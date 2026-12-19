"""Pure-stdlib T4 controlled ablation workspace materializer and verifier.

Materializes isolated ``control`` and ``treatment`` stage plans and
``scripts/continue_classical.py`` invocations from a verified
``t4-ablation-plan-v1`` spec (``scripts/colab_r4/ablation_plan.py``), writes a
tamper-evident workspace manifest, and verifies workspace integrity on disk.

Aligned with ``scripts/continue_classical.py`` stage-plan keys
(``repetition_weight``, ``repetition_scope``, ``epoch_window_shifts``,
``allow_extra_window``) and CLI flags (``--pilot-updates`` / ``--full-stage``).

No PyTorch, NumPy, GPU, or cloud access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.ablation_plan import AblationSpecError, verify_ablation_spec  # noqa: E402

WORKSPACE_FORMAT = "t4-ablation-workspace-v1"
STAGE_PLAN_FORMAT = "classical-continuation-plan-v1"
MAX_PILOT_UPDATES = 300
MAX_SAVE_EVERY = 250
MAX_SAVE_SECONDS = 300
VALID_DEVICES = ("auto", "cpu", "cuda")
ARMS = ("control", "treatment")

# Exact stage-plan keys required by scripts/continue_classical.py:prepare().
REQUIRED_BASE_PLAN_KEYS = (
    "format",
    "parent",
    "data_identity",
    "epochs",
    "context",
    "batch",
    "accumulation",
    "seed",
    "learning_rate",
    "warmup_updates",
    "checkpoint_ratio",
    "diagnosis",
    "admission_report_sha256",
)


class AblationRunnerError(ValueError):
    """Structured error raised when ablation workspace operations fail."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise AblationRunnerError("invalid-arm", f"arm must be one of {ARMS}, got {arm!r}")
    return arm


def _require_non_empty_str(value: Any, code: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AblationRunnerError(code, f"{label} must be a non-empty string")
    return value


def _validate_base_stage_plan(base_stage_plan: Any) -> None:
    if not isinstance(base_stage_plan, dict):
        raise AblationRunnerError("invalid-plan", "base_stage_plan must be a dict")

    missing = [k for k in REQUIRED_BASE_PLAN_KEYS if k not in base_stage_plan]
    if missing:
        raise AblationRunnerError(
            "invalid-plan",
            f"base_stage_plan missing required keys: {', '.join(missing)}",
        )

    if base_stage_plan.get("format") != STAGE_PLAN_FORMAT:
        raise AblationRunnerError(
            "invalid-plan",
            f"base_stage_plan format must be {STAGE_PLAN_FORMAT!r}",
        )

    for key in ("epochs", "context", "batch", "accumulation", "warmup_updates"):
        val = base_stage_plan.get(key)
        if type(val) is not int or val < 1:
            raise AblationRunnerError("invalid-plan", f"base_stage_plan.{key} must be a positive int")

    if type(base_stage_plan.get("seed")) is not int:
        raise AblationRunnerError("invalid-plan", "base_stage_plan.seed must be an int")

    lr = base_stage_plan.get("learning_rate")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise AblationRunnerError("invalid-plan", "base_stage_plan.learning_rate must be finite and > 0")

    ratio = base_stage_plan.get("checkpoint_ratio")
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or not 0 <= ratio <= 1
    ):
        raise AblationRunnerError(
            "invalid-plan", "base_stage_plan.checkpoint_ratio must be finite and in [0, 1]"
        )

    _require_non_empty_str(base_stage_plan.get("diagnosis"), "invalid-plan", "base_stage_plan.diagnosis")
    _require_non_empty_str(
        base_stage_plan.get("admission_report_sha256"),
        "invalid-plan",
        "base_stage_plan.admission_report_sha256",
    )

    parent = base_stage_plan.get("parent")
    if not isinstance(parent, dict):
        raise AblationRunnerError("invalid-plan", "base_stage_plan.parent must be a dict")
    if not isinstance(parent.get("model"), dict):
        raise AblationRunnerError("invalid-plan", "base_stage_plan.parent.model must be a dict")
    _require_non_empty_str(
        parent.get("tokenizer_sha256"), "invalid-plan", "base_stage_plan.parent.tokenizer_sha256"
    )


def materialize_arm_stage_plan(
    spec: Dict[str, Any],
    arm: str,
    base_stage_plan: Dict[str, Any],
) -> Dict[str, Any]:
    """Build an isolated, deep-copied stage plan for ``control`` or ``treatment``.

    Preserves ``base_stage_plan['parent']['model']`` and
    ``base_stage_plan['parent']['tokenizer_sha256']`` required by
    ``scripts/continue_classical.py``, maps repetition settings onto the
    trainer's canonical ``repetition_weight`` and ``repetition_scope`` keys,
    and ensures ``control`` never inherits treatment-only knobs.
    """
    try:
        verified = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationRunnerError("invalid-spec", str(exc)) from exc

    _validate_arm(arm)
    _validate_base_stage_plan(base_stage_plan)

    plan_data_id = base_stage_plan.get("data_identity")
    spec_data_id = verified["data_identity"]
    if plan_data_id != spec_data_id:
        raise AblationRunnerError(
            "data-identity-mismatch",
            f"base_stage_plan data_identity {plan_data_id!r} != spec data_identity {spec_data_id!r}",
        )

    parent_spec = verified["parent"]
    arm_spec = verified[arm]
    source_run_id = parent_spec["source_run_id"]
    arm_run_id = arm_spec["run_id"]
    if arm_run_id == source_run_id:
        raise AblationRunnerError(
            "arm-collision",
            f"{arm} run_id {arm_run_id!r} collides with parent source_run_id",
        )

    plan = copy.deepcopy(base_stage_plan)
    plan["run_id"] = arm_run_id

    merged_parent = dict(plan["parent"])
    merged_parent.update(
        {
            "sha256": parent_spec["sha256"],
            "fingerprint": parent_spec["fingerprint"],
            "updates": parent_spec["updates"],
            "tokens": parent_spec["tokens"],
            "file_id": parent_spec["file_id"],
        }
    )
    plan["parent"] = merged_parent

    # Strip non-trainer legacy aliases before applying arm policy.
    plan.pop("unlikelihood_weight", None)
    plan.pop("han_local", None)

    if arm == "control":
        plan["repetition_weight"] = 0.0
        for treatment_key in (
            "repetition_scope",
            "epoch_window_shifts",
            "allow_extra_window",
        ):
            plan.pop(treatment_key, None)
    else:
        plan["repetition_weight"] = float(verified["unlikelihood_weight"])
        if verified["han_local"]:
            plan["repetition_scope"] = "han_local"
        else:
            plan.pop("repetition_scope", None)

        shifts = list(verified["epoch_window_shifts"])
        allow_extra = bool(verified["allow_extra_window"])
        if shifts:
            if len(shifts) != plan["epochs"]:
                raise AblationRunnerError(
                    "invalid-windows",
                    f"epoch_window_shifts length ({len(shifts)}) must equal plan epochs ({plan['epochs']})",
                )
            plan["epoch_window_shifts"] = shifts
        else:
            plan.pop("epoch_window_shifts", None)

        if allow_extra:
            if not shifts:
                raise AblationRunnerError(
                    "invalid-windows",
                    "allow_extra_window requires non-empty epoch_window_shifts matching plan epochs",
                )
            plan["allow_extra_window"] = True
        else:
            plan.pop("allow_extra_window", None)

    plan["ablation_arm"] = arm
    plan["ablation_spec_sha256"] = verified["spec_sha256"]
    plan["budget_updates"] = verified["budget_updates"]
    return plan


def build_arm_command(
    spec: Dict[str, Any],
    arm: str,
    *,
    python_bin: str,
    script_path: str,
    packed_dir: str,
    plan_path: str,
    parent_checkpoint_path: str,
    out_dir: str,
    journal_dir: str,
    device: str = "cuda",
    save_every: int = 100,
    save_seconds: int = 180,
    generation_tokens: int = 120,
    eval_every: Optional[int] = None,
    eval_batches: Optional[int] = None,
    revision: Optional[str] = None,
    allow_full_stage: bool = False,
) -> List[str]:
    """Emit the ``scripts/continue_classical.py`` argv list for one ablation arm.

    Enforces the trainer's explicit pilot/full-stage boundary: budgets in
    ``1..300`` emit ``--pilot-updates <budget_updates>``; budgets above 300
    require ``allow_full_stage=True`` and emit ``--full-stage``.
    """
    try:
        verified = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationRunnerError("invalid-spec", str(exc)) from exc

    _validate_arm(arm)

    for label, val in (
        ("python_bin", python_bin),
        ("script_path", script_path),
        ("packed_dir", packed_dir),
        ("plan_path", plan_path),
        ("parent_checkpoint_path", parent_checkpoint_path),
        ("out_dir", out_dir),
        ("journal_dir", journal_dir),
        ("device", device),
    ):
        _require_non_empty_str(val, "invalid-arg", label)

    if device not in VALID_DEVICES:
        raise AblationRunnerError("invalid-arg", f"device must be one of {VALID_DEVICES}, got {device!r}")

    if Path(out_dir) == Path(journal_dir):
        raise AblationRunnerError("path-collision", "out_dir must differ from journal_dir")

    if type(save_every) is not int or not 1 <= save_every <= MAX_SAVE_EVERY:
        raise AblationRunnerError(
            "invalid-arg", f"save_every must be an int in 1..{MAX_SAVE_EVERY}"
        )
    if (
        isinstance(save_seconds, bool)
        or not isinstance(save_seconds, (int, float))
        or not math.isfinite(save_seconds)
        or not 0 < save_seconds <= MAX_SAVE_SECONDS
    ):
        raise AblationRunnerError(
            "invalid-arg", f"save_seconds must be in (0, {MAX_SAVE_SECONDS}]"
        )
    if type(generation_tokens) is not int or generation_tokens <= 0:
        raise AblationRunnerError("invalid-arg", "generation_tokens must be a positive int")

    effective_eval_every = verified["eval_every"] if eval_every is None else eval_every
    effective_eval_batches = verified["eval_batches"] if eval_batches is None else eval_batches
    if type(effective_eval_every) is not int or effective_eval_every <= 0:
        raise AblationRunnerError("invalid-arg", "eval_every must be a positive int")
    if type(effective_eval_batches) is not int or effective_eval_batches <= 0:
        raise AblationRunnerError("invalid-arg", "eval_batches must be a positive int")

    if type(allow_full_stage) is not bool:
        raise AblationRunnerError("invalid-arg", "allow_full_stage must be a bool")

    budget_updates = verified["budget_updates"]
    budget_flags: List[str]
    if budget_updates <= MAX_PILOT_UPDATES:
        budget_flags = ["--pilot-updates", str(budget_updates)]
    elif allow_full_stage:
        budget_flags = ["--full-stage"]
    else:
        raise AblationRunnerError(
            "budget-exceeds-pilot-limit",
            f"budget_updates={budget_updates} exceeds continue_classical.py --pilot-updates cap "
            f"({MAX_PILOT_UPDATES}); pass allow_full_stage=True to emit --full-stage explicitly",
        )

    folder_id = verified[arm]["folder_id"]

    cmd = [
        python_bin,
        script_path,
        "--packed",
        packed_dir,
        "--plan",
        plan_path,
        "--parent-checkpoint",
        parent_checkpoint_path,
        "--device",
        device,
        *budget_flags,
        "--save-every",
        str(save_every),
        "--save-seconds",
        str(save_seconds),
        "--eval-every",
        str(effective_eval_every),
        "--eval-batches",
        str(effective_eval_batches),
        "--generation-tokens",
        str(generation_tokens),
        "--out",
        out_dir,
        "--folder-id",
        folder_id,
        "--journal-dir",
        journal_dir,
    ]
    if revision is not None:
        _require_non_empty_str(revision, "invalid-arg", "revision")
        cmd.extend(["--revision", revision])
    return cmd


def _write_exclusive_json(path: Path, payload: Any) -> str:
    if path.exists():
        raise AblationRunnerError("file-exists", f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (_canonical_json_bytes(payload).decode("utf-8") + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_file(path)


def prepare_ablation_workspace(
    spec: Dict[str, Any],
    base_stage_plan: Dict[str, Any],
    workspace_root: Union[str, Path],
    *,
    python_bin: str = "/usr/bin/python3",
    script_path: str,
    packed_dir: str,
    parent_checkpoint_path: str,
    device: str = "cuda",
    save_every: int = 100,
    save_seconds: int = 180,
    generation_tokens: int = 120,
    revision: Optional[str] = None,
    allow_full_stage: bool = False,
) -> Dict[str, Any]:
    """Create an isolated control/treatment workspace and write a SHA-256 manifest."""
    try:
        verified = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationRunnerError("invalid-spec", str(exc)) from exc

    # Validate stage plans and commands BEFORE creating any directories on disk.
    root = Path(workspace_root)
    reserved_rel = (
        "ablation-spec.json",
        "control/stage-plan.json",
        "treatment/stage-plan.json",
        "commands.json",
        "manifest.json",
    )
    for rel in reserved_rel:
        target = root / rel
        if target.exists():
            raise AblationRunnerError("file-exists", f"refusing to overwrite existing file: {target}")

    arm_dirs: Dict[str, Dict[str, Path]] = {}
    for arm in ARMS:
        arm_root = root / arm
        out_dir = arm_root / "out"
        journal_dir = arm_root / "upload-journal"
        for d in (out_dir, journal_dir):
            if d.exists():
                raise AblationRunnerError("file-exists", f"refusing to reuse existing directory: {d}")
        arm_dirs[arm] = {
            "plan": arm_root / "stage-plan.json",
            "out": out_dir,
            "journal": journal_dir,
        }

    control_plan = materialize_arm_stage_plan(verified, "control", base_stage_plan)
    treatment_plan = materialize_arm_stage_plan(verified, "treatment", base_stage_plan)

    commands = {
        arm: build_arm_command(
            verified,
            arm,
            python_bin=python_bin,
            script_path=script_path,
            packed_dir=packed_dir,
            plan_path=str(arm_dirs[arm]["plan"]),
            parent_checkpoint_path=parent_checkpoint_path,
            out_dir=str(arm_dirs[arm]["out"]),
            journal_dir=str(arm_dirs[arm]["journal"]),
            device=device,
            save_every=save_every,
            save_seconds=save_seconds,
            generation_tokens=generation_tokens,
            revision=revision,
            allow_full_stage=allow_full_stage,
        )
        for arm in ARMS
    }

    for arm in ARMS:
        arm_dirs[arm]["out"].mkdir(parents=True, exist_ok=False)
        arm_dirs[arm]["journal"].mkdir(parents=True, exist_ok=False)

    all_paths = [
        arm_dirs["control"]["out"],
        arm_dirs["control"]["journal"],
        arm_dirs["treatment"]["out"],
        arm_dirs["treatment"]["journal"],
    ]
    if len({p.resolve() for p in all_paths}) != len(all_paths):
        raise AblationRunnerError("path-collision", "arm output and journal paths must be disjoint")

    files: List[Dict[str, str]] = [
        {
            "path": "ablation-spec.json",
            "sha256": _write_exclusive_json(root / "ablation-spec.json", verified),
        },
        {
            "path": "control/stage-plan.json",
            "sha256": _write_exclusive_json(arm_dirs["control"]["plan"], control_plan),
        },
        {
            "path": "treatment/stage-plan.json",
            "sha256": _write_exclusive_json(arm_dirs["treatment"]["plan"], treatment_plan),
        },
        {
            "path": "commands.json",
            "sha256": _write_exclusive_json(root / "commands.json", commands),
        },
    ]

    manifest_body = {
        "format": WORKSPACE_FORMAT,
        "spec_sha256": verified["spec_sha256"],
        "files": files,
    }
    manifest_sha256 = _sha256_bytes(_canonical_json_bytes(manifest_body))
    manifest = {**manifest_body, "manifest_sha256": manifest_sha256}
    _write_exclusive_json(root / "manifest.json", manifest)
    return manifest


def _flag_value(cmd: List[str], flag: str) -> Optional[str]:
    if flag not in cmd:
        return None
    idx = cmd.index(flag) + 1
    if idx >= len(cmd):
        return None
    return cmd[idx]


def verify_ablation_workspace(workspace_root: Union[str, Path]) -> Dict[str, Any]:
    """Verify workspace manifest digest, all file digests, spec, and arm isolation."""
    root = Path(workspace_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise AblationRunnerError("missing-manifest", f"manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != WORKSPACE_FORMAT:
        raise AblationRunnerError("invalid-manifest", "unexpected workspace manifest format")

    recorded_manifest_sha = manifest.get("manifest_sha256")
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if _sha256_bytes(_canonical_json_bytes(manifest_body)) != recorded_manifest_sha:
        raise AblationRunnerError("manifest-tampered", "manifest_sha256 verification failed")

    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise AblationRunnerError("invalid-manifest", "manifest files list is empty")

    listed_paths = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise AblationRunnerError("invalid-manifest", "malformed manifest file entry")
        rel = entry.get("path")
        expected_sha = entry.get("sha256")
        if not isinstance(rel, str) or not isinstance(expected_sha, str):
            raise AblationRunnerError("invalid-manifest", "malformed manifest file entry")
        target = root / rel
        if not target.is_file():
            raise AblationRunnerError("missing-file", f"workspace file missing: {rel}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise AblationRunnerError("file-tampered", f"SHA-256 mismatch for {rel}")
        listed_paths.add(rel)

    required_paths = {
        "ablation-spec.json",
        "control/stage-plan.json",
        "treatment/stage-plan.json",
        "commands.json",
    }
    if not required_paths <= listed_paths:
        raise AblationRunnerError("invalid-manifest", "manifest missing required workspace files")

    spec = json.loads((root / "ablation-spec.json").read_text(encoding="utf-8"))
    try:
        verified = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationRunnerError("invalid-spec", str(exc)) from exc

    if manifest.get("spec_sha256") != verified["spec_sha256"]:
        raise AblationRunnerError(
            "spec-mismatch", "manifest spec_sha256 does not match ablation-spec.json"
        )

    ctrl_plan = json.loads((root / "control/stage-plan.json").read_text(encoding="utf-8"))
    treat_plan = json.loads((root / "treatment/stage-plan.json").read_text(encoding="utf-8"))
    commands = json.loads((root / "commands.json").read_text(encoding="utf-8"))

    # Control isolation checks
    if ctrl_plan.get("repetition_weight") != 0.0:
        raise AblationRunnerError(
            "arm-contamination", "control stage plan must force repetition_weight=0.0"
        )
    for forbidden_key in ("repetition_scope", "epoch_window_shifts", "allow_extra_window"):
        if forbidden_key in ctrl_plan:
            raise AblationRunnerError(
                "arm-contamination", f"control stage plan must not set {forbidden_key}"
            )

    # Treatment alignment checks
    if treat_plan.get("repetition_weight") != float(verified["unlikelihood_weight"]):
        raise AblationRunnerError(
            "arm-mismatch", "treatment repetition_weight disagrees with ablation spec"
        )
    if verified["han_local"] and treat_plan.get("repetition_scope") != "han_local":
        raise AblationRunnerError(
            "arm-mismatch", "treatment repetition_scope must be 'han_local' when han_local=True"
        )

    if ctrl_plan.get("run_id") != verified["control"]["run_id"]:
        raise AblationRunnerError("arm-mismatch", "control stage plan run_id disagrees with spec")
    if treat_plan.get("run_id") != verified["treatment"]["run_id"]:
        raise AblationRunnerError("arm-mismatch", "treatment stage plan run_id disagrees with spec")
    if ctrl_plan.get("run_id") == treat_plan.get("run_id"):
        raise AblationRunnerError("arm-collision", "control and treatment run_id must differ")

    out_dirs = set()
    journal_dirs = set()
    source_folder_id = verified["parent"]["source_folder_id"]
    for arm in ARMS:
        cmd = commands.get(arm)
        if not isinstance(cmd, list):
            raise AblationRunnerError("invalid-commands", f"missing or malformed command for {arm}")
        folder_val = _flag_value(cmd, "--folder-id")
        if folder_val != verified[arm]["folder_id"] or folder_val == source_folder_id:
            raise AblationRunnerError("folder-mismatch", f"{arm} command --folder-id mismatch")
        out_val = _flag_value(cmd, "--out")
        journal_val = _flag_value(cmd, "--journal-dir")
        if not out_val or not journal_val or out_val == journal_val:
            raise AblationRunnerError("path-collision", f"{arm} command missing or colliding --out/--journal-dir")
        out_dirs.add(out_val)
        journal_dirs.add(journal_val)

        pilot_val = _flag_value(cmd, "--pilot-updates")
        has_full = "--full-stage" in cmd
        if (pilot_val is None) == (not has_full):
            raise AblationRunnerError(
                "invalid-commands", f"{arm} command must specify exactly one of --pilot-updates or --full-stage"
            )
        if pilot_val is not None and pilot_val != str(verified["budget_updates"]):
            raise AblationRunnerError(
                "invalid-commands", f"{arm} command --pilot-updates disagrees with budget_updates"
            )

    if len(out_dirs) != len(ARMS) or len(journal_dirs) != len(ARMS) or (out_dirs & journal_dirs):
        raise AblationRunnerError("path-collision", "control and treatment --out/--journal-dir must be disjoint")

    return manifest


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare or verify an isolated T4 ablation workspace (pure stdlib).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="materialize an ablation workspace")
    mode.add_argument(
        "--verify-workspace",
        metavar="WORKSPACE_DIR",
        help="verify an existing ablation workspace manifest and files",
    )

    p.add_argument("--spec", help="path to ablation-spec.json (--prepare)")
    p.add_argument("--base-plan", help="path to base stage-plan.json (--prepare)")
    p.add_argument("--workspace-root", help="target workspace directory (--prepare)")
    p.add_argument("--python-bin", default="/usr/bin/python3")
    p.add_argument("--script-path", default="scripts/continue_classical.py")
    p.add_argument("--packed-dir")
    p.add_argument("--parent-checkpoint-path")
    p.add_argument("--device", default="cuda", choices=VALID_DEVICES)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--save-seconds", type=int, default=180)
    p.add_argument("--generation-tokens", type=int, default=120)
    p.add_argument("--revision", default=None)
    p.add_argument("--allow-full-stage", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.verify_workspace:
        manifest = verify_ablation_workspace(args.verify_workspace)
        print(
            json.dumps(
                {"verified": True, "manifest_sha256": manifest["manifest_sha256"]},
                sort_keys=True,
            )
        )
        return 0

    for name, val in (
        ("--spec", args.spec),
        ("--base-plan", args.base_plan),
        ("--workspace-root", args.workspace_root),
        ("--packed-dir", args.packed_dir),
        ("--parent-checkpoint-path", args.parent_checkpoint_path),
    ):
        if not val:
            raise AblationRunnerError("missing-arg", f"{name} is required with --prepare")

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    base_plan = json.loads(Path(args.base_plan).read_text(encoding="utf-8"))
    manifest = prepare_ablation_workspace(
        spec,
        base_plan,
        args.workspace_root,
        python_bin=args.python_bin,
        script_path=args.script_path,
        packed_dir=args.packed_dir,
        parent_checkpoint_path=args.parent_checkpoint_path,
        device=args.device,
        save_every=args.save_every,
        save_seconds=args.save_seconds,
        generation_tokens=args.generation_tokens,
        revision=args.revision,
        allow_full_stage=args.allow_full_stage,
    )
    print(json.dumps(manifest, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
