"""Pure-stdlib T4 controlled ablation plan builder and promotion-gate verifier.

Builds a deterministic, canonical JSON contract pairing a control arm and a
treatment arm, both isolated from a verified parent checkpoint, for small-budget
T4 ablation trials (``han_local`` repetition unlikelihood and/or
``epoch_window_shifts`` + ``allow_extra_window``). Verifies the contract before
any training starts and scores paired outcomes against a conservative promotion
gate.

No PyTorch, NumPy, GPU, or cloud access. Only synthetic IDs appear in tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_FORMAT = "t4-ablation-plan-v1"

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX = re.compile(r"[0-9a-f]+\Z")


class AblationSpecError(ValueError):
    """Structured validation error for ablation specs.

    ``errors`` is a list of dicts with keys ``code``, ``field``, ``message``.
    """

    def __init__(self, errors: List[Dict[str, str]]):
        self.errors = errors
        super().__init__(
            "; ".join(f"{e.get('code')}:{e.get('field')}:{e.get('message')}" for e in errors)
        )


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _spec_digest(spec: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(spec)).hexdigest()


def build_ablation_spec(
    *,
    # Verified parent checkpoint identity.
    file_id: str,
    sha256: str,
    fingerprint: str,
    updates: int,
    tokens: int,
    source_run_id: str,
    source_folder_id: str,
    # Paired arm identity (both arms inherit the single parent checkpoint).
    control_run_id: str,
    control_folder_id: str,
    treatment_run_id: str,
    treatment_folder_id: str,
    # Trial budget.
    budget_updates: int,
    # Repetition unlikelihood (han_local scope).
    han_local: bool = False,
    unlikelihood_weight: float = 0.0,
    # Window schedule.
    epoch_window_shifts: Optional[List[int]] = None,
    allow_extra_window: bool = False,
    # Data identity and evaluation protocol (shared by both arms).
    data_identity: str,
    eval_seed: int = 8675309,
    eval_batches: int = 8,
    eval_every: int = 500,
) -> Dict[str, Any]:
    """Build a deterministic canonical ablation spec.

    Returns a dict with a ``spec_sha256`` field that is the SHA-256 of the
    canonical JSON of every other field. Raises :class:`AblationSpecError` with
    a structured list of errors (``code``/``field``/``message``) on invalid
    input.
    """
    errors: List[Dict[str, str]] = []

    def need(cond: bool, code: str, field: str, message: str) -> None:
        if not cond:
            errors.append({"code": code, "field": field, "message": message})

    # --- Parent checkpoint identity -------------------------------------
    need(isinstance(file_id, str) and bool(file_id), "invalid-parent", "parent.file_id", "parent file_id is required")
    need(_is_hex64(sha256), "invalid-parent", "parent.sha256", "parent sha256 must be lowercase 64-hex")
    need(
        isinstance(fingerprint, str) and bool(fingerprint) and bool(_HEX.fullmatch(fingerprint)),
        "invalid-parent",
        "parent.fingerprint",
        "parent fingerprint must be hex",
    )
    need(type(updates) is int and updates >= 0, "invalid-parent", "parent.updates", "parent updates must be a non-negative int")
    need(type(tokens) is int and tokens >= 0, "invalid-parent", "parent.tokens", "parent tokens must be a non-negative int")
    need(isinstance(source_run_id, str) and bool(source_run_id), "invalid-parent", "parent.source_run_id", "source_run_id is required")
    need(isinstance(source_folder_id, str) and bool(source_folder_id), "invalid-parent", "parent.source_folder_id", "source_folder_id is required")

    # --- Arm identity ----------------------------------------------------
    for name, value in (
        ("control_run_id", control_run_id),
        ("control_folder_id", control_folder_id),
        ("treatment_run_id", treatment_run_id),
        ("treatment_folder_id", treatment_folder_id),
    ):
        need(isinstance(value, str) and bool(value), "invalid-arm", name, f"{name} is required")

    # --- Collision protection (frozen live stream) -----------------------
    need(control_run_id != treatment_run_id, "arm-collision", "control_run_id", "control run_id must differ from treatment run_id")
    need(control_folder_id != treatment_folder_id, "arm-collision", "control_folder_id", "control folder_id must differ from treatment folder_id")
    need(control_run_id != source_run_id, "arm-collision", "control_run_id", "control run_id must differ from source_run_id")
    need(control_folder_id != source_folder_id, "arm-collision", "control_folder_id", "control folder_id must differ from source_folder_id")
    need(treatment_run_id != source_run_id, "arm-collision", "treatment_run_id", "treatment run_id must differ from source_run_id")
    need(treatment_folder_id != source_folder_id, "arm-collision", "treatment_folder_id", "treatment folder_id must differ from source_folder_id")

    # --- Data identity ---------------------------------------------------
    need(isinstance(data_identity, str) and bool(data_identity), "invalid-data", "data_identity", "data_identity is required")

    # --- Trial budget ----------------------------------------------------
    need(type(budget_updates) is int and budget_updates > 0, "invalid-budget", "budget_updates", "budget_updates must be a positive int")

    # --- Repetition unlikelihood -----------------------------------------
    need(type(han_local) is bool, "invalid-repetition", "han_local", "han_local must be a boolean")
    need(
        _is_finite_number(unlikelihood_weight) and unlikelihood_weight >= 0.0,
        "invalid-repetition",
        "unlikelihood_weight",
        "unlikelihood_weight must be finite and >= 0",
    )
    if han_local and unlikelihood_weight <= 0.0:
        errors.append(
            {
                "code": "invalid-repetition",
                "field": "unlikelihood_weight",
                "message": "unlikelihood_weight must be > 0 when han_local is enabled",
            }
        )

    # --- Window schedule -------------------------------------------------
    need(type(allow_extra_window) is bool, "invalid-windows", "allow_extra_window", "allow_extra_window must be a boolean")
    shifts: List[int] = list(epoch_window_shifts) if epoch_window_shifts is not None else []
    need(
        all(type(s) is int and s >= 0 for s in shifts),
        "invalid-windows",
        "epoch_window_shifts",
        "epoch_window_shifts must be a list of non-negative ints",
    )

    # --- Evaluation protocol ---------------------------------------------
    need(type(eval_seed) is int and eval_seed >= 0, "invalid-eval", "eval_seed", "eval_seed must be a non-negative int")
    need(type(eval_batches) is int and eval_batches >= 1, "invalid-eval", "eval_batches", "eval_batches must be >= 1")
    need(type(eval_every) is int and eval_every >= 1, "invalid-eval", "eval_every", "eval_every must be >= 1")

    if errors:
        raise AblationSpecError(errors)

    parent = {
        "file_id": file_id,
        "sha256": sha256,
        "fingerprint": fingerprint,
        "updates": updates,
        "tokens": tokens,
        "source_run_id": source_run_id,
        "source_folder_id": source_folder_id,
    }
    control = {"run_id": control_run_id, "folder_id": control_folder_id}
    treatment = {"run_id": treatment_run_id, "folder_id": treatment_folder_id}

    spec: Dict[str, Any] = {
        "format": _FORMAT,
        "parent": parent,
        "control": control,
        "treatment": treatment,
        "budget_updates": budget_updates,
        "han_local": han_local,
        "unlikelihood_weight": float(unlikelihood_weight),
        "epoch_window_shifts": shifts,
        "allow_extra_window": allow_extra_window,
        "data_identity": data_identity,
        "eval_seed": eval_seed,
        "eval_batches": eval_batches,
        "eval_every": eval_every,
    }
    # spec_sha256 covers every field except itself so the digest is self-consistent.
    spec["spec_sha256"] = _spec_digest(spec)
    return spec


def verify_ablation_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly validate an ablation contract.

    Returns the spec on success. Raises :class:`AblationSpecError` with a
    structured list of errors (``code``/``field``/``message``) on any violation:

    * control/treatment ``run_id``/``folder_id`` collide with each other or with
      ``source_run_id``/``source_folder_id`` (protects the frozen live stream),
    * arms disagree on parent checkpoint ``sha256``/``fingerprint``,
      ``data_identity``, ``budget_updates``, or evaluation seed/protocol,
    * ``budget_updates <= 0``, invalid ``unlikelihood_weight`` (negative or
      non-finite), or invalid ``epoch_window_shifts``,
    * ``spec_sha256`` fails verification when present.
    """
    errors: List[Dict[str, str]] = []

    def need(cond: bool, code: str, field: str, message: str) -> None:
        if not cond:
            errors.append({"code": code, "field": field, "message": message})

    if not isinstance(spec, dict):
        raise AblationSpecError(
            [{"code": "invalid-spec", "field": "spec", "message": "spec must be a JSON object"}]
        )

    if spec.get("format") != _FORMAT:
        errors.append(
            {
                "code": "invalid-spec",
                "field": "format",
                "message": f"unsupported format: {spec.get('format')!r}",
            }
        )

    parent = spec.get("parent")
    control = spec.get("control")
    treatment = spec.get("treatment")
    if not (isinstance(parent, dict) and isinstance(control, dict) and isinstance(treatment, dict)):
        if errors:
            raise AblationSpecError(errors)
        raise AblationSpecError(
            [
                {
                    "code": "invalid-spec",
                    "field": "parent/control/treatment",
                    "message": "parent, control and treatment must be objects",
                }
            ]
        )

    # --- Parent checkpoint identity -------------------------------------
    need(_is_hex64(parent.get("sha256")), "parent-mismatch", "parent.sha256", "parent sha256 must be lowercase 64-hex")
    need(
        isinstance(parent.get("fingerprint"), str)
        and bool(parent["fingerprint"])
        and bool(_HEX.fullmatch(parent["fingerprint"])),
        "parent-mismatch",
        "parent.fingerprint",
        "parent fingerprint must be hex",
    )
    need(
        type(parent.get("updates")) is int and parent["updates"] >= 0,
        "parent-mismatch",
        "parent.updates",
        "parent updates must be a non-negative int",
    )
    need(
        type(parent.get("tokens")) is int and parent["tokens"] >= 0,
        "parent-mismatch",
        "parent.tokens",
        "parent tokens must be a non-negative int",
    )
    need(
        isinstance(parent.get("source_run_id"), str) and bool(parent["source_run_id"]),
        "parent-mismatch",
        "parent.source_run_id",
        "parent source_run_id is required",
    )
    need(
        isinstance(parent.get("source_folder_id"), str) and bool(parent["source_folder_id"]),
        "parent-mismatch",
        "parent.source_folder_id",
        "parent source_folder_id is required",
    )

    # --- Arm identity ----------------------------------------------------
    for arm_name, arm in (("control", control), ("treatment", treatment)):
        for key in ("run_id", "folder_id"):
            need(
                isinstance(arm.get(key), str) and bool(arm[key]),
                f"invalid-{arm_name}",
                f"{arm_name}.{key}",
                f"{arm_name} {key} is required",
            )

    # --- Collision protection (frozen live stream) -----------------------
    c_run, c_folder = control["run_id"], control["folder_id"]
    t_run, t_folder = treatment["run_id"], treatment["folder_id"]
    s_run, s_folder = parent["source_run_id"], parent["source_folder_id"]
    need(c_run != t_run, "arm-collision", "control.run_id", "control run_id must differ from treatment run_id")
    need(c_folder != t_folder, "arm-collision", "control.folder_id", "control folder_id must differ from treatment folder_id")
    need(c_run != s_run, "arm-collision", "control.run_id", "control run_id must differ from source_run_id")
    need(c_folder != s_folder, "arm-collision", "control.folder_id", "control folder_id must differ from source_folder_id")
    need(t_run != s_run, "arm-collision", "treatment.run_id", "treatment run_id must differ from source_run_id")
    need(t_folder != s_folder, "arm-collision", "treatment.folder_id", "treatment folder_id must differ from source_folder_id")

    # --- Arm agreement on shared contract --------------------------------
    need(
        isinstance(spec.get("data_identity"), str) and bool(spec["data_identity"]),
        "arm-disagreement",
        "data_identity",
        "data_identity is required",
    )
    need(
        type(spec.get("budget_updates")) is int and spec["budget_updates"] > 0,
        "arm-disagreement",
        "budget_updates",
        "budget_updates must be a positive int",
    )
    need(
        type(spec.get("eval_seed")) is int and spec["eval_seed"] >= 0,
        "arm-disagreement",
        "eval_seed",
        "eval_seed must be a non-negative int",
    )
    need(
        type(spec.get("eval_batches")) is int and spec["eval_batches"] >= 1,
        "arm-disagreement",
        "eval_batches",
        "eval_batches must be >= 1",
    )
    need(
        type(spec.get("eval_every")) is int and spec["eval_every"] >= 1,
        "arm-disagreement",
        "eval_every",
        "eval_every must be >= 1",
    )
    need(type(spec.get("han_local")) is bool, "arm-disagreement", "han_local", "han_local must be a boolean")
    need(
        _is_finite_number(spec.get("unlikelihood_weight")) and spec["unlikelihood_weight"] >= 0.0,
        "arm-disagreement",
        "unlikelihood_weight",
        "unlikelihood_weight must be finite and >= 0",
    )
    if spec.get("han_local") and spec.get("unlikelihood_weight", 0.0) <= 0.0:
        errors.append(
            {
                "code": "arm-disagreement",
                "field": "unlikelihood_weight",
                "message": "unlikelihood_weight must be > 0 when han_local is enabled",
            }
        )
    need(type(spec.get("allow_extra_window")) is bool, "arm-disagreement", "allow_extra_window", "allow_extra_window must be a boolean")
    shifts = spec.get("epoch_window_shifts")
    need(
        isinstance(shifts, list) and all(type(s) is int and s >= 0 for s in shifts),
        "arm-disagreement",
        "epoch_window_shifts",
        "epoch_window_shifts must be a list of non-negative ints",
    )

    # --- spec_sha256 verification when present ---------------------------
    spec_sha = spec.get("spec_sha256")
    if spec_sha is not None:
        need(_is_hex64(spec_sha), "digest-mismatch", "spec_sha256", "spec_sha256 must be lowercase 64-hex")
        without_digest = {k: v for k, v in spec.items() if k != "spec_sha256"}
        if _spec_digest(without_digest) != spec_sha:
            errors.append(
                {
                    "code": "digest-mismatch",
                    "field": "spec_sha256",
                    "message": "spec_sha256 does not match canonical spec",
                }
            )

    if errors:
        raise AblationSpecError(errors)
    return spec


DEFAULT_POLICY: Dict[str, Any] = {
    "ppl_max_relative_increase": 0.0,
    "cloze_top1_min_delta": 0.0,
    "variant_acc_min_delta": 0.0,
    "allow_loop_regression": False,
    "allow_short_eos_regression": False,
    "require_measurable_improvement": True,
}


def _metric(metrics: Dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def evaluate_ablation_gate(
    control_metrics: Dict[str, Any],
    treatment_metrics: Dict[str, Any],
    policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate paired control vs treatment outcomes.

    Metrics keys read from each arm: ``old_ppl`` / ``new_ppl``, ``cloze_top1``,
    ``variant_acc``, ``loop_count``, ``short_eos_count``. The gate compares the
    treatment's ``new_ppl`` against the control's ``old_ppl`` baseline, requires
    cloze/variant to not regress beyond tolerance, forbids loop/short_eos
    regression unless the policy allows it, and requires a measurable
    improvement when configured.

    Returns ``{"promote": bool, "checks": [...], "reasons": [...]}``. Each check
    is ``{"name", "passed", "detail"}``.
    """
    if not isinstance(control_metrics, dict) or not isinstance(treatment_metrics, dict):
        raise ValueError("control_metrics and treatment_metrics must be objects")

    if policy is None:
        gate_policy: Dict[str, Any] = dict(DEFAULT_POLICY)
    else:
        gate_policy = dict(DEFAULT_POLICY)
        gate_policy.update(policy)

    checks: List[Dict[str, Any]] = []
    reasons: List[str] = []
    promote = True

    def fail(name: str, detail: str) -> None:
        nonlocal promote
        checks.append({"name": name, "passed": False, "detail": detail})
        reasons.append(detail)
        promote = False

    def pass_(name: str, detail: str) -> None:
        checks.append({"name": name, "passed": True, "detail": detail})

    ppl_tol = float(gate_policy.get("ppl_max_relative_increase", 0.0))
    cloze_delta = float(gate_policy.get("cloze_top1_min_delta", 0.0))
    var_delta = float(gate_policy.get("variant_acc_min_delta", 0.0))

    # PPL: treatment new_ppl must not regress beyond tolerance vs control old_ppl.
    ctrl_ppl = _metric(control_metrics, "old_ppl", "ppl", "baseline_ppl")
    treat_ppl = _metric(treatment_metrics, "new_ppl", "ppl", "baseline_ppl")
    if _is_number(ctrl_ppl) and _is_number(treat_ppl):
        limit = ctrl_ppl * (1.0 + ppl_tol)
        if treat_ppl > limit:
            fail(
                "ppl",
                f"treatment PPL {treat_ppl:.6f} exceeds control baseline {ctrl_ppl:.6f} "
                f"by more than {ppl_tol:.4f} relative tolerance",
            )
        else:
            pass_("ppl", f"treatment PPL {treat_ppl:.6f} within tolerance of control baseline {ctrl_ppl:.6f}")
    else:
        fail("ppl", "missing or non-finite PPL in control old_ppl or treatment new_ppl")

    # cloze_top1: treatment must improve or match control by min delta.
    c_cloze = _metric(control_metrics, "cloze_top1")
    t_cloze = _metric(treatment_metrics, "cloze_top1")
    if _is_number(c_cloze) and _is_number(t_cloze):
        if t_cloze < c_cloze + cloze_delta:
            fail(
                "cloze_top1",
                f"treatment cloze_top1 {t_cloze:.6f} below control {c_cloze:.6f} + min delta {cloze_delta:.6f}",
            )
        else:
            pass_("cloze_top1", f"treatment cloze_top1 {t_cloze:.6f} >= control {c_cloze:.6f} + min delta {cloze_delta:.6f}")
    else:
        fail("cloze_top1", "missing or non-finite cloze_top1 in control or treatment")

    # variant_acc: treatment must improve or match control by min delta.
    c_var = _metric(control_metrics, "variant_acc")
    t_var = _metric(treatment_metrics, "variant_acc")
    if _is_number(c_var) and _is_number(t_var):
        if t_var < c_var + var_delta:
            fail(
                "variant_acc",
                f"treatment variant_acc {t_var:.6f} below control {c_var:.6f} + min delta {var_delta:.6f}",
            )
        else:
            pass_("variant_acc", f"treatment variant_acc {t_var:.6f} >= control {c_var:.6f} + min delta {var_delta:.6f}")
    else:
        fail("variant_acc", "missing or non-finite variant_acc in control or treatment")

    # loop_count: treatment must not regress (higher is worse).
    c_loop = _metric(control_metrics, "loop_count")
    t_loop = _metric(treatment_metrics, "loop_count")
    if _is_number(c_loop) and _is_number(t_loop):
        if not gate_policy.get("allow_loop_regression", False) and t_loop > c_loop:
            fail("loop_count", f"treatment loop_count {t_loop} regresses vs control {c_loop}")
        else:
            pass_("loop_count", f"treatment loop_count {t_loop} does not regress vs control {c_loop}")
    else:
        fail("loop_count", "missing or non-finite loop_count in control or treatment")

    # short_eos_count: treatment must not regress (higher is worse).
    c_eos = _metric(control_metrics, "short_eos_count")
    t_eos = _metric(treatment_metrics, "short_eos_count")
    if _is_number(c_eos) and _is_number(t_eos):
        if not gate_policy.get("allow_short_eos_regression", False) and t_eos > c_eos:
            fail("short_eos_count", f"treatment short_eos_count {t_eos} regresses vs control {c_eos}")
        else:
            pass_("short_eos_count", f"treatment short_eos_count {t_eos} does not regress vs control {c_eos}")
    else:
        fail("short_eos_count", "missing or non-finite short_eos_count in control or treatment")

    # Measurable improvement: at least one metric improves beyond tolerance.
    if gate_policy.get("require_measurable_improvement", True):
        improved = False
        if (
            _is_number(ctrl_ppl)
            and _is_number(treat_ppl)
            and treat_ppl < ctrl_ppl * (1.0 - max(ppl_tol, 0.0))
        ):
            improved = True
        if _is_number(c_cloze) and _is_number(t_cloze) and t_cloze > c_cloze + cloze_delta:
            improved = True
        if _is_number(c_var) and _is_number(t_var) and t_var > c_var + var_delta:
            improved = True
        if not improved:
            fail("measurable_improvement", "no measurable improvement over control beyond tolerance")
        else:
            pass_("measurable_improvement", "measurable improvement over control detected")

    return {"promote": promote, "checks": checks, "reasons": reasons}


# ---------------------------------------------------------------------------
# Minimal CLI
# ---------------------------------------------------------------------------

def _parse_shifts(value: Optional[List[str]]) -> List[int]:
    if not value:
        return []
    return [int(v) for v in value]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build, verify, or gate T4 ablation plans (pure stdlib).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="build a canonical ablation spec")
    mode.add_argument("--verify", metavar="SPEC_JSON", help="verify an ablation spec from a JSON file")
    mode.add_argument(
        "--gate",
        nargs=2,
        metavar=("CONTROL_JSON", "TREATMENT_JSON"),
        help="evaluate the promotion gate from two metrics JSON files",
    )

    # Build arguments.
    p.add_argument("--file-id", help="parent checkpoint Drive file_id")
    p.add_argument("--sha256", help="parent checkpoint lowercase SHA-256")
    p.add_argument("--fingerprint", help="parent checkpoint fingerprint")
    p.add_argument("--parent-updates", type=int, help="parent checkpoint updates")
    p.add_argument("--parent-tokens", type=int, help="parent checkpoint tokens")
    p.add_argument("--source-run-id", help="source training run_id")
    p.add_argument("--source-folder-id", help="source training folder_id")
    p.add_argument("--control-run-id", help="control arm run_id")
    p.add_argument("--control-folder-id", help="control arm folder_id")
    p.add_argument("--treatment-run-id", help="treatment arm run_id")
    p.add_argument("--treatment-folder-id", help="treatment arm folder_id")
    p.add_argument("--budget-updates", type=int, help="trial budget updates (positive int)")
    p.add_argument("--han-local", action="store_true", help="enable han_local repetition unlikelihood")
    p.add_argument("--unlikelihood-weight", type=float, default=0.0, help="repetition unlikelihood weight (>= 0)")
    p.add_argument("--epoch-window-shifts", nargs="*", type=int, help="per-epoch window shifts (non-negative ints)")
    p.add_argument("--allow-extra-window", action="store_true", help="allow an extra edge window")
    p.add_argument("--data-identity", help="shared data identity string")
    p.add_argument("--eval-seed", type=int, default=8675309, help="evaluation seed")
    p.add_argument("--eval-batches", type=int, default=8, help="evaluation batches")
    p.add_argument("--eval-every", type=int, default=500, help="evaluation every N updates")
    p.add_argument("--output", help="write built spec to this JSON file (default: stdout)")
    p.add_argument("--policy", help="gate policy JSON file (--gate only)")
    return p


def _cmd_build(args: argparse.Namespace) -> int:
    spec = build_ablation_spec(
        file_id=args.file_id,
        sha256=args.sha256,
        fingerprint=args.fingerprint,
        updates=args.parent_updates,
        tokens=args.parent_tokens,
        source_run_id=args.source_run_id,
        source_folder_id=args.source_folder_id,
        control_run_id=args.control_run_id,
        control_folder_id=args.control_folder_id,
        treatment_run_id=args.treatment_run_id,
        treatment_folder_id=args.treatment_folder_id,
        budget_updates=args.budget_updates,
        han_local=args.han_local,
        unlikelihood_weight=args.unlikelihood_weight,
        epoch_window_shifts=_parse_shifts(args.epoch_window_shifts),
        allow_extra_window=args.allow_extra_window,
        data_identity=args.data_identity,
        eval_seed=args.eval_seed,
        eval_batches=args.eval_batches,
        eval_every=args.eval_every,
    )
    text = json.dumps(spec, sort_keys=True, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.verify).read_text(encoding="utf-8"))
    verify_ablation_spec(spec)
    print(f"VALID {_FORMAT}: spec_sha256={spec.get('spec_sha256')}")
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    control_metrics = json.loads(Path(args.gate[0]).read_text(encoding="utf-8"))
    treatment_metrics = json.loads(Path(args.gate[1]).read_text(encoding="utf-8"))
    policy: Optional[Dict[str, Any]] = None
    if args.policy:
        policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    result = evaluate_ablation_gate(control_metrics, treatment_metrics, policy=policy)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2))
    return 0 if result["promote"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = parser().parse_args(argv)
    if args.build:
        return _cmd_build(args)
    if args.verify:
        return _cmd_verify(args)
    if args.gate:
        return _cmd_gate(args)
    raise ValueError("no mode selected")


if __name__ == "__main__":
    sys.exit(main())
