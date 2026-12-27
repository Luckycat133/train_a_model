from __future__ import annotations
from .ablation_orchestrator_io import _SPEC_PARAM_KEYS
from .ablation_runner import ARMS, VALID_DEVICES
from scripts.colab_r4.ablation_orchestrator_io import _load_json_object
import argparse, json, sys
from pathlib import Path
from typing import Any, Dict, List, Optional
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path: sys.path.insert(0, str(_REPO_ROOT))
from scripts.colab_r4.ablation_orchestrator_audit import audit_ablation_outcome, plan_and_prepare_ablation
from scripts.colab_r4.ablation_orchestrator_io import AblationOrchestratorError
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Orchestrate T4 controlled ablation bundle preparation and outcome audit (pure stdlib).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--prepare-bundle",
        action="store_true",
        help="build+verify spec, prepare+verify workspace, and emit t4-ablation-bundle-v1",
    )
    mode.add_argument(
        "--audit-outcome",
        action="store_true",
        help="verify workspace and audit paired control/treatment outcomes",
    )

    # Shared arguments.
    p.add_argument("--workspace-root", required=True, help="target ablation workspace directory")
    p.add_argument(
        "--out",
        default=None,
        help="optional output JSON path (bundle receipt or audit verdict; refuses overwrite)",
    )

    # --prepare-bundle spec arguments (either --spec-params JSON or individual flags).
    p.add_argument(
        "--spec-params",
        default=None,
        help="JSON file with build_ablation_spec keyword arguments (--prepare-bundle)",
    )
    p.add_argument("--file-id", default=None, help="parent checkpoint file_id")
    p.add_argument("--sha256", default=None, help="parent checkpoint lowercase SHA-256")
    p.add_argument("--fingerprint", default=None, help="parent checkpoint hex fingerprint")
    p.add_argument("--parent-updates", type=int, default=None, help="parent checkpoint updates")
    p.add_argument("--parent-tokens", type=int, default=None, help="parent checkpoint tokens")
    p.add_argument("--source-run-id", default=None, help="parent source training run_id")
    p.add_argument("--source-folder-id", default=None, help="parent source training folder_id")
    p.add_argument("--control-run-id", default=None, help="control arm run_id")
    p.add_argument("--control-folder-id", default=None, help="control arm folder_id")
    p.add_argument("--treatment-run-id", default=None, help="treatment arm run_id")
    p.add_argument("--treatment-folder-id", default=None, help="treatment arm folder_id")
    p.add_argument("--budget-updates", type=int, default=None, help="trial budget updates")
    p.add_argument("--han-local", action="store_true", help="enable han_local repetition unlikelihood")
    p.add_argument(
        "--unlikelihood-weight",
        type=float,
        default=0.0,
        help="repetition unlikelihood weight (>= 0)",
    )
    p.add_argument(
        "--epoch-window-shifts",
        nargs="*",
        type=int,
        default=None,
        help="per-epoch window shifts (non-negative ints)",
    )
    p.add_argument("--allow-extra-window", action="store_true", help="allow an extra edge window")
    p.add_argument("--data-identity", default=None, help="shared data identity string")
    p.add_argument("--eval-seed", type=int, default=8675309, help="evaluation seed")
    p.add_argument("--eval-batches", type=int, default=8, help="evaluation batches")
    p.add_argument("--eval-every", type=int, default=500, help="evaluation every N updates")

    # --prepare-bundle workspace arguments.
    p.add_argument("--base-plan", default=None, help="path to base stage-plan.json (--prepare-bundle)")
    p.add_argument("--python-bin", default="/usr/bin/python3")
    p.add_argument("--script-path", default="scripts/continue_classical.py")
    p.add_argument("--packed-dir", default=None, help="packed dataset directory (--prepare-bundle)")
    p.add_argument(
        "--parent-checkpoint-path",
        default=None,
        help="parent checkpoint path (--prepare-bundle)",
    )
    p.add_argument("--device", default="cuda", choices=VALID_DEVICES)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--save-seconds", type=int, default=180)
    p.add_argument("--generation-tokens", type=int, default=120)
    p.add_argument("--revision", default=None)
    p.add_argument("--allow-full-stage", action="store_true")

    # --audit-outcome arguments.
    p.add_argument("--control-report", default=None, help="control eval report JSON (--audit-outcome)")
    p.add_argument(
        "--control-validation",
        default=None,
        help="control validation receipt JSON (--audit-outcome)",
    )
    p.add_argument(
        "--treatment-report",
        default=None,
        help="treatment eval report JSON (--audit-outcome)",
    )
    p.add_argument(
        "--treatment-validation",
        default=None,
        help="treatment validation receipt JSON (--audit-outcome)",
    )
    p.add_argument("--control-predictions", default=None, help="optional control predictions JSON")
    p.add_argument("--treatment-predictions", default=None, help="optional treatment predictions JSON")
    p.add_argument("--policy", default=None, help="optional gate policy JSON")
    p.add_argument("--short-han-threshold", type=int, default=120)
    p.add_argument(
        "--require-explicit-data-identity",
        action="store_true",
        help="require every arm report and validation receipt to include data_identity",
    )
    return p


def _collect_spec_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    if args.spec_params is not None:
        raw = _load_json_object(Path(args.spec_params), "spec_params")
        unknown = sorted(set(raw.keys()) - set(_SPEC_PARAM_KEYS) - set(ARMS))
        if unknown:
            raise AblationOrchestratorError(
                "invalid-spec-params",
                f"unknown keys in spec_params: {', '.join(unknown)}",
            )
        required_keys = (
            "file_id",
            "sha256",
            "fingerprint",
            "updates",
            "tokens",
            "source_run_id",
            "source_folder_id",
            "control_run_id",
            "control_folder_id",
            "treatment_run_id",
            "treatment_folder_id",
            "budget_updates",
            "data_identity",
        )
        missing = [k for k in required_keys if k not in raw]
        if missing:
            raise AblationOrchestratorError(
                "missing-arg",
                f"spec_params missing required keys: {', '.join(missing)}",
            )
        return raw

    required_flags = (
        ("--file-id", args.file_id),
        ("--sha256", args.sha256),
        ("--fingerprint", args.fingerprint),
        ("--parent-updates", args.parent_updates),
        ("--parent-tokens", args.parent_tokens),
        ("--source-run-id", args.source_run_id),
        ("--source-folder-id", args.source_folder_id),
        ("--control-run-id", args.control_run_id),
        ("--control-folder-id", args.control_folder_id),
        ("--treatment-run-id", args.treatment_run_id),
        ("--treatment-folder-id", args.treatment_folder_id),
        ("--budget-updates", args.budget_updates),
        ("--data-identity", args.data_identity),
    )
    for flag, val in required_flags:
        if val is None or val == "":
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --prepare-bundle (or provide --spec-params)",
            )

    return {
        "file_id": args.file_id,
        "sha256": args.sha256,
        "fingerprint": args.fingerprint,
        "updates": args.parent_updates,
        "tokens": args.parent_tokens,
        "source_run_id": args.source_run_id,
        "source_folder_id": args.source_folder_id,
        "control_run_id": args.control_run_id,
        "control_folder_id": args.control_folder_id,
        "treatment_run_id": args.treatment_run_id,
        "treatment_folder_id": args.treatment_folder_id,
        "budget_updates": args.budget_updates,
        "han_local": args.han_local,
        "unlikelihood_weight": args.unlikelihood_weight,
        "epoch_window_shifts": list(args.epoch_window_shifts)
        if args.epoch_window_shifts is not None
        else None,
        "allow_extra_window": args.allow_extra_window,
        "data_identity": args.data_identity,
        "eval_seed": args.eval_seed,
        "eval_batches": args.eval_batches,
        "eval_every": args.eval_every,
    }


def _cmd_prepare_bundle(args: argparse.Namespace) -> int:
    for flag, val in (
        ("--base-plan", args.base_plan),
        ("--packed-dir", args.packed_dir),
        ("--parent-checkpoint-path", args.parent_checkpoint_path),
    ):
        if not val:
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --prepare-bundle",
            )

    spec_kwargs = _collect_spec_kwargs(args)
    base_plan = _load_json_object(Path(args.base_plan), "base_plan")
    bundle = plan_and_prepare_ablation(
        **spec_kwargs,
        base_stage_plan=base_plan,
        workspace_root=args.workspace_root,
        packed_dir=args.packed_dir,
        parent_checkpoint_path=args.parent_checkpoint_path,
        python_bin=args.python_bin,
        script_path=args.script_path,
        device=args.device,
        save_every=args.save_every,
        save_seconds=args.save_seconds,
        generation_tokens=args.generation_tokens,
        revision=args.revision,
        allow_full_stage=args.allow_full_stage,
        bundle_receipt_path=args.out,
    )
    print(json.dumps(bundle, sort_keys=True, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit_outcome(args: argparse.Namespace) -> int:
    for flag, val in (
        ("--control-report", args.control_report),
        ("--control-validation", args.control_validation),
        ("--treatment-report", args.treatment_report),
        ("--treatment-validation", args.treatment_validation),
    ):
        if not val:
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --audit-outcome",
            )

    control_report = _load_json_object(Path(args.control_report), "control_report")
    control_validation = _load_json_object(Path(args.control_validation), "control_validation")
    treatment_report = _load_json_object(Path(args.treatment_report), "treatment_report")
    treatment_validation = _load_json_object(Path(args.treatment_validation), "treatment_validation")
    control_predictions = (
        _load_json_object(Path(args.control_predictions), "control_predictions")
        if args.control_predictions is not None
        else None
    )
    treatment_predictions = (
        _load_json_object(Path(args.treatment_predictions), "treatment_predictions")
        if args.treatment_predictions is not None
        else None
    )
    policy = (
        _load_json_object(Path(args.policy), "policy")
        if args.policy is not None
        else None
    )

    verdict = audit_ablation_outcome(
        args.workspace_root,
        control_eval_report=control_report,
        control_validation_receipt=control_validation,
        treatment_eval_report=treatment_report,
        treatment_validation_receipt=treatment_validation,
        control_predictions=control_predictions,
        treatment_predictions=treatment_predictions,
        policy=policy,
        short_han_threshold=args.short_han_threshold,
        require_explicit_data_identity=args.require_explicit_data_identity,
        output_verdict_path=args.out,
    )
    print(json.dumps(verdict, sort_keys=True, ensure_ascii=False, indent=2))
    return 0 if verdict["gate"]["promote"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.prepare_bundle:
        return _cmd_prepare_bundle(args)
    if args.audit_outcome:
        return _cmd_audit_outcome(args)
    raise AblationOrchestratorError("invalid-mode", "no mode selected")

