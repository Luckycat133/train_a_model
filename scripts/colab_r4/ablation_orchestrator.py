from __future__ import annotations
import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path: sys.path.insert(0, str(_REPO_ROOT))
from scripts.classical_eval.ablation_bridge import (
    BridgeError as BridgeError,
    build_ablation_verdict as build_ablation_verdict,
    extract_arm_metrics as extract_arm_metrics,
)
from scripts.colab_r4.ablation_orchestrator_audit import (
    audit_ablation_outcome as audit_ablation_outcome,
    plan_and_prepare_ablation as plan_and_prepare_ablation,
)
from scripts.colab_r4.ablation_orchestrator_cli import main as main
from scripts.colab_r4.ablation_orchestrator_io import (
    AUDIT_VERDICT_FORMAT as AUDIT_VERDICT_FORMAT,
    BUNDLE_FORMAT as BUNDLE_FORMAT,
    AblationOrchestratorError as AblationOrchestratorError,
)
from scripts.colab_r4.ablation_plan import (
    AblationSpecError as AblationSpecError,
    build_ablation_spec as build_ablation_spec,
    verify_ablation_spec as verify_ablation_spec,
)
from scripts.colab_r4.ablation_runner import (
    ARMS as ARMS,
    VALID_DEVICES as VALID_DEVICES,
    AblationRunnerError as AblationRunnerError,
    prepare_ablation_workspace as prepare_ablation_workspace,
    verify_ablation_workspace as verify_ablation_workspace,
)
if __name__ == "__main__": sys.exit(main())
