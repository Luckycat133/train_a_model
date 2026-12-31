"""Pure-stdlib command line interface for inkcat (inkcat / lingmao)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from . import (
    DISPLAY_NAME,
    MODEL_FAMILY,
    __version__,
)
from .agent import AgentConfig, AgentLoop
from .chat_template import SPECIAL_TOKENS
from .config import HARDWARE_PRESETS, MODEL_PRESETS, SUPPORTED_OPTIMIZERS
from .training import TRAINING_STAGES, build_training_plan
from .data import SUPPORTED_DOMAINS, audit_jsonl_dataset
from .reasoning import FormatVerifier, ToolCallVerifier
from .tools import ToolRegistry, ToolSpec
from .vision import plan_image_tiles


def _json_print(payload: dict) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


def _calc_handler(**kwargs) -> str:
    expression = str(kwargs.get("expression", ""))
    allowed = set("0123456789+-*/().% ")
    if not expression or not set(expression) <= allowed:
        raise ValueError("expression contains disallowed characters")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S102 - deterministic safe subset


def _convert_gb_to_tb_handler(**kwargs) -> str:
    gb = float(kwargs.get("gb", 0))
    return f"{gb / 1024.0:.4f} TB"


def _tool_call_block(name: str, arguments: dict) -> str:
    return (
        f"{SPECIAL_TOKENS['tool_call']}"
        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
        + f"{SPECIAL_TOKENS['tool_call_end']}"
    )


def _make_demo_model_fn():
    """Deterministic demo model: think -> calc tool -> convert tool -> final answer."""

    def model_fn(prompt: str) -> str:
        model_fn.calls += 1  # type: ignore[attr-defined]
        if "<|image_start|>" in prompt:
            return (
                "<|think|>The user shared an image; I can describe it directly.<|/think|>"
                "The image content is described visually; no tools are needed."
            )
        if model_fn.calls == 1:  # type: ignore[attr-defined]
            return (
                "<|think|>I need to compute 256 * 1024 first.<|/think|>"
                + _tool_call_block("calc", {"expression": "256 * 1024"})
            )
        if model_fn.calls == 2:  # type: ignore[attr-defined]
            return (
                "<|think|>Now I will convert 1024 GB to TB.<|/think|>"
                + _tool_call_block("convert_gb_to_tb", {"gb": 1024})
            )
        return (
            "<|think|>I have all tool results; composing the final answer.<|/think|>"
            "256 * 1024 = 262144; 1024 GB = 1.0000 TB."
        )

    model_fn.calls = 0  # type: ignore[attr-defined]
    return model_fn


def cmd_version(args: argparse.Namespace) -> int:
    _json_print(
        {
            "name": MODEL_FAMILY,
            "display_name": DISPLAY_NAME,
            "version": __version__,
            "schema_version": "inkcat-cli-version-v2",
        }
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    report = {
        "schema_version": "inkcat-doctor-v2",
        "version": __version__,
        "hardware_presets": {
            name: {
                "display_name": profile.display_name,
                "unified_memory_gb": profile.unified_memory_gb,
                "recommended_backend": profile.recommended_backend,
                "usable_memory_fraction": profile.usable_memory_fraction,
                "supports_bf16": profile.supports_bf16,
                "supports_mps": profile.supports_mps,
            }
            for name, profile in HARDWARE_PRESETS.items()
        },
        "model_presets": sorted(MODEL_PRESETS.keys()),
        "supported_domains": list(SUPPORTED_DOMAINS),
        "training_stages": list(TRAINING_STAGES),
    }
    if args.json:
        _json_print(report)
    else:
        print(f"{DISPLAY_NAME} ({MODEL_FAMILY}) {__version__}")
        for name, info in report["hardware_presets"].items():
            print(f"  {name}: {info['display_name']} -> {info['recommended_backend']}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    plan = build_training_plan(
        model_name=args.model,
        hardware_name=args.hardware,
        stage=args.stage,
        seq_len=args.seq_len,
        micro_batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        precision=args.precision,
        optimizer=args.optimizer,
        lora_rank=args.lora_rank,
        chunked_ce=args.chunked_ce,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    if args.json:
        _json_print(plan)
    else:
        print(
            f"plan {args.model} on {args.hardware} stage={args.stage}: "
            f"params={plan['parameter_estimate']:,}, "
            f"tensor_estimate_gib={plan['memory_estimate_gb']['total_gb']:.2f}, "
            f"estimated_fit={plan['fits_hardware']}, measured=False"
        )
    return 0


def cmd_vision_plan(args: argparse.Namespace) -> int:
    plan = plan_image_tiles(args.width, args.height)
    payload = {
        "schema_version": "inkcat-vision-plan-v2",
        "width": args.width,
        "height": args.height,
        "grid_w": plan.grid_w,
        "grid_h": plan.grid_h,
        "num_tiles": plan.num_tiles,
        "tokens_per_tile": plan.tokens_per_tile,
        "total_image_tokens": plan.total_image_tokens,
        "aspect_distortion": plan.aspect_distortion,
    }
    if args.json:
        _json_print(payload)
    else:
        print(
            f"vision {args.width}x{args.height}: grid={plan.grid_w}x{plan.grid_h}, "
            f"tiles={plan.num_tiles}, tokens={plan.total_image_tokens}"
        )
    return 0


def cmd_audit_data(args: argparse.Namespace) -> int:
    from pathlib import Path

    report = audit_jsonl_dataset(Path(args.input), Path(args.out) if args.out else None)
    if args.json or args.out:
        _json_print(report)
    else:
        print(
            f"audit {args.input}: {report['valid_records']}/{report['total_records']} valid, "
            f"domains={report['domain_counts']}"
        )
    return 0


def cmd_agent_demo(args: argparse.Namespace) -> int:
    import time

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="calc",
            description="Evaluate a simple arithmetic expression.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "arithmetic expression"}
                },
                "required": ["expression"],
            },
        ),
        _calc_handler,
    )
    registry.register(
        ToolSpec(
            name="convert_gb_to_tb",
            description="Convert gigabytes to terabytes.",
            parameters={
                "type": "object",
                "properties": {
                    "gb": {"type": "number", "description": "value in gigabytes"}
                },
                "required": ["gb"],
            },
        ),
        _convert_gb_to_tb_handler,
    )

    loop = AgentLoop(
        model_fn=_make_demo_model_fn(),
        registry=registry,
        config=AgentConfig(max_steps=6, enable_thinking=True),
    )
    start = time.perf_counter()
    trajectory = loop.run("Please compute 256 * 1024 and convert 1024 GB to TB.")
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Deterministic verification pass over the recorded trajectory.
    format_verifier = FormatVerifier(require_thinking=True)
    tool_verifier = ToolCallVerifier(required_names=["calc", "convert_gb_to_tb"])
    demo_text = "\n".join(
        f"<|think|>{step.thinking}<|/think|>\n{step.content}"
        for step in trajectory.steps
    )
    tool_call_text = "\n".join(
        _tool_call_block(call.name, call.arguments)
        for step in trajectory.steps
        for call in step.tool_calls
    )
    format_result = format_verifier.verify(demo_text)
    tool_result = tool_verifier.verify(tool_call_text or demo_text)
    final_answer = trajectory.final_answer
    exact_passed = (
        "262144" in final_answer and "1.0000 TB" in final_answer
    )
    exact_result = {
        "expected": "262144 and 1.0000 TB",
        "actual": final_answer,
        "passed": exact_passed,
    }

    payload: dict[str, Any] = {
        "schema_version": "inkcat-agent-demo-v2",
        "quality_passed": False,
        "elapsed_ms": elapsed_ms,
        "max_steps": 6,
        "steps": trajectory.to_jsonl_record()["steps"],
        "final_answer": final_answer,
        "verification": {
            "format": format_result.details,
            "tool_call": tool_result.details,
            "exact_match": exact_result,
        },
    }
    if args.json:
        _json_print(payload)
    else:
        print(f"agent-demo: {trajectory.final_answer} ({elapsed_ms:.1f} ms)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inkcat", description="Inkcat 0.2 (灵猫墨韵 0.2) CLI"
    )
    parser.add_argument("--version", action="store_true", help="show version and exit")
    sub = parser.add_subparsers(dest="command")

    p_doctor = sub.add_parser("doctor", help="print environment/hardware report")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=cmd_doctor)

    p_plan = sub.add_parser("plan", help="build a training plan")
    p_plan.add_argument("--model", required=True, choices=sorted(MODEL_PRESETS))
    p_plan.add_argument("--hardware", required=True, choices=sorted(HARDWARE_PRESETS))
    p_plan.add_argument("--stage", default="pretrain", choices=list(TRAINING_STAGES))
    p_plan.add_argument("--seq-len", type=int, default=None, help="defaults to 1024 for current Torch text training, 4096 for future plans (context-capped)")
    p_plan.add_argument("--batch-size", type=int, default=2)
    p_plan.add_argument("--grad-accum", type=int, default=8)
    p_plan.add_argument("--precision", default=None, help="compute precision: T4 defaults to fp16, CPU to fp32, supported future hardware to bf16")
    p_plan.add_argument("--optimizer", default="adamw", choices=SUPPORTED_OPTIMIZERS)
    p_plan.add_argument("--lora-rank", type=int, default=0)
    p_plan.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p_plan.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")
    p_plan.add_argument("--no-chunked-ce", action="store_false", dest="chunked_ce", default=True,
                        help="disable sequence-chunked cross-entropy (full logits buffer)")
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_vision = sub.add_parser("vision-plan", help="plan image tiles")
    p_vision.add_argument("--width", type=int, required=True)
    p_vision.add_argument("--height", type=int, required=True)
    p_vision.add_argument("--json", action="store_true")
    p_vision.set_defaults(func=cmd_vision_plan)

    p_audit = sub.add_parser("audit-data", help="audit a JSONL dataset")
    p_audit.add_argument("--input", required=True)
    p_audit.add_argument("--out", default=None)
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=cmd_audit_data)

    p_demo = sub.add_parser("agent-demo", help="run deterministic agent demo")
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=cmd_agent_demo)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        return cmd_version(args)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
