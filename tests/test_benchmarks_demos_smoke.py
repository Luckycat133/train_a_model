import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_benchmarks_and_demos_parse_cleanly():
    """Verify benchmark and demo scripts exist and parse as valid Python AST."""
    targets = [
        REPO_ROOT / "benchmarks/benchmark_architecture.py",
        REPO_ROOT / "benchmarks/checkpointing_benchmark.py",
        REPO_ROOT / "benchmarks/compile_benchmark.py",
        REPO_ROOT / "benchmarks/micro_mla_sft.py",
        REPO_ROOT / "scripts/demos/demo_awq.py",
        REPO_ROOT / "scripts/demos/demo_train.py",
        REPO_ROOT / "scripts/demos/generate_demo.py",
    ]
    for path in targets:
        assert path.is_file(), f"Missing expected script: {path}"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert isinstance(tree, ast.Module)
