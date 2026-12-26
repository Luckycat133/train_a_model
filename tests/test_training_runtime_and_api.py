"""Domain tests for training runtime, MLA/KV cache contracts, and API server guards."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import List, Optional, Union

import pytest
import torch

from src.config import VERSION
from src.model import ModernAttention, MultiHeadLatentAttention
from src.training.checkpoint_manager import CheckpointManager, TrainingStats
from src.training.pretrain import CausalLMTrainingConfig, create_pretrain_trainer
from src.training.rl_trainer import GRPOTrainer, PreferenceDataset, RLConfig, create_rl_trainer
from src.training.sft_trainer import create_sft_trainer
from scripts.tokenizer import ClassicalTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "tokenizer.json"


def test_pretrain_sft_and_rl_trainers_share_runtime_and_preserve_mla_contracts(tmp_path):
    torch.manual_seed(2026)
    cfg_from_dict = CausalLMTrainingConfig.from_dict(
        {
            "model": {
                "d_model": 32,
                "nhead": 4,
                "num_layers": 1,
                "use_mla": True,
                "mla_latent_dim": 8,
                "mla_num_latent_heads": 2,
            },
            "training": {
                "train_file": str(ROOT / "examples/quick_train.jsonl"),
                "stride": 16,
                "label_smoothing": 0.05,
            },
        }
    )
    assert cfg_from_dict.train_file == str(ROOT / "examples/quick_train.jsonl")
    assert cfg_from_dict.stride == 16 and cfg_from_dict.label_smoothing == 0.05
    assert cfg_from_dict.use_mla is True

    pretrain_dir = tmp_path / "pretrain_modular"
    clm_trainer = create_pretrain_trainer(
        train_file=str(ROOT / "examples/quick_train.jsonl"),
        tokenizer_path=str(TOKENIZER_PATH),
        model_save_dir=str(pretrain_dir),
        context_length=32,
        batch_size=2,
        epochs=1,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        accumulation_steps=2,
        use_amp=False,
        use_gradient_checkpointing=False,
        use_mla=True,
        mla_latent_dim=8,
        mla_num_latent_heads=2,
        auto_resume=False,
        device=torch.device("cpu"),
        use_accelerate=False,
    )
    trained_model = clm_trainer.fit()
    assert isinstance(trained_model.transformer_blocks[0].attention, MultiHeadLatentAttention)
    ckpt_files = sorted(pretrain_dir.glob("checkpoint_epoch_*.pt"))
    assert ckpt_files
    saved_ckpt = torch.load(ckpt_files[-1], map_location="cpu", weights_only=True)
    assert saved_ckpt["trainer_type"] == "causal_lm"
    assert saved_ckpt["mla_config"] == {"use_mla": True, "mla_latent_dim": 8, "mla_num_latent_heads": 2}

    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text(
        '{"instruction":"山光","output":"悦鸟性"}\n{"instruction":"潭影","output":"空人心"}\n', encoding="utf-8"
    )
    sft_trainer = create_sft_trainer(
        train_file=str(sft_file),
        pretrained_path=str(ckpt_files[-1]),
        model_save_dir=str(tmp_path / "sft_out"),
        tokenizer_path=str(TOKENIZER_PATH),
        context_length=32,
        batch_size=2,
        epochs=1,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        use_amp=False,
        auto_resume=False,
        max_prompt_length=24,
        max_response_length=6,
    )
    assert isinstance(sft_trainer.model.transformer_blocks[0].attention, MultiHeadLatentAttention)
    probe = torch.randint(0, len(sft_trainer.tokenizer.token_to_id), (1, 10))
    with torch.no_grad():
        torch.testing.assert_close(trained_model.eval()(probe), sft_trainer.model.eval()(probe), rtol=0, atol=0)

    tok = ClassicalTokenizer()
    tok.load(str(TOKENIZER_PATH))
    pref_file = tmp_path / "pref.jsonl"
    pref_file.write_text('{"prompt":"春眠","chosen":"不觉晓","rejected":"不知秋"}\n', encoding="utf-8")
    pref_ds = PreferenceDataset(str(pref_file), tok, max_length=32, max_prompt_length=16)
    sample = pref_ds[0]
    dpo = create_rl_trainer(
        method="dpo",
        pretrained_path=str(ckpt_files[-1]),
        model_save_dir=str(tmp_path / "dpo"),
        tokenizer_path=str(TOKENIZER_PATH),
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_len=64,
        use_amp=False,
        use_ema=True,
        device=torch.device("cpu"),
        use_accelerate=False,
    )
    dpo._setup_ema()
    dpo_loss, dpo_metrics = dpo.compute_loss({
        "prompt_ids": sample["prompt_ids"].unsqueeze(0),
        "chosen_ids": sample["chosen_ids"].unsqueeze(0),
        "rejected_ids": sample["rejected_ids"].unsqueeze(0),
    })
    assert torch.isfinite(dpo_loss) and "reward_margin" in dpo_metrics

    grpo = GRPOTrainer(
        config=RLConfig(
            vocab_size=len(tok.token_to_id),
            d_model=32,
            nhead=4,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            max_len=64,
            context_length=32,
            max_response_length=4,
            grpo_group_size=2,
            use_amp=False,
            model_save_dir=str(tmp_path / "grpo"),
        ),
        reward_fn=lambda _p, resp: float(len(resp)),
        tokenizer=tok,
        device=torch.device("cpu"),
        use_accelerate=False,
    )
    grpo.model = grpo.build_model().to(grpo.device)
    grpo_loss, grpo_metrics = grpo.compute_loss({"prompts": ["春眠"]})
    assert torch.isfinite(grpo_loss) and grpo_metrics["num_samples"] == 2


def test_model_config_validation_under_optimize_and_cache_guards():
    opt_check = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "from src.model_config import ModelArchitectureConfig\n"
                "for bad in ({'d_model': 30, 'nhead': 4}, {'num_kv_heads': 0}, {'use_moe': True, 'num_experts': 2, 'top_k': 3}):\n"
                "    try:\n"
                "        ModelArchitectureConfig(**bad).validate()\n"
                "    except ValueError:\n"
                "        pass\n"
                "    else:\n"
                "        raise SystemExit('expected ValueError under -O')\n"
            ),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert opt_check.returncode == 0, opt_check.stderr

    attn = ModernAttention(32, 4, num_kv_heads=2).eval()
    mla = MultiHeadLatentAttention(32, 4, latent_dim=8, num_latent_heads=2).eval()
    x = torch.randn(1, 3, 32)
    with pytest.raises(ValueError, match="Invalid KV cache"):
        attn(x, past_key_values=(torch.randn(1, 2, 4, 8),))
    with pytest.raises(ValueError, match="Invalid MLA cache"):
        mla(x, past_key_values=(torch.randn(1, 2, 2, 4),))
    assert VERSION == "0.10.35"


def test_checkpoint_manager_save_final_accelerate_single_rank(tmp_path):
    class _FakeAccel:
        num_processes = 1
        process_index = 0
        is_main_process = True
        is_local_main_process = True
        project_configuration = None

        def wait_for_everyone(self):
            return None

        def save_state(self, output_dir: str):
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_bytes(b"weights")
            (out / "optimizer.bin").write_bytes(b"opt")
            (out / "scheduler.bin").write_bytes(b"sched")
            (out / "random_states_0.pkl").write_bytes(b"rng")
            return str(out)

    mgr = CheckpointManager(save_dir=str(tmp_path))
    stats = TrainingStats(current_epoch=1, current_step=10, optimizer_updates=10)
    contract = {"arch": "test"}
    final_dir = mgr._save_final_accelerate(_FakeAccel(), contract, stats)
    assert final_dir.name == "final"
    assert (final_dir / "trainer-manifest.json").is_file()
    mgr.validate_accelerate(final_dir, contract)


def _load_api_server_helpers(module_name: str):
    api_path = ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"MAX_PROMPT_CHARS", "MAX_BATCH_PROMPTS"}:
                    selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {"_is_bool", "validate_generation_params", "iter_sse_events"}:
            selected_nodes.append(node)
    namespace = {
        "List": List,
        "Optional": Optional,
        "Union": Union,
        "Iterator": __import__("typing").Iterator,
        "json": json,
        "logger": __import__("logging").getLogger(module_name),
    }
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(api_path), "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def test_validate_generation_params_rejects_booleans():
    server_mod = _load_api_server_helpers("api_server_bool_test")
    for flag in (True, False):
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", temperature=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", top_k=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", top_p=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", repetition_penalty=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", max_length=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", max_new_tokens=flag)


def test_iter_sse_events_sanitizes_mid_stream_exception():
    server_mod = _load_api_server_helpers("api_server_sse_test")

    def failing_stream():
        yield "partial"
        raise RuntimeError("SECRET_TOKEN_12345")

    frames = list(server_mod.iter_sse_events(failing_stream()))
    assert len(frames) == 2
    assert frames[0] == 'data: {"text": "partial"}\n\n'
    assert "SECRET_TOKEN_12345" not in frames[1]
    assert '"error": "Internal inference error"' in frames[1]
    assert '"done": true' in frames[1]


def test_api_server_validate_generation_params():
    api_path = ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"MAX_PROMPT_CHARS", "MAX_BATCH_PROMPTS"}:
                    selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {"_is_bool", "validate_generation_params"}:
            selected_nodes.append(node)

    namespace = {"List": List, "Optional": Optional, "Union": Union}
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(api_path), "exec"), namespace)
    validate = namespace["validate_generation_params"]

    validate("床前明月光")
    validate(["prompt 1", "prompt 2"])

    with pytest.raises(ValueError):
        validate("床前明月光", temperature=-0.5)
    with pytest.raises(ValueError):
        validate("床前明月光", max_new_tokens=4096)
    with pytest.raises(ValueError):
        validate([])
    with pytest.raises(ValueError):
        validate("x" * 20000)


def test_api_server_routes_and_sse_wiring():
    api_path = ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))

    route_paths = set()
    stream_endpoint_calls_iter_sse = False
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if getattr(dec.func.value, "id", None) == "app" and dec.func.attr in {"get", "post"}:
                        if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                            route_paths.add((dec.func.attr.upper(), dec.args[0].value))
            if node.name == "generate_stream_endpoint":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "iter_sse_events":
                        stream_endpoint_calls_iter_sse = True

    assert ("GET", "/") in route_paths
    assert ("GET", "/health") in route_paths
    assert ("POST", "/generate") in route_paths
    assert ("POST", "/generate/stream") in route_paths
    assert ("GET", "/model/info") in route_paths
    assert stream_endpoint_calls_iter_sse
