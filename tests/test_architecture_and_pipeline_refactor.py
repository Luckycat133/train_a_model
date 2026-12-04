"""Regressions for decoupled architecture configs, shared trainer runtime, cleaners, and evaluators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.config import ModelArchitectureConfig, QUICK_SMOKE_PRESET, TrainingPreset
from src.data.cleaners import CleaningPipeline, DataCleaner, QualityFilter, TextCleaner
from src.data.formatters import DialogueFormatter, JSONLFormatter
from src.evaluation.open_evaluator import OpenEndedEvaluator, ReferenceFreeEvaluator
from src.model import SimpleTransformer
from src.trainer import _atomic_torch_save, train_model
from src.training.base_trainer import BaseTrainer, TrainingConfig
from src.training.runtime import atomic_torch_save, build_adamw_param_groups, resolve_device, unwrap_logits

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer.json"


def test_model_architecture_config_builds_bit_identical_transformer():
    arch = ModelArchitectureConfig(
        vocab_size=41,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        max_len=32,
        use_mla=True,
        mla_latent_dim=8,
        mla_num_latent_heads=2,
    )
    torch.manual_seed(101)
    from_cfg = SimpleTransformer.from_config(arch).eval()
    torch.manual_seed(101)
    direct = SimpleTransformer(**arch.to_model_kwargs()).eval()

    tokens = torch.randint(0, 41, (2, 9))
    with torch.no_grad():
        torch.testing.assert_close(from_cfg(tokens), direct(tokens), rtol=0, atol=0)
    assert from_cfg.mla_config == {"use_mla": True, "mla_latent_dim": 8, "mla_num_latent_heads": 2}

    train_cfg = TrainingConfig(d_model=32, nhead=4, num_layers=2, dim_feedforward=64, use_mla=True, mla_latent_dim=8, mla_num_latent_heads=2)
    projected = train_cfg.architecture_config(vocab_size=41, dropout=0.0, max_len=32)
    assert projected == arch


def test_quick_smoke_preset_and_shared_runtime_primitives(tmp_path):
    assert isinstance(QUICK_SMOKE_PRESET, TrainingPreset)
    ns = argparse.Namespace(
        train_file="dataset/train_data_train.jsonl",
        model_save_dir="model_weights",
        seed=None,
    )
    QUICK_SMOKE_PRESET.apply_to_namespace(ns)
    assert ns.train_file == "examples/quick_train.jsonl"
    assert ns.model_save_dir == "quick_runs"
    assert (ns.d_model, ns.nhead, ns.num_layers, ns.dim_feedforward) == (32, 4, 1, 64)
    assert (ns.batch_size, ns.epochs, ns.accumulation_steps, ns.seed) == (1, 1, 1, 42)
    assert ns.use_amp is False and ns.auto_resume is False

    assert resolve_device(no_cuda=True) == torch.device("cpu")
    assert _atomic_torch_save is atomic_torch_save

    model = SimpleTransformer(vocab_size=24, d_model=16, nhead=2, num_layers=1, dim_feedforward=32)
    groups = build_adamw_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2 and groups[0]["weight_decay"] == 0.05 and groups[1]["weight_decay"] == 0.0
    raw = torch.randn(3, 5, 24)
    assert torch.equal(unwrap_logits(raw), raw)
    assert torch.equal(unwrap_logits((raw, None)), raw)


def test_base_trainer_accepts_injected_accelerator_or_cpu_device(tmp_path):
    class ToyTrainer(BaseTrainer):
        def build_model(self):
            return nn.Linear(4, 2)

        def compute_loss(self, batch, **kwargs):
            out = self.model(batch["input_ids"])
            loss = (out - batch["target_ids"]).square().mean()
            return loss, {"mse": loss.item()}

    cfg = TrainingConfig(model_save_dir=str(tmp_path), use_amp=False, epochs=1, accumulation_steps=1)
    trainer = ToyTrainer(cfg, device=torch.device("cpu"), use_accelerate=False)
    trainer.model = trainer.build_model()
    step_metrics = trainer.eval_step({"input_ids": torch.ones(2, 4), "target_ids": torch.zeros(2, 2)})
    assert step_metrics["loss"] >= 0.0


def test_text_cleaner_and_formatters_preserve_contracts(tmp_path):
    cleaner = TextCleaner(convert_to_simple=True)
    assert cleaner.clean_text("前文 https://example.com^NOTE 后文") == "前文 ^NOTE 后文"
    assert cleaner.clean_text("出处 https://example.com/a?b=1唐詩宋詞") == "出处 唐诗宋词"
    assert cleaner.clean_text("繁體書門與長風") == "繁体书门与长风"

    raw = [
        {"text": "春眠不觉晓，处处闻啼鸟。"},
        {"text": "春眠不觉晓，处处闻啼鸟。"},
    ]
    snapshot = [dict(row) for row in raw]
    out_file = tmp_path / "cleaned.jsonl"
    pipeline = CleaningPipeline(
        cleaner=TextCleaner(convert_to_traditional=True),
        deduper=DataCleaner(),
        filter=QualityFilter(min_length=5),
    )
    result = pipeline.process(raw, output_path=str(out_file))
    assert raw == snapshot
    assert len(result) == 1
    assert json.loads(out_file.read_text(encoding="utf-8").strip())["text"] == result[0]["text"]

    dlg = DialogueFormatter()
    openai_rows = dlg.to_openai(
        [{"id": "d1", "system": "用文言", "conversations": [{"from": "human", "value": "问"}, {"from": "gpt", "value": "答"}]}]
    )
    assert openai_rows[0]["messages"][0] == {"role": "system", "content": "用文言"}
    assert len(dlg.to_training_format(openai_rows, format_type="prompt_response")) == 1

    txt_in = tmp_path / "in.txt"
    txt_out = tmp_path / "out.jsonl"
    txt_in.write_text("天地玄黄\n宇宙洪荒\n", encoding="utf-8")
    stats = JSONLFormatter().convert(txt_in, txt_out)
    assert (stats.input_count, stats.output_count) == (2, 2)


def test_open_ended_and_reference_free_evaluators_generate_once_on_single_use_iterators():
    class CountingGenerator(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.calls = 0

        def generate(self, prompt, max_length=100, num_return_sequences=1):
            self.calls += 1
            return f"generated sequence number {self.calls} with enough words."

    prompts = [torch.tensor([[1, 2]]), torch.tensor([[3, 4]])]
    model = CountingGenerator()
    evaluator = OpenEndedEvaluator()
    report = evaluator.evaluate(model, iter(prompts))
    assert model.calls == 2
    assert {r.metric_name for r in report.results} == {
        "ngram_diversity",
        "unique_ratio",
        "repetition_rate",
        "coherence",
        "fluency",
    }

    model.calls = 0
    ref_free = ReferenceFreeEvaluator()
    ref_report = ref_free.evaluate(model, iter(prompts))
    assert model.calls == 2
    assert {r.metric_name for r in ref_report.results} == {"length_variation", "semantic_coverage"}

    evaluator.register_metric("unique_ratio", lambda m, ds: 0.42 if ds is prompts else 0.0)
    override_values = {r.metric_name: r.value for r in evaluator.evaluate(model, prompts).results}
    assert override_values["unique_ratio"] == 0.42
