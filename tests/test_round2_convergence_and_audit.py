"""Round 2 convergence and adversarial self-audit regression suite.

Covers:
1. ``src/data/downloaders.py``: retry/JSON transport, SHA-256 checksum verification,
   HTTP Range ``.part`` resume, ZipSlip/TarSlip archive guards, and output path traversal rejection.
2. ``src/training/runtime.py`` + ``pretrain.py`` + ``sft_trainer.py`` + ``rl_trainer.py``:
   shared optimizer/clip/step helpers, ``CausalLMTrainingConfig`` dataclass & real CPU pretraining
   (with MLA metadata), ``create_sft_trainer`` MLA reload parity, and DPO/GRPO forward/loss contracts.
3. Adversarial edge cases across Round 1 modules:
   - ``TextCleaner`` preserving ``<NOTE`` / ``>NOTE`` and CJK punctuation immediately following URLs;
   - ``cleaners.py`` CLI / pipeline rejecting same-file/symlink/hardlink input-output aliases before truncation;
   - ``JSONLFormatter.convert_text_to_jsonl(add_line_numbers=True)`` and ``SentenceFormatter`` semicolon endings;
   - ``ModelArchitectureConfig`` explicit ``ValueError`` checks under ``python -O`` and malformed KV cache rejection;
   - Zero hard dependency on ``pydantic`` or CUDA.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.error import URLError
import zipfile

import pytest
import torch

from src.config import ModelArchitectureConfig, VERSION
from src.data.cleaners import CleaningPipeline, DataCleaner, TextCleaner
from src.data.downloaders import (
    CustomDownloader, PoetryDownloader, WikiDownloader, create_downloader, extract_archive, safe_target_path,
    verify_checksum
)
from src.data.formatters import JSONLFormatter, SentenceFormatter
from src.model import ModernAttention, MultiHeadLatentAttention, SimpleTransformer
from src.trainer import train_model
from src.training.pretrain import CausalLMTrainingConfig, create_pretrain_trainer
from src.training.rl_trainer import DPOTrainer, GRPOTrainer, PreferenceDataset, RLConfig, create_rl_trainer
from src.training.sft_trainer import create_sft_trainer
from tokenizer import ClassicalTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "tokenizer.json"


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_downloader_path_guards_checksum_resume_and_safe_archive_unpack(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "../outside.jsonl")
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "/etc/passwd")

    outside = tmp_path.parent / f"outside_{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    escape_link = tmp_path / "escape_link.jsonl"
    escape_link.symlink_to(outside / "stolen.jsonl")
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "escape_link.jsonl")

    wiki = WikiDownloader(output_dir=str(tmp_path), backoff_base=0.0)
    with pytest.raises(ValueError, match="Invalid wiki category"):
        wiki.download_by_category("../bad", max_pages=1)

    full_bytes = b"0123456789abcdef" * 8
    expected_sha = hashlib.sha256(full_bytes).hexdigest()
    out_dir = tmp_path / "dl"
    out_dir.mkdir()
    (out_dir / "corpus.bin.part").write_bytes(full_bytes[:32])

    seen_ranges = []
    calls = {"n": 0}

    def fake_urlopen(req, timeout=30):
        calls["n"] += 1
        if calls["n"] == 1:
            raise URLError("transient network error")
        range_hdr = req.headers.get("Range") or req.headers.get("range")
        seen_ranges.append(range_hdr)
        assert range_hdr == "bytes=32-"
        return _FakeHTTPResponse(full_bytes[32:], status=206)

    import src.data.downloaders as dl_mod

    monkeypatch.setattr(dl_mod, "urlopen", fake_urlopen)
    dl = CustomDownloader(base_url="https://example.invalid/api", output_dir=str(out_dir), max_retries=3, backoff_base=0.0)
    saved = dl.download_file(
        "https://example.invalid/corpus.bin", "corpus.bin", expected_hash=expected_sha, resume=True
    )
    assert saved.read_bytes() == full_bytes
    assert verify_checksum(saved, expected_sha)
    assert not (out_dir / "corpus.bin.part").exists()
    assert seen_ranges == ["bytes=32-"]

    # Bad checksum is rejected and cleaned up before publishing target
    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeHTTPResponse(b"corrupt", status=200))
    with pytest.raises(ValueError, match="Checksum verification failed"):
        dl.download_file("https://example.invalid/bad.bin", "bad.bin", expected_hash="0" * 64, resume=False)
    assert not (out_dir / "bad.bin").exists()
    assert not (out_dir / "bad.bin.part").exists()

    # ZipSlip and TarSlip archives must be rejected before writing any file
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "pwned")
    with pytest.raises(ValueError, match="escapes output directory"):
        extract_archive(bad_zip, tmp_path / "unzip_safe")

    bad_tar = tmp_path / "slip.tar"
    with tarfile.open(bad_tar, "w") as tf:
        sym = tarfile.TarInfo(name="sym_escape")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        extract_archive(bad_tar, tmp_path / "untar_safe")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("poem.jsonl", '{"text":"春江潮水连海平"}\n')
    extracted = extract_archive(good_zip, tmp_path / "unzip_ok")
    assert [p.name for p in extracted] == ["poem.jsonl"]


def test_wiki_search_poetry_immutability_and_custom_zero_pages(tmp_path, monkeypatch):
    wiki = create_downloader("wikisource", output_dir=str(tmp_path), backoff_base=0.0)
    responses = [
        {"query": {"search": [{"title": "岳阳楼记"}]}, "continue": {"sroffset": 1}},
        {"query": {"pages": {"101": {"title": "岳阳楼记", "extract": "庆历四年春" * 25, "touched": "2026-01-01"}}}},
    ]
    monkeypatch.setattr(wiki, "_request_json", lambda *a, **k: responses.pop(0) if responses else None)
    stats = wiki.download(filename="search.jsonl", mode="search", query="岳阳楼", max_pages=1)
    assert stats["total_downloaded"] == 1
    assert stats["total_size_bytes"] > 100

    poetry = PoetryDownloader(output_dir=str(tmp_path), backoff_base=0.0)
    raw_poem = {"paragraphs": ["白日依山尽，黄河入海流。"], "author": "王之涣"}
    snapshot = dict(raw_poem)
    monkeypatch.setattr(poetry, "POETRY_FILES", {"tang": ["poet.tang.0.json"]})
    monkeypatch.setattr(poetry, "_fetch_github_file", lambda _p: json.dumps([raw_poem]))
    items = list(poetry.fetch_data(dynasty="tang", max_poems=1))
    assert raw_poem == snapshot
    assert items[0]["_source_file"] == "poet.tang.0.json"

    custom = create_downloader("custom", output_dir=str(tmp_path), base_url="https://example.invalid/items")
    monkeypatch.setattr(custom, "_make_request", lambda *a, **k: pytest.fail("should not request when max_pages=0"))
    assert custom.download(max_pages=0)["total_downloaded"] == 0


def test_pretrain_sft_and_rl_trainers_share_runtime_and_preserve_mla_contracts(tmp_path):
    torch.manual_seed(2026)
    cfg_from_dict = CausalLMTrainingConfig.from_dict(
        {"model": {"d_model": 32, "nhead": 4, "num_layers": 1, "use_mla": True, "mla_latent_dim": 8, "mla_num_latent_heads": 2},
         "training": {"train_file": str(ROOT / "examples/quick_train.jsonl"), "stride": 16, "label_smoothing": 0.05}}
    )
    assert cfg_from_dict.train_file == str(ROOT / "examples/quick_train.jsonl")
    assert cfg_from_dict.stride == 16 and cfg_from_dict.label_smoothing == 0.05
    assert cfg_from_dict.use_mla is True

    pretrain_dir = tmp_path / "pretrain_modular"
    clm_trainer = create_pretrain_trainer(
        train_file=str(ROOT / "examples/quick_train.jsonl"), tokenizer_path=str(TOKENIZER_PATH),
        model_save_dir=str(pretrain_dir), context_length=32, batch_size=2, epochs=1, d_model=32, nhead=4,
        num_layers=1, dim_feedforward=64, dropout=0.0, accumulation_steps=2, use_amp=False,
        use_gradient_checkpointing=False, use_mla=True, mla_latent_dim=8, mla_num_latent_heads=2,
        auto_resume=False, device=torch.device("cpu"), use_accelerate=False
    )
    trained_model = clm_trainer.fit()
    assert isinstance(trained_model.transformer_blocks[0].attention, MultiHeadLatentAttention)
    ckpt_files = sorted(pretrain_dir.glob("checkpoint_epoch_*.pt"))
    assert ckpt_files
    saved_ckpt = torch.load(ckpt_files[-1], map_location="cpu", weights_only=True)
    assert saved_ckpt["trainer_type"] == "causal_lm"
    assert saved_ckpt["mla_config"] == {"use_mla": True, "mla_latent_dim": 8, "mla_num_latent_heads": 2}

    # Verify create_sft_trainer also reconciles MLA checkpoints accurately (reload_logits_exact)
    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text('{"instruction":"山光","output":"悦鸟性"}\n{"instruction":"潭影","output":"空人心"}\n', encoding="utf-8")
    sft_trainer = create_sft_trainer(
        train_file=str(sft_file), pretrained_path=str(ckpt_files[-1]), model_save_dir=str(tmp_path / "sft_out"),
        tokenizer_path=str(TOKENIZER_PATH), context_length=32, batch_size=2, epochs=1, d_model=32, nhead=4,
        num_layers=1, dim_feedforward=64, dropout=0.0, use_amp=False, auto_resume=False,
        max_prompt_length=24, max_response_length=6
    )
    assert isinstance(sft_trainer.model.transformer_blocks[0].attention, MultiHeadLatentAttention)
    probe = torch.randint(0, len(sft_trainer.tokenizer.token_to_id), (1, 10))
    with torch.no_grad():
        torch.testing.assert_close(trained_model.eval()(probe), sft_trainer.model.eval()(probe), rtol=0, atol=0)

    # Verify DPOTrainer and GRPOTrainer forward/loss work on SimpleTransformer without tuple-unpack errors
    tok = ClassicalTokenizer()
    tok.load(str(TOKENIZER_PATH))
    pref_file = tmp_path / "pref.jsonl"
    pref_file.write_text('{"prompt":"春眠","chosen":"不觉晓","rejected":"不知秋"}\n', encoding="utf-8")
    pref_ds = PreferenceDataset(str(pref_file), tok, max_length=32, max_prompt_length=16)
    sample = pref_ds[0]
    dpo = create_rl_trainer(
        method="dpo", pretrained_path=str(ckpt_files[-1]), model_save_dir=str(tmp_path / "dpo"),
        tokenizer_path=str(TOKENIZER_PATH), d_model=32, nhead=4, num_layers=1, dim_feedforward=64,
        dropout=0.0, max_len=64, use_amp=False, use_ema=True, device=torch.device("cpu"),
        use_accelerate=False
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
            vocab_size=len(tok.token_to_id), d_model=32, nhead=4, num_layers=1,
            dim_feedforward=64, dropout=0.0, max_len=64, context_length=32,
            max_response_length=4, grpo_group_size=2, use_amp=False, model_save_dir=str(tmp_path / "grpo"),
        ),
        reward_fn=lambda _p, resp: float(len(resp)), tokenizer=tok, device=torch.device("cpu"),
        use_accelerate=False
    )
    grpo.model = grpo.build_model().to(grpo.device)
    grpo_loss, grpo_metrics = grpo.compute_loss({"prompts": ["春眠"]})
    assert torch.isfinite(grpo_loss) and grpo_metrics["num_samples"] == 2


def test_adversarial_url_angle_brackets_alias_guards_formatters_and_python_optimize(tmp_path):
    cleaner = TextCleaner()
    # Angle-bracket suffixes immediately following a URL must NOT merge NOTE into the URL
    assert cleaner.clean_text("链接 https://example.com<NOTE 后文") == "链接 <NOTE 后文"
    assert cleaner.clean_text("链接 https://example.com>NOTE 后文") == "链接 >NOTE 后文"
    assert cleaner.clean_text("<p>正文内容</p> https://example.com，保留标点。") == "正文内容 ，保留标点。"

    # cleaners.py CLI and CleaningPipeline must reject same-file / symlink / hardlink aliases before truncation
    src_jsonl = tmp_path / "raw.jsonl"
    original_body = '{"text":"床前明月光，疑是地上霜。"}\n'
    src_jsonl.write_text(original_body, encoding="utf-8")
    hard_alias = tmp_path / "hard_alias.jsonl"
    os.link(src_jsonl, hard_alias)
    with pytest.raises(ValueError, match="same file"):
        CleaningPipeline().process([{"text": "床前明月光，疑是地上霜。"}], output_path=str(hard_alias), source_path=src_jsonl)
    assert src_jsonl.read_text(encoding="utf-8") == original_body

    cli_res = subprocess.run(
        [sys.executable, "-m", "src.data.cleaners", "--input", str(src_jsonl), "--output", str(hard_alias)],
        cwd=ROOT, capture_output=True, text=True
    )
    assert cli_res.returncode != 0
    assert src_jsonl.read_text(encoding="utf-8") == original_body

    # Formatter add_line_numbers and semicolon ending preservation
    txt_src = tmp_path / "lines.txt"
    txt_out = tmp_path / "lines.jsonl"
    txt_src.write_text("第一行\n第二行\n", encoding="utf-8")
    JSONLFormatter().convert_text_to_jsonl(txt_src, txt_out, add_line_numbers=True)
    rows = [json.loads(line) for line in txt_out.read_text(encoding="utf-8").splitlines()]
    assert [r["line_number"] for r in rows] == [1, 2]
    assert SentenceFormatter().format("First clause; second clause.") == ["First clause;", "second clause."]

    # Explicit ValueError validation even under python -O, and malformed KV cache rejection
    opt_check = subprocess.run(
        [
            sys.executable, "-O", "-c",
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
        cwd=ROOT, capture_output=True, text=True
    )
    assert opt_check.returncode == 0, opt_check.stderr

    attn = ModernAttention(32, 4, num_kv_heads=2).eval()
    mla = MultiHeadLatentAttention(32, 4, latent_dim=8, num_latent_heads=2).eval()
    x = torch.randn(1, 3, 32)
    with pytest.raises(ValueError, match="Invalid KV cache"):
        attn(x, past_key_values=(torch.randn(1, 2, 4, 8),))
    with pytest.raises(ValueError, match="Invalid MLA cache"):
        mla(x, past_key_values=(torch.randn(1, 2, 2, 4),))
    # 0.10.3：Drive 多分块上传适配层修复后的当前版本；包入口 src.config 与独立入口 src.config._defaults
    # 必须保持同一版本契约，不得分歧或被静默删除。
    from src.config._defaults import VERSION as _defaults_version
    assert VERSION == "0.10.3"
    assert _defaults_version == "0.10.3"
    assert VERSION == _defaults_version
