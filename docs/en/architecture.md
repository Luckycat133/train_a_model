# Architecture: implementation and acceptance boundaries

Updated 2026-11-29. This experimental repository is preparing for archive. Current evidence is recorded in [EXPERIMENT_REPORT.md](../../EXPERIMENT_REPORT.md); the original 2026-11-15 architecture audit is preserved below as history.

## Public training path

```text
python -m src.run
  -> argparse + flat YAML defaults + optional quick preset
  -> src.trainer.train_model
  -> src.dataset.LMDataset + src.model.SimpleTransformer
  -> local training/checkpoint helpers
```

`--train` is a data-path alias. The CLI supports `--quick`, `--save_dir`, `--resume`, explicit `--resume_from`, and opt-in `--use_mla` with its latent/group settings. It does not expose SFT, `--prepare`, or `--eval` subcommands. The [parser](../../src/run.py) and `--help` define the available flags.

`src/training/` remains a separate trainer family; the public CLI does not dispatch to it. Its [SFT CPU tests](../../tests/test_sft_cpu_smoke.py) load a known pretraining checkpoint, check weight identity, perform updates with response-only labels, and reload saved weights. That bounded path does not certify every RL, Accelerate or distributed branch. Richer `src/data/` utilities are not automatically the datasets used by the CLI.

## Model and optimization contracts

The default `modern` model uses RoPE attention, RMSNorm and SwiGLU. [CPU tests](../../tests/test_cpu_training.py) verify supported attention forward/gradient, causality and past dependence. Optional [MLA tests](../../tests/test_mla_cpu.py) verify explicit-projection equivalence and compressed cached/full-prefix decoding; the CLI and checkpoint-loaded SFT both exercise MLA. Compression shape does not establish quality or hardware speed.

The `legacy` model uses sinusoidal encoding and TransformerEncoder. Both its ordinary and activation-checkpoint paths now apply the same causal mask. [Attention/cache regressions](../../tests/test_attention_cache.py) verify future isolation, past dependence and gradients; they do not establish full legacy checkpoint-resume or model-quality acceptance.

| Invocation | Return value |
|---|---|
| default forward | logits `[B,L,V]` |
| `use_cache=True` | `(logits, cache)` |
| `return_aux_loss=True` | `(logits, cache_or_none, auxiliary_loss)` |

Callers must not unpack default logits as a two-item tuple. ModernAttention keeps unexpanded `[batch, tokens, kv_heads, head_dim]` cache entries and applies RoPE at the accumulated token offset. SDPA and eager attention share causal/sliding-window and user-mask semantics, including single-token decoding. The regressions compare cached/full-prefix outputs and mask/bias behavior.

`use_checkpoint` and `gradient_checkpointing` address the same model policy. Modern layers checkpoint the first `floor(layer_count × ratio)` layers; legacy encoder supports whole-encoder ratios 0 or 1. Evaluation/no-grad do not recompute, and modern cache decoding bypasses checkpointing. These CPU numerical checks must remain separate from GPU-memory, throughput, distributed training and model-quality claims.

PyTorch's `nn.Module.compile` contract applies; the project does not promise private `_compiled` fields or a custom `decompile()` method. The prototype trainer uses `compile_model`, `compile_mode` and `compile_backend`; its CPU eager-backend gate verifies behavior, not accelerated kernel performance.

MoE load balancing counts actual selected expert IDs and normalizes by routed tokens (`tokens × top_k`). [CPU MoE tests](../../tests/test_moe_cpu.py) compare auxiliary loss and gradients, including activation-checkpoint recomputation. `expert_load` is the latest router-probability diagnostic snapshot (which recomputation may refresh), not cumulative training statistics or reproducibility evidence.

## Data and configuration ownership

`LMDataset` consumes integer IDs from `encode()` when a tokenizer is supplied, with [ID validation tests](../../tests/test_tokenizer_id_contract.py). The public CLI supplies the project tokenizer. Direct dataset construction without a tokenizer still has a character-modulo fallback; it is not evidence of a production encoding contract. Tokenizer `train()` remains a no-op, and the builder produces a character vocabulary rather than a learned BPE/Unigram model. `ClassicalTokenizer.dictionary_path` is a compatibility attribute and does not load a file; provide lexical entries through `dictionary=`. Vocabulary round trips use the existing builder, save and load path rather than assuming `train()` creates token IDs.

File formatters share source/output alias protection, preserving normal output permissions and symlink behavior. See [data formats](../data/formats.md#格式化器用法). Corpus rights, document-boundary isolation, held-out splits and quality evaluation remain separate responsibilities.

`src/config/_defaults.py` owns shared constants. Normal `src.config` imports use the package; the legacy file loader reuses the same constants while retaining its historical checkpoint/compile overrides. CLI flat YAML and the experimental nested configuration loader remain distinct input contracts. Record the imported `__file__` when diagnosing configuration.

## Checkpoints and evidence

The public CPU path supports verified completed-epoch resume: [tests/test_cpu_training.py](../../tests/test_cpu_training.py) compare parameters, optimizer/scheduler state, RNG, steps and loss against continuous training. Mid-epoch continuity is not claimed. [SFT tests](../../tests/test_sft_cpu_smoke.py) separately validate checkpoint identity and updated-weight round trips. Never equate inference loading with exact training resume.

The optional BaseTrainer Accelerate path has separately verified single-process CPU completed-epoch resume, using manifests for ownership, configuration, model/loader shape and checkpoint-file SHA-256. Old manifest-free directories are rejected. A shape match does not establish corpus identity: callers must supply unchanged data. `current_step` counts microbatches and `optimizer_updates` counts actual updates. Default accumulation weights microbatches equally; positive finite `loss_weight` or the existing SFT `num_tokens` metric supplies an explicit denominator. Manual trainer accumulation has CPU tests, but exact manual-trainer resume and distributed/device behavior remain separate gates.

At `4003de49`, [CI run 46243864424](https://github.com/Luckycat133/train_a_model/actions/runs/46243864424) passed baseline, tokenizer ID/dataset, and real CPU training/epoch-resume jobs, including two matching micro-MLA builds. The [validation gates](../development/VALIDATION.md) contain broader acceptance requirements; this run does not establish every G0–G6 capability. The 0.9.5 candidate passed the full two-directory offline suite (430 passed, one CUDA-only performance test skipped) with non-None pytest returns treated as errors. The experiment report records its environment and the remaining native/distributed/quality gates.

<details>
<summary>Historical architecture audit — 2026-11-15 (preserved verbatim)</summary>

# Architecture: implementation and acceptance boundaries

Audit date: 2026-11-15. Source baseline: `01a5b3b9faf04ff0a70bfdbbd2ee97f76c5a2c4f`.
This is an experimental repository preparing for archive, not an accepted end-to-end training platform. See the [roadmap](../../ROADMAP.md), [audit](../archive/audits/AUDIT_2026-11-15.md), and [validation gates](../development/VALIDATION.md).

## Actual public training path

```text
python -m src.run
  -> argparse + flat YAML defaults + optional quick preset
  -> src.trainer.train_model
  -> src.dataset.LMDataset + src.model.SimpleTransformer
  -> local training/checkpoint helpers (currently blocked)
```

`--train` is a data-path alias, not a training-mode subcommand. `--quick`, `--save_dir` and `--resume` exist. The parser does not expose `--prepare`, `--eval`, SFT, MLA, or all Python-level model options. Consult `--help`; do not invent flags from configuration schemas.

## A separate, unintegrated trainer prototype

`src/training/base_trainer.py`, `pretrain.py`, and `sft_trainer.py` define another trainer family with optional Accelerate integration. The public CLI does not dispatch to it. Subclass constructor arguments and the model-output contract currently disagree with the base class/model. SFT data preparation also needs shift, leakage, padding and tokenizer-interface fixes.

Similarly, the richer `src/data/` implementations must not be assumed to be the datasets used by the public CLI. An implementation in one branch does not establish delivery in another.

## Model contract

`SimpleTransformer` defaults to `mode="modern"`: embeddings, RoPE attention, RMSNorm and SwiGLU; GQA, sliding-window attention, MoE and caching are optional branches. `legacy` uses sinusoidal positional encoding and a TransformerEncoder. It currently lacks an explicit causal mask and is not a verified autoregressive fallback.

Current return values:

| Invocation | Return value |
|---|---|
| default forward | logits `[B,L,V]` |
| `use_cache=True` | `(logits, cache)` |
| `return_aux_loss=True` | `(logits, cache_or_none, auxiliary_loss)` |

The default tensor must not be unpacked as `(outputs, _)`. Neither model branch is numerically accepted: SDPA layout/mask errors and cache position/head-shape problems are documented in the audit. Optional gradient checkpointing and MoE also have blocking contracts.

`MultiHeadLatentAttention` is **not defined in the audited `src/model.py`**. References in `debug_mla.py`, tests, and configuration constants are not an MLA implementation. An MLA design needs an explicit compressed-cache representation, position handling, model routing and full-prefix versus cached-decoding equivalence before acceptance.

## Data and tokenizer boundary

`LMDataset` parses JSONL text and makes shifted windows. It currently consumes `tokenize`/`batch_tokenize` strings where integer IDs are expected; its fallback uses `ord(c) % 30000`. Neither path is an accepted production encoding contract. Concatenation and memory mapping do not by themselves establish document-boundary isolation or bounded-memory streaming.

`ClassicalTokenizer` is a deterministic maximum-match prototype. `train()` is a no-op. `build_tokenizer.py` creates a character vocabulary while phrase matching remains enabled. Loading a JSON vocabulary does not implement that tokenizer format's merges, normalization or special-token policy.

## Configuration boundary

Both `src/config.py` and the `src/config/` package exist. The package initializer attempts imports from `src.config` itself and has fallback constants. Record the actual imported `__file__`; do not assume edits to the standalone module affect execution. The public CLI's flat YAML and experimental nested configuration loaders are separate contracts pending consolidation.

## Checkpoints and verification

The two trainer paths have different checkpoint naming/state conventions. Both contain invalid `torch.save(..., weights_only=True)` calls. The main path's auto-resume discovery and restore order do not establish optimizer/scheduler/scaler/RNG continuity. Inference weight loading and exact training resume are distinct capabilities.

Only source compilation and two CLI tests are covered by the existing CI. The [gates](../development/VALIDATION.md) define the required future behavior; publishing this document does not implement those gates or fix the runtime. A successful smoke run, once obtained, will still not prove language-model quality.

</details>
