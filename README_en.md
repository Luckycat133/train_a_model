# Inkcat 0.2 (灵猫墨韵 0.2)

[English](./README_en.md) | [简体中文](./README.md) | [0.2 Architecture & T4 Kernels](./docs/architecture-0.2.md) | [v0.1 Archive](./docs/v0.1-archive.md)

[![Version](https://img.shields.io/badge/version-0.2.0--dev-10b981.svg)](./CHANGELOG.md)
[![v0.1%20Release](https://img.shields.io/badge/Inkcat%200.1-archived%20%26%20released-6366f1.svg)](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**Inkcat 0.2** scales up from the archived `v0.1` 126M base model to **`513M` (primary Colab T4 full-param tier)** and **`1.07B` (max Colab T4 full-param Adafactor tier)** using lossless **Tesla T4 (`sm_75`) operator optimizations**, with active `0.2` training focused squarely on **poetic Classical Chinese chat** (chat, poetry composition, poetry revision, and classical writing). Multilingual, vision, tool calling, reasoning, and agent capabilities remain reserved as clean `0.3+` roadmap tracks for future migration to **Mac mini M5P 64G** / **Mac Studio M2U 192G** once T4 capacity is outgrown.

> **Looking for Inkcat 0.1 (`灵猫墨韵 0.1`)?**
> Released at [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1); full `v0.1` source is frozen on branch [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1).

## Targeted Tesla T4 (`sm_75`) Optimizations

- **Lossless Chunked Cross-Entropy (`chunked_cross_entropy`)**: rematerializes each projection/CE chunk during backward instead of retaining every vocabulary activation. A 256-position chunk gives a theoretical 4× single-logits-buffer ratio at sequence length 1024 (8× at 2048); loss/gradient equivalence is tested on real CPU PyTorch, not a measured CUDA peak-VRAM claim.
- **Fused QKV + GQA + MemEff SDPA (`FusedGQAAttention`)**: single QKV GEMM, 6:1/8:1 GQA, `SDPBackend.EFFICIENT_ATTENTION` preference on `sm_75`, and KV-cached chat decoding.
- **Fused SwiGLU (`FusedSwiGLU`), Fused RMSNorm (`FusedRMSNorm`), and Cached RoPE (`RotaryEmbedding`)**: 64/128/256-aligned dimensions for Turing Tensor Cores.
- **Memory-Efficient Optimizers (`build_t4_optimizer`)**: prefer CUDA `AdamW(fused=True)` for `513M`; built-in `MemoryEfficientAdafactor` stores FP32 row/column moments (`4 × (rows + cols)` bytes per matrix), preserves FP32 state after low-precision checkpoint restore, and reuses one FP32 matrix scratch. Missing optional `adamw8bit` dependencies/CPU fallback are explicit, and reports identify the actual implementation.
- **T4 Classical Chat Trainer (`trainer_t4.py`)**: FP16 AMP + `GradScaler`, per-layer gradient checkpointing (`use_reentrant=False`), `-100` prompt-token loss masking for Classical Chat SFT, and atomic `weights_only=True` checkpoints.

## Scaled-Up Presets

| Preset | Est. Params | Target Hardware | Mode (`chunked_ce=true`) | Est. Tensor Budget (not peak) | Budget | Role |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `inkcat-0.2-t4-500m` | ~513M | Colab T4 16G | FP16 + Fused AdamW (`seq=1024, mb=2`) | `7.91 GiB` | `13.6 GiB` | Active 0.2 T4 primary |
| `inkcat-0.2-t4-1b` | ~1.07B | Colab T4 16G | FP16 + Adafactor (`seq=1024, mb=1`) | `8.19 GiB` | `13.6 GiB` | Active 0.2 T4 1B tier |
| `inkcat-0.2-3b` | ~2.97B | Mac mini M5P 64G | BF16 LoRA (`r=16, seq=4096`) | `8.43 GiB` | `48.0 GiB` | Future 0.3+ tier |
| `inkcat-0.2-7b` | ~6.27B | Mac Studio M2U 192G | BF16 full AdamW (`seq=4096`) | `97.63 GiB` | `153.6 GiB` | Future 0.3+ flagship |

T4 estimates use FP32 parameter/gradient storage with FP16 autocast computation, actual optimizer persistent-state shapes and heuristic activation/logits sizes. The 1.07B Adafactor moment state is about 3.14 MiB. Excluded: transient workspaces, allocator/runtime overhead, autocast weight caches, and SDPA Math fallback memory. Estimated fit is not a measured CUDA peak or quality guarantee; future MLX/LoRA plans are hypothetical.

```bash
pip install --no-deps -e .
inkcat doctor --json
inkcat plan --model inkcat-0.2-t4-500m --hardware colab-t4-16g --seq-len 1024 --batch-size 2 --optimizer adamw --json
inkcat plan --model inkcat-0.2-t4-1b   --hardware colab-t4-16g --seq-len 1024 --batch-size 1 --optimizer adafactor --json
```

## Runtime device and precision

`pretrain`, `sft`, `benchmark`, and `eval-chat` accept `--device auto/cpu/cuda/cuda:N` and `--precision auto/fp16/fp32`. Auto resolves the current CUDA index (or CPU when no CUDA device is available); explicit unavailable CUDA is an error, not a silent fallback. CUDA defaults to FP16 autocast and CPU to FP32. Explicit FP32 disables ambient autocast. Optimizer routing, CUDA synchronization, and memory queries use the selected indexed GPU. Benchmark reports distinguish setup/warmup and timed allocator peaks (MiB), use the larger as `peak_vram_mb`, and require a successful warmup update. CPU memory is not reported as measured VRAM. Simulated CUDA-call tests do not establish real T4 performance.

## Supervised-target-aware loss head

Training retains the original sequence chunk boundaries (default 256) and global shifted-target mean CE. Fully masked chunks skip vocabulary projection, and partially masked chunks gather only supervised hidden rows before native per-token final RMSNorm and the LM head. Norm/projection/CE rematerialize during backward; the shifted hidden sequence no longer receives a full contiguous duplicate. Dense chunks and public logits/KV contracts stay intact; caller-supplied normalizers keep whole-input semantics. Half/BF16 logits use FP32 CE and cross-chunk accumulation even outside autocast, avoiding overflow of a finite mean. All-ignored batches retain exact graph-connected zero gradients. The head excludes ignored non-finite rows, not a guarantee that arbitrary non-finite upstream decoder state is harmless.

A real tiny CPU example (batch 2, 16 shifted positions, vocabulary 41) projects four supervised rows instead of 32 (164 instead of 1,312 logits elements), including backward rematerialization. Saved-tensor storage pointers verify no full shifted hidden duplicate. Existing dense and exact CPU autocast rematerialization regressions remain intact. The planner keeps its dense worst-case budget; no T4 peak memory, end-to-end throughput or literary-quality claim is made.

## Native generation and cache storage

Native generation projects only the last prompt position through final RMSNorm and the vocabulary head; the public `forward` still returns every position by default (optional `logits_to_keep=N` selects the tail). The full prompt Transformer/KV computation is unchanged. Public GQA caches own their compressed K/V storage instead of retaining the fused QKV allocation via a value view. Native requests reuse a geometrically growing, budget-bounded KV buffer, preallocate output tokens, and maintain an incremental seen-token mask for repetition penalties. Finished rows stop sampling, and every submodule's original train/eval flag is restored on exit. Legacy forward overrides and ordinary tuple caches remain supported. Small real CPU tests validate cached logits, seeded sampling, and backing storage; no production T4 peak or throughput measurement is claimed.

**Incremental GQA attention:** for one new token with no attention dropout, fold the query heads within each KV group into independent SDPA query rows, reading the original compressed K/V prefix instead of materializing six/eight copies of the full history. No handcrafted softmax or new GQA backend is required. Multi-token causal prefill/chunk decode and stochastic-dropout paths retain their existing repeat layout; the T4 EFFICIENT/MATH preference is unchanged. In real CPU tensors (batch 2, two KV heads, total prefix 20, head dimension 8, FP32), SDPA K/V input backing shrinks from 30,720 to 5,120 bytes for 6:1, and 40,960 to 5,120 for 8:1. Persistent cache remains 5,120 bytes; native capacity views share the original compressed backing. This is not a GPU allocator peak or throughput measurement.

Private generation buffers bind each layer's unique owner, prefix storage/offset/stride, length, capacity, floating dtype and device, checking all detectable layer-state conflicts before the first append. Growth publishes a new backing only after copying both old and new K/V successfully. Ordinary tuple caches and dense noncontiguous views remain supported. The private cache checks identity/layout, not a content hash or concurrent-mutation isolation; arbitrary mid-model failure discards the request-local cache.

## Local Classical Chinese chat CLI

Run `python -m inkcat.chat_cli --checkpoint model_fp16.pt --tokenizer-path vocab.json --device auto` (or `python -m inkcat.colab_runner chat ...`) for the local REPL; `--prompt` selects one turn and `--json` emits diagnostics. The REPL supports `/history`, `/reset` and `/quit`; Ctrl-C cancels generation without committing a partial turn. Plain dialogue rejects reserved role markers and conflicting pending user input. Every session has its own committed-turn seed index and bounded context; generation validates the output row and only commits against the same history revision. MPS uses FP32; a seeded fallback requires restorable MPS RNG state. The MPS boundary is synthetic-tested only, and diagnostics do not claim model quality.

## Local Web Playground

`python -m inkcat.chat_server --checkpoint model_fp16.pt --tokenizer-path vocab.json --device auto` (also `python -m inkcat.colab_runner serve ...`) listens on loopback by default. Each page receives an independent, bounded in-memory token, and refreshing starts a new session. Only backends with an explicit `session` argument support isolation; legacy loopback requests without a token still use the shared default session.

Pass `X-Inkcat-Session` to the API after GET `/api/session`. Token-scoped POST `/api/chat` optionally accepts sequential integer `request_id` starting at the returned `next_request_id` (1 for new sessions). Retrying the latest committed ID with the same effective input returns the same receipt without another generation; conflicting, outdated or skipped IDs return 409. Reset clears the receipt and advances the sequence. Browser retries freeze the original request and preserve any newer draft; the transcript updates only after a valid receipt. Only the latest successful receipt is retained in memory, not across refresh/eviction or process failure. The legacy tokenless API does not promise replay after connection loss.

The real engine generates into an isolated draft ChatSession, validates the exact single turn and serializable response, then commits only if the live session is unchanged. Invalid replies/reset races cannot create phantom turns in session-capable engines. A separate registry lock leaves health/new pages/session resets responsive during serialized model inference. Admission is bounded to eight active/queued chats, 32 HTTP handlers and 64 sessions; active sessions are pinned and overload returns 503. Closing fences pending drafts but cannot interrupt a native model call. Strict Host/Origin/Fetch-Site, framing and JSON guards remain. Explicit remote binding is for trusted networks only, with tokens but **not authentication or TLS**. Tests use synthetic loopback backends and tiny real CPU models; they do not qualify production deployment, Mac/GPU inference or literary quality.

## Multi-turn Classical SFT and visible-target preflight

`sft` and `preflight-data` supervise only the final assistant reply by default; opt in with `--supervise-all-turns` to supervise every assistant body and EOS. System/user/tool-response history, assistant headers and template separators stay masked. Unicode and legacy whitespace encoders share one template boundary; incomplete literal `<|` text cannot swallow a subsequent EOS. Normal legacy features and their fingerprints are preserved. Nonempty images/tool_calls in text JSONL are rejected rather than silently discarded; the existing direct Message API retains valid structured tool calls but rejects control markers, non-finite numbers and invalid Unicode in their JSON. Evaluation accepts system history, excludes the final reference answer and strictly parses text JSON.

Multi-turn preflight checks exact matching supervised spans with the same model-visible causal prefix after left truncation, in addition to whole-feature overlap, including validation rows beyond the first 64. This catches short validation conversations already supervised inside longer training rows, not semantic/near-duplicate or source-level overlap. The historical `all_unknown_reply_examples` remains source-level. New `effective_reply_content_targets`, `effective_unknown_reply_content_targets`, `effective_all_unknown_reply_examples` and `eos_only_supervised_examples` describe retained content supervision rather than counting only EOS as useful reply text. Reports remain `quality_passed=false`.

## Session progress and recovery

For an empty checkpoint directory, `pretrain --init-checkpoint <weights.pt>` and the equivalent SFT option initialize weights only, starting fresh optimizer/step/cursor with source provenance. Existing full-state resume checkpoints take priority. Validate training options, paths and source data before model allocation. Operational setup failures record a failed phase and unverified checkpoint candidate instead of retaining a stale completed status; rejected data/seed/resume identity still leave previous reports untouched. `step`, cursor and supervised targets advance together only after a verified successful accumulation window; `observed_trainer_step` and saved `checkpoint_step` are distinct. New checkpoints bind a session segment ledger to input cursor, actual target count and saved batch/accumulation settings; older valid checkpoints keep explicit limited provenance. Outcome distinguishes reaching the target, already being at it, and requesting no updates. A local OS advisory lock prevents overlapping writers on the same host and detected checkpoint collisions are not overwritten. It is not a cross-VM distributed lock for shared Google Drive; continue to use one writer per checkpoint directory.

Full-state resume preflights the checkpoint schema, named model shapes, seed/data/tokenizer identity, progress ledger and RNG format before allocating the model. The same file snapshot is reused for the live restore, with required `weights_only=True`. Standard Torch ZIP files use private mmap; caller-configured shared mappings use safe eager CPU reads. Pre-ZIP files are supported only when the installed weights-only loader supports that container. PyTorch 2.16 explicitly refuses it; Inkcat requests a standard ZIP-format checkpoint and never retries unsafe pickle. Reports expose `checkpoint_read_basis`. Retained host optimizer storages are detached from mapped source storage, and detected source changes abort or block a partially restored trainer. Saving lets Torch serialize each storage rather than first copying the entire model to CPU. These are small CPU/file-contract checks, not production T4/Drive measurements; continue to use one writer and do not rewrite an artifact in place while reading.

Known AdamW, SGD and Adafactor checkpoint states validate initialized moment values, required fields, steps and algorithm options before model allocation, and check their actual parameter layout and destination dtype again before live restore. Lazy empty state and valid legacy scalar steps remain supported, with AdamW counters checked for an exactly incrementable next step; older checkpoints without names retain positional verification. Device dispatch remains bound to the current device. GradScaler validates all fields, a positive FP32 scale with a representable reciprocal, growth/backoff factors and int32 counters; invalid runtime scales cannot advance an update. Saving refuses detected non-finite Inkcat weights or invalid known optimizer/scaler state before replacing an existing checkpoint. Scalar reductions avoid copying full moment tensors; validation is at checkpoint boundaries rather than every update, not a guarantee for arbitrary numerical settings or external optimizers. The optional 8-bit backend retains its original identity/shape checks and is not hardware-tested.

## Zero-FUSE checkpoint synchronization

`inkcat.colab_sync` is a stdlib-only, dependency-injected backend interface; it does not sign in to or contact Drive/S3 itself. Status and checkpoint uploads consume identity-checked private staging snapshots, not live files. Same-size/same-mtime replacements are detected. A manager binds one checkpoint stream, rotates only after a new receipt's size matches, and retries verified-superseded IDs without trashing the current ID. Size is not a remote digest/readback guarantee; use one writer and a backend with synchronous reads, stable object IDs and idempotent trash. Cleanup failures and pending trash IDs are observable. `stop(timeout=...)` joins the same worker's single final flush; on timeout the worker continues and a later stop obtains its result, without a parallel sync. Tests use synthetic files and fake backends, not live cloud services.

## Randomness and session continuation

Full checkpoints now capture Python, Torch CPU, and the selected CUDA RNG, together with the update settings used for scheduling and accumulation. Valid older checkpoints still load with an explicit missing-RNG limitation; device/Torch-version changes and updated training settings are reported, not silently treated as exact reproduction. An AMP overflow rewinds the failed window's RNG before replay. Training sample seeds depend on seed/stage/step/prompt; evaluation seeds depend on seed/category/prompt, independently of panel order. Reports expose the exact 64-bit `sampling_seed_hex`. Training, evaluation, and benchmark scopes restore the caller's Python and Torch CPU/selected-device RNG even on failure, without reseeding other GPUs. This verifies RNG continuity, not bitwise reproducibility across hardware, Torch versions, concurrent threads, or external NumPy/private RNGs.

## Weight export and verification

```bash
python -m inkcat.colab_runner export-fp16 --checkpoint checkpoint_step_000100.pt --preset inkcat-0.2-t4-500m --output model_fp16.pt --config-output model_config.json
python -m inkcat.colab_runner verify-export --weights model_fp16.pt --config model_config.json
```

Export, chat evaluation, and SFT initialization share strict named tensor, declared preset/spec, step and recorded tokenizer-identity checks. FP16 conversion rejects non-floating, non-finite or overflowing tensors and uses compact independent storage. Standard PyTorch ZIP checkpoints use CPU memory mapping; raw states/metadata-less wrappers in supported containers remain supported with explicitly limited identity/step provenance. Legacy non-ZIP containers require a weights-only-capable runtime; otherwise a clear format error requests standard ZIP. The optional config sidecar binds the exact weights SHA-256/size, and the pure-standard-library `verify-export` checks that byte binding (not model accuracy or config authenticity). FP16 exports contain weights only, not resumable optimizer state.
