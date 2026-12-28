# Lingmao Moyun — Experiment Status and Closeout Report

Status: **Experimental — Preparing for Archive**  

## Stage R6 literary corpus curator, GPU SFT engine, and Stage R5 Epoch 2 closeout — 2026-12-28 (0.10.38)

Adds a pure-stdlib Stage R6 Classical Chinese literary corpus curator and SFT seed builder ([literary_corpus_curator.py](scripts/classical_eval/literary_corpus_curator.py), wired as `lingmao curate` with `classify`, `curate`, and `build-sft` subcommands; [27 offline regressions](tests/test_classical_eval_literary_curator.py) pass) that excludes chronicles/gazetteers and empty `redirect_to` stubs, classifies non-chronicle literary collections (`ci_qu`, `poetics_criticism`, `literary_anthology`, `arts_aesthetics`, `classical_notes`, `poetry`) while preserving original orthography (`orthography_preserved=true`), audits exact pinned-vocabulary OOV with finite `[0, 1]` bounds, rejects symlinks and non-finite JSON, generates deterministic `chat`/`compose_poem`/`revise_poem`/`classical_writing` SFT seeds (`synthetic_draft=true` for degraded poem drafts targeting authentic poems), and preserves `quality_passed=false`. Upgrades experimental [src/training/sft_trainer.py](src/training/sft_trainer.py) with single-GPU CUDA AMP (`float16`/`bfloat16` + `GradScaler`, `nullcontext()` on CPU), real gradient accumulation (strict positive int validation), gradient checkpointing, atomic `save_sft_checkpoint`/`load_sft_checkpoint` (`weights_only=True`), and pure-Python Classical Chinese SFT prompt templates (`CLASSICAL_SFT_TASKS` and `format_classical_sft_prompt`; [tests/test_sft_trainer_classical.py](tests/test_sft_trainer_classical.py)). Expands `lingmao` CLI ([scripts/classical_ops.py](scripts/classical_ops.py); [48 offline regressions](tests/test_classical_ops_cli.py) pass) to 24 commands (21 pure-stdlib tools) and CI `baseline`/`stdlib-py39` to 30 pure-stdlib suites. Records Stage R5 Epoch 2 completion (`18,312 / 18,312` steps, `stage_complete=true`; record old-domain PPL `45.8249` at `step 18,056`, `-1.0701` vs frozen R4d parent; new-domain PPL `250.5355`, `249.8719` at `step 17,056`; step `18,312` 5-prompt `rep8=0.0000`, `rep4≈1.20%`, cross-runtime advisory reference). Frozen active R4d and completed Stage R5 training source, data, and checkpoints remain untouched; offline curation, unit tests, and PPL do not substitute for live T4 execution or human literary quality acceptance.

## Sample orthography/EOS analytics, closeout-helper deduplication, and AST CI guard — 2026-12-28 (0.10.37)

Extends [sample_inspector.py](scripts/classical_eval/sample_inspector.py) with pure-stdlib Classical Chinese orthography analytics (`TRAD_SIMP_PAIRS` 70 disjoint 1-to-1 pairs, `analyze_script_profile`, per-row and aggregate `script_profile` with `trad_hits`/`simp_hits`/`trad_ratio`/`script_label`/`han_ratio`, and strict boolean-denominator `eos_rate` that never coerces non-bool values; surfaced in JSON, terminal, and HTML-escaped zero-CDN reports while preserving `quality_passed=false`; [33 offline regressions](tests/test_classical_eval_sample_inspector.py) pass). Removes 8 duplicate top-level definitions and fixes docstring placement in [epoch_closeout_helpers.py](scripts/classical_eval/epoch_closeout_helpers.py), adds sanitized `script_profile`/`eos_rate` rendering for both `inspect` and `compare` modes in [epoch_closeout.py](scripts/classical_eval/epoch_closeout.py), and adds a pure-stdlib AST duplicate-definition regression guard in [test_extracted_submodules.py](tests/test_extracted_submodules.py) wired into both `baseline` and `stdlib-py39` (29 suites) in `.github/workflows/ci.yml`. Frozen active training source, data, and checkpoints remain untouched; offline analytics and unit tests do not substitute for live T4 execution or human literary quality acceptance.

## Sample-integrated epoch closeout bundles and 6-stage lingmao demo — 2026-12-27 (0.10.36)

Integrates [sample_inspector.py](scripts/classical_eval/sample_inspector.py) into [epoch_closeout.py](scripts/classical_eval/epoch_closeout.py) (`--samples`, `--baseline-samples`, `--no-sample-html`), embedding normalized `sample_summary` (handling zero-baseline `mean_rep4_rel_pct: None` safely) in `closeout-report.json`/`closeout-summary.md`, writing zero-CDN `sample-report.html` attested by `SHA256SUMS`, and enforcing `is_symlink()` guards across all auxiliary input paths (`quality_passed=false`; [38 offline regressions](tests/test_classical_eval_epoch_closeout.py) pass). Upgrades `lingmao demo` ([scripts/classical_ops.py](scripts/classical_ops.py)) to a 6-stage end-to-end showcase producing both `dashboard.html` and `sample_report.html` ([47 offline regressions](tests/test_classical_ops_cli.py) pass), verified in both `baseline` and `stdlib-py39` CI jobs. Records latest real Stage R5 milestone `step 16,056` (`45.8425 / 250.2934`, `-1.0525 / -0.5617` vs frozen R4d parent at identical step). Frozen active training source, data, and checkpoints remain untouched; offline bundles and unit tests do not substitute for live T4 execution or human literary quality acceptance.

## Classical Chinese sample repetition inspector and full Python 3.9 CI gate — 2026-12-26 (0.10.35)

Adds a pure-stdlib Classical Chinese continuation quality & repetition inspector ([scripts/classical_eval/sample_inspector.py](scripts/classical_eval/sample_inspector.py), wired as `lingmao samples` with `inspect` and side-by-side `compare` subcommands; [25 offline regressions](tests/test_classical_eval_sample_inspector.py) pass) supporting Stage R5 `stats.rows` and legacy panel dumps, highlighting exact merged repeated 4-gram/8-gram spans in terminal and zero-CDN dark/light HTML5 reports with `distinct_2`/`distinct_4`, Han ratio, XSS escaping, basename-only privacy, symlink/non-finite JSON guards, and conservative `quality_passed=false`. Eliminates the remaining Python 3.10+/3.11+ gaps across [protocol.py](scripts/classical_eval/protocol.py), [test_classical_reuse.py](tests/test_classical_reuse.py), and [test_classical_eval_concordance.py](tests/test_classical_eval_concordance.py), and adds a dedicated `stdlib-py39` GitHub Actions job enforcing all 28 pure-stdlib test suites and zero-dependency `lingmao` (20/20 tools) editable-install smoke on Python 3.9. Frozen active training source, data, and checkpoints remain untouched; offline inspection and unit tests do not substitute for live T4 execution or human literary quality acceptance.
## Atomic epoch closeout bundler, full 19-tool lingmao CLI catalog, and CI baseline hardening — 2026-12-26 (0.10.34)

Adds a pure-stdlib atomic stage/epoch closeout bundler and tamper-evident verifier ([scripts/classical_eval/epoch_closeout.py](scripts/classical_eval/epoch_closeout.py): `classical-epoch-closeout-v1` / `classical-epoch-closeout-verify-v1`, composing `stage_trajectory`, `milestone_comparator`, `dashboard`, `quota_ledger`, and `checkpoint_inventory` into `closeout-report.json`, `closeout-summary.md`, `dashboard.html`, and `SHA256SUMS`, enforcing required-artifact attestation, untracked-file detection, symlink and non-finite JSON rejection, basename-only privacy hygiene, and conservative `quality_passed=false`; [28 offline regressions](tests/test_classical_eval_epoch_closeout.py) pass). Expands [scripts/classical_ops.py](scripts/classical_ops.py) to wire all 19 pure-stdlib ops/eval tools into `lingmao` with categorized `lingmao list`, full-module `lingmao doctor` (19/19), `lingmao demo --json` (`lingmao-demo-summary-v1`), hardened `SystemExit` normalization, and fixes an unescaped `%` crash in `stage_trajectory.py --help` ([46 offline regressions](tests/test_classical_ops_cli.py) pass). Upgrades `.github/workflows/ci.yml` `baseline` to execute all 23 pure-stdlib test suites plus zero-dependency editable install and `lingmao` CLI smoke checks on every push/PR. Frozen active training source, data, and checkpoints remain untouched; offline bundles and unit tests do not substitute for live T4 execution or semantic quality acceptance.

## Unified lingmao CLI, zero-dependency interactive HTML dashboard, and 1080p showcase assets — 2026-12-26 (0.10.33)

Adds modern PEP 621 zero-dependency packaging ([pyproject.toml](pyproject.toml), installing the `lingmao` console script with `dependencies = []` and optional `[train]`/`[dev]` extras), a unified pure-stdlib CLI ([scripts/classical_ops.py](scripts/classical_ops.py): `doctor`, ~4 ms end-to-end 5-stage synthetic `demo`, and pass-through dispatch to `trajectory`/`compare`/`quota`/`inventory`/`validate`/`dashboard`; [19 offline regressions](tests/test_classical_ops_cli.py) pass), and a self-contained zero-CDN interactive HTML5 dashboard generator ([scripts/classical_eval/dashboard.py](scripts/classical_eval/dashboard.py): `classical-dashboard-v1`, dual-domain SVG convergence plots with non-overlapping ticks and parent baseline badges, optional ablation & quota cards, accessible responsive milestone tables, strict XSS escaping, and conservative `quality_passed=false`; [20 offline regressions](tests/test_classical_eval_dashboard.py) pass). Accompanied by bilingual README overhauls, a 1080p showcase video ([demo_showcase.mp4](docs/assets/demo_showcase.mp4)), README GIF ([demo_showcase.gif](docs/assets/demo_showcase.gif)), and sample offline dashboard ([sample_dashboard.html](docs/assets/sample_dashboard.html)). Frozen active training source, data and checkpoints remain untouched; offline showcases and unit tests do not substitute for live T4 execution or semantic quality acceptance.

## Quota/disconnect ledger validator and cross-stage milestone comparator — 2026-12-25 (0.10.32)

The offline Colab R4 and classical evaluation suites add two pure-standard-library modules: [quota_ledger.py](scripts/colab_r4/quota_ledger.py) (`validate_event`, `load_ledger`, `summarize_ledger`, `append_event`, and `validate`/`summarize`/`append` CLI) strictly separating non-limit disconnects from explicit usage-limit refusals while remaining compatible with legacy JSONL entries omitting `explicit_limit`, enforcing real T4 device evidence, checking timestamp monotonicity and duplicate rejection, summarizing closed limit-to-grant intervals, open negative observations, and non-limit disconnect streaks with `fixed_reset_time_known=false` (`t4-quota-summary-v1`; [21 offline regressions](tests/test_colab_quota_ledger.py) pass), and [milestone_comparator.py](scripts/classical_eval/milestone_comparator.py) (`load_receipt`, `compare_milestones`, `render_comparison_markdown`, and CLI) comparing dual-domain validation trajectories against an optional parent baseline with explicit `runtime_policy` (including integer `cudnn_version`) cross-runtime provenance separation (`cross_runtime_reference=true` on drift), step-normalized slopes per 1k steps, domain-divergence and split-SHA mismatch alerts, and conservative `quality_passed=false` (`classical-milestone-comparison-v1`; [21 offline regressions](tests/test_classical_eval_milestone_comparator.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or semantic quality acceptance.

## Checkpoint inventory retention planner and deterministic blind-review packets — 2026-12-21 (0.10.31)

The offline Colab R4 and classical evaluation suites add two pure-standard-library modules: [checkpoint_inventory.py](scripts/colab_r4/checkpoint_inventory.py) (`audit_checkpoint_inventory`, `plan_conservative_retention`, `verify_inventory_report`, and `audit`/`plan-retention`/`verify` CLI) auditing checkpoint completeness, SHA-256 validity, run/fingerprint parity, identical vs. conflicting duplicate steps, cadence gaps, finite-threshold size outliers, and leak hygiene (`t4-checkpoint-inventory-v1`), plus producing purely advisory conservative retention plans (`t4-checkpoint-retention-plan-v1`, `dry_run=true`, `destructive_action_taken=false`, `quality_passed=false`, routing incomplete/duplicate/malformed entries to `manual_review`; [21 offline regressions](tests/test_colab_checkpoint_inventory.py) pass), and [eval_cadence_planner.py](scripts/classical_eval/eval_cadence_planner.py) (`select_eval_candidates`, `build_blind_review_packet`, `render_blind_review_markdown`, `verify_blind_packet`, and `select-candidates`/`build-blind-packet`/`verify-packet` CLI) quarantining incomplete/bad-SHA/mismatched-fingerprint/duplicate-step checkpoints (`classical-eval-cadence-v1`) and building deterministic seeded `Candidate A/B` blind-review packets with separate `packet_sha256`-bound unblinding keys, word-boundary arm-label leak checks, and atomic multi-file rollback (`classical-blind-review-packet-v1`, `quality_passed=false`; [21 offline regressions](tests/test_classical_eval_eval_cadence_planner.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Cross-runtime migration provenance and dual-domain stage trajectory comparator — 2026-12-20 (0.10.30)

The offline Colab R4 and classical evaluation suites add two pure-standard-library modules: [migration_provenance.py](scripts/colab_r4/migration_provenance.py) (`build_migration_receipt`, `verify_migration_provenance`, and `build-receipt`/`verify-migration` CLI) enforcing complete parent checkpoint digest binding, `weights_only` zero-state-carryover invariants, normalized `run_id`/`fingerprint`/`namespace` isolation, runtime-policy diff reporting, exclusive `--out` writes, and public-repo leak hygiene (`t4-migration-receipt-v1` / `t4-migration-provenance-v1`, `quality_passed=false`; [18 offline regressions](tests/test_colab_migration_provenance.py) pass), and [stage_trajectory.py](scripts/classical_eval/stage_trajectory.py) (`normalize_milestone`, `compare_stage_trajectory`, `render_trajectory_markdown`, `verify_stage_trajectory`, and `--compare-trajectory`/`--verify` CLI) supporting direct validation receipts and `classical-panel-snapshot-v1` payloads with strictly increasing steps, split-target drift detection, per-transition and cumulative regression alerts, deterministic Markdown rendering, and tamper-evident `trajectory_sha256` (`classical-stage-trajectory-v1`, `quality_passed=false`; [19 offline regressions](tests/test_classical_eval_stage_trajectory.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Receipt/quota-ledger validator and deterministic ablation archive — 2026-12-20 (0.10.29)

The offline Colab R4 tooling adds two pure-standard-library modules: [receipt_validator.py](scripts/colab_r4/receipt_validator.py) (`validate_receipt_payload`, `validate_manifest_payload`, `validate_quota_ledger_payload`, `validate_bundle_payload`, `scan_text_for_leaks`, and `validate-receipt`/`validate-manifest`/`validate-quota-ledger`/`validate-bundle`/`leak-scan` CLI) verifying schema parity, monotonic step/timestamp progression, boolean `explicit_limit` consistency, and public-repo leak hygiene without false positives on lowercase 32/40/64-hex digests (`t4-receipt-validation-v1`, [14 offline regressions](tests/test_colab_receipt_validator.py) pass), and [ablation_archive.py](scripts/colab_r4/ablation_archive.py) (`pack_ablation_archive`, `verify_ablation_archive`, `inspect_ablation_archive`, and `pack`/`verify`/`inspect` CLI) packaging typed ablation artifacts into deterministic directory or fixed-timestamp (`2020-01-01 00:00:00`) `.zip` bundles with `archive-index.json` (`t4-ablation-archive-index-v1`) and `SHA256SUMS`, rejecting path traversal, duplicate zip members, and bundle symlinks while checking digest/size parity and role-aware cross-artifact identity consistency (`t4-ablation-archive-verify-v1`, `quality_passed=false`; [12 offline regressions](tests/test_colab_ablation_archive.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests and archive verification do not substitute for live T4 execution or quality acceptance.

## Offline ablation dry-run report and cross-checkpoint panel regression trends — 2026-12-20 (0.10.28)

The offline Colab R4 and classical evaluation suites add two pure-standard-library modules: [ablation_dry_run_report.py](scripts/colab_r4/ablation_dry_run_report.py) (`build_ablation_dry_run_report`, `render_dry_run_markdown`, `verify_dry_run_report`, and `--generate`/`--verify-report` CLI) combining `readiness_check.py`, `ablation_orchestrator.py`, and `ablation_runner.py` to verify epoch-boundary readiness, workspace preflight, and control-vs-treatment stage-plan diffs into tamper-evident `t4-ablation-dry-run-report-v1` JSON (`quality_passed=false`, `offline_dry_run=true`, canonical `report_sha256`) and deterministic Markdown checklists ([9 offline regressions](tests/test_colab_ablation_dry_run_report.py) pass), and [panel_regression.py](scripts/classical_eval/panel_regression.py) (`analyze_panel_snapshot`, `compare_panel_snapshots`, `summarize_panel_trend`, and `--compare`/`--trend` CLI) built on `panels.diagnose()` to emit deterministic `classical-panel-snapshot-v1`, paired `classical-panel-comparison-v1`, and strictly monotonic `classical-panel-trend-v1` summaries with `quality_passed=false` and atomic exclusive `--out` writes ([10 offline regressions](tests/test_classical_eval_panel_regression.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests and dry-run reports do not substitute for live T4 execution or quality acceptance.

## Controlled T4 ablation end-to-end orchestrator and preflight readiness checks — 2026-12-19 (0.10.27)

The Colab R4 tooling adds two pure-standard-library offline modules: [ablation_orchestrator.py](scripts/colab_r4/ablation_orchestrator.py) (`plan_and_prepare_ablation`, `audit_ablation_outcome`, and `--prepare-bundle`/`--audit-outcome` CLI) connecting `ablation_plan.py`, `ablation_runner.py`, and `scripts/classical_eval/ablation_bridge.py` into tamper-evident `t4-ablation-bundle-v1` receipts and collision-checked `t4-ablation-audit-v1` verdicts (`quality_passed=false`; [13 offline regressions](tests/test_colab_ablation_orchestrator.py) pass), and [readiness_check.py](scripts/colab_r4/readiness_check.py) (`check_epoch_boundary_readiness`, `check_ablation_preflight`, and `--check-epoch`/`--check-ablation-preflight` CLI returning exit code `0`/`2`) emitting structured `t4-readiness-report-v1` checks for checkpoint completeness, update-boundary progress, active-run conflicts, parent-checkpoint identity parity, and arm isolation ([42 offline regressions](tests/test_colab_readiness_check.py) pass). Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Controlled T4 ablation workspace runner and tamper-evident manifest — 2026-12-19 (0.10.26)

The Colab R4 tooling adds a pure-standard-library [ablation workspace runner](scripts/colab_r4/ablation_runner.py) (`materialize_arm_stage_plan`, `build_arm_command`, `prepare_ablation_workspace`, `verify_ablation_workspace`, and `--prepare`/`--verify-workspace` CLI) that materializes isolated `control` and `treatment` stage plans aligned with `scripts/continue_classical.py` (`repetition_weight`, `repetition_scope`, `epoch_window_shifts`, `allow_extra_window`, preserving `parent.model`/`tokenizer_sha256`), emits parser-verified `--pilot-updates` / `--full-stage` commands bound to isolated `--folder-id`/`--out`/`--journal-dir` targets, and enforces exclusive creation plus SHA-256 tamper verification (`t4-ablation-workspace-v1`); [13 offline regressions](tests/test_colab_ablation_runner.py) pass. Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Controlled ablation evaluation bridge and per-seed continuation diff — 2026-12-18 (0.10.25)

The classical evaluation tooling adds a pure-standard-library [ablation gate bridge](scripts/classical_eval/ablation_bridge.py) (`extract_arm_metrics`, `compare_paired_continuations`, `build_ablation_verdict`, and CLI) that binds `classical-eval-report-v1` reports and dual-domain validation receipts to identical complete checkpoint identities, computes per-`(item_id, seed)` `resolved`/`added` diffs across 7 continuation failure cues, and emits deterministic `t4-ablation-verdict-v1` artifacts (`quality_passed=false`, canonical `verdict_sha256`); [11 offline regressions](tests/test_classical_eval_ablation_bridge.py) pass. Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Non-adjacent refrain diagnostics and controlled T4 ablation contract — 2026-12-17 (0.10.24)

The classical evaluation [diagnostics](scripts/classical_eval/panels.py) add `find_refrain_repeats` (`clause_refrain` and `subject_frame`, excluding `曰`/`云` dialogue attributions and pure function-word strings) as an additive `refrain_repeat` review cue in `diagnose()`; [32 regressions](tests/test_classical_eval_panels.py) pass.

The Colab R4 tooling adds a pure-standard-library [controlled T4 ablation plan and promotion-gate verifier](scripts/colab_r4/ablation_plan.py) (`build_ablation_spec`, `verify_ablation_spec`, `evaluate_ablation_gate`, plus `--build`/`--verify`/`--gate` CLI) enforcing arm/source isolation, shared parent checkpoint and budget invariants, and conservative promotion checks for `han_local` and `epoch_window_shifts`/`allow_extra_window` trials; [52 synthetic regressions](tests/test_colab_ablation_plan.py) pass. Frozen active training source, data and checkpoints remain untouched; offline unit tests do not substitute for live T4 execution or quality acceptance.

## Classical evaluation review cues and retired-checkpoint copy — 2026-12-15 (0.10.23)

The classical evaluation [diagnostics](scripts/classical_eval/panels.py) add offset-preserving periodic repeats (`find_periodic_repeats`), dense book-title repeats (`find_book_title_repeats`), and alternating/slotted clause-template loops (`find_alternating_templates`) to `diagnose()` as additive review cues; flags are review cues, never quality verdicts. [29 regressions](tests/test_classical_eval_panels.py) pass.

The deferred eval [checkpoint copy](scripts/colab_r4/eval_copy.py) is now a generalized pure-standard-library isolated copy of any verified retired cloud checkpoint, with retired-download identity verification, quiet-window/save-window guards, and step-generalized target counting (`compute_target_count`). [72 synthetic regressions](tests/test_colab_eval_copy.py) pass — 154 across the classical eval/colab offline suite on Python 3.12. Frozen training source, data and checkpoints are untouched; offline unit tests do not substitute for live T4 recovery, dual-domain validation, or semantic quality acceptance.

## Local cross-record overlap audit — 2026-12-13 (0.10.22)

A 24-character passage with four evenly spaced edits can share no five-character run with its counterpart. The optional [local matcher](src/corpus/local_matches.py) uses overlapping 192-code-point blocks and counts trigram occurrences. It verifies an exact run of 12 or a bounded local Levenshtein alignment within each record pair. A shared passage can be a quotation or a witness to a different reading. Reviewers need the surrounding text before making a decision.

[Regressions](tests/test_corpus_local_matches.py) cover insertion and deletion in both directions, repeated trigrams, terminal edits, block boundaries, short records and a small exhaustive comparison. The [usage contract](docs/data/classical-corpus.md#记录间局部重出核查01022) specifies the budgets and offsets. This tool does not alter snapshots or grant training approval.

## Extra window within the existing microbatch budget — 2026-12-13 (0.10.21)

The optional [shift plan](docs/data/classical-corpus.md#末批余量内的额外窗口01021) can use a vacant row in the final microbatch. The target count and the number of updates per epoch stay fixed. Row order and the number of valid targets per update may change. The [resume checks](tests/test_classical_continuation_cpu.py) cover a change in row count across epochs and a resumed run across two interruptions. New CPU receipts bind the sampler digest and both window test files. CUDA recovery, throughput and model quality still require separate measurements.

## Read-only section audit for line-initial ◎ — 2026-12-13 (0.10.20)

[The section auditor](src/corpus/sections.py) records exact Unicode offsets and UTF-8 digests for editions that mark titles with line-initial `◎`. A reviewer can inspect a damaged entry separately from its neighbors. The audit preserves source text and grants no training approval. See the [contract and example](docs/data/classical-corpus.md#显式行首分篇核查01020) and [focused regressions](tests/test_corpus_sections.py).

## Local Han repetition candidates — 2026-12-13 (0.10.19)

The opt-in `han_local` policy uses raw-token time bounds and compares Han suffixes across a limited set of separators. The minimum suffix length grows with distance. It excludes non-Han targets, all gold tokens, and duplicate candidate IDs. The historical raw and Han-filtered modes retain their matching rules. Earlier frozen runs still require their exact source revision.

The lightweight tests cover raw window edges, delimiter and EOS handling, distinct alternatives, and a case where a nearer occurrence fails but an earlier one qualifies. Run `python -m pytest -q tests/test_classical_repetition_local.py tests/test_classical_repetition_scope.py` for candidate checks. The CPU integration fixture in `tests/test_classical_repetition.py` compares uninterrupted and split runs with nonzero auxiliary loss and checks that a changed scope invalidates the fingerprint. The policy remains disabled by default. GPU quality, real throughput and full-state cloud recovery require a separate controlled run.

## Page-aware corpus parsing — 2026-12-11 (0.10.7)

Read-only diagnosis covered all 9550 stage1-new TRAIN records and 856 remaining candidate records, verified 477 original/prepared parents and actually read 64 stratified records across 16 works with adjacent context. All 9550 stage1 heads and 9547 tails abut removed `pb` markers; this establishes print-page lineage, not that every boundary is semantically broken. Explicit word/numeral cuts and attribution outside a child slice were observed, alongside valid poetry, formulas, commentary, headings and independent endings. The five fixed same-prompt/seed outputs show a repetition signal, not a causal demonstration that line breaks alone caused model regression.

The explicit `--kanripo-page-aware` path is restricted to Kanripo paragraph ingestion. It removes only standalone page-marker lines and their own terminators, retains ordinary single line breaks and true blank paragraphs, and binds a new page-aware-v2 pipeline/parent policy. Legacy defaults and historical prepared identities remain intact; audit reconstruction accepts only the two complete supported pipeline identities and rejects unknown prefixes, non-string identities or conflicting policies. Derived record identity still requires its parent chain when the metadata pointer is deleted. Offsets must be two non-bool integers satisfying `0 <= start < end <= len(body)`; missing, negative and out-of-range offsets fail closed. See the [corpus guide](docs/data/classical-corpus.md#kanripo-分页感知摄入0107) for exact scope. New parsing does not approve data or train a model. Current source `e29dcd0b` and stage2 frozen inputs/checkpoints remain unchanged. Model-quality effects for this parsing policy: **NOT_RUN**. Focused version-contract check: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_round2_convergence_and_audit.py::test_adversarial_url_angle_brackets_alias_guards_formatters_and_python_optimize` — **1 passed**, exit 0, 1.46 seconds, macOS CPU / corpus-venv. Final whole-repository offline gate (`tests test`): **805 passed, 1 existing CUDA-only skipped**, exit 0, 61.14 seconds, including **72 new page-aware/audit cases**. Main's retained log is the external experiment artifact `work/v3-stage-20261211/page_aware_final_gate.log`; it supersedes the initial 110-test focused receipt. Coverage includes literal page breaks, unchanged legacy identity, raw CRLF/offsets, valid/invalid CLI combinations, retained verse/formula/blank-line structure, full pipeline identity, and rejection of bool/negative/out-of-range offsets or missing parent pointers. These CPU engineering checks do not establish model-quality improvement or new GPU/Drive acceptance.

## Same-document prefix exposure — 2026-12-12 (0.10.13)

The [coverage audit](scripts/audit_classical_windows.py) compares three hypothetical passes over a fixed stream of 75,003,133 tokens in 395,703 documents. A target qualifies for a given history length if that many tokens precede it in the same document. The audit excludes EOS targets. Shuffling alone preserves internal cuts. Moving those cuts by 0, 130 and 260 slots in successive passes redistributes which targets lose context. Each pass still covers 75,003,132 prediction targets in 146,491 windows of width 512, including EOS targets.

| History | Eligible non-EOS targets | Never enough history, fixed | Never enough history, shifted |
|---|---:|---:|---:|
| 64 | 54,878,225 | 6,756,397 | 0 |
| 128 | 49,110,176 | 12,184,466 | 0 |
| 256 | 44,297,362 | 22,058,113 | 0 |
| 320 | 43,179,831 | 26,899,720 | 4,977,829 |
| 512 | 40,701,387 | 40,621,912 | 40,462,931 |

The 256-token shortfall **summed across passes** increased slightly from 66,174,339 to 66,185,595. The change gives more distinct positions at least one adequate view. It does not increase the total context budget. The audit measures opportunities in the data, without estimating semantic coherence or model quality. The live training plan remains unchanged.

## Drive restore identity and loss stability — 2026-12-12 (0.10.12)

The updated controller binds a selected checkpoint to the worker's verified download, first counters and final report. Synthetic tests exercise incomplete listings, conflicting content at the same progress, a changed selection and stale output. A separate loss regression compares the gradient on a wrong, nearly certain token with the old clamped formula. The optional loss remains disabled by default. A skipped optimizer attempt must contribute neither to logged cross-entropy nor to the weighted penalty.

The [0.10.11 Linux run](https://github.com/Luckycat133/train_a_model/actions/runs/48981023041) recorded 898 passes and one skip on the earlier revision. A new stage needs its own resume evidence and a matched quality comparison. The original deployed trainer remains pinned.

## Independent classical evaluation — 2026-12-12 (0.10.11)

The [evaluation tools](scripts/classical_eval/README.md) keep questions, private reference keys and predictions separate. A new process loads the original frozen model on a verified T4 for development inference only. Offline scoring and text checks require no model. The data preparation step groups works by author. The program checks work identifiers for overlap.

1. For character completion, rank a left-context shortlist with the likelihood of the right context. For textual variants, rank two candidate readings against a designated edition. Compare each with a literal concordance baseline and report results by work.
2. For continuation, use fixed prompts and two seeds for up to 256 new characters. Review continuity and repetition independently.

We replayed 11 archived five-prompt panels under the original 120-token policy. The older rule flagged 5 of 55 outputs. The new checks retained those 5 and flagged 15 more. Of all 20, 8 showed strong loop signals and 12 warranted routine review. These counts guide inspection. Semantic quality remains open.

## Classical pilots and delivery scope — 2026-12-12 (0.10.10)

The historical R4d Colab deployment used the training source at `a93c0f9`, based on a prior step-7004 checkpoint. A Tesla T4 ran the shared-context continuation after the pilot comparison. At continuation update 2068 the old and new validation sets had perplexities of 48.78 and 256.38 (727,369 and 60,847 targets). The [parameterized driver](scripts/colab_r4/README.md) has its own source hash and has not been redeployed in this release.

The separate [MLX run](experiments/classical_mlx/README.md) initialized 1,502,019,584 parameters from scratch on an Apple M5 Pro, with seed 20261212 and MLX 0.32.5. It processed 131,072 targets across 128 updates. Reloading update 4 reproduced the update-5 batch, weights, optimizer and loss in the historical implementation. The versioned repository includes an offline verifier for the archived update-128 manifest. This release did not repeat the training run.

| Historical MLX update | Validation NLL | Bigram NLL | Han NLL | Punctuation as top prediction |
|---|---:|---:|---:|---:|
| 64 | 6.8535 | 6.8426 | 7.8686 | 95.82% |
| 128 | 6.7885 | 6.7462 | 7.7312 | 95.25% |

Each MLX score covers 727,370 targets with an initial synthetic EOS and windows of 256. The bigram comparator uses only the same training targets and interpolates toward smoothed unigram frequencies. At update 128 none of 589,014 Han targets were top-1 hits. All four greedy samples collapsed into punctuation. Quality failed. These scores use a different protocol from the Colab validation. Historical checkpoints, corpus and account settings remain outside Git.

## Checkpoint efficiency candidate — 2026-12-11 (0.10.6)

Fresh, complete Drive restoration now carries an explicit downloaded-SHA verification receipt. After matching file size/SHA, fingerprint, path and counters, the stage runner adopts those exact bytes as the canonical local initial checkpoint and writes `latest.json`, without serializing or publishing the same point again. Conflicting destinations fail closed; metadata-only receipts, local resume and warm starts retain the initial save. Initial signal handling retains a valid point and receipt. Subsequent updates still use the synchronous size/MD5/complete barrier at no more than 250 updates or 300 seconds; hard reclamation can still lose the unsaved interval.

Network chunks default to 64 MiB, configurable in aligned 256 KiB..64 MiB bounds (CLI: whole MiB, 1..64); streaming hash reads remain 8 MiB. The 64 MiB cap is a project buffering policy. The official SDK public non-stream upload interface reads a bounded byte chunk for replay, avoiding retries of an exhausted stream after HTTP 503. Local loopback tests exercise actual SDK 308 progress, 503 replay and exact received bytes; they do not contact Google. Three regression tests first failed on the old implementation. The repaired transport/storage/stage suite passed **67 tests in 48.70 seconds**, exit 0, with two additional conflicting-file/symlink checks passing in 0.64 seconds. Tiny-model CPU exact-state restoration and fault-injecting storage doubles are separate from live GPU/Drive evidence. This candidate requires a new stage fingerprint and matching evidence; the deployed source58 stage remains unchanged. Real-cloud numerical validation and transfer timings remain open; no measured speedup is claimed.

Final whole-repository offline gate: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test` — **733 passed, 1 CUDA-only skipped**, exit 0, 80.65 seconds, macOS CPU / Torch 2.15.0. The two pre-existing `prepare_data.py` invalid-escape SyntaxWarnings remain unchanged. No public large-model CPU training or real-cloud benchmark was run.

## Strict continuation runtime policy — 2026-12-11 (0.10.5)

The new continuation path configures `torch.use_deterministic_algorithms(True, warn_only=False)` in `prepare()`, before model execution. CUDA requires canonical `CUBLAS_WORKSPACE_CONFIG=:4096:8` before initialization; conflicting workspace values, late first application, or later deterministic/precision flag drift fail closed. CPU does not require or alter CUDA environment settings. Actual policy/backend settings and the policy module SHA are bound to the stage fingerprint. CPU gate receipts also bind the policy identity and both related test-source hashes; old policy checkpoints are not exact resumes under this new identity. The frozen v2 runner and historical stage artifacts are unchanged.

Focused local verification: `python -m pytest -q tests/test_classical_runtime_policy.py tests/test_classical_continuation_cpu.py tests/test_round2_convergence_and_audit.py` — **40 passed**, exit 0, 22.26 seconds, macOS CPU / Torch 2.15.0. Includes real tiny-model cross-epoch and Drive-transport-double full-state equality. Control-plane CUDA doubles are not GPU numerical evidence. Actual CUDA/Drive all-state `torch.equal` acceptance for the new source remains a separate gate; no operator-level root cause or performance claim is made here.

## Continued-pretraining scope — 2026-12-09 (0.10.4)

The separately authorized next task is v3 corpus admission and continued **base** pretraining from the verified, completed v2 model. The new [stage entry point](scripts/continue_classical.py) makes an explicit weights-only warm start: optimizer, scheduler, scaler, data cursor, counters and RNG reset, with a new run/plan/data/source/parent identity. Exact full-state restoration applies within that new stage, including deterministic epoch transitions; historical v2 source, fingerprint and completed one-pass evidence remain unchanged. Newly collected `review` sources are not automatically admitted. New-stage CUDA, live Drive restoration, held-out quality and resource measurements require separate receipts; no new GPU or language-quality pass is inferred here.

The current **external** authorized schedule is once daily at 15:00 Asia/Shanghai. It follows an already running job rather than dispatching duplicates and, while useful and numerically healthy, continues across diagnosed stage boundaries until Colab usage limits or runtime reclamation. Complete checkpoints synchronously reach verified Drive storage at update boundaries on the earlier of at most 250 updates or 300 seconds; hard reclamation may prevent any final save. Quota ends that day's GPU dispatch, followed by log/code/data review and next-day restoration. Stage completion, quality improvement and quota are not permission to delete or disable the external task; only an explicit user instruction stops it. Historical statements below that the original v2 task was deleted describe that earlier closeout and do not override this current instruction. Training scripts do not own the external schedule. See the [stage guide](docs/data/classical-corpus.md#阶段续训0104) for migration, admission and recovery contracts.

## Current engineering evidence — 2026-11-29

Branch head: `6c24a37` (`fix(audit): harden server, cleanup, config, and training runtime`) on `refactor/audit-20261220` (superseding the earlier `f4d2be9`, `b7bea72`, `85d0dd1`, `0c7e197`, `213b060`, `55da8a6`, `9e8179b`, `d015ecf`, and `74f0c7a` audit notes; `src/training/checkpoint_manager.py` raises on optimizer/scheduler restore failure and ignores transient dotfiles/`*.tmp` during manifest checks, while `compute_resume_fingerprint` uses bounded head/tail/strided `blake2b` sampling). The 2026-11-15 audit preserved below is a historical snapshot. Its statements about missing MLA and unverified CPU training describe that earlier commit, not the current branch. The project remains experimental; bounded engineering tests do not establish production model quality, corpus rights, GPU performance, or archive completion.

### Contract boundaries

- `src/training/sft_trainer.py:175` (`SFTTrainer.__init__`): raises `NotImplementedError("Experimental SFT supports only single-process CPU")` when `accelerator is not None` or `device` is not `None`/CPU; also enforces single-batch accumulation, response-only masking, and eager modern attention without sliding window or checkpointing.
- `src/evaluation/base_evaluator.py:286` (`BaseEvaluator._evaluate`): abstract hook raising `NotImplementedError("Subclasses must implement _evaluate method")`; concrete evaluation flows must subclass and implement `_evaluate`.
- `src/data/base_dataset.py:123` (`BaseDataset._process_single_item`): abstract item-transform hook raising `NotImplementedError("Subclasses must implement _process_single_item")`; concrete dataset subclasses must implement per-item sample construction.

The GitHub Actions run [46243864424](https://github.com/Luckycat133/train_a_model/actions/runs/46243864424) was rechecked against commit `4003de4914eb10178fe057710cabd57991ce828b`: all three jobs succeeded. The [workflow](.github/workflows/ci.yml) and [README](README.md#验证范围与入口) define the scope:

- CLI and JSONL merge contracts, compilation, and offline pipeline checks.
- Tokenizer ID/dataset contracts in [tests/test_tokenizer_id_contract.py](tests/test_tokenizer_id_contract.py).
- Public CPU smoke, exact epoch resume, checkpoint-loaded SFT, MLA numerical/cache tests, and two matching micro-MLA benchmark builds. See [tests/test_cpu_training.py](tests/test_cpu_training.py), [tests/test_sft_cpu_smoke.py](tests/test_sft_cpu_smoke.py), and [tests/test_mla_cpu.py](tests/test_mla_cpu.py).

The benchmark packaging/upload steps were skipped on the refactor branch; this run does not prove a new published artifact. CUDA, MPS, distributed training, model quality, and native compile performance remain outside this CI evidence.

### 0.9.5 local regression closure

The isolated 0.9.5 candidate passed **430 tests, with 1 skipped**, exit 0 (5.97 seconds), using:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests
python -m compileall -q src tests
```

Environment: macOS arm64, Python 3.12.15, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.1, chardet 7.7.0, matplotlib 3.11.2, Accelerate 1.16.0, huggingface-hub 2.5.0, safetensors 0.8.0 and pytest 9.2.0. Extra test dependencies were installed in isolated temporary directories, not the global environment. Compilation exited 0. The single skipped gate is `tests/arch_upgrades.py::TestFlashAttention::test_flash_attention_performance`, guarded by CUDA availability; CUDA was unavailable. Candidate results do not imply a new remote CI run or publication.

The lightweight job was also reproduced in a clean environment containing only `requirements-ci.txt` and NumPy: tokenizer ID plus formatter tests passed **37 tests** without PyTorch. The formatter gate therefore runs with tokenizer-id dependencies, while CPU CI installs full test dependencies and Accelerate and runs both test directories. Returned values from pytest tests are now treated as errors rather than silently accepted as passing assertions.

| Area | Concrete verification |
|---|---|
| Formatters | 30 regressions cover JSON objects/whitespace/JSONL, sentence metadata, public factory/module CLI, and all seven file-writing entry points against same-path/symlink/hardlink aliases. Unrelated output retains its symlink, inode and mode. |
| Attention/cache | 52 regressions cover cached/full-prefix results, unexpanded GQA cache, RoPE offsets, masks/biases, causal and sliding-window paths, and legacy causal forward/gradients. |
| Checkpointing | Real forward/backward checks cover shared switches, valid ratios, dropout RNG, evaluation/no-grad/cache bypass and trainer-applied policy. |
| MoE | 6 CPU regressions compare actual expert routing statistics, normalized auxiliary loss and gradients, including checkpoint recomputation. |
| Compilation | CPU eager-backend tests use the supported `nn.Module.compile`/trainer interfaces, not private wrapper assumptions; no Inductor/CUDA speed claim. |
| Optional trainer | 27 Accelerate/manual CPU regressions use real parameters, optimizer updates and epoch-resume comparisons, not only mocked method calls. |

Formatter alias checks happen before output truncation and preserve ordinary output-open semantics. They do not implement atomic publication or guard against concurrent path replacement; a later conversion error can still leave partial unrelated output.

### Frozen v2 full-pass completion — 2026-12-08

The frozen v2 run downloaded the latest update-8750 checkpoint from Drive, verified SHA-256, and resumed real GPU optimization on a free T4 / `torch 2.14.1+cu130`. It finished at 9120 updates / 9120 attempts / 74707867 next-token targets, remaining windows 0, `state=complete`, `pass_complete=true`, exit 0. Updates 9000 and 9120 automatically saved complete checkpoints through the Drive barrier. Training source `2a5d9b6`, data identity `70da51b…`, fingerprint `d2fe182…`, tokenizer and model remained frozen; no new v3 review corpus was admitted. Completion covers one pass over this frozen snapshot, not all classical Chinese texts.

Full packed held-out evaluation consumed validation 727369 targets (NLL 3.931151767105142, perplexity 50.965644430240324) and test 287398 targets (NLL 4.028126151393549, perplexity 56.155585530033086). The FP16 inference export strictly reloaded and produced finite CUDA logits. Five actual prompt generations retain a surface classical style but repeat and remain semantically/factually unreliable; next-character metrics and completed engineering gates do not establish usable language quality or an instruction model. Sampling, exact artifact digests and full identities are recorded in the [complete-pass results](docs/data/classical-corpus.md#冻结v2完整单遍结果2026-12-08).

This final continuation covered only 370 updates / 3027968 tokens. Its 381.81588247 seconds include checkpoint saves, limited validation and generation, rather than a full epoch from scratch; mean optimizer-attempt time was 0.579094363584 seconds, peak allocated GPU memory 7.449779987 GiB and reserved 7.828125 GiB. Evidence comes from the external `续训20261208` result, full held-out JSON, training log and run record. Weights, evaluation and logs have been saved to Drive with independent connector metadata agreement. Strict inference readback passed. A fresh Store also downloaded the final 1513318411-byte checkpoint in full from Drive inside Colab / Torch 2.14.1+cu130, matched SHA-256, decoded with `weights_only=True` on CPU, confirmed complete state keys and finite model weights, and strictly restored the sampler at cursor 291828 / remaining 0. This readback performed no extra optimizer step; real GPU optimization from 8750 to 9120 is separately demonstrated.

Mac downloading of the final complete checkpoint encountered rclone project rate limits and did not produce an independent local final checkpoint. The verified final 252009872-byte inference export and result/evaluation/log/config/metrics/readback evidence are available locally, with the older complete update-8750 local backup retained. The automatic continuation task met its stop condition and was deleted; the current chat remains. This does not establish repository archive completion.

The 667 passed / 1 CUDA-only skipped suite and prior CI are historical code-gate results, not newly executed tests for this documentation closeout. The full GPU pass, held-out evaluation and inference checks are separately observed evidence. Earlier interruptions and recovery records remain below.

### Drive multichunk transport repair — 2026-12-07 (0.10.3)

A real free T4 session (`torch 2.14.1+cu130`) resumed from update 1000 to 1250, reaching 10240000 tokens at approximately 14.5k tokens/s with 7.45 GiB peak GPU memory. The first automatic upload of the approximately 1.51 GB complete checkpoint failed because bare `httplib2.Http` treated resumable-upload progress HTTP 308 as a redirect and raised `RedirectMissingLocation`. The save barrier stopped the process, preserving the cloud update-1000 checkpoint and the complete update-1250 local temporary file.

After correcting the transport with official `googleapiclient.http.build_http`, the real update-1250 complete checkpoint (1513318411 bytes) was uploaded and independently verified through the Drive connector for server size and MD5. These 250 updates need not be repeated. The permanent `build_drive_service` helper centralizes this transport for the durable entry; only the upload adapter changes, with frozen training source `2a5d9b66def189b17970223ef8ae0517940fb307`, data, model, sampler and checkpoint fingerprint preserved.

The earlier live CPU checkpoint was only 70237 bytes, below a single 8 MiB chunk, and did not exercise intermediate upload-progress 308 responses. All four real loopback multichunk transport tests passed using the actual Google SDK against a local HTTP service, without mocks or skips. The complete local suite passed **667 tests, with 1 CUDA-only skipped**, exit 0, with 2 pre-existing `prepare_data` SyntaxWarnings, using `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test`.

Install `python -m pip install -r requirements-drive.txt` for the adapter and complete suite; it pins the Drive SDK/HTTP transport versions listed in the [Drive guide](docs/data/classical-corpus.md#drive-多分块上传修复0103). CPU CI installs these dependencies; baseline does not. The 0.10.3 repair bundle has been uploaded and MD5-verified.

The real GPU multichunk automatic-save loop subsequently passed: a new process downloaded server update 1250 and verified SHA-256, trained to update 1500, and automatically uploaded the 1513318411-byte complete checkpoint through the save barrier. Training continued only after server size/MD5 verification and `complete=true`, and was observed at update 1625. An independent Drive connector also verified update-1500 size and MD5; checkpoint digests are recorded in the Drive guide. This is evidence separate from the full local suite and the four loopback HTTP tests. The same training pass later disconnected as recorded below; update-1500 NLL 4.782824993 on fixed 65536 validation targets is not the final full held-out evaluation. Prior corpus, CPU and training evidence remains historical below.

#### Historical Colab disconnection and durable point — 2026-12-07

The same GPU process that restored server update 1250 was last observed at update 8850 / 72499099 tokens. At approximately 17:56 Beijing time, Colab displayed `Runtime disconnected`, with the reason text `inactivity or maximum duration`; the evidence does not distinguish those causes. At that time, no reconnection or restart had been performed; the real GPU continuation and completed pass followed on 2026-12-08. The newest confirmed complete cloud checkpoint is update 8750 / 71679899 tokens, 1513318411 bytes. Independent Drive-connector and rclone metadata agree; checkpoint hashes are recorded in the [Drive guide](docs/data/classical-corpus.md#2026-12-07-中断与可继续的云端点). The existing rclone single-stream retry independently downloaded the full checkpoint; size, MD5 and SHA-256 match. CPU `torch.load(weights_only=True)` validated complete state fields and finite floating model weights; strict sampler restoration also succeeded. This was read-only validation using Mac Torch 2.15, without optimizer updates; actual training remains Torch 2.14.1+cu130, and an actual GPU optimizer continuation from update 8750 had not yet been executed at that historical checkpoint. The earlier real GPU restoration from update 1250 remains separately verified.

At the 2026-12-07 interruption, the one-pass target of 74707867 tokens and final full-held-out evaluation were incomplete; both completed on 2026-12-08 as recorded above. At least the last 100 observed updates (8850 minus 8750) are not saved; this does not establish that exactly 100 updates were lost. Repetition can cover the final interval of up to 250 updates plus progress covered by an in-flight save. Resume must select the newest valid checkpoint for the same fingerprint rather than force update 1000. The frozen v2 data, vocabulary, model, training source and fingerprint are unchanged; no new v3 corpus was admitted.

The software evidence remains 667 passed / 1 CUDA-only skipped, exit 0; [CI 47778000628](https://github.com/Luckycat133/train_a_model/actions/runs/47778000628) passed all three jobs for commit `68f53bd`. These engineering results do not establish language quality or completion of the full training pass.

### Research corpus expansion — 2026-12-06 (0.10.2)

The separate research database holds 130 fixed full-text source versions: 25 original `approved` versions and 105 new `review` versions (26 + 79). It contains 377107 complete source records / 194965726 original characters and 403675 derived paragraphs, totaling 780782 rows, including 7583 provenance-only parents. The two additions contribute 6413 complete source files / 63771937 original characters. The 10148-entry catalogue has fixed full text for 128 distinct KR IDs; this is not a complete collection of all classical Chinese texts, and version count is not work count.

The `src.corpus` CLI adds `merge --incoming`, `audit`, `quality`, and `index`. Merge preserves source status and provenance. A separate quality-annotation overlay leaves stored original/clean texts and flags unchanged, conservatively excludes missing-character placeholders such as `ZX` and `⬤` and explicit volume headings/contents/endings, and retains dense ancient commentary for review. Exact fingerprints and candidate views do not approve training admission or prove whole-database near-duplicate removal. When an overlay exists, admission must reject stale/incomplete/hash-mismatched annotations and exclude `candidate_excluded` rows; legacy databases without the overlay retain prior behavior. See [database commands and boundaries](docs/data/classical-corpus.md#研究数据库扩充0102).

Data mutations invalidate derived indexes/annotations within the same transaction. Admission validates the quality overlay and reads admitted rows in the same SQLite read snapshot; missing related tables, stale state, incomplete rows, or text-hash mismatches fail closed when an overlay exists. Legacy databases with no overlay retain the prior admission behavior. Search continues to expose review and quarantined originals independently of training admission.

The final complete software suite, including SQLite read-snapshot protection, passed with **660 passed, 1 CUDA-only skipped**, exit 0, using Python 3.12 / Torch 2.15 and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test`.

The real-database workflow completed with exit 0: all document text hashes, foreign keys, and paragraph parent/offsets passed, and the quality-rule overlay and canonical exact index were built. The exact index contains 671090 unique groups and 13944 duplicate rows; `near_dedup_performed=false`. Exclusion flags overlap with prior quarantine, so neither counts of flags nor old/new exclusion totals should be added as distinct rows. Detailed annotation, incremental-exclusion, candidate and character counts, together with the quality identity, are recorded in the [real-database engineering results](docs/data/classical-corpus.md#实库工程核验结果). These checks do not approve language quality or rights. All 105 new sources, including unique review candidates, remain `review`.

The 79-version batch passed pinned Git tree/file SHA verification, original/clean text hashes, paragraph parent/offset checks, SQLite quick/FK checks, and logically identical re-ingestion into a private backup. Its portable SQLite backup is logically identical, with archive payload readback and split-part concatenation SHA verified. This batch-level evidence does not establish whole-library language quality or rights. Kanripo's organization-level CC-BY-SA statement is not per-book legal clearance.

New sources remain `review` and do not enter the frozen v2 snapshot, vocabulary, training fingerprint, or step-1000 checkpoint continuation. The free GPU still reports usage limits; no new training, paid compute, account switch, or background automation was started. Historical v1/v2 and Drive-adapter evidence remains below.

### Drive checkpoint adapter — 2026-12-06 (0.10.1)

The separate [durable resume entry](scripts/pretrain_classical_durable.py) synchronously publishes a complete checkpoint every 250 updates through the Drive API. A checkpoint becomes discoverable as complete only after the server size and MD5 match the local file. Save failure raises before further training; older checkpoints are retained. Recovery selects the newest complete record for the same run and fingerprint, checks downloaded SHA-256, and records rejection and fallback when a newer object is corrupt.

The adapter wraps `torch.save` only inside one training process. It does not change the frozen training source `2a5d9b66def189b17970223ef8ae0517940fb307`, model, sampler, or checkpoint fingerprint; software version 0.10.1 is separate from the training identity. Abrupt termination can still require repeating the last interval of up to 250 updates and progress covered by an in-flight save. This is not a zero-loss guarantee.

Validation: 16 new protocol and frozen-runner integration regressions cover upload-failure stop, argument-alias bypass refusal, cached-source mixing refusal, and preservation of the training random stream across HTTP retry jitter. The complete local suite passed 593 tests, with 1 CUDA-only test skipped and 2 pre-existing SyntaxWarnings (exit 0).

After explicit user authorization, a real Colab `torch 2.14.1+cpu` session uploaded a 70237-byte complete tiny Transformer checkpoint, matched Drive server size/MD5, deleted the local test file, and restored through a new Store with downloaded SHA-256 verification. Split 2+2 updates exactly matched continuous 4-update model, optimizer, scheduler, scaler, sampler, Python/NumPy/CPU RNG and counters. This used the real Drive API, not the fake protocol transport. The original 19 parts were also restored and SHA-256 checked, then the real step-1000 checkpoint was published as a 1513318411-byte single file through the new Store; an independent Drive connector confirmed size and MD5. Its SHA-256 is `80cfd93cd4ade3bb91e1c630b6d2f1e2794a52196a9ec465ac50162312207a23`; MD5 is `49b72bb94868342e1a84257d0176f62b`.

A GPU reconnect still reports usage limits; full training has not resumed. CPU cloud validation does not establish the GPU end-to-end path. No background automation, paid compute, or account switch was added. The 4225-step observation and durable step-1000 recovery point below remain unchanged.

### Current engineering evidence — 2026-12-06 (0.10.0)

The bounded classical-Chinese corpus research pipeline at 0.10.0 is not a replacement of the main training CLI: it does not start `src.run` training, commits no weights or data, and does not equate loss decrease with usable language ability. The v1 snapshot is retained as historical evidence.

- v2 corpus: 25 fixed source versions; 370694 complete source-text records / 131033789 original characters, 84757 derived paragraphs; database totals 455451 rows including 1170 `provenance_only` parent rows; 410403 rows admitted; quarantine holds 45048 rows including 1170 parent rows and does not equal all-dirty data; catalogue candidates 10148 are not all fully fetched. v2 snapshot: 400465 records / 75322172 characters (train 392950 / 74314918 chars, validation 4106 / 723264, test 3409 / 283990); character vocabulary 16539; train 74707868 tokens. v2 provides original text plus parent-child paragraph position provenance; Kanripo `--paragraphs` isolates bad segments only and preserves book `work_id`; one cleaning family is required, with one segmentation strategy per source.
- v1 corpus (historical, retained): 8 fixed source versions, 369917 original records / 117513562 characters; 8131 records isolated, 361786 admitted; after exact + MinHash dedup, 356869 records / 70949151 characters retained; character vocabulary 15914; training 69294909 tokens.
- Commands: `src/corpus/__main__.py` (`ingest/catalogue/search/snapshot/stats`, required `--db`) never starts training and `--out` is a directory, not `snapshot.json`; `scripts/pretrain_classical.py pack` requires a sealed `classical-training-snapshot-v1` snapshot with split SHA-256 matching the manifest; `train` supports exactly one epoch, CPU examples use `--tiny`, `--checkpoint-ratio` defaults to 1 (allowed 0..1, bound to config and resume fingerprint), `--resume` restores source/config/data/runtime checkpoints.
- Gates/evidence: source fixed at `2a5d9b66def189b17970223ef8ae0517940fb307`; GitHub Actions 47614296120 — three jobs succeeded; ingestion-guard revision `ef46597`: 577 local tests passed, 1 CUDA-only skipped; Actions 47619192860 passed all three jobs. This software-side regression is separate from the frozen training source (historical: GitHub Actions 47613008419 for `6eebec4` — three jobs succeeded). Whole-library snapshot verification passed; four gates corpus_audit / cpu_resume / gpu_resume / gpu_pilot passed per data identity `70da51b10bfd8e69f5dce3a1c6f9af325fe87b1c074f1cd0b411ff9f9bfcbbf4` and final receipts. GPU same-source tiny no-recompute FP16, 2+2 vs 4 precise resume — all states consistent. v2 model 125983899 parameters; context 256, batch 32, accum 1, explicit `--checkpoint-ratio 0` (code default remains 1); baseline compute 14752 tokens/s, GPU peak 7.472 GiB; v2 ratio 0.5 compute 12629 tokens/s — cross-data baseline does not justify a strict speedup claim.
- Pilot: 300 updates / 2457600 tokens in 226.36 s (including final save/eval/generation); validation 65536 targets NLL 9.839299 → 5.810269; generation remains repetitive and semantically incoherent — engineering gate pass does not equal language quality pass.
- Full-pass: interrupted by the free Colab GPU quota at the last observed 4225/9120 updates and 34611099/74707867 tokens. The pass and final full-held-out evaluation are incomplete. Fixed 65536-target validation at step 4000 had NLL 4.253155; that checkpoint download failed, so the verified durable recovery point is step 1000 (8192000 tokens), with a full checkpoint and exported inference weights saved separately.

Existing archive-history positioning is preserved; archive exit criteria are unchanged.

### Trainer accumulation and resume boundaries

The optional trainer's Accelerate path now uses real `prepare`/`accumulate`, optimizer `step`/`zero_grad` and synchronized scheduler updates. Default accumulation weights each microbatch equally. Callers can supply a positive finite `loss_weight`; the existing SFT `num_tokens` metric is also honored as an explicit denominator. The trainer does not infer arbitrary RL/sample weighting. `current_step` remains a microbatch counter; `optimizer_updates` records parameter-update count separately.

For **single-process CPU Accelerate**, explicit and automatic completed-epoch resume compare continuous three-epoch training with one epoch plus restoration through epoch three. Model parameters, SGD momentum, scheduler and Python/NumPy/Torch RNG match, including shuffled loading. Checkpoint ownership/format, configuration, model shape, loader shape and saved-file SHA-256 manifests are checked before loading. Old Accelerate directories without manifests are rejected; automatic discovery only considers owned valid epoch directories. Interrupted mid-epoch work does not masquerade as a resumable completed epoch.

**Callers must preserve dataset identity.** Loader shape and saved-file checksums do not detect changed corpus content with the same shape. The public CLI's separately tested completed-epoch resume remains distinct. Manual trainer accumulation is tested, but exact manual-trainer resume is not claimed. GPU/MPS, distributed Accelerate, Inductor acceleration and model quality remain unverified by this CPU suite; the scaler-construction spy is not a CUDA runtime test.

### Initial failures and why they were fixed

The unchanged `4003de49` snapshot, with broad legacy-test dependencies supplied, initially reported 57 failed, 242 passed and 16 skipped. A formatter-only candidate added 30 passing regressions but retained the same 57 failed IDs. These results were diagnostic baselines, not accepted delivery:

| Initial group | Failed | Resolution |
|---|---:|---|
| `tests/training.py` | 31 | Resolve actual source paths from the test file; isolate working directories instead of requiring `/workspace`. |
| `tests/gradient_checkpointing.py` | 16 | Implement the shared real model policy and test actual outputs/gradients and layer ratios. |
| `tests/compile.py` | 9 | Replace unsupported private-wrapper assumptions with PyTorch's supported compile and trainer contracts. |
| `tests/accelerate.py` | 1 | Replace misleading mocked division with real gradients; then exercise the optional Accelerate implementation and its genuine update/resume defects. |

Ten legacy pytest wrappers also returned booleans/tuples that pytest ignored, and a second `test_edge_cases` definition shadowed ten parameterized cases. The wrappers now assert helper outcomes while script helpers retain their return values; the shadowed cases were restored. Failure injection verifies that false helper results and failing script checks yield failures/nonzero exits. This closes a test-result reliability issue rather than hiding failures with skips.

## Historical audit — 2026-11-15

The remainder is preserved as the original audit record, including its then-current blockers and proposed next steps. Use the current evidence section above for the branch's verified engineering status.

Source audit: **2026-11-15**, commit `01a5b3b9faf04ff0a70bfdbbd2ee97f76c5a2c4f`  
This date records a source/evidence review, not successful full training verification. The previous report was dated 2026-07-18.

## What this repository contains

A classical-Chinese-oriented Transformer training experiment with data/tokenizer prototypes, a public CLI training path, and a separate experimental trainer family. Modern model components and pretrain/SFT code exist, but interface and numerical blockers prevent acceptance as a complete platform. The audited model file does not define the MLA class referenced by debug/tests.

See the [audit](docs/archive/audits/AUDIT_2026-11-15.md), [roadmap](ROADMAP.md), and [gates](docs/development/VALIDATION.md). This documentation change fixes no training code and adds no CI jobs.

## Smoke experiment: acceptance target, not a passing result

```bash
python -m pip install -r requirements.txt
python -m src.run --quick --no_cuda
```

The preset selects the public fixture, one epoch, a 32-dimensional one-layer model and ignored `quick_runs/` output. Current source has tokenizer/AMP/scaler/checkpoint blockers. The complete command was **not executed in a dependency-compliant environment in this audit**. Do not describe it as a demonstrated working pipeline until G1–G3 pass.

## Current evidence

| Item | Evidence and status |
|---|---|
| Lightweight CI | Historical CI run 32663275544 succeeded on the audited commit; compilation and two CLI tests only |
| Local audit probes | Standalone API/tensor reproductions on Python 3.13.5 / PyTorch 2.10.0+cpu; below repository's torch>=2.13 requirement; not repository tests |
| Fixed seed and full reproducibility | Not established across the public trainer and data state |
| Dataset version / licensing | Public smoke fixture tracked; production corpus manifest, rights and split isolation not independently accepted |
| Tokenizer | Prototype and builder exist; ID/string and vocabulary/segmentation contracts are blocked |
| Attention / MLA | Numerical/cache blockers; MLA definition absent from the audited model file |
| True pretrain / SFT / resume | Not accepted; concrete source blockers recorded |
| Loss curves / held-out metrics | No independently verified quality evidence |
| Generation quality | Not independently verified |
| CUDA / MPS / distributed / compile | Not executed in this audit; no performance claim |
| Public weight URL / checksum | No independently verified public release |

Historical source evidence: [CI run](https://github.com/Luckycat133/train_a_model/actions/runs/32663275544). Dependency bot successes are not training evidence. A minimal reproduction of a bad operation is not a full-suite result.

## Weight inventory and data responsibility

Historical weights may exist in earlier Git commits. New `.pt`, `.pth`, and `.ckpt` files remain excluded. External release requires the documentation in `model_weights/README.md`, data rights/version, resolved model/tokenizer configuration, evaluation limits and SHA-256.

History cleanup remains separate: complete backup, reviewed object inventory, collaborator/device coordination and explicit approval before a force-push window. This audit neither rewrites history nor changes repository archival settings.

## Conclusions and next decision

First restore a numerically correct, saveable, reproducible CPU baseline (ROADMAP R1). Existing smoke claims, performance figures and test names are not substitutes for evidence. Without a licensed corpus, compute/token budget and fixed evaluation, another unbounded from-scratch run is not justified by current results.

If development continues, the proposed next experiment is a bounded SFT baseline after the common runtime passes its gates. MLA and other architecture research remain conditional projects, not delivered capabilities.

## Archive exit criteria

- Weights explicitly declared unavailable, or a reviewed external URL and SHA-256 documented.
- R1 engineering smoke verified with exact command, environment, commit and artifacts. Until then this exit criterion remains blocked; recording a failure is not a passing result.
- Final limitations, dataset responsibility and available metrics recorded without overclaiming; no quality claim from smoke alone.
- Required historical weight cleanup completed under its separately approved plan. Until then record the remaining objects and leave this exit criterion open; documentation is not cleanup.

No automatic archive or history rewrite is authorized by this roadmap.
