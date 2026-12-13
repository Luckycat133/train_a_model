# Lingmao Moyun · Experimental — Preparing for Archive
Start with README.md, EXPERIMENT_REPORT.md and [.agents/SKILLS.md](.agents/SKILLS.md). Prioritize reproducibility and safe closeout. No unbounded pretraining.

- `python -m src.run --help` exposes src/run.py. CPU smoke `--quick --no_cuda` reads examples/quick_train.jsonl and writes quick_runs/. Prefer --resume_from for explicit checkpoints.
- Check defaults in src/config/_defaults.py via src/config/__init__.py and the separate legacy src/config.py (gradient checkpointing and compile settings differ).
- CI runs `python -m compileall -q src` and `pytest -q tests/test_cli_contract.py`. Legacy tests live under test/. Compilation and smoke runs cannot establish quality.
- Never commit new .pt/.pth/.ckpt weights. Do not rewrite history or force-push without explicit approval. See model_weights/README.md and CHANGELOG.md.
- Use train-a-model-development for engineering and lingmao-experiment-closeout for experiment provenance and archive evidence.
