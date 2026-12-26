"""CLI entry point for the Lingmao Moyun training system.

Invoke via ``python -m src.run`` or ``python train_model.py``.
"""

import argparse
import shutil
from pathlib import Path

import yaml

from src.config import (
    DEFAULT_ACCUMULATION_STEPS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_D_MODEL,
    DEFAULT_DIM_FEEDFORWARD,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_WEIGHT_DECAY,
    MLA_LATENT_DIM,
    MLA_NUM_LATENT_HEADS,
    MODEL_SAVE_DIR,
    QUICK_SMOKE_PRESET,
    SWA_WINDOW_SIZE,
    USE_CHECKPOINT,
    USE_COMPILE,
    USE_SLIDING_WINDOW,
    USE_WEIGHT_TYING,
)
from src.logger import get_logger

logger = get_logger("LingmaoMoyun")


def _clean_before_run(model_save_dir: str, clean_plots: bool = True) -> None:
    """Delete run-scoped stale logs and optionally plot files before training."""
    repo_root = Path(__file__).resolve().parent.parent
    save_path = Path(model_save_dir)
    resolved_save = save_path.resolve()
    log_dir = repo_root / "logs" / "train_model"
    resolved_log_dir = log_dir.resolve()

    # Only clean shared logs/train_model when targeting the default repo-local save directory
    # and when no other run/checkpoint artifacts exist outside that run scope.
    default_save_dir = (repo_root / MODEL_SAVE_DIR).resolve()
    run_scoped_log_dir = resolved_save / "logs"
    if resolved_save != default_save_dir and run_scoped_log_dir.exists() and run_scoped_log_dir.is_dir():
        if resolved_save == repo_root or repo_root not in resolved_save.parents:
            logger.warning(f"Refusing to clean unsafe run-scoped log directory: {run_scoped_log_dir}")
        else:
            shutil.rmtree(run_scoped_log_dir)
            run_scoped_log_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cleaned run-scoped log directory: {run_scoped_log_dir}")
    elif resolved_save == default_save_dir and resolved_log_dir.exists():
        if resolved_log_dir == repo_root or repo_root not in resolved_log_dir.parents:
            logger.warning(f"Refusing to clean unsafe log directory: {resolved_log_dir}")
        else:
            shutil.rmtree(resolved_log_dir)
            resolved_log_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cleaned log directory: {resolved_log_dir}")

    if clean_plots:
        plot_dir = resolved_save
        if plot_dir.exists() and plot_dir.is_dir():
            removed = 0
            for pf in plot_dir.glob("training_stats_*.png"):
                try:
                    pf.unlink()
                    removed += 1
                except OSError:
                    pass
            if removed:
                logger.info(f"Removed {removed} old plot file(s)")


def _apply_quick_preset(args: argparse.Namespace) -> None:
    """Apply the deterministic CPU-friendly smoke preset when ``--quick`` is set."""
    if not args.quick:
        return
    QUICK_SMOKE_PRESET.apply_to_namespace(args, default_save_dir=MODEL_SAVE_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lingmao Moyun Language Model Training")

    # Data
    parser.add_argument("--train_file", type=str, default="dataset/train_data_train.jsonl")
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--tokenizer_path", type=str, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--context_length", type=int, default=DEFAULT_CONTEXT_LENGTH)

    # Model
    parser.add_argument("--d_model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--nhead", type=int, default=DEFAULT_NHEAD)
    parser.add_argument("--num_layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dim_feedforward", type=int, default=DEFAULT_DIM_FEEDFORWARD)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--use_mla", action="store_true", help="Use experimental modern latent KV attention")
    parser.add_argument("--mla_latent_dim", type=int, default=MLA_LATENT_DIM)
    parser.add_argument("--mla_num_latent_heads", type=int, default=MLA_NUM_LATENT_HEADS)

    # Training
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=None, help="Set the PyTorch training seed")
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--checkpoint_every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--model_save_dir", type=str, default=MODEL_SAVE_DIR)
    parser.add_argument("--accumulation_steps", type=int, default=DEFAULT_ACCUMULATION_STEPS)
    parser.add_argument("--max_grad_norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--use_checkpoint", dest="use_checkpoint", action="store_true", default=USE_CHECKPOINT)
    parser.add_argument("--no_use_checkpoint", dest="use_checkpoint", action="store_false")
    parser.add_argument("--use_compile", dest="use_compile", action="store_true", default=USE_COMPILE)
    parser.add_argument("--no_use_compile", dest="use_compile", action="store_false")
    parser.add_argument("--use_weight_tying", dest="use_weight_tying", action="store_true", default=USE_WEIGHT_TYING)
    parser.add_argument("--no_use_weight_tying", dest="use_weight_tying", action="store_false")
    parser.add_argument("--use_sliding_window", dest="use_sliding_window", action="store_true", default=USE_SLIDING_WINDOW)
    parser.add_argument("--no_use_sliding_window", dest="use_sliding_window", action="store_false")
    parser.add_argument("--window_size", type=int, default=SWA_WINDOW_SIZE)

    # Mixed precision / device
    parser.add_argument("--use_amp", dest="use_amp", action="store_true", default=True)
    parser.add_argument("--no_use_amp", dest="use_amp", action="store_false")
    parser.add_argument("--no_cuda", action="store_true")

    # Resume
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument("--no_auto_resume", dest="auto_resume", action="store_false")

    # Stable convenience aliases documented in README
    parser.add_argument("--quick", action="store_true",
                        help="Run a one-epoch CPU-friendly smoke experiment")
    parser.add_argument("--train", dest="train_file", help="Alias for --train_file")
    parser.add_argument("--save_dir", dest="model_save_dir", help="Alias for --model_save_dir")
    parser.add_argument("--resume", action="store_true",
                        help="Resume automatically from the newest checkpoint")

    # Behaviour
    parser.add_argument("--night_mode", dest="night_mode", action="store_true", default=True)
    parser.add_argument("--no_night_mode", dest="night_mode", action="store_false")
    parser.add_argument("--clean_before_run", action="store_true", default=False,
                        help="Delete old logs/plots before starting")

    # Config file - parse first to get config path
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")

    config_probe, _ = parser.parse_known_args()
    if config_probe.config:
        config_path = Path(config_probe.config)
        if not config_path.is_file():
            parser.error(f"Config file not found: {config_path}")
        with open(config_path, encoding="utf-8") as f:
            config_overrides = yaml.safe_load(f)
        if config_overrides is None:
            config_overrides = {}
        if not isinstance(config_overrides, dict):
            parser.error("Config file must contain a YAML mapping")
        valid_destinations = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(config_overrides) - valid_destinations)
        if unknown_keys:
            parser.error("Unknown config keys: " + ", ".join(unknown_keys))
        type_map = {action.dest: action.type for action in parser._actions if action.type is not None}
        for key, value in config_overrides.items():
            expected_type = type_map.get(key)
            if expected_type is int and (isinstance(value, bool) or not isinstance(value, int)):
                parser.error(f"Config key '{key}' expects an integer")
            if expected_type is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
                parser.error(f"Config key '{key}' expects a number")
        parser.set_defaults(**config_overrides)
        args = parser.parse_args()
    else:
        args = parser.parse_args()
    _apply_quick_preset(args)
    if args.resume:
        args.auto_resume = True

    from src.trainer import train_model
    from src.training.runtime import resolve_device

    device = resolve_device(no_cuda=args.no_cuda)
    if args.clean_before_run:
        _clean_before_run(args.model_save_dir)

    train_model(
        train_file=args.train_file,
        test_file=args.test_file,
        model_save_dir=args.model_save_dir,
        tokenizer_path=args.tokenizer_path,
        context_length=args.context_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        use_amp=args.use_amp,
        checkpoint_every=args.checkpoint_every,
        accumulation_steps=args.accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        device=device,
        resume_from=args.resume_from,
        auto_resume=args.auto_resume,
        night_mode=args.night_mode,
        use_checkpoint=args.use_checkpoint,
        use_compile=args.use_compile,
        use_weight_tying=args.use_weight_tying,
        use_sliding_window=args.use_sliding_window,
        window_size=args.window_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_mla=args.use_mla,
        mla_latent_dim=args.mla_latent_dim,
        mla_num_latent_heads=args.mla_num_latent_heads,
    )


if __name__ == "__main__":
    main()
