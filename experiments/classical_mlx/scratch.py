import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Explicit, bounded R4 MLX training. No automatic local jobs."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        required=True,
        help="explicit opt-in to full-parameter training",
    )
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument(
        "--until", type=int, required=True, help="absolute final update, not a duration"
    )
    args = parser.parse_args()
    if not __debug__ or not 0 <= args.resume < args.until:
        parser.error("Require assertions enabled and 0 <= resume < until")
    return args


if __name__ == "__main__":
    args = parse_args()
    from model import main

    main(args)
