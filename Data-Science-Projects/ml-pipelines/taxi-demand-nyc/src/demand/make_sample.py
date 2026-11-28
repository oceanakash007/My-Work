"""CLI: write synthetic TLC-schema trip files for smoke-testing the pipeline."""
import argparse

from .data import make_synthetic_trips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--zones", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/tlc_sample")
    args = ap.parse_args()
    n = make_synthetic_trips(args.out, args.months, args.zones, args.seed)
    print(f"Wrote {n:,} synthetic trips ({args.zones} zones, {args.months} monthly files) to {args.out}/")


if __name__ == "__main__":
    main()
