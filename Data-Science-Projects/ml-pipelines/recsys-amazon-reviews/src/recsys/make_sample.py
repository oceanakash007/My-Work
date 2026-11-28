"""CLI: write a synthetic "rating_only" file for smoke-testing the pipeline."""
import argparse
from pathlib import Path

from .data import make_synthetic_reviews


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--users", type=int, default=20_000)
    ap.add_argument("--items", type=int, default=3_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/reviews_sample.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_reviews(args.users, args.items, args.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic interactions ({df['user_id'].nunique():,} users, "
          f"{df['parent_asin'].nunique():,} items) to {out}")


if __name__ == "__main__":
    main()
