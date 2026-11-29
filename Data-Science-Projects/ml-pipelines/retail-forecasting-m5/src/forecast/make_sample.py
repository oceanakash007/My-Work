"""CLI: write synthetic M5-schema files for smoke-testing the pipeline."""
import argparse
from pathlib import Path

from .data import make_synthetic_m5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/m5_sample")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wide, calendar, prices = make_synthetic_m5(args.items, args.days, seed=args.seed)
    wide.to_csv(out / "sales_train_evaluation.csv", index=False)
    calendar.to_csv(out / "calendar.csv", index=False)
    prices.to_csv(out / "sell_prices.csv", index=False)
    print(f"Wrote {len(wide):,} synthetic series x {args.days} days "
          f"({len(wide) * args.days:,} observations) to {out}/")


if __name__ == "__main__":
    main()
