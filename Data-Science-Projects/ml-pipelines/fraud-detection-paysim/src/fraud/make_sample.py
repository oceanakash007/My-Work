"""CLI: write a synthetic PaySim-schema sample for smoke-testing the pipeline."""
import argparse
from pathlib import Path

from .data import make_synthetic_paysim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/paysim_sample.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_paysim(args.rows, args.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic rows ({df['isFraud'].mean():.3%} fraud) to {out}")


if __name__ == "__main__":
    main()
