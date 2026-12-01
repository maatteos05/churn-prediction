"""Apply decision 8 to two recorded experiments and save the verdict with the new one.

    python scripts/compare_experiments.py --new s3_e1_exposure --base s3_ref_lgbm --rule promote

Reads both experiments' per-fold scores at Nov 10 and Oct 31. Writes
experiments/<new>/verdict_vs_<base>.json and refuses to overwrite it.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.compare import two_date_check

FILES = {"nov10": "folds_forward.csv", "oct31": "folds_forward_oct31.csv"}


def load(tag):
    return {date: pd.read_csv(C.EXPERIMENTS / tag / name) for date, name in FILES.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--rule", required=True, choices=["promote", "safety"])
    args = ap.parse_args()
    new, base = load(args.new), load(args.base)
    res = two_date_check(new, base, args.rule)
    with (C.EXPERIMENTS / args.new / f"verdict_vs_{args.base}.json").open("x") as f:
        json.dump({"new": args.new, "base": args.base, **res}, f, indent=2)

    print(f"{args.new} vs {args.base} ({args.rule} rule)")
    for date in FILES:
        for metric, col in (("auc", "auc"), ("balacc", "balacc_prior")):
            d, a, b = res["differences"][date][metric], new[date][col], base[date][col]
            print(f"  {date} {metric:6s}: {b.mean():.4f} ± {b.std():.4f} -> {a.mean():.4f} ± {a.std():.4f} | "
                  f"difference {d['mean_diff']:+.4f} ± {d['std_diff']:.4f}, better in {d['folds_better']}/{d['n_folds']}")
        print(f"  {date} flagged: {base[date]['flagged_prior'].mean():.3f} -> {new[date]['flagged_prior'].mean():.3f}")
    print("  checks:", res["checks"])
    print("  ==>", "PASSED" if res["passed"] else "FAILED")
