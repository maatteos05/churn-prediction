"""Apply decision 8 to two recorded experiments and save the verdict with the new one.

    python scripts/compare_experiments.py --new s3_e1_exposure --base s3_ref_lgbm --rule promote

Reads both experiments' per-fold scores at Nov 10 and Oct 31. Writes
experiments/<new>/verdict_vs_<base>_<rule>.json and refuses to overwrite it (older files have no rule suffix).

Several tags can be given when the same setup was run on different split seeds. Their folds are pooled,
and the verdict (named after all the base tags) is saved with the last --new tag.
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
ACTIVE = {"nov10": "folds_forward_active.csv", "oct31": "folds_forward_oct31_active.csv"}  # scripts/rescore_active.py


def load(tags, files=FILES):
    return {date: pd.concat([pd.read_csv(C.EXPERIMENTS / t / name) for t in tags], ignore_index=True)
            for date, name in files.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True, nargs="+")
    ap.add_argument("--base", required=True, nargs="+")
    ap.add_argument("--rule", required=True, choices=["promote", "safety", "robust"])
    ap.add_argument("--eval", default="all", choices=["all", "active"],
                    help="active: churners + stayers with an event in their label window")
    args = ap.parse_args()
    files = ACTIVE if args.eval == "active" else FILES
    new, base = load(args.new, files), load(args.base, files)
    new_name, base_name = "+".join(args.new), "+".join(args.base)
    res = two_date_check(new, base, args.rule)
    with (C.EXPERIMENTS / args.new[-1] / (f"verdict_vs_{base_name}_{args.rule}" + ("_active" if args.eval == "active" else "") + ".json")).open("x") as f:
        json.dump({"new": new_name, "base": base_name, "eval": args.eval, **res}, f, indent=2)

    print(f"{new_name} vs {base_name} ({args.rule} rule, evaluated on {args.eval})")
    for date in FILES:
        for metric, col in (("auc", "auc"), ("balacc", "balacc_prior")):
            d, a, b = res["differences"][date][metric], new[date][col], base[date][col]
            print(f"  {date} {metric:6s}: {b.mean():.4f} ± {b.std():.4f} -> {a.mean():.4f} ± {a.std():.4f} | "
                  f"difference {d['mean_diff']:+.4f} ± {d['std_diff']:.4f}, better in {d['folds_better']}/{d['n_folds']}")
        print(f"  {date} flagged: {base[date]['flagged_prior'].mean():.3f} -> {new[date]['flagged_prior'].mean():.3f}")
    print("  checks:", res["checks"])
    print("  ==>", "PASSED" if res["passed"] else "FAILED")
