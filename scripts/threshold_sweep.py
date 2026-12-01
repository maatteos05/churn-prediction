"""Write submissions that flag fixed shares of real test users, from a recorded experiment's final refit.

    python scripts/threshold_sweep.py --tag s3_e5_bag5 --shares 35 40 45 50 55 60

Files go to submissions/sweep/<date>_<tag>_top<share>.csv, and each gets a row in submissions/log.csv.
latest.csv and submission.csv are never touched. forward_balacc stays empty, because the recorded one
is for the training-churn-rate threshold, not for these. Nothing is sent to Kaggle.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.data import is_real_user
from src.submission import build_submission, quantile_flags, write_submission

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shares", required=True, nargs="+", type=int, help="percent of real test users to flag")
    args = ap.parse_args()
    forward = json.loads((C.EXPERIMENTS / args.tag / "metrics.json").read_text())["forward"]
    final = pd.read_parquet(C.EXPERIMENTS / args.tag / "test_final.parquet")
    folder, log = C.SUBMISSIONS / "sweep", C.SUBMISSIONS / "log.csv"
    folder.mkdir(exist_ok=True)

    paths = {s: folder / f"{date.today().isoformat()}_{args.tag}_top{s}.csv" for s in args.shares}
    if any(p.exists() for p in paths.values()):
        sys.exit("Some of these files already exist")
    rows = []
    for share, path in paths.items():
        flags = quantile_flags(final["userId"], final["pred"], share / 100)
        sub = build_submission(final["userId"], flags)
        write_submission(sub, path)
        real = is_real_user(sub["id"])
        rows.append({
            "filename": f"sweep/{path.name}", "exp_tag": args.tag,
            "forward_auc": f"{forward['auc_mean']:.4f} ± {forward['auc_std']:.4f}", "forward_balacc": "",
            "test_flagged_share": f"{sub.loc[real, 'target'].mean():.4f}", "public_lb": "",
        })
        print(f"{path.name}: {sub['target'].sum()} flagged, lowest flagged score {final['pred'][flags == 1].min():.5f}")
    old = pd.read_csv(log, dtype=str, keep_default_na=False)
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(log, index=False)
