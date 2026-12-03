"""Write a raw-threshold submission from a recorded experiment, and log it in submissions/log.csv.

    python scripts/make_submission.py --tag s2_v3_lgbm

Uses the final refit's test scores, thresholded at that model's own training churn rate.
This only writes local files. Nothing is sent to Kaggle.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.submission import build_submission, raw_threshold_flags, record_submission

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--version-only", action="store_true",
                    help="write submissions/versions/<tag>_raw.csv; leave latest.csv and submission.csv alone")
    args = ap.parse_args()
    tag = args.tag
    metrics = json.loads((C.EXPERIMENTS / tag / "metrics.json").read_text())
    final = pd.read_parquet(C.EXPERIMENTS / tag / "test_final.parquet")
    sub = build_submission(final["userId"], raw_threshold_flags(final["pred"], metrics["final"]["train_rate"]))
    print(record_submission(sub, tag, "raw", metrics["forward"], version_only=args.version_only))
