"""Write submissions/versions/<tag>_raw.csv for every finished experiment that doesn't have one yet.

    python scripts/export_submissions.py

Same rule as make_submission.py (final refit, raw threshold = its training churn rate), and each file
is added to submissions/log.csv. latest.csv and submission.csv are never touched. Safe to run repeatedly.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.submission import build_submission, raw_threshold_flags, record_submission


def export_all() -> list:
    done = []
    for exp in sorted(p for p in C.EXPERIMENTS.iterdir() if p.is_dir()):
        target = C.SUBMISSIONS / "versions" / f"{exp.name}_raw.csv"
        metrics, preds = exp / "metrics.json", exp / "test_final.parquet"
        if target.exists() or not metrics.exists() or not preds.exists():
            continue
        m = json.loads(metrics.read_text())
        final = pd.read_parquet(preds)
        sub = build_submission(final["userId"], raw_threshold_flags(final["pred"], m["final"]["train_rate"]))
        done.append(record_submission(sub, exp.name, "raw", m["forward"], version_only=True))
    return done


if __name__ == "__main__":
    for path in export_all():
        print(path)
