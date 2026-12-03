"""Run one experiment and record it in experiments/<tag>/ and results/scoreboard.csv."""
import json
import subprocess
import time
from datetime import datetime

import pandas as pd
import yaml

from src import config as C
from src.matrix import check_matrix, feature_columns, load_dataset, load_train_at_test_cutoff
from src.validation import fit_final, repeated_forward_cv, stacked_cv


def git_state() -> str:
    run = lambda *a: subprocess.run(["git", *a], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    # experiments/ and results/ are outputs of the runs themselves, so they don't count as code changes
    dirty = run("status", "--porcelain", "--", "src", "configs", "run.py")
    return run("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def run_experiment(cfg: dict, tag: str = None) -> str:
    tag = tag or f"{cfg['name']}_{datetime.now():%Y%m%d-%H%M%S}"
    out = C.EXPERIMENTS / tag
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a past result
    start, commit = time.time(), git_state()
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "git_commit": commit}, sort_keys=False))

    train, test = load_dataset(cfg)
    check_matrix(train)
    check_matrix(test)
    nov20 = load_train_at_test_cutoff(cfg, like=train)
    schemes = {
        "forward": repeated_forward_cv(train, test, cfg, nov20),
        "forward_oct31": repeated_forward_cv(train, test, cfg, valid_cutoff=C.SECOND_CUTOFF),
        "stacked": stacked_cv(train, test, cfg),
        "final": fit_final(train, test, cfg),
    }

    metrics = {name: r["metrics"] for name, r in schemes.items()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    for name, r in schemes.items():
        if "oof" in r:
            r["oof"].to_parquet(out / f"oof_{name}.parquet")
        if "folds" in r:
            r["folds"].to_csv(out / f"folds_{name}.csv", index=False)
        r["test"].to_parquet(out / f"test_{name}.parquet")
        if r.get("nov20") is not None:
            r["nov20"].to_parquet(out / f"nov20_{name}.parquet")
        if r["importance"] is not None:
            r["importance"].rename("importance").to_csv(out / f"importance_{name}.csv", index_label="feature")

    row = {
        "tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
        "model": cfg["model"], "feature_set": cfg["feature_set"], "blocks": "+".join(cfg["blocks"]),
        "n_features": len(feature_columns(train)), "cutoffs": "+".join(cfg["cutoffs"]), "history_cap_days": cfg.get("history_cap_days"), "seed": cfg["seed"],
        "split_seeds": "+".join(map(str, cfg["split_seeds"])), "n_bags": cfg.get("n_bags", 1),
        "seconds": round(time.time() - start),
    }
    for name, m in metrics.items():
        row.update({f"{name}_{k}": v for k, v in m.items() if not isinstance(v, list)})
    (out / "notes.md").write_text(f"# {tag}\n\n{cfg.get('notes') or 'No notes in the config.'}\n")
    append_row(row)
    return tag


def append_row(row: dict):
    """Append one row. New metric columns are added on the right; old rows keep their values."""
    C.SCOREBOARD.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if C.SCOREBOARD.exists():
        old = pd.read_csv(C.SCOREBOARD, dtype=str)
        if row["tag"] in set(old["tag"]):
            raise ValueError(f"tag already in the scoreboard: {row['tag']}")
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    tmp = C.SCOREBOARD.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(C.SCOREBOARD)  # replace, not rename: rename refuses to overwrite on Windows
