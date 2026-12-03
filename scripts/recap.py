"""Write results/RECAP.md: one row per version listed in results/recap_registry.yaml.

    python scripts/recap.py

Scores come from each experiment's metrics.json; changes are paired per-fold differences vs the entry's
`base` (same split seeds and folds), computed with src.compare.paired. Missing experiments are listed
as "running / not run" so the registry can be written before a run finishes.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src import config as C
from src.compare import paired

REGISTRY = C.ROOT / "results" / "recap_registry.yaml"
OUT = C.ROOT / "results" / "RECAP.md"
FILES = {"nov10": "folds_forward.csv", "oct31": "folds_forward_oct31.csv"}


def scores(tag):
    path = C.EXPERIMENTS / tag / "metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    nan = float("nan")
    o = m.get("forward_oct31", {})  # older experiments were scored at Nov 10 only
    return {"nov10_auc": m["forward"]["auc_mean"], "nov10_bal": m["forward"].get("balacc_prior_mean", nan),
            "oct31_auc": o.get("auc_mean", nan), "oct31_bal": o.get("balacc_prior_mean", nan),
            "flagged": m.get("final", {}).get("test_flagged_prior")}


def changes(tag, base):
    try:
        new = {d: pd.read_csv(C.EXPERIMENTS / tag / f) for d, f in FILES.items()}
        old = {d: pd.read_csv(C.EXPERIMENTS / base / f) for d, f in FILES.items()}
        return {f"{d}_{m}": paired(new[d], old[d], col)
                for d in FILES for m, col in (("auc", "auc"), ("bal", "balacc_prior"))}
    except (FileNotFoundError, ValueError):
        return None


def submission_file(e):
    """Registry `file`, else submissions/versions/<tag>_raw.csv if it was exported."""
    if e.get("file"):
        return e["file"]
    path = C.SUBMISSIONS / "versions" / f"{e['tag']}_raw.csv"
    return path.relative_to(C.SUBMISSIONS).as_posix() if path.exists() else None


def logged_lb():
    """filename -> public LB typed into submissions/log.csv."""
    log = C.SUBMISSIONS / "log.csv"
    if not log.exists():
        return {}
    rows = pd.read_csv(log, dtype=str, keep_default_na=False)
    return {r["filename"]: r["public_lb"] for _, r in rows.iterrows() if r["public_lb"]}


def pair(a, b):
    return "—" if a != a else f"{a:.4f} / {b:.4f}"  # a != a: NaN (not scored at that date)


def fmt_change(c):
    return f"{c['mean_diff']:+.4f} ({c['folds_better']}/{c['n_folds']})"


def best_table(reg, lbs, top=8):
    """Full-tier versions (6 split seeds x 5 bags, the final model's setup) ranked by expected test quality:
    the mean of the Nov-10 and Oct-31 AUC (ranking quality; BalAcc at a fixed threshold is noisier)."""
    rows = []
    for e in reg["versions"]:
        s, file = scores(e["tag"]), submission_file(e)
        if e.get("tier") != "full" or s is None or not file or s["oct31_auc"] != s["oct31_auc"]:
            continue
        rows.append((0.5 * (s["nov10_auc"] + s["oct31_auc"]), 0.5 * (s["nov10_bal"] + s["oct31_bal"]), e, s, file))
    rows.sort(key=lambda r: -r[0])
    out = ["## Best submissions to upload (full tier, ranked by mean AUC of Nov 10 and Oct 31)", "",
           "Upload from the top. Differences under ~0.002 are within noise, and the best of many versions "
           "tested on the same users looks a little better offline than it really is.", "",
           "| Rank | Version | Idea | Mean AUC | Mean BalAcc | Test flagged | Submission | Public LB |",
           "|---|---|---|---|---|---|---|---|"]
    for k, (auc, bal, e, s, file) in enumerate(rows[:top], 1):
        flagged = f"{s['flagged']:.1%}" if s["flagged"] is not None else ""
        lb = e.get("lb") or lbs.get(file, "")
        out.append(f"| {k} | `{e['tag']}` | {e['idea']} | {auc:.4f} | {bal:.4f} | {flagged} | "
                   f"[{file}](../submissions/{file}) | {lb} |")
    scored = sorted(((float(v), f) for f, v in lbs.items() if not f.startswith("sweep/")), reverse=True)
    out += ["", "## Uploaded files ranked by public LB", "",
            "A 1-bag screen file and the 5-bag final model differ by up to ~0.008 on the LB from seed noise alone "
            "(s9_screen_ref 0.68610 vs s4 0.69419, same settings), so prefer full-tier files of the top ideas.", "",
            "| Rank | File | Public LB |", "|---|---|---|"]
    out += [f"| {k} | [{f}](../submissions/{f}) | {v:.5f} |" for k, (v, f) in enumerate(scored, 1)]
    return out + [""]


def main():
    reg = yaml.safe_load(REGISTRY.read_text())
    lines = [
        "# Recap of model versions",
        "",
        "Forward split (train on earlier snapshots, score held-out users at a later cutoff). AUC and Balanced "
        "Accuracy at the training-churn-rate threshold, mean over split seeds x 5 folds. **Changes** are paired "
        "per-fold differences vs the version in *Base* (folds better / total). *Tier*: `full` = 6 split seeds, "
        "5 bags (comparable with the final model); `screen` = 3 seeds, 1 bag (fast filter, compared only with the "
        "screen reference). *Submission* is the ready-to-upload CSV under `submissions/` (raw threshold = the model's "
        "training churn rate). Public LB comes from the registry or from the `public_lb` column of "
        "`submissions/log.csv`; type scores there after submitting.",
        "",
        "Generated by `scripts/recap.py` from `results/recap_registry.yaml`. Do not edit by hand.",
        "",
        "| # | Version | Tier | Idea | Nov-10 AUC / BalAcc | Oct-31 AUC / BalAcc | Change vs base: Nov-10 AUC, BalAcc; Oct-31 AUC, BalAcc | Base | Test flagged | Submission | Public LB | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lbs = logged_lb()
    lines[-2:-2] = best_table(reg, lbs) + ["## All versions", ""]
    for i, e in enumerate(reg["versions"], 1):
        s, file = scores(e["tag"]), submission_file(e)
        lb = e.get("lb") or lbs.get(file or "", "")
        file_txt = f"[{file}](../submissions/{file})" if file else ""
        if s is None:
            lines.append(f"| {i} | `{e['tag']}` | {e.get('tier', '')} | {e['idea']} | running / not run | | | "
                         f"{e.get('base') or ''} | | {file_txt} | {lb} | {e.get('verdict') or 'pending'} |")
            continue
        ch = changes(e["tag"], e["base"]) if e.get("base") else None
        ch_txt = "; ".join(fmt_change(ch[k]) for k in ("nov10_auc", "nov10_bal", "oct31_auc", "oct31_bal")) if ch else ""
        flagged = f"{s['flagged']:.1%}" if s["flagged"] is not None else ""
        lines.append(
            f"| {i} | `{e['tag']}` | {e.get('tier', '')} | {e['idea']} | {pair(s['nov10_auc'], s['nov10_bal'])} | "
            f"{pair(s['oct31_auc'], s['oct31_bal'])} | {ch_txt} | {e.get('base') or ''} | {flagged} | "
            f"{file_txt} | {lb} | {e.get('verdict') or 'pending'} |")
    if reg.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in reg["notes"]]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
