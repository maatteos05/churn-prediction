"""Compare src/features with the V3 function taken directly from notebooks/EDA.ipynb.

    python scripts/check_v3_parity.py reference   # run the notebook function once, cache results
    python scripts/check_v3_parity.py compare     # rebuild with src/ and compare every value
"""
import ast
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import config as C
from src.config import resolve_blocks
from src.data import EVENT_COLUMNS, load_events
from src.features import build_features

REF = C.PROCESSED / "legacy_v3_reference"
JOBS = [("train", c) for c in ["2018-10-21", "2018-10-26", "2018-10-31", "2018-11-05", "2018-11-10"]]
JOBS += [("test", "2018-11-20")]


def legacy_function():
    """Execute only KEY_PAGES and extract_features_v3 from the notebook cell, unmodified."""
    nb = json.loads((C.ROOT / "notebooks" / "EDA.ipynb").read_text())
    src = next(s for s in ("".join(c["source"]) for c in nb["cells"]) if "def extract_features_v3" in s)
    keep = [
        n for n in ast.parse(src).body
        if (isinstance(n, ast.FunctionDef) and n.name == "extract_features_v3")
        or (isinstance(n, ast.Assign) and n.targets[0].id == "KEY_PAGES")
    ]
    ns = {"np": np, "pd": pd}
    exec(compile(ast.Module(keep, []), "EDA.ipynb", "exec"), ns)
    return ns["extract_features_v3"]


def reference():
    REF.mkdir(parents=True, exist_ok=True)
    fn, raw, loaded = legacy_function(), None, None
    for split, cutoff in JOBS:
        path = REF / f"{split}_{cutoff}.parquet"
        if path.exists():
            print("exists, skipped:", path.name)
            continue
        if loaded != split:
            del raw
            raw, loaded = pd.read_parquet(C.RAW / f"{split}.parquet", columns=EVENT_COLUMNS), split
        t = time.time()
        out = fn(raw, pd.Timestamp(cutoff), exclude_churned=(split == "train"))
        out.to_parquet(path)
        print(f"{path.name}: {out.shape} in {time.time() - t:.0f}s", flush=True)


def compare():
    blocks, events, loaded, failed = resolve_blocks("v3"), None, None, False
    for split, cutoff in JOBS:
        if loaded != split:
            del events
            events, loaded = load_events(split), split
        t = time.time()
        new = build_features(events, cutoff, blocks)
        took = time.time() - t
        new.index = new.index.astype(str)
        ref = pd.read_parquet(REF / f"{split}_{cutoff}.parquet").set_index("userId")
        only_ref, only_new = ref.index.difference(new.index), new.index.difference(ref.index)
        cols_ok = set(ref.columns) == set(new.columns)
        common = ref.index.intersection(new.index)
        diffs = {}
        for col in ref.columns.intersection(new.columns):
            a, b = ref.loc[common, col], new.loc[common, col]
            if pd.api.types.is_numeric_dtype(a):
                same = np.isclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
            else:
                same = ((a == b) | (a.isna() & b.isna())).to_numpy()
            if not same.all():
                diffs[col] = int((~same).sum())
        order_ok = list(ref.loc[common].index) == list(new.loc[common].index)
        print(f"{split} {cutoff}: {new.shape} in {took:.0f}s | same columns: {cols_ok} | same row order: {order_ok} | "
              f"users only in reference: {list(only_ref)[:5]}, only in new: {list(only_new)[:5]} | "
              f"differing values: {diffs or 'none'}", flush=True)
        failed |= bool(diffs) or not cols_ok or not order_ok or len(only_ref) > 0 or len(only_new) > 0
    print("EXACT MATCH" if not failed else "DIFFERENCES FOUND (see above)")


if __name__ == "__main__":
    {"reference": reference, "compare": compare}[sys.argv[1]]()
