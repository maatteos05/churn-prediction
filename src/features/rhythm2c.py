"""Rhythm 2c: the rhythm2 ratios over an even longer recent window (last 10 sessions, last 21 days).

rhythm2b (last 5 sessions / 14 days) helped on top of rhythm2 (last 3 / 7 days), so this checks
whether a third horizon still adds information. Same definitions as rhythm2b.
"""
import pandas as pd

from src.features.rhythm2b import build_window


def build(ctx) -> pd.DataFrame:
    return build_window(ctx, 10, 21)
