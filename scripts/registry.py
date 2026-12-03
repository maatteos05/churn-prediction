"""Small helpers to keep results/recap_registry.yaml up to date (text edits keep its comments)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

REG = C.ROOT / "results" / "recap_registry.yaml"


def set_verdict(tag, verdict):
    s = REG.read_text(encoding="utf-8")
    i = s.index("{tag: %s," % tag)
    j = s.index("}", i)
    entry = s[i:j]
    if "verdict:" in entry:
        k = entry.index(", verdict:")
        entry = entry[:k]
    s = s[:i] + entry + f', verdict: "{verdict}"' + s[j:]
    REG.write_text(s, encoding="utf-8")


def add(section, entries):
    """entries: list of (tag, tier, idea, base). Appended before notes: under a comment line."""
    s = REG.read_text(encoding="utf-8")
    block = f"  # --- {section} ---\n" + "".join(
        f'  - {{tag: {t}, tier: {tier}, idea: "{idea}"' + (f", base: {base}" if base else "") + "}\n"
        for t, tier, idea, base in entries if "{tag: %s," % t not in s)
    REG.write_text(s.replace("notes:", block + "notes:", 1), encoding="utf-8")
