"""Plan upgrades and downgrades over the full history."""
import pandas as pd


def build(ctx) -> pd.DataFrame:
    p = ctx.pages()
    out = pd.DataFrame(index=ctx.users)
    out["ever_upgraded"] = (p["Submit Upgrade"] > 0).astype(int)
    out["ever_downgraded"] = (p["Submit Downgrade"] > 0).astype(int)
    out["n_level_switches"] = p["Submit Upgrade"] + p["Submit Downgrade"]
    return out
