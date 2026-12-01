"""Run one experiment: python run.py --config configs/<name>.yaml [--tag unique_tag]"""
import argparse
import json

from src import config as C
from src.config import load_config
from src.experiment import run_experiment

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", help="default: <config name>_<timestamp>; existing tags are refused")
    args = ap.parse_args()
    tag = run_experiment(load_config(args.config), args.tag)
    print(f"experiments/{tag}")
    print(json.dumps(json.loads((C.EXPERIMENTS / tag / "metrics.json").read_text()), indent=2))
