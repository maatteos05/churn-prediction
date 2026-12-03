"""Run experiments on the school SLURM cluster from this laptop (SSH key login, no password).

    python scripts/cluster.py push                  # send the committed code (git bundle) to the cluster
    python scripts/cluster.py submit s9_a s9_b ...  # one SLURM job per config; the tag is the config name
    python scripts/cluster.py status                # queued/running jobs and finished experiments
    python scripts/cluster.py pull                  # copy finished experiments back, merge their scoreboard
                                                    # rows, export submissions and rebuild the recap

Only committed code runs remotely (push refuses a dirty tree), so every result maps to a commit.
The data lives in ~/churn/churn-prediction/data/raw on the cluster (copied once, checked by SHA-256).
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.experiment import append_row

HOST = "piranha.polytechnique.fr"  # any lab machine works: they share the home folder and the queue
REMOTE = "churn/churn-prediction"  # relative to the remote home
SSH = ["ssh", "-o", "BatchMode=yes", HOST]
SCP = ["scp", "-q", "-o", "BatchMode=yes"]


def run(cmd, check=True, capture=True):
    out = subprocess.run(cmd, capture_output=capture, text=True)
    noise = lambda s: "\n".join(l for l in (s or "").splitlines() if not l.startswith("**"))
    if check and out.returncode:
        raise SystemExit(f"failed: {' '.join(cmd[:4])} ...\n{noise(out.stderr)}")
    return noise(out.stdout)


def remote(script, check=True):
    return run(SSH + [script], check)


def push():
    """-f on checkout: results pulled from the cluster and then committed here already exist there as
    untracked files (same content). Files of running experiments are not in any commit, so untouched."""
    if run(["git", "status", "--porcelain", "--", "src", "configs", "scripts", "run.py"], capture=True).strip():
        raise SystemExit("commit src/, configs/, scripts/ and run.py first: only committed code runs remotely")
    bundle = C.ROOT / ".tmp" / "repo.bundle"
    run(["git", "bundle", "create", str(bundle), "--all"])
    run(SCP + [str(bundle), f"{HOST}:churn/repo.bundle"])
    print(remote(f"cd {REMOTE} && git fetch -q ../repo.bundle main && git checkout -q -f -B main FETCH_HEAD "
                 f"&& git log --oneline -1"))


def submit(configs):
    missing = [c for c in configs if not (C.ROOT / "configs" / f"{c}.yaml").exists()]
    if missing:
        raise SystemExit(f"unknown configs: {missing}")
    for c in configs:
        print(c, remote(f"cd {REMOTE} && mkdir -p .tmp results/rows && if [ -d experiments/{c} ]; then echo 'exists on the cluster, skipped'; "
                        f"else sbatch --parsable --job-name={c} scripts/slurm_job.sh {c}; fi"))


def status():
    print(remote("squeue --me -o '%.10i %.28j %.8T %.10M %R'"))
    print("finished on the cluster:", remote(f"cd {REMOTE} && ls -d experiments/*/metrics.json 2>/dev/null "
                                             f"| cut -d/ -f2 | tr '\\n' ' '"))
    failed = remote(f"cd {REMOTE} && grep -l -E 'Traceback|CANCELLED|TIME LIMIT' .tmp/slurm-*.log 2>/dev/null", check=False)
    if failed.strip():
        print("logs with errors:", failed)


def pull():
    done = remote(f"cd {REMOTE} && ls results/rows/*.csv 2>/dev/null | xargs -r -n1 basename | sed 's/\\.csv$//'",
                  check=False).split()
    local = set(pd.read_csv(C.SCOREBOARD, dtype=str)["tag"]) if C.SCOREBOARD.exists() else set()
    new = [t for t in done if t not in local]
    for tag in new:
        here = C.EXPERIMENTS / tag
        if here.exists() and any(here.iterdir()):
            raise SystemExit(f"experiments/{tag} already exists here: not overwriting it")
        if here.exists():
            here.rmdir()  # empty placeholder that keeps the local queue from running it too
        run(SCP + ["-r", f"{HOST}:{REMOTE}/experiments/{tag}", str(C.EXPERIMENTS / tag)])
        row_file = C.ROOT / ".tmp" / f"row_{tag}.csv"
        run(SCP + [f"{HOST}:{REMOTE}/results/rows/{tag}.csv", str(row_file)])
        row = pd.read_csv(row_file, dtype=str, keep_default_na=False).iloc[0].to_dict()
        append_row({**row, "machine": "cluster"})
        print("pulled", tag)
    if not new:
        print("nothing new on the cluster")
    for script in ("export_submissions.py", "recap.py"):
        print(run([sys.executable, str(C.ROOT / "scripts" / script)]).strip())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["push", "submit", "status", "pull"])
    ap.add_argument("configs", nargs="*")
    a = ap.parse_args()
    {"push": push, "status": status, "pull": pull}.get(a.command, lambda: submit(a.configs))()
