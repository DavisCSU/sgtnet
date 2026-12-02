
"""Cost of the optimizer: per-iteration wall clock, total time, peak memory,
plus the lazy TPO variants that evaluate the candidate pack every k steps.
Results feed the Overhead column of Table 3 and Table S6.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs

CONFIGS = [
    ("RMSprop", "RMSprop", {}),
    ("Adam", "Adam", {}),
    ("AdamW", "AdamW", {}),
    ("Lion", "Lion", {}),
    ("SGTNet+Adam (no search)", "SGTNet", {"opt": "Adam", "lr": 3e-3}),
    ("TPO (M=3)", "SGTNet", {"opt": "TPO", "population": 3, "pop_every": 1, "lr": 3e-3}),
    ("TPO (M=5)", "SGTNet", {"opt": "TPO", "population": 5, "pop_every": 1, "lr": 3e-3}),
    ("TPO-L (M=5,k=5)", "SGTNet", {"opt": "TPO", "population": 5, "pop_every": 5, "lr": 3e-3}),
    ("TPO-L (M=5,k=10)", "SGTNet", {"opt": "TPO", "population": 5, "pop_every": 10, "lr": 3e-3}),
]


def build(scale=4000, seed=42, repeats=3):
    jobs = []
    for name, method, kw in CONFIGS:
        for r in range(repeats):
            sets = {}
            opt = kw.get("opt", name)
            for k, v in kw.items():
                if k == "opt":
                    continue
                sets[k] = v
            jobs.append({"method": method, "scale": scale, "seed": seed + r,
                         "optimizer": opt, "tag": f"eff:{name}:{r}", "sets": sets,
                         "epochs": 30})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_jobs(build(scale=args.scale, repeats=args.repeats),
             workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()