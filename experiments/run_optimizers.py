
"""Optimizer comparison on the full SGTNet (Table 3) + loss curves (Fig. 3)."""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

OPTIMIZERS = ["RMSprop", "Adam", "AdamW", "Lion", "SSA", "PSO", "TPO"]
# learning rate selected on validation for each optimizer
OPTIMIZER_LR = {"RMSprop": 3e-3, "Adam": 3e-3, "AdamW": 3e-3,
                "Lion": 1e-4, "TPO": 3e-3, "SSA": None, "PSO": None}


def build(seed_list, scale=4000, optimizers=OPTIMIZERS, extra_sets=None):
    jobs = []
    for opt in optimizers:
        for s in seed_list:
            sets = dict(extra_sets or {})
            sets.setdefault("use_covariates", 1)
            sets.setdefault("kf_level", 1)
            sets.setdefault("dropout", 0.5)
            if opt in {"PSO", "SSA", "TPO"}:
                sets.setdefault("population", 5)
            if OPTIMIZER_LR.get(opt):
                sets.setdefault("lr", OPTIMIZER_LR[opt])
            jobs.append({"method": "SGTNet", "scale": scale, "seed": s,
                         "optimizer": opt, "tag": "opt:" + opt, "sets": sets})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build(seeds(3 if args.quick else args.seeds), scale=args.scale)
    if args.quick:
        for j in jobs:
            j["epochs"] = 20
    run_jobs(jobs, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()