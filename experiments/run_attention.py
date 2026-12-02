"""Attention controls for GDA (Table 4 of the manuscript).

The user branch is fitted with GDA, with squeeze-and-excitation (SE), with
coordinate attention (CA) and with no attention at all, everything else being
identical.  The four variants share the backbone, the Kalman prior, the
covariates and the optimizer, so the table isolates the attention mechanism.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

VARIANTS = ["NoAttn", "SE", "CA", "CBAM", "TA", "MHA", "GDA"]
BASE = {"use_covariates": 1, "kf_level": 1, "dropout": 0.5}


def build(seed_list, scale=4000):
    jobs = []
    for m in VARIANTS:
        for s in seed_list:
            sets = dict(BASE, lr=3e-3)
            jobs.append({"method": m, "scale": scale, "seed": s,
                         "optimizer": "Adam", "tag": "attn:" + m.lower(),
                         "sets": sets})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build(seeds(args.seeds), scale=args.scale)
    run_jobs(jobs, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()