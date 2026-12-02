"""SKP comparative test (Table 2 of the manuscript).

Five variants of the brand branch are compared on the same split, seeds,
covariates and optimizer.  The first four do *not* receive the Kalman prior, so
the table isolates the way brand information is represented; the last one is the
Kalman prior used by SGTNet.  The middle rows are the two earlier designs of the
module, kept in the paper because they show which mechanism does not work.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

# (label, method, kf_level)
VARIANTS = [
    ("NCF (no brand state)", "NCF", 0),
    ("Sparse projection", "Sparse", 0),
    ("Sparse projection + EMA", "SMA", 0),
    ("Per-brand embedding filter", "KFBrand", 0),
    ("Kalman prior (SKP)", "NCF", 1),
]
BASE = {"use_covariates": 1, "dropout": 0.5, "lr": 3e-3}


def build(seed_list, scale=4000):
    jobs = []
    for label, m, kf in VARIANTS:
        for s in seed_list:
            sets = dict(BASE, kf_level=kf)
            tag = "skpvar:" + label.replace(" ", "_").replace("(", "").replace(")", "")
            jobs.append({"method": m, "scale": scale, "seed": s,
                         "optimizer": "Adam", "tag": tag, "sets": sets})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_jobs(build(seeds(args.seeds), scale=args.scale),
             workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
