
"""Encoding fairness control for the tree baselines (Table 13, Reviewer 1.3).

LightGBM is fitted three times on the same split: with out-of-fold target
encoding of the identifiers (the protocol used in the main tables), with
LightGBM's native categorical handling, and with sparse one-hot identifiers.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds


def build(seed_list, scale=4000):
    jobs = []
    for enc in ("target", "native", "onehot"):
        for s in seed_list:
            job = {"method": "LightGBM" if enc != "native" else "LightGBM-native",
                   "scale": scale, "seed": s, "tag": f"enc:{enc}"}
            if enc == "onehot":
                job["gbdt_mode"] = "onehot"
            jobs.append(job)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_jobs(build(seeds(args.seeds), scale=args.scale), workers=args.workers,
             dry_run=args.dry_run)


if __name__ == "__main__":
    main()
