
"""Cross-category generalization (Reviewer 3.5).

Two categories of Amazon Reviews 2023 that are different from All_Beauty
(Health_and_Personal_Care and Musical_Instruments), two sample sizes that are
both >= 4000, NCF backbone vs the full model, 5 seeds.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

CATEGORIES = ["Health_and_Personal_Care", "Musical_Instruments"]
METHODS = [("NCF", "NCF", "Adam"), ("SGTNet", "SGTNet", "TPO")]


def build(seed_list, categories=CATEGORIES, scales=(4000, 8000)):
    jobs = []
    for cat in categories:
        for label, method, opt in METHODS:
            for n in scales:
                for s in seed_list:
                    jobs.append({"method": method, "scale": n, "seed": s,
                                 "category": cat, "optimizer": opt,
                                 "sets": {"lr": 3e-3},
                                 "tag": f"gen:{label}",
                                 "data_dir": f"data/processed"})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--scales", default="4000,8000")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build(seeds(2 if args.quick else args.seeds),
                 categories=args.categories.split(","),
                 scales=[int(x) for x in args.scales.split(",")])
    if args.quick:
        for j in jobs:
            j["epochs"] = 15
    run_jobs(jobs, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()