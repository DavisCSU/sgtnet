
"""Rating-noise robustness of the components (Reviewer 3.2).

Training ratings are corrupted with probability rho: the selected rating is
shifted by a non-zero integer in [-2, 2] and clipped to [1, 5].  The test set
is always clean, so the curves show how much each component absorbs label
noise.  Output feeds Fig. 5 (MAE vs rho) and Table S5.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

# (label, method, optimizer, learning rate)
# (label, method, optimizer, learning rate, kf_level)
SETUPS = [
    ("NCF(Adam)", "NCF", "Adam", 3e-3, 0),
    ("+SKP", "NCF", "Adam", 3e-3, 1),
    ("+GDA", "GDA", "Adam", 3e-3, 0),
    ("SGTNet(Adam)", "SGTNet", "Adam", 3e-3, 1),
    ("SGTNet(TPO)", "SGTNet", "TPO", 3e-3, 1),
]
RHOS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]


def build(seed_list, scale=4000, rhos=RHOS, setups=SETUPS):
    jobs = []
    for label, method, opt, lr, kf in setups:
        for rho in rhos:
            for s in seed_list:
                sets = {"lr": lr, "dropout": 0.5, "use_covariates": 1,
                        "kf_level": kf}
                jobs.append({"method": method, "scale": scale, "seed": s,
                             "optimizer": opt, "noise": rho, "sets": sets,
                             "tag": f"noise:{label}:r{rho:.2f}"})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=5)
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