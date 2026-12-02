
"""Component ablation on the 4,000-interaction dataset (Table 4).

variant            method              optimizer
----------------------------------------------------
NCF                NCF                 Adam
+SKP               SKP                 Adam
+GDA               GDA                 Adam
+TPO               NCF                 TPO
+SKP+GDA           SGTNet-noTPO        Adam
+SKP+TPO           SKP                 TPO
+GDA+TPO           GDA                 TPO
SGTNet             SGTNet              TPO
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

# (label, method, optimizer, learning rate chosen on validation)
# (label, method, optimizer, learning rate, kf_level)  -- SKP is the causal
# per-brand Kalman state that enters as a covariate, so its ablation is the
# kf_level flag rather than a different architecture
VARIANTS = [
    ("NCF", "NCF", "Adam", 3e-3, 0),
    ("+SKP", "NCF", "Adam", 3e-3, 1),
    ("+GDA", "GDA", "Adam", 3e-3, 0),
    ("+TPO", "NCF", "TPO", 3e-3, 0),
    ("+SKP+GDA", "GDA", "Adam", 3e-3, 1),
    ("+SKP+TPO", "NCF", "TPO", 3e-3, 1),
    ("+GDA+TPO", "GDA", "TPO", 3e-3, 0),
    ("SGTNet", "SGTNet", "TPO", 3e-3, 1),
]


def build(seed_list, scale=4000, variants=VARIANTS):
    jobs = []
    for label, method, opt, lr, kf in variants:
        for s in seed_list:
            # every variant shares the same regularisation: the ablation must
            # isolate the modules, not a change of dropout
            sets = {"lr": lr, "use_covariates": 1, "kf_level": kf, "dropout": 0.5}
            jobs.append({"method": method, "scale": scale, "seed": s,
                         "optimizer": opt, "sets": sets,
                         "tag": "abl:" + label})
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