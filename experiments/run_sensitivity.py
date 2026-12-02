
"""Hyper-parameter sensitivity of SKP, GDA and TPO (Reviewer 3.3).

Each configuration changes exactly one hyper-parameter with respect to the
default setting, which is the controlled-variable protocol used in Table S2-S4
and in Fig. 6.
"""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

SKP_GRID = {
    "kf_q0": [0.01, 0.05, 0.2],
    "kf_q1": [0.005, 0.02, 0.08],
    "kf_R": [0.1, 0.5, 2.0],
    "kf_P0": [0.5, 1.0, 5.0],
}
GDA_GRID = {
    "gate_threshold": [0.1, 0.3, 0.5, 0.7, 0.9],
    "gate_alpha": [0.05, 0.1, 0.2, 0.3, 0.5],
}
TPO_GRID = {
    "step_scales": [(1.0,), (0.75, 1.0, 1.5), (0.5, 0.75, 1.0, 1.5, 2.0),
                    (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)],
    "population": [1, 3, 5],
    "pop_every": [1, 5, 10],
    "lr": [5e-4, 1e-3, 3e-3, 3e-3],
    "weight_decay": [0.0, 1e-5, 1e-3],
}


BASE = {"use_covariates": 1, "kf_level": 1, "dropout": 0.5}


def _tagval(v):
    if isinstance(v, tuple):
        return "-".join(("%g" % x) for x in v)
    return ("%g" % v) if isinstance(v, float) else str(v)


def build(seed_list, scale=4000, include=("skp", "gda", "tpo")):
    """One-at-a-time sweeps around the configuration used in the main tables.

    SKP rows vary the parameters of the per-brand Kalman filter.  They are run
    on the NCF backbone with Adam so that the effect of the filter is not mixed
    with GDA or with the optimizer.
    """
    jobs = []
    if "skp" in include:
        for k, vals in SKP_GRID.items():
            for v in vals:
                for s in seed_list:
                    sets = dict(BASE, lr=3e-3)
                    sets[k] = v
                    jobs.append({"method": "NCF", "scale": scale, "seed": s,
                                 "optimizer": "Adam", "tag": f"sens:SKP:{k}={_tagval(v)}",
                                 "sets": sets})
    if "gda" in include:
        for k, vals in GDA_GRID.items():
            for v in vals:
                for s in seed_list:
                    sets = dict(BASE, lr=3e-3)
                    sets[k] = v
                    jobs.append({"method": "GDA", "scale": scale, "seed": s,
                                 "optimizer": "Adam", "tag": f"sens:GDA:{k}={_tagval(v)}",
                                 "sets": sets})
    if "tpo" in include:
        for k, vals in TPO_GRID.items():
            for v in vals:
                for s in seed_list:
                    sets = dict(BASE, lr=3e-3)
                    sets[k] = v
                    jobs.append({"method": "SGTNet", "scale": scale, "seed": s,
                                 "optimizer": "TPO", "tag": f"sens:TPO:{k}={_tagval(v)}",
                                 "sets": sets})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--include", default="skp,gda,tpo")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build(seeds(2 if args.quick else args.seeds), scale=args.scale,
                 include=tuple(args.include.split(",")))
    if args.quick:
        for j in jobs:
            j["epochs"] = 15
    run_jobs(jobs, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()