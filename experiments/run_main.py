
"""Main comparison: 4 sample sizes x 8 methods x 10 seeds (Tables 5-8 / S3)."""
from __future__ import annotations

import argparse

from experiments.common import run_jobs, seeds

METHODS = ["LightFM", "LightGBM", "DeepFM", "DNN", "xDeepFM", "XGBoost",
           "LightGCN", "SGTNet"]
TORCH_ADAM = {"DeepFM", "DNN", "xDeepFM", "LightGCN"}
# learning rate for the population optimizer, tuned on validation for the
# temporal task (3e-3 was better than 1e-3 and 3e-3)
TPO_LR = 3e-3
# learning rate selected on the validation split for each method (4,000 interactions)
METHOD_LR = {"SGTNet": 3e-3, "NCF": 3e-3, "SKP": 3e-3, "GDA": 1e-3,   # SGTNet uses TPO_LR below
             "DNN": 1e-3, "DeepFM": 1e-3, "xDeepFM": 1e-3, "LightGCN": 1e-3}


def build(methods, scales, seed_list):
    jobs = []
    for m in methods:
        for n in scales:
            for s in seed_list:
                jobs.append({
                    "method": m, "scale": n, "seed": s,
                    "optimizer": "TPO" if m == "SGTNet" else ("Adam" if m in TORCH_ADAM else None),
                    "sets": dict({"lr": TPO_LR if m == "SGTNet" else METHOD_LR.get(m, 3e-3)},
                             **({"dropout": 0.5} if m == "SGTNet" else {}),
                             **({"use_covariates": 1, "kf_level": 1}
                                if m in {"SGTNet", "NCF", "DeepFM", "DNN", "xDeepFM",
                                         "LightGCN"} else {})),
                    "tag": "",
                })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--scales", default="1000,2000,4000,8000")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scales = [int(s) for s in args.scales.split(",")]
    seed_list = seeds(3 if args.quick else args.seeds)
    jobs = build(args.methods.split(","), scales, seed_list)
    if args.quick:
        for j in jobs:
            j["epochs"] = 20
    run_jobs(jobs, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()