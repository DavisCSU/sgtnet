
"""Trivial reference predictors: global mean, user mean, brand mean, and a
shrunk user+brand bias model.

They are the cheapest defence against the objection that a learned model only
recovers the average rating of the user and of the brand (Reviewer 4, comment 5;
Reviewer 2, comment 5).  No training is involved, so they run in seconds.

    python -m experiments.run_trivial --scales 1000 2000 4000 8000
"""
from __future__ import annotations

import argparse

import numpy as np

from src.dataio import load_split
from src.metrics import regression_metrics
from src.utils import RunSpec, save_run

METHODS = ["GlobalMean", "UserMean", "BrandMean", "UserBrandBias"]
LAM = 10.0


def fit_predict(train, test, method: str, lam: float = LAM) -> np.ndarray:
    mu = float(train["rating"].mean())
    if method == "GlobalMean":
        return np.full(len(test), mu)

    if method == "UserMean":
        stats = train.groupby("user_id")["rating"].agg(["sum", "count"])
        est = (stats["sum"] + lam * mu) / (stats["count"] + lam)
        return test["user_id"].map(est).fillna(mu).to_numpy(dtype=float)

    if method == "BrandMean":
        stats = train.groupby("brand_key")["rating"].agg(["sum", "count"])
        est = (stats["sum"] + lam * mu) / (stats["count"] + lam)
        return test["brand_key"].map(est).fillna(mu).to_numpy(dtype=float)

    if method == "UserBrandBias":
        bu = {}
        bi = {}
        for _ in range(10):
            u = train.groupby("user_id")["rating"].apply(lambda s: s.mean())
            bu = ((train["rating"] - mu - train["brand_key"].map(bi).fillna(0.0))
                  .groupby(train["user_id"]).sum()
                  / (train.groupby("user_id").size() + lam)).to_dict()
            bi = ((train["rating"] - mu - train["user_id"].map(bu).fillna(0.0))
                  .groupby(train["brand_key"]).sum()
                  / (train.groupby("brand_key").size() + lam)).to_dict()
        pred = (mu + test["user_id"].map(bu).fillna(0.0).to_numpy()
                + test["brand_key"].map(bi).fillna(0.0).to_numpy())
        return np.clip(pred, 1.0, 5.0)

    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
    ap.add_argument("--category", default="All_Beauty")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for scale in args.scales:
        split = load_split(args.category, scale, args.data_dir)
        for method in METHODS:
            pred = fit_predict(split.train, split.test, method)
            metrics = regression_metrics(split.test["rating"].to_numpy(), pred)
            valid_pred = fit_predict(split.train, split.valid, method)
            valid = regression_metrics(split.valid["rating"].to_numpy(), valid_pred)
            spec = RunSpec(method=method, scale=scale, seed=args.seed,
                           category=args.category, tag="trivial")
            save_run(spec, {"method": method, "test": metrics, "valid": valid,
                            "split": split.summary(), "ms_per_iter": 0.0,
                            "train_time_s": 0.0, "n_params": 0,
                            "history": []})
            print(f"[{args.category} n={scale}] {method:14s} "
                  f"MAE={metrics['MAE']:.4f} MSE={metrics['MSE']:.4f} "
                  f"Acc@1.0={metrics['Acc@1.0']:.4f}")


if __name__ == "__main__":
    main()
