
"""Paired significance tests (Table 9 of the manuscript).

For every sample size we pair the per-seed test MSE (and MAE) of SGTNet with
each baseline, run a two-sided paired t-test and a Wilcoxon signed-rank test,
and correct the family of comparisons with the Holm-Bonferroni procedure.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats as st

from analysis.tables import (METRICS, aggregate, filter_runs, load_runs,
                             results_dir, save_table)

BASELINES = ["LightFM", "LightGBM", "DeepFM", "DNN", "xDeepFM", "XGBoost", "LightGCN"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        val = max(val, prev)
        adj[i] = val
        prev = val
    return adj


def cohen_dz(a, b):
    d = np.asarray(a) - np.asarray(b)
    sd = np.std(d, ddof=1)
    return float(np.mean(d) / sd) if sd > 0 else float("nan")


def paired_tests(runs, metric="MSE"):
    main = filter_runs(runs, tag_exact="")
    rows = []
    for scale in sorted({r["scale"] for r in main}):
        sub = [r for r in main if r["scale"] == scale]
        by_method = {}
        for r in sub:
            by_method.setdefault(r["method"], {})[r["seed"]] = r["test"].get(metric)
        if "SGTNet" not in by_method:
            continue
        ours = by_method["SGTNet"]
        pvals, block = [], []
        for b in BASELINES:
            if b not in by_method:
                continue
            common = sorted(set(ours) & set(by_method[b]))
            if len(common) < 3:
                continue
            a = np.array([ours[s] for s in common], dtype=float)
            c = np.array([by_method[b][s] for s in common], dtype=float)
            t_stat, p_t = st.ttest_rel(a, c)
            try:
                _, p_w = st.wilcoxon(a, c)
            except ValueError:
                p_w = float("nan")
            block.append({"scale": scale, "baseline": b, "n": len(common),
                          "ours_mean": float(a.mean()), "base_mean": float(c.mean()),
                          "improvement": float(c.mean() - a.mean()),
                          "t": float(t_stat), "p_ttest": float(p_t),
                          "p_wilcoxon": float(p_w), "dz": cohen_dz(a, c)})
            pvals.append(p_t)
        if block:
            adj = holm(pvals)
            for row, p in zip(block, adj):
                row["p_holm"] = float(p)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    runs = load_runs()
    out = []
    for metric in ("MSE", "MAE"):
        df = paired_tests(runs, metric=metric)
        if df.empty:
            continue
        df.insert(0, "metric", metric)
        out.append(df)
        md = df.to_markdown(index=False, floatfmt=".4g")
        save_table(md, f"table_paired_tests_{metric.lower()}.md")
        save_table(df, f"table_paired_tests_{metric.lower()}.csv")
        print(md + "\n")
    if out:
        df = pd.concat(out, ignore_index=True)
        save_table(df, "table_paired_tests.csv")


if __name__ == "__main__":
    main()
