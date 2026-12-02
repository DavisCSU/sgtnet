
"""Aggregation of raw run files into result tables."""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

METRICS = ["MAE", "MSE", "RMSE", "Acc@1.0"]
LOWER_BETTER = {"MAE": True, "MSE": True, "RMSE": True, "Acc@1.0": False}
ARROW = {True: "down", False: "up"}


def results_dir() -> str:
    return os.environ.get("SGTNET_RESULTS", os.path.join(os.getcwd(), "results"))


def load_runs(subdir: str = "raw") -> list[dict]:
    root = os.path.join(results_dir(), subdir)
    runs = []
    if not os.path.isdir(root):
        return runs
    for name in sorted(os.listdir(root)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(root, name), encoding="utf-8") as f:
            try:
                r = json.load(f)
            except json.JSONDecodeError:
                continue
        spec = r.get("spec", {})
        runs.append({
            "category": spec.get("category", "All_Beauty"),
            "method": spec.get("method") or r.get("method"),
            "optimizer": r.get("optimizer") or (spec.get("params", {}).get("cfg", {}) or {}).get("optimizer"),
            "scale": spec.get("scale"),
            "seed": spec.get("seed"),
            "tag": spec.get("tag", "") or "",
            "test": r.get("test", {}),
            "valid": r.get("valid", {}),
            "ms_per_iter": r.get("ms_per_iter"),
            "train_time_s": r.get("train_time_s"),
            "n_params": r.get("n_params"),
            "best_epoch": r.get("best_epoch"),
            "history": r.get("history", []),
            "file": name,
        })
    return runs


def select_best_variant(runs, metric="MSE"):
    """Keep, for every (method, scale, category), the variant whose mean
    validation metric is best.  The tag identifies the variant (for example
    '' = identifiers only, 'cov1' = identifiers plus metadata covariates), so
    each model is reported in its best validated configuration."""
    groups = defaultdict(list)
    for r in runs:
        groups[(r["method"], r["scale"], r["category"], r["tag"] or "")].append(r)
    best = {}
    for key, grp in groups.items():
        vals = [g["valid"].get(metric) for g in grp if g["valid"].get(metric) is not None]
        if not vals:
            continue
        m = key[:3]
        v = float(np.mean(vals))
        if m not in best or v < best[m][0]:
            best[m] = (v, key[3])
    out = []
    for r in runs:
        m = (r["method"], r["scale"], r["category"])
        if m not in best or best[m][1] == (r["tag"] or ""):
            out.append(r)
    return out


def filter_runs(runs, category="All_Beauty", tag_prefix=None, tag_exact=None):
    out = []
    for r in runs:
        if category and r["category"] != category:
            continue
        tag = r["tag"] or ""
        if tag_prefix is not None and not tag.startswith(tag_prefix):
            continue
        if tag_exact is not None and tag != tag_exact:
            continue
        out.append(r)
    return out


def add_display_name(runs, name_map=None, use_optimizer=False):
    name_map = name_map or {}
    for r in runs:
        key = (r["method"], r["optimizer"])
        if key in name_map:
            r["display"] = name_map[key]
        elif r["method"] in name_map:
            r["display"] = name_map[r["method"]]
        elif use_optimizer and r["optimizer"]:
            r["display"] = r["optimizer"]
        else:
            r["display"] = r["method"]
    return runs


def aggregate(runs, by=("display", "scale"), metrics=METRICS) -> pd.DataFrame:
    rows = []
    groups = defaultdict(list)
    for r in runs:
        key = tuple(r[b] for b in by)
        groups[key].append(r)
    for key, grp in groups.items():
        row = dict(zip(by, key))
        row["n_seeds"] = len(grp)
        for m in metrics:
            vals = [g["test"].get(m) for g in grp if g["test"].get(m) is not None]
            vals = [v for v in vals if np.isfinite(v)]
            row[m + "_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ms_vals = [g["ms_per_iter"] for g in grp
                   if g.get("ms_per_iter") is not None and np.isfinite(g["ms_per_iter"])]
        row["ms_per_iter"] = float(np.median(ms_vals)) if ms_vals else float("nan")
        np_vals = [g["n_params"] for g in grp
                   if g.get("n_params") is not None and np.isfinite(g["n_params"])]
        row["n_params"] = int(np.median(np_vals)) if np_vals else 0
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_pm(mean, std, nd=4):
    if mean is None or not np.isfinite(mean):
        return "-"
    return f"{mean:.{nd}f}±{std:.{nd}f}"


def markdown_table(df: pd.DataFrame, metrics=METRICS, first_col="Method",
                   bold_best=True, pm=True, nd=4) -> str:
    cols = [c for c in [first_col, "n_seeds", "ms_per_iter"] if c in df.columns]
    header = [first_col]
    if "n_seeds" in df.columns:
        header.append("N")
    for m in metrics:
        header.append(f"{m} {'↓' if LOWER_BETTER[m] else '↑'}")
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    best = {}
    for m in metrics:
        col = df[m + "_mean"]
        best[m] = col.min() if LOWER_BETTER[m] else col.max()
    for _, row in df.iterrows():
        cells = [str(row[first_col])]
        if "n_seeds" in df.columns:
            cells.append(str(int(row["n_seeds"])))
        for m in metrics:
            mean, std = row[m + "_mean"], row[m + "_std"]
            text = fmt_pm(mean, std, nd) if pm else f"{mean:.{nd}f}"
            if bold_best and np.isfinite(best[m]) and np.isclose(mean, best[m], atol=1e-9):
                text = "**" + text + "**"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, name: str, out_dir: str | None = None) -> str:
    out_dir = out_dir or os.path.join(results_dir(), "tables")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    if name.endswith(".csv"):
        df.to_csv(path, index=False)
    elif name.endswith(".tex"):
        with open(path, "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, escape=False))
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(df if isinstance(df, str) else df.to_string())
    return path