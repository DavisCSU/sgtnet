
"""Generate every result table of the manuscript from results/raw/.

    python -m analysis.make_tables

Outputs markdown + csv under results/tables/.  The manuscript numbers are
copied from these files, so tables and artifact can never disagree.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from analysis.tables import (METRICS, add_display_name, aggregate, filter_runs,
                             load_runs, markdown_table, results_dir, save_table,
                             select_best_variant)

MAIN_NAME = {
    "LightFM": "LightFM", "LightGBM": "LightGBM", "DeepFM": "DeepFM",
    "DNN": "DNN", "xDeepFM": "xDeepFM", "XGBoost": "XGBoost",
    "LightGCN": "LightGCN", "SGTNet": "SGTNet",
}
MAIN_ORDER = ["LightFM", "LightGBM", "DeepFM", "DNN", "xDeepFM", "XGBoost",
              "LightGCN", "SGTNet"]


def _order(df, order, key="display"):
    if df.empty:
        return df
    df = df.copy()
    df["_o"] = df[key].map({k: i for i, k in enumerate(order)}).fillna(999)
    return df.sort_values(["_o", key]).drop(columns=["_o"])


def table_dataset_stats():
    rows = []
    root = os.path.join(os.getcwd(), "data", "processed")
    if not os.path.isdir(root):
        return None
    for cat in sorted(os.listdir(root)):
        stats = os.path.join(root, cat, "stats.json")
        if not os.path.exists(stats):
            continue
        with open(stats, encoding="utf-8") as f:
            s = json.load(f)
        for scale, d in s.get("scales", {}).items():
            rows.append({
                "Dataset": cat.replace("_", " "),
                "Scale": int(scale),
                "Train": d["train"], "Valid": d["valid"], "Test": d["test"],
                "Users": d["users"], "Brands": d["brands"],
            })
    return pd.DataFrame(rows)


def main_tables(runs):
    main = select_best_variant([r for r in runs if r["category"] == "All_Beauty"
                                         and (r["tag"] or "") in ("", "cov1")])
    if not main:
        print("[warn] no main-run results found")
        return
    df = aggregate(add_display_name(main, MAIN_NAME))
    for scale in sorted(df["scale"].unique()):
        sub = _order(df[df.scale == scale], MAIN_ORDER)
        md = markdown_table(sub, first_col="display", pm=True)
        save_table(md, f"table_main_n{scale}.md")
        save_table(sub, f"table_main_n{scale}.csv")
        print(f"table_main_n{scale}\n{md}\n")


def ablation_table(runs):
    abl = filter_runs(runs, tag_prefix="abl:")
    if not abl:
        return
    for r in abl:
        r["display"] = r["tag"].split(":", 1)[1]
    order = ["NCF", "+SKP", "+GDA", "+TPO", "+SKP+GDA", "+SKP+TPO",
             "+GDA+TPO", "SGTNet"]
    df = _order(aggregate(abl), order)
    md = markdown_table(df, first_col="display")
    save_table(md, "table_ablation.md")
    save_table(df, "table_ablation.csv")
    print(f"table_ablation\n{md}\n")


def optimizer_table(runs):
    opt = filter_runs(runs, tag_prefix="opt:")
    if not opt:
        return
    for r in opt:
        r["display"] = r["tag"].split(":", 1)[1]
    order = ["RMSprop", "Adam", "AdamW", "Lion", "SSA", "PSO", "TPO"]
    df = _order(aggregate(opt), order)
    md = markdown_table(df, first_col="display")
    save_table(md, "table_optimizers.md")
    save_table(df, "table_optimizers.csv")
    print(f"table_optimizers\n{md}\n")


def efficiency_table(runs):
    eff = filter_runs(runs, tag_prefix="eff:")
    if not eff:
        return
    rows = []
    for r in eff:
        parts = r["tag"].split(":")
        rows.append({
            "Setting": parts[1] if len(parts) > 1 else r["tag"],
            "ms_per_iter": r["ms_per_iter"],
            "train_time_s": r["train_time_s"],
            "n_params": r["n_params"],
        })
    df = pd.DataFrame(rows).groupby("Setting", as_index=False).agg(
        ms_per_iter=("ms_per_iter", "median"),
        train_time_s=("train_time_s", "median"),
        n_params=("n_params", "median"))
    md = df.to_markdown(index=False, floatfmt=".3f")
    save_table(md, "table_efficiency.md")
    save_table(df, "table_efficiency.csv")
    print(f"table_efficiency\n{md}\n")


def generalization_table(runs):
    gen = filter_runs(runs, category=None, tag_prefix="gen:")
    if not gen:
        return
    for r in gen:
        r["display"] = r["category"].replace("_", " ") + " / " + r["method"]
    df = aggregate(gen, by=("display", "scale"))
    md = markdown_table(df, first_col="display")
    save_table(md, "table_generalization.md")
    save_table(df, "table_generalization.csv")
    print(f"table_generalization\n{md}\n")


def noise_table(runs):
    noise = filter_runs(runs, tag_prefix="noise:")
    if not noise:
        return
    def split_tag(tag):
        parts = tag.split(":")
        setup, rho = parts[1], parts[2]
        return setup, float(rho.replace("r", ""))
    for r in noise:
        r["display"], r["rho"] = split_tag(r["tag"])
    df = aggregate(noise, by=("display", "rho"))
    pivot = df.pivot(index="display", columns="rho", values="MAE_mean")
    md = pivot.to_markdown(floatfmt=".4f")
    save_table(md, "table_noise_mae.md")
    save_table(pivot, "table_noise_mae.csv")
    print(f"table_noise_mae\n{md}\n")


def sensitivity_tables(runs):
    sens = filter_runs(runs, tag_prefix="sens:")
    if not sens:
        return
    parsed = []
    for r in sens:
        parts = r["tag"].split(":")
        module, kv = parts[1], parts[2]
        key, value = kv.split("=", 1)
        r["module"], r["param"], r["value"] = module, key, value
        parsed.append(r)
    frames = []
    for module in ("SKP", "GDA", "TPO"):
        sub = [r for r in parsed if r["module"] == module]
        if not sub:
            continue
        df = aggregate(sub, by=("param", "value"))
        df = df.sort_values(["param", "value"])
        frames.append(("Sensitivity " + module, df))
        md = df[["param", "value", "MAE_mean", "MAE_std", "MSE_mean", "MSE_std"]].to_markdown(
            index=False, floatfmt=".4f")
        save_table(md, f"table_sensitivity_{module.lower()}.md")
        save_table(df, f"table_sensitivity_{module.lower()}.csv")
        print(f"table_sensitivity_{module.lower()}\n{md}\n")


def main():
    runs = load_runs()
    print(f"loaded {len(runs)} runs from {results_dir()}")
    stats = table_dataset_stats()
    if stats is not None:
        md = stats.to_markdown(index=False)
        save_table(md, "table_dataset_stats.md")
        save_table(stats, "table_dataset_stats.csv")
        print(md + "\n")
    main_tables(runs)
    ablation_table(runs)
    optimizer_table(runs)
    efficiency_table(runs)
    generalization_table(runs)
    noise_table(runs)
    sensitivity_tables(runs)


if __name__ == "__main__":
    main()