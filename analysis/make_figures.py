
"""All figures of the revised manuscript, generated from results/raw/."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.tables import (aggregate, filter_runs, load_runs, results_dir)

FIGS = os.path.join(results_dir(), "figures")
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "-", "figure.dpi": 300,
})
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]


def _save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("figure ->", os.path.join(FIGS, name + ".pdf"))


def fig_noise(runs):
    noise = filter_runs(runs, tag_prefix="noise:")
    if not noise:
        return
    for r in noise:
        parts = r["tag"].split(":")
        r["display"] = parts[1]
        r["rho"] = float(parts[2].replace("r", ""))
    df = aggregate(noise, by=("display", "rho"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, metric in zip(axes, ("MAE", "MSE")):
        for i, (name, grp) in enumerate(df.groupby("display")):
            grp = grp.sort_values("rho")
            ax.plot(grp["rho"], grp[metric + "_mean"], "o-", markersize=3,
                    color=PALETTE[i % len(PALETTE)], label=name)
            ax.fill_between(grp["rho"], grp[metric + "_mean"] - grp[metric + "_std"],
                            grp[metric + "_mean"] + grp[metric + "_std"],
                            color=PALETTE[i % len(PALETTE)], alpha=0.15, linewidth=0)
        ax.set_xlabel("Training-rating noise rate rho")
        ax.set_ylabel(metric)
    axes[0].legend(frameon=False)
    _save(fig, "fig_noise_robustness")


def fig_sensitivity(runs):
    sens = filter_runs(runs, tag_prefix="sens:")
    if not sens:
        return
    for r in sens:
        parts = r["tag"].split(":")
        r["module"], kv = parts[1], parts[2]
        r["param"], r["value"] = kv.split("=", 1)
    df = aggregate(sens, by=("module", "param", "value"))
    modules = [m for m in ("SKP", "GDA", "TPO") if m in set(df["module"])]
    n_panels = sum(len(df[df.module == m]["param"].unique()) for m in modules)
    fig, axes = plt.subplots(1, n_panels, figsize=(2.2 * n_panels, 2.4), squeeze=False)
    k = 0
    for module in modules:
        for param in df[df.module == module]["param"].unique():
            ax = axes[0, k]
            sub = df[(df.module == module) & (df.param == param)].copy()
            sub = sub.sort_values("value")
            x = np.arange(len(sub))
            ax.errorbar(x, sub["MAE_mean"], yerr=sub["MAE_std"], fmt="o-",
                        markersize=3, capsize=2, color=PALETTE[k % len(PALETTE)])
            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in sub["value"]], rotation=0)
            ax.set_title(f"{module}: {param}", fontsize=7)
            ax.set_ylabel("MAE")
            k += 1
    _save(fig, "fig_sensitivity")


def fig_optimizer_curves(runs):
    opt = filter_runs(runs, tag_prefix="opt:")
    if not opt:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for i, (name, grp) in enumerate(_group(opt, "tag")):
        curves = [np.array([h["valid_mse"] for h in g["history"]]) for g in grp if g["history"]]
        if not curves:
            continue
        L = min(len(c) for c in curves)
        if L < 2:
            continue
        mean = np.mean([c[:L] for c in curves], axis=0)
        ax.plot(np.arange(1, L + 1), mean, color=PALETTE[i % len(PALETTE)],
                label=name.split(":", 1)[-1])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE")
    ax.legend(frameon=False, ncol=2)
    _save(fig, "fig_optimizer_curves")


def _group(runs, tag_key="tag"):
    groups = {}
    for r in runs:
        key = r.get(tag_key, "")
        groups.setdefault(key, []).append(r)
    return sorted(groups.items())


def fig_ablation(runs):
    abl = filter_runs(runs, tag_prefix="abl:")
    if not abl:
        return
    for r in abl:
        r["display"] = r["tag"].split(":", 1)[1]
    df = aggregate(abl)
    order = ["NCF", "+SKP", "+GDA", "+TPO", "+SKP+GDA", "+SKP+TPO", "+GDA+TPO", "SGTNet"]
    df["_o"] = df["display"].map({k: i for i, k in enumerate(order)})
    df = df.sort_values("_o")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.bar(np.arange(len(df)), df["MAE_mean"], yerr=df["MAE_std"], capsize=2,
           color=[PALETTE[0]] * (len(df) - 1) + [PALETTE[3]])
    ax.set_xticks(np.arange(len(df)))
    ax.set_xticklabels(df["display"], rotation=30, ha="right")
    ax.set_ylabel("MAE")
    _save(fig, "fig_ablation")


def fig_scale(runs):
    main = filter_runs(runs, tag_exact="")
    if not main:
        return
    df = aggregate(main, by=("method", "scale"))
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (name, grp) in enumerate(df.groupby("method")):
        grp = grp.sort_values("scale")
        ax.plot(grp["scale"], grp["MAE_mean"], "o-", markersize=3,
                color=PALETTE[i % len(PALETTE)], label=name)
    ax.set_xlabel("Number of interactions")
    ax.set_ylabel("MAE")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    _save(fig, "fig_scale_curve")


def main():
    runs = load_runs()
    print(f"loaded {len(runs)} runs")
    fig_noise(runs)
    fig_sensitivity(runs)
    fig_optimizer_curves(runs)
    fig_ablation(runs)
    fig_scale(runs)


if __name__ == "__main__":
    main()
