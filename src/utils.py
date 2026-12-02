
"""Shared helpers: seeding, device, metrics, IO."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field, asdict

import numpy as np


# --------------------------------------------------------------------------- #
# seeding / device
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True):
    import torch

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, tol: float = 1.0) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        f"Acc@{tol}": float(np.mean(np.abs(err) <= tol)),
        "n": int(len(y_true)),
    }


# --------------------------------------------------------------------------- #
# experiment bookkeeping
# --------------------------------------------------------------------------- #
@dataclass
class RunSpec:
    method: str
    scale: int
    seed: int
    category: str = "All_Beauty"
    tag: str = ""            # extra label, e.g. "noise=0.1" or "M=5"
    params: dict = field(default_factory=dict)

    def slug(self) -> str:
        base = f"{self.category}_{self.method}_n{self.scale}_s{self.seed}"
        if self.tag:
            base += f"_{self.tag}"
        return base.replace("/", "-").replace(" ", "")

    def as_dict(self) -> dict:
        return asdict(self)


def results_root() -> str:
    return os.environ.get("SGTNET_RESULTS", os.path.join(os.getcwd(), "results"))


def run_path(spec: RunSpec) -> str:
    return os.path.join(results_root(), "raw", f"{spec.slug()}.json")


def already_done(spec: RunSpec) -> bool:
    return os.path.exists(run_path(spec))


def save_run(spec: RunSpec, payload: dict) -> str:
    path = run_path(spec)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(payload)
    payload["spec"] = spec.as_dict()
    payload["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    return path


def load_runs(prefix: str = "", root: str | None = None) -> list[dict]:
    root = root or os.path.join(results_root(), "raw")
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        if not name.endswith(".json") or not name.startswith(prefix):
            continue
        with open(os.path.join(root, name), encoding="utf-8") as f:
            out.append(json.load(f))
    return out


class Timer:
    """Wall-clock timer used for the per-iteration overhead measurements."""

    def __init__(self):
        self.t0 = time.perf_counter()

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
        return False


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
