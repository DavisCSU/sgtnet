
"""Regression metrics used throughout the paper."""
from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred, tol: float = 1.0) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        f"Acc@{tol}": float(np.mean(np.abs(err) <= tol)),
        "n": int(len(y_true)),
    }
