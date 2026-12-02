"""Comparison baselines for the SGTNet revision: one entry point per method.

Neural baselines (PyTorch)
    DNNRegressor, DeepFM, xDeepFM, BiasedMF (MF) and LightGCN.  All of them share
    forward(uid, bid) -> (B,) ratings, so train.py can run them with exactly the
    same data split, MSE loss and early-stopping code as SGTNet.
    build_torch_model(name, split) is the factory; for LightGCN it also installs
    the training graph (build_edge_index) so the returned model is ready for a
    forward pass.

Gradient boosting
    fit_predict_xgb, fit_predict_lgbm and fit_predict_lgbm_native (target-encoded
    ids vs. native categorical ids, the high-cardinality fairness control), plus
    the fit_predict_gbdt dispatcher.

Hybrid matrix factorisation
    fit_predict_lightfm (LightFM with the regression loss).

Typical use::

    from src.baselines import build_torch_model, predict_split
    model = build_torch_model("DeepFM", split)
    # ... shared training loop in train.py ...
    preds = predict_split(model, split, "test")

    from src.baselines import fit_predict_gbdt
    result = fit_predict_gbdt("XGBoost", split, seed=0)   # {"test": ..., "valid": ...}
"""
from __future__ import annotations

from typing import Sequence

import torch.nn as nn

from .gbdt import (
    GBDT_METHODS,
    fit_predict_gbdt,
    fit_predict_lgbm,
    fit_predict_lgbm_native,
    fit_predict_xgb,
)
from .lightfm_wrap import build_interaction_matrix, fit_predict_lightfm
from .lightgcn import LightGCN, build_edge_index, predict, predict_split
from .torch_models import (
    BiasedMF,
    DNNRegressor,
    DeepFM,
    squash_rating,
    xDeepFM,
)

__all__ = [
    # neural models
    "DNNRegressor",
    "DeepFM",
    "xDeepFM",
    "BiasedMF",
    "LightGCN",
    "build_torch_model",
    "build_edge_index",
    "predict",
    "predict_split",
    "squash_rating",
    "TORCH_MODEL_NAMES",
    # gradient boosting
    "fit_predict_xgb",
    "fit_predict_lgbm",
    "fit_predict_lgbm_native",
    "fit_predict_gbdt",
    "GBDT_METHODS",
    # hybrid MF
    "fit_predict_lightfm",
    "build_interaction_matrix",
]

#: canonical names understood by build_torch_model
TORCH_MODEL_NAMES = ("DNN", "DeepFM", "xDeepFM", "MF", "LightGCN")

#: accepted spellings (case-insensitive, dashes/underscores ignored)
_TORCH_ALIASES = {
    "dnn": "DNN",
    "mlp": "DNN",
    "deepfm": "DeepFM",
    "xdeepfm": "xDeepFM",
    "mf": "MF",
    "biasedmf": "MF",
    "biasmf": "MF",
    "lightgcn": "LightGCN",
    "lgcn": "LightGCN",
}


def _alias_key(name: str) -> str:
    """Lower-case and drop every non-alphanumeric character (xDeepFM == xdeepfm)."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def build_torch_model(
    name: str,
    split,
    dim: int = 16,
    hidden: Sequence[int] | int = (64, 32),
    dropout: float = 0.3,
    n_layers: int = 3,
    n_cov: int = 0,
) -> nn.Module:
    """Build a neural baseline for the given data split.

    Parameters
    ----------
    name:
        One of TORCH_MODEL_NAMES ("DNN", "DeepFM", "xDeepFM", "MF", "LightGCN").
        Matching is case-insensitive and tolerant of dashes/underscores
        ("xdeepfm", "light-gcn", "biasedMF" all work).
    split:
        src.dataio.SplitData; only n_users, n_brands and the training graph
        (for LightGCN) are read from it.
    dim:
        Embedding width for every model.
    hidden:
        Hidden widths of the MLP towers (DNN/DeepFM/xDeepFM).  Ignored by
        BiasedMF (no MLP) and by LightGCN (fixed 32-wide rating head).
    dropout:
        Dropout rate (embedding/thin-tower regulariser depending on the model).
    n_layers:
        Propagation depth, LightGCN only.

    Returns
    -------
    An nn.Module ready for forward(uid, bid); no device move and no global
    side effect is performed (train.py owns the device and the optimiser).
    """
    key = _alias_key(name)
    if key not in _TORCH_ALIASES:
        raise ValueError(
            f"unknown torch baseline {name!r}; expected one of {TORCH_MODEL_NAMES}. "
            "Tree baselines are built via fit_predict_gbdt / fit_predict_xgb / fit_predict_lgbm."
        )
    canonical = _TORCH_ALIASES[key]

    n_users = int(getattr(split, "n_users"))
    n_brands = int(getattr(split, "n_brands"))
    if n_users < 1 or n_brands < 1:
        raise ValueError(f"split has degenerate id spaces: n_users={n_users}, n_brands={n_brands}")

    if canonical == "DNN":
        return DNNRegressor(n_users, n_brands, dim=dim, hidden=hidden, dropout=dropout,
                            n_cov=n_cov)
    if canonical == "DeepFM":
        return DeepFM(n_users, n_brands, dim=dim, hidden=hidden, dropout=dropout,
                      n_cov=n_cov)
    if canonical == "xDeepFM":
        return xDeepFM(n_users, n_brands, dim=dim, hidden=hidden, dropout=dropout,
                       n_cov=n_cov)
    if canonical == "MF":
        return BiasedMF(n_users, n_brands, dim=dim, hidden=hidden, dropout=dropout)

    model = LightGCN(n_users, n_brands, dim=dim, n_layers=n_layers, dropout=dropout)
    model.set_graph(build_edge_index(split, n_users))
    return model