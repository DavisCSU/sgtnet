"""Gradient-boosting baselines on the shared tabular feature representation.

All three entry points consume the exact same split object as SGTNet and report
validation/test metrics computed with utils.regression_metrics, so the numbers
can be dropped straight into the manuscript tables.

Protocol
--------
* features: dataio.build_tabular_features (out-of-fold target encoding of the
  high-cardinality ids plus the numeric behavioural features);
* objective: L2 / squared error, i.e. the same MSE the neural models minimise;
* early stopping: on the validation split with a patience of
  EARLY_STOPPING_ROUNDS rounds, capped at N_ESTIMATORS trees;
* predictions are clipped to the [1, 5] rating range (standard post-processing
  for rating regression; it can only help a bounded label space).

fit_predict_lgbm_native is the "high-cardinality categorical" control: instead of
target encoding, the raw uid/bid columns are handed to LightGBM as native pandas
categorical features, which is the fair way to ask whether the target-encoded
representation is what drives the gap to SGTNet.

Parameter aliases: the scikit-learn wrappers are given the sklearn spellings,
which LightGBM maps 1:1 onto its native names --
min_child_samples == min_data_in_leaf, colsample_bytree == feature_fraction,
subsample == bagging_fraction, subsample_freq == bagging_freq.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

# Imported relatively when used as src.baselines.*; the flat fallbacks keep the
# modules importable when src/ itself is the top-level path (cd src && python -m baselines.x).
if __package__ and "." in __package__:
    from ..dataio import NUMERIC_COLS, SplitData, _fill_numeric, build_tabular_features
    from ..utils import regression_metrics
else:  # pragma: no cover - flat sys.path / direct script execution
    from dataio import NUMERIC_COLS, SplitData, _fill_numeric, build_tabular_features  # type: ignore
    from utils import regression_metrics  # type: ignore

__all__ = [
    "XGB_PARAMS",
    "LGBM_PARAMS",
    "fit_predict_xgb",
    "fit_predict_lgbm",
    "fit_predict_lgbm_native",
    "fit_predict_gbdt",
]

EARLY_STOPPING_ROUNDS = 50
N_ESTIMATORS = 500
RATING_MIN = 1.0
RATING_MAX = 5.0

#: defaults from the revision protocol (Table "implementation details")
XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "n_estimators": N_ESTIMATORS,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_lambda": 1.0,
    "n_jobs": -1,
}

#: sklearn spellings of the LightGBM configuration in the manuscript
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": N_ESTIMATORS,
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 10,      # == min_data_in_leaf
    "colsample_bytree": 0.8,      # == feature_fraction
    "subsample": 0.8,             # == bagging_fraction
    "subsample_freq": 1,          # == bagging_freq
    "n_jobs": -1,
    "verbose": -1,
}


# --------------------------------------------------------------------------- #
# optional dependencies (never a silent fallback)
# --------------------------------------------------------------------------- #
def _import_xgb():
    """Import xgboost, turning any import problem into a clear RuntimeError."""
    try:
        import xgboost as xgb
    except Exception as exc:  # ImportError, or a broken native library
        raise RuntimeError(
            "XGBoost is required for fit_predict_xgb but could not be imported "
            f"({type(exc).__name__}: {exc}). Install it with: pip install 'xgboost>=2.0'"
        ) from exc
    return xgb


def _import_lgbm():
    """Import lightgbm, turning any import problem into a clear RuntimeError."""
    try:
        import lightgbm as lgb
    except Exception as exc:  # ImportError, or a broken native library
        raise RuntimeError(
            "LightGBM is required for the LightGBM baselines but could not be imported "
            f"({type(exc).__name__}: {exc}). Install it with: pip install 'lightgbm>=4.0'"
        ) from exc
    return lgb


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _feature_matrices(split: SplitData, mode: str):
    """Return (X_train, y_train, X_valid, y_valid, X_test, y_test) as float64 y."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = build_tabular_features(split, mode=mode)
    return (
        X_tr, np.asarray(y_tr, dtype=np.float64),
        X_va, np.asarray(y_va, dtype=np.float64),
        X_te, np.asarray(y_te, dtype=np.float64),
    )


def _resolve_params(defaults: Mapping[str, Any], overrides: Mapping[str, Any] | None, seed: int) -> dict:
    """Defaults + seed, then user overrides (an explicit key wins over the seed)."""
    cfg: dict[str, Any] = dict(defaults)
    cfg["random_state"] = int(seed)
    if overrides:
        cfg.update(dict(overrides))
    return cfg


def _finalise(values: np.ndarray, clip: bool) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).reshape(-1)
    if clip:
        out = np.clip(out, RATING_MIN, RATING_MAX)
    return out


def _result(
    method: str,
    y_valid: np.ndarray,
    p_valid: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    model_size: int,
    n_features: int,
    **extra: Any,
) -> dict:
    """Uniform result payload returned by every fit_predict_* baseline."""
    payload = {
        "method": method,
        "test": regression_metrics(y_test, p_test),
        "valid": regression_metrics(y_valid, p_valid),
        "model_size": int(model_size),
        "n_features": int(n_features),
    }
    payload.update(extra)
    return payload


def _xgb_size(model) -> int:
    """Number of nodes across all trees (falls back to the number of trees)."""
    booster = model.get_booster()
    try:
        return int(booster.trees_to_dataframe().shape[0])
    except Exception:
        pass
    try:
        return int(booster.num_boosted_rounds())
    except Exception:
        return int(len(booster.get_dump()))


def _xgb_trees(model) -> int:
    """Number of boosted rounds actually fitted (not the requested n_estimators)."""
    try:
        return int(model.get_booster().num_boosted_rounds())
    except Exception:
        return int(getattr(model, "n_estimators", 0))


def _xgb_predict(model, X) -> np.ndarray:
    """Predict with the early-stopped number of trees, independent of xgboost version."""
    # xgboost's best_iteration property raises AttributeError when early stopping
    # was not used, which is exactly what getattr's default handles.
    best = getattr(model, "best_iteration", None)
    if best is not None:
        try:
            return np.asarray(model.predict(X, iteration_range=(0, int(best) + 1)), dtype=np.float64)
        except TypeError:  # xgboost < 1.4
            pass
    return np.asarray(model.predict(X), dtype=np.float64)


def _lgbm_size(model) -> int:
    """Number of nodes across all trees (falls back to the number of trees)."""
    booster = model.booster_
    try:
        return int(booster.trees_to_dataframe().shape[0])
    except Exception:
        return int(booster.num_trees())


def _lgbm_trees(model) -> int:
    try:
        return int(model.booster_.num_trees())
    except Exception:
        return 0


def _lgbm_predict(model, X) -> np.ndarray:
    """Predict with the early-stopped number of trees, independent of lightgbm version."""
    best = getattr(model, "best_iteration_", None)
    if best is not None:
        return np.asarray(model.predict(X, num_iteration=int(best)), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64)


def _fit_lgbm(lgb, cfg: dict, X_tr, y_tr, X_va, y_va, categorical_feature):
    """LightGBM training with the shared 50-round early-stopping protocol."""
    model = lgb.LGBMRegressor(**cfg)
    callbacks = [
        lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
        lgb.log_evaluation(period=0),
    ]
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="rmse",
        categorical_feature=categorical_feature,
        callbacks=callbacks,
    )
    return model


# --------------------------------------------------------------------------- #
# XGBoost
# --------------------------------------------------------------------------- #
def fit_predict_xgb(
    split: SplitData,
    mode: str = "target",
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    clip: bool = True,
) -> dict:
    """Train XGBoost on the tabular features and evaluate on valid/test.

    Parameters
    ----------
    split:
        Shared src.dataio.SplitData (same object the neural models use).
    mode:
        "target" (out-of-fold target encoding, default) or "onehot" (sparse
        one-hot ids, for the high-dimensional fairness check).
    seed:
        Stored in random_state unless params overrides it.
    params:
        Optional overrides merged on top of XGB_PARAMS.
    clip:
        Clip predictions to [1, 5] (default True).

    Returns
    -------
    dict with keys "test", "valid" (regression_metrics dicts), "model_size"
    (total number of tree nodes), "n_features", plus "method", "n_trees",
    "best_iteration" and "encoder".
    """
    xgb = _import_xgb()
    X_tr, y_tr, X_va, y_va, X_te, y_te = _feature_matrices(split, mode)
    cfg = _resolve_params(XGB_PARAMS, params, seed)

    early_stopping = int(cfg.pop("early_stopping_rounds", EARLY_STOPPING_ROUNDS))
    # the location of early_stopping_rounds moved between xgboost 1.x and 2.x;
    # try the constructor first and fall back to fit()
    model = None
    try:
        model = xgb.XGBRegressor(early_stopping_rounds=early_stopping, **cfg)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    except TypeError:
        model = None
    if model is None:
        model = xgb.XGBRegressor(**cfg)
        try:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False,
                      early_stopping_rounds=early_stopping)
        except TypeError:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    p_va = _finalise(_xgb_predict(model, X_va), clip)
    p_te = _finalise(_xgb_predict(model, X_te), clip)
    best = getattr(model, "best_iteration", None)
    return _result(
        "XGBoost", y_va, p_va, y_te, p_te,
        model_size=_xgb_size(model), n_features=int(X_tr.shape[1]),
        n_trees=_xgb_trees(model),
        best_iteration=int(best) if best is not None else -1,
        encoder=mode,
    )


# --------------------------------------------------------------------------- #
# LightGBM (target-encoded features)
# --------------------------------------------------------------------------- #
def fit_predict_lgbm(
    split: SplitData,
    mode: str = "target",
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    clip: bool = True,
) -> dict:
    """Train LightGBM on the tabular features and evaluate on valid/test.

    Same contract as fit_predict_xgb; "model_size" is the total number of tree
    nodes and "n_trees" the number of fitted trees.
    """
    lgb = _import_lgbm()
    X_tr, y_tr, X_va, y_va, X_te, y_te = _feature_matrices(split, mode)
    cfg = _resolve_params(LGBM_PARAMS, params, seed)
    model = _fit_lgbm(lgb, cfg, X_tr, y_tr, X_va, y_va, categorical_feature="auto")

    p_va = _finalise(_lgbm_predict(model, X_va), clip)
    p_te = _finalise(_lgbm_predict(model, X_te), clip)
    return _result(
        "LightGBM", y_va, p_va, y_te, p_te,
        model_size=_lgbm_size(model), n_features=int(X_tr.shape[1]),
        n_trees=_lgbm_trees(model),
        best_iteration=int(getattr(model, "best_iteration_", -1)),
        encoder=mode,
    )


# --------------------------------------------------------------------------- #
# LightGBM with native categorical ids
# --------------------------------------------------------------------------- #
def _native_frame(frame: pd.DataFrame, n_users: int, n_brands: int) -> pd.DataFrame:
    """Numeric features + raw uid/bid as pandas categoricals with shared levels.

    The category list is passed explicitly (0 .. n-1) so that train/valid/test
    share one code mapping; casting each frame on its own would silently assign
    different codes to the same id and corrupt the categorical splits.
    """
    filled = _fill_numeric(frame)  # reuse dataio's imputation for identical numerics
    numeric = list(NUMERIC_COLS) + ["price_missing", "brand_rating_number_missing"]
    out = filled[numeric].astype(np.float32).copy()
    uids = np.clip(filled["uid"].to_numpy(dtype=np.int64), 0, n_users - 1)
    bids = np.clip(filled["bid"].to_numpy(dtype=np.int64), 0, n_brands - 1)
    out["uid"] = pd.Categorical(uids, categories=np.arange(n_users))
    out["bid"] = pd.Categorical(bids, categories=np.arange(n_brands))
    return out


def fit_predict_lgbm_native(
    split: SplitData,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    clip: bool = True,
) -> dict:
    """LightGBM with native categorical handling of the raw user/brand ids.

    This is the control requested by the reviewers: the high-cardinality ids are
    not target encoded, they are passed as pandas categorical columns and split
    by LightGBM's native categorical algorithm (with the library defaults for
    cat_smooth / max_cat_threshold / min_data_per_group).  Everything else
    (features, trees, early stopping, metrics) is identical to fit_predict_lgbm.
    """
    lgb = _import_lgbm()
    n_users, n_brands = int(split.n_users), int(split.n_brands)
    X_tr = _native_frame(split.train, n_users, n_brands)
    X_va = _native_frame(split.valid, n_users, n_brands)
    X_te = _native_frame(split.test, n_users, n_brands)
    y_tr = split.train["rating"].to_numpy(dtype=np.float64)
    y_va = split.valid["rating"].to_numpy(dtype=np.float64)
    y_te = split.test["rating"].to_numpy(dtype=np.float64)

    cfg = _resolve_params(LGBM_PARAMS, params, seed)
    model = _fit_lgbm(lgb, cfg, X_tr, y_tr, X_va, y_va, categorical_feature=["uid", "bid"])

    p_va = _finalise(_lgbm_predict(model, X_va), clip)
    p_te = _finalise(_lgbm_predict(model, X_te), clip)
    return _result(
        "LightGBM-Native", y_va, p_va, y_te, p_te,
        model_size=_lgbm_size(model), n_features=int(X_tr.shape[1]),
        n_trees=_lgbm_trees(model),
        best_iteration=int(getattr(model, "best_iteration_", -1)),
        encoder="native-categorical",
    )


# --------------------------------------------------------------------------- #
# dispatcher used by experiments/run_main.py
# --------------------------------------------------------------------------- #
_GBDT_ALIASES: dict[str, Callable[..., dict]] = {
    "xgboost": fit_predict_xgb,
    "xgb": fit_predict_xgb,
    "lightgbm": fit_predict_lgbm,
    "lgbm": fit_predict_lgbm,
    "lightgbmnative": fit_predict_lgbm_native,
    "lgbmnative": fit_predict_lgbm_native,
}

GBDT_METHODS = ("XGBoost", "LightGBM", "LightGBM-Native")


def _alias_key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def fit_predict_gbdt(
    name: str,
    split: SplitData,
    mode: str = "target",
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    clip: bool = True,
) -> dict:
    """Dispatch to XGBoost / LightGBM / LightGBM-Native by method name.

    Accepted spellings are case-insensitive and ignore dashes/underscores, e.g.
    "LightGBM", "lightgbm", "lgbm", "LightGBM-Native" or "lgbm_native".
    """
    key = _alias_key(name)
    if key not in _GBDT_ALIASES:
        raise ValueError(f"unknown GBDT baseline {name!r}; expected one of {GBDT_METHODS}")
    fn = _GBDT_ALIASES[key]
    if fn is fit_predict_lgbm_native:
        return fn(split, seed=seed, params=params, clip=clip)
    return fn(split, mode=mode, seed=seed, params=params, clip=clip)
