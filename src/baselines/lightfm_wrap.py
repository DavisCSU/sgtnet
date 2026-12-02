"""LightFM baseline (Kula, RecSys 2015) for explicit rating prediction.

LightFM is a hybrid matrix-factorisation model whose latent vectors are the sum
of per-id and per-feature embeddings.  This wrapper uses it in its pure
collaborative form (no side features) with the squared-error "regression" loss,
which is the setting that matches the MSE objective of SGTNet and of the other
baselines.

Because LightFM has no built-in early stopping, the wrapper trains one epoch at
a time and keeps the predictions of the epoch with the best validation RMSE
(patience PATIENCE, at most MAX_EPOCHS epochs), which reproduces the same
"select on validation, report on test" protocol as the neural and tree models.

Ratings are rescaled to [0, 1] for training ((r - 1) / 4) because the regression
loss is most stable on that range, and predictions are mapped back to [1, 5]
(1 + 4 * y) and clipped before the metrics are computed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if __package__ and "." in __package__:
    from ..utils import regression_metrics
else:  # pragma: no cover - flat sys.path / direct script execution
    from utils import regression_metrics  # type: ignore

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..dataio import SplitData

__all__ = ["build_interaction_matrix", "fit_predict_lightfm"]

RATING_MIN = 1.0
RATING_MAX = 5.0
RATING_SPAN = RATING_MAX - RATING_MIN      # 4.0

MAX_EPOCHS = 30
PATIENCE = 10
PREDICT_BATCH = 65536


# --------------------------------------------------------------------------- #
# optional dependency
# --------------------------------------------------------------------------- #
def _import_lightfm():
    """Import lightfm, turning any import problem into a clear RuntimeError."""
    try:
        from lightfm import LightFM
    except Exception as exc:  # ImportError, or a missing C extension / libomp
        raise RuntimeError(
            "LightFM is required for fit_predict_lightfm but could not be imported "
            f"({type(exc).__name__}: {exc}). Install it with: pip install lightfm "
            "(a C/C++ toolchain is needed on platforms without prebuilt wheels)."
        ) from exc
    return LightFM


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def build_interaction_matrix(split: "SplitData"):
    """CSR (n_users x n_brands) matrix of the training ratings, scaled to [0, 1].

    Duplicate (uid, bid) pairs are averaged instead of summed, so the matrix
    stays on the rating scale and a user who reviewed a brand twice does not get
    a target of 2.0.
    """
    from scipy.sparse import csr_matrix

    train = split.train
    grouped = train.groupby(["uid", "bid"], sort=False)["rating"].mean().reset_index()
    rows = grouped["uid"].to_numpy(dtype=np.int64)
    cols = grouped["bid"].to_numpy(dtype=np.int64)
    values = (grouped["rating"].to_numpy(dtype=np.float64) - RATING_MIN) / RATING_SPAN
    values = np.clip(values, 0.0, 1.0)
    return csr_matrix(
        (values.astype(np.float32), (rows, cols)),
        shape=(int(split.n_users), int(split.n_brands)),
    )


def _id_arrays(frame, n_users: int, n_brands: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(uid, bid, rating) of a split with ids clipped into the matrix shape."""
    uids = np.clip(np.asarray(frame["uid"].to_numpy(), dtype=np.int64), 0, n_users - 1)
    bids = np.clip(np.asarray(frame["bid"].to_numpy(), dtype=np.int64), 0, n_brands - 1)
    ratings = np.asarray(frame["rating"].to_numpy(), dtype=np.float64)
    return uids, bids, ratings


def _predict_pairs(
    model,
    uids: np.ndarray,
    bids: np.ndarray,
    num_threads: int,
    clip: bool = True,
) -> np.ndarray:
    """Point-wise predictions, denormalised back to the [1, 5] scale."""
    if uids.size == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(uids.size, dtype=np.float64)
    for start in range(0, uids.size, PREDICT_BATCH):
        stop = start + PREDICT_BATCH
        raw = model.predict(
            uids[start:stop].astype(np.int32),
            bids[start:stop].astype(np.int32),
            num_threads=int(num_threads),
        )
        out[start:stop] = np.asarray(raw, dtype=np.float64)
    out = RATING_MIN + RATING_SPAN * out
    return np.clip(out, RATING_MIN, RATING_MAX) if clip else out


def _lightfm_size(model, n_users: int, n_brands: int, no_components: int) -> int:
    """Number of free parameters (id embeddings + biases; no side features)."""
    try:
        return int(
            model.user_embeddings.size
            + model.item_embeddings.size
            + model.user_biases.size
            + model.item_biases.size
        )
    except AttributeError:  # pragma: no cover - very old lightfm
        return int((n_users + n_brands) * (no_components + 1))


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def fit_predict_lightfm(
    split: "SplitData",
    seed: int = 0,
    no_components: int = 16,
    epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    learning_rate: float = 0.05,
    item_alpha: float = 1e-6,
    user_alpha: float = 1e-6,
    num_threads: int = 1,
    clip: bool = True,
    verbose: bool = False,
) -> dict:
    """Fit LightFM (loss="regression") and return valid/test metrics.

    Parameters
    ----------
    split:
        Shared src.dataio.SplitData; interactions come from split.train only.
    seed:
        LightFM random_state.  Combined with num_threads=1 this makes the run
        deterministic.
    no_components:
        Latent dimensionality (16 everywhere, for parity with SGTNet's dim).
    epochs, patience:
        Maximum epochs and early-stopping patience on validation RMSE.
    learning_rate, item_alpha, user_alpha:
        LightFM SGD / L2 hyper-parameters.
    clip:
        Clip the denormalised predictions to [1, 5] (default True).
    verbose:
        Forwarded to LightFM's fit_partial.

    Returns
    -------
    dict with "test"/"valid" (regression_metrics), "model_size" (parameters),
    plus "method", "best_epoch", "epochs_trained" and "n_components".
    """
    LightFM = _import_lightfm()

    n_users, n_brands = int(split.n_users), int(split.n_brands)
    interactions = build_interaction_matrix(split)
    va_u, va_b, va_y = _id_arrays(split.valid, n_users, n_brands)
    te_u, te_b, te_y = _id_arrays(split.test, n_users, n_brands)

    model = LightFM(
        loss="regression",
        no_components=int(no_components),
        learning_rate=float(learning_rate),
        item_alpha=float(item_alpha),
        user_alpha=float(user_alpha),
        random_state=int(seed),
    )

    best_rmse = float("inf")
    best_valid = np.zeros(0, dtype=np.float64)
    best_test = np.zeros(0, dtype=np.float64)
    best_epoch = 0
    bad_epochs = 0
    epochs = max(1, int(epochs))

    for epoch in range(1, epochs + 1):
        model.fit_partial(
            interactions,
            epochs=1,
            num_threads=int(num_threads),
            verbose=bool(verbose),
        )
        p_valid = _predict_pairs(model, va_u, va_b, num_threads, clip=clip)
        rmse = float(np.sqrt(np.mean((p_valid - va_y) ** 2)))
        if rmse < best_rmse - 1e-9:
            best_rmse = rmse
            best_valid = p_valid
            best_test = _predict_pairs(model, te_u, te_b, num_threads, clip=clip)
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience > 0 and bad_epochs >= int(patience):
                break

    if best_epoch == 0:  # no epoch improved on +inf, cannot happen, but be safe
        best_valid = _predict_pairs(model, va_u, va_b, num_threads, clip=clip)  # pragma: no cover
        best_test = _predict_pairs(model, te_u, te_b, num_threads, clip=clip)   # pragma: no cover
        best_epoch = epochs                                                     # pragma: no cover

    return {
        "method": "LightFM",
        "test": regression_metrics(te_y, best_test),
        "valid": regression_metrics(va_y, best_valid),
        "model_size": _lightfm_size(model, n_users, n_brands, int(no_components)),
        "n_components": int(no_components),
        "best_epoch": int(best_epoch),
        "epochs_trained": int(epoch),
        "loss": "regression",
    }
