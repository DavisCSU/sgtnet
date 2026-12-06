
"""Dataset loading, identifier encoding and tabular features.

All aggregate covariates are computed from the TRAINING split only and then
mapped onto validation and test, so that no statistic of a held-out interaction
enters its own features.  Attributes that describe the target itself (the number
of reviews aggregated into the pair, the standard deviation of those reviews,
the verified-purchase share) are deliberately NOT used as features: they are part
of the target definition and would leak the label.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

SHRINK = 10.0


@dataclass
class SplitData:
    category: str
    scale: int
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    n_users: int
    n_brands: int
    rating_mean: float
    rating_std: float

    def summary(self) -> dict:
        return {
            "category": self.category, "scale": self.scale,
            "n_train": int(len(self.train)), "n_valid": int(len(self.valid)),
            "n_test": int(len(self.test)), "n_users": self.n_users,
            "n_brands": self.n_brands,
            "mean": round(float(self.rating_mean), 4),
            "std": round(float(self.rating_std), 4),
        }


NUMERIC_COLS = [
    "price", "brand_rating_number", "brand_avg_rating",
    "user_activity", "brand_popularity", "user_mean_rating", "brand_mean_rating",
    "brand_kf_level",
]

COV_COLS = NUMERIC_COLS


def covariates(split, use_kf_level: bool = True) -> tuple:
    """Standardised covariate matrices (train statistics) for the neural models."""
    cols = list(COV_COLS)
    if not use_kf_level:
        cols = [c for c in cols if c != "brand_kf_level"]
    tr = _fill_numeric(split.train)
    va = _fill_numeric(split.valid)
    te = _fill_numeric(split.test)
    mu = tr[cols].mean()
    sd = tr[cols].std(ddof=0).replace(0.0, 1.0)
    out = []
    for f in (tr, va, te):
        z = (f[cols] - mu) / sd
        out.append(z.to_numpy(dtype=np.float32))
    return tuple(out)


def kf_level_frames(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame,
                    q0: float = 0.05, q1: float = 0.02, r: float = 0.5,
                    p0: float = 1.0, cap: float = 365.0,
                    init_level: float = 4.0) -> tuple:
    """Causal per-brand Kalman level, computed from *this split's* training rows.

    The three frames are concatenated, sorted by review timestamp and scanned
    once.  Every row receives the prior estimate (the level built from strictly
    earlier training interactions of the same brand); only training rows update
    the state.  Computing the level inside the split, rather than from the full
    corpus, keeps the sample-size experiments honest: a 1,000-interaction subset
    estimates its brand states from those 1,000 interactions and from nothing
    else.
    """
    frames = []
    for name, f in (("train", train), ("valid", valid), ("test", test)):
        g = f.copy()
        g["__src"] = name
        frames.append(g)
    allrows = pd.concat(frames, ignore_index=True)
    ts = allrows["last_ts"].to_numpy(dtype=float)
    rating = allrows["rating"].to_numpy(dtype=float)
    brand = allrows["brand_key"].to_numpy()
    is_train = (allrows["__src"] == "train").to_numpy()
    order = np.argsort(ts, kind="mergesort")

    level = np.full(len(allrows), float(init_level), dtype=float)
    x, P, last = {}, {}, {}
    for i in order:
        b = brand[i]
        t = float(ts[i])
        xb = x.get(b, init_level)
        Pb = P.get(b, p0)
        if b in last:
            days = max(0.0, (t - last[b]) / 86_400_000.0)
            Pb = Pb + q1 * min(days, cap)
        level[i] = xb
        if is_train[i]:
            K = Pb / (Pb + r)
            x[b] = xb + K * (rating[i] - xb)
            P[b] = (1.0 - K) * Pb + q0
            last[b] = t

    allrows["brand_kf_level"] = level
    out = []
    for name, f in (("train", train), ("valid", valid), ("test", test)):
        g = allrows[allrows["__src"] == name].drop(columns="__src")
        g.index = f.index
        out.append(g)
    return tuple(out)


def with_kf_level(split, q0: float = 0.05, q1: float = 0.02, r: float = 0.5,
                  p0: float = 1.0, cap: float = 365.0):
    """Return a copy of the split whose Kalman level is recomputed in-split."""
    import dataclasses
    tr, va, te = kf_level_frames(split.train, split.valid, split.test,
                                 q0=q0, q1=q1, r=r, p0=p0, cap=cap)
    return dataclasses.replace(split, train=tr, valid=va, test=te)


def _attach_train_statistics(train: pd.DataFrame, others: list[pd.DataFrame]):
    """Shrunk user/brand means and activity counts, estimated on train only."""
    mu = float(train["rating"].mean())
    ucnt = train.groupby("user_id").size()
    bcnt = train.groupby("brand_key").size()
    usum = train.groupby("user_id")["rating"].sum()
    bsum = train.groupby("brand_key")["rating"].sum()

    def stats_for(df):
        n_u = df["user_id"].map(ucnt).fillna(0.0)
        n_b = df["brand_key"].map(bcnt).fillna(0.0)
        m_u = ((df["user_id"].map(usum).fillna(0.0) + SHRINK * mu) / (n_u + SHRINK))
        m_b = ((df["brand_key"].map(bsum).fillna(0.0) + SHRINK * mu) / (n_b + SHRINK))
        out = df.copy()
        out["user_activity"] = n_u.astype(float)
        out["brand_popularity"] = n_b.astype(float)
        out["user_mean_rating"] = m_u.astype(float)
        out["brand_mean_rating"] = m_b.astype(float)
        return out

    return stats_for, others


def load_split(category: str, scale: int, data_dir: str = "data/processed") -> SplitData:
    path = os.path.join(data_dir, category, "brand_%d.csv" % scale)
    if not os.path.exists(path):
        raise FileNotFoundError("%s not found: run src.data_prep first" % path)
    df = pd.read_csv(path)
    for c in ("user_id", "brand_key"):
        df[c] = df[c].astype(str)
    df["rating"] = df["rating"].astype(float)

    train = df[df.split == "train"].reset_index(drop=True)
    valid = df[df.split == "valid"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)

    stats_for, _ = _attach_train_statistics(train, [valid, test])
    train, valid, test = stats_for(train), stats_for(valid), stats_for(test)

    users = pd.Index(train["user_id"].unique())
    brands = pd.Index(train["brand_key"].unique())
    u_map = {u: i + 1 for i, u in enumerate(users)}
    b_map = {b: i + 1 for i, b in enumerate(brands)}

    def encode(frame):
        f = frame.copy()
        f["uid"] = f["user_id"].map(u_map).fillna(0).astype(np.int64)
        f["bid"] = f["brand_key"].map(b_map).fillna(0).astype(np.int64)
        return f

    train, valid, test = encode(train), encode(valid), encode(test)

    # The Kalman level is estimated inside this subset, from its own training
    # rows only, so that a 1,000-interaction subset cannot borrow information
    # from the rest of the corpus.  Neural models may recompute it with tuned
    # parameters (see train.with_kf_level); tree models use this column as is.
    level_tr, level_va, level_te = kf_level_frames(train, valid, test)
    train = level_tr
    valid = level_va
    test = level_te

    return SplitData(
        category=category, scale=scale,
        train=train, valid=valid, test=test,
        n_users=len(u_map) + 1, n_brands=len(b_map) + 1,
        rating_mean=float(train.rating.mean()),
        rating_std=float(train.rating.std(ddof=0)) or 1.0,
    )


def _fill_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in NUMERIC_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["price_missing"] = out["price"].isna().astype(float)
    out["brand_rating_number_missing"] = out["brand_rating_number"].isna().astype(float)
    med = out[NUMERIC_COLS].median(numeric_only=True)
    out[NUMERIC_COLS] = out[NUMERIC_COLS].fillna(med).fillna(0.0)
    return out


def target_encode(train: pd.DataFrame, frames, col: str, n_splits: int = 5,
                  seed: int = 0, smoothing: float = 10.0):
    """Out-of-fold target encoding of a high-cardinality identifier."""
    rng = np.random.default_rng(seed)
    n = len(train)
    folds = np.zeros(n, dtype=int)
    order = rng.permutation(n)
    for k in range(n_splits):
        folds[order[k::n_splits]] = k

    prior = float(train["rating"].mean())
    train_enc = np.full(n, prior, dtype=float)
    for k in range(n_splits):
        m = folds == k
        other = train.loc[~m]
        agg = other.groupby(col)["rating"].agg(["mean", "count"])
        enc = (agg["mean"] * agg["count"] + prior * smoothing) / (agg["count"] + smoothing)
        train_enc[m] = pd.Series(train.loc[m, col]).map(enc).fillna(prior).to_numpy()

    full = train.groupby(col)["rating"].agg(["mean", "count"])
    full_enc = (full["mean"] * full["count"] + prior * smoothing) / (full["count"] + smoothing)

    outs = []
    for f in frames:
        outs.append(pd.Series(f[col]).map(full_enc).fillna(prior).to_numpy(dtype=float))
    return train_enc, outs


def build_tabular_features(split: SplitData, mode: str = "target"):
    """Return (X_train, y_train, X_valid, y_valid, X_test, y_test).

    mode="target" : out-of-fold target encoding of the identifiers + covariates
    mode="onehot" : sparse one-hot identifiers + covariates
    """
    tr = _fill_numeric(split.train)
    va = _fill_numeric(split.valid)
    te = _fill_numeric(split.test)

    if mode == "target":
        u_tr, (u_va, u_te) = target_encode(tr, [va, te], "user_id")
        b_tr, (b_va, b_te) = target_encode(tr, [va, te], "brand_key")
        cols = NUMERIC_COLS + ["price_missing", "brand_rating_number_missing"]
        X_tr = np.column_stack([tr[cols].to_numpy(dtype=np.float32), u_tr, b_tr])
        X_va = np.column_stack([va[cols].to_numpy(dtype=np.float32), u_va, b_va])
        X_te = np.column_stack([te[cols].to_numpy(dtype=np.float32), u_te, b_te])
    elif mode == "onehot":
        from scipy import sparse
        n_u, n_b = split.n_users, split.n_brands
        cols = NUMERIC_COLS + ["price_missing", "brand_rating_number_missing"]

        def block(df):
            rows = np.arange(len(df))
            U = sparse.csr_matrix((np.ones(len(df)), (rows, df["uid"].to_numpy())), shape=(len(df), n_u))
            B = sparse.csr_matrix((np.ones(len(df)), (rows, df["bid"].to_numpy())), shape=(len(df), n_b))
            N = sparse.csr_matrix(df[cols].to_numpy(dtype=np.float32))
            return sparse.hstack([N, U, B]).tocsr()

        return (block(tr), tr.rating.to_numpy(), block(va), va.rating.to_numpy(),
                block(te), te.rating.to_numpy())
    else:
        raise ValueError("unknown mode: " + str(mode))

    return (X_tr.astype(np.float32), tr.rating.to_numpy(dtype=np.float32),
            X_va.astype(np.float32), va.rating.to_numpy(dtype=np.float32),
            X_te.astype(np.float32), te.rating.to_numpy(dtype=np.float32))


def inject_rating_noise(df: pd.DataFrame, rho: float, seed: int, max_shift: int = 2) -> pd.DataFrame:
    """Shift a fraction rho of the training ratings by a non-zero integer."""
    out = df.copy()
    if rho <= 0:
        return out
    rng = np.random.default_rng(seed)
    n = len(out)
    mask = rng.random(n) < rho
    idx = np.flatnonzero(mask)
    shifts = rng.integers(-max_shift, max_shift + 1, size=len(idx))
    shifts[shifts == 0] = 1
    vals = np.clip(np.round(out["rating"].to_numpy()[idx] + shifts), 1, 5)
    out.loc[out.index[idx], "rating"] = vals
    return out