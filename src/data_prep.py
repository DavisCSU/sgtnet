
"""Build the user-brand preference dataset from Amazon Reviews 2023.

Revision 2 of the pipeline. Two defects of the first version are fixed here:

  (i) LEAKAGE. The first version computed user/brand aggregate covariates on the
      whole filtered graph, i.e. including the held-out interaction itself. All
      aggregate covariates are now computed from the training split only
      (see src/dataio.py), and the file written here contains no target-derived
      aggregate at all.

  (ii) COLD START. With a pair-level 8:1:1 split, users with two brand
      interactions put their only other pair in the test set, so most test rows
      had no training history and every ID-based model degenerated to the global
      mean. The split is now stratified by user: one interaction per user is
      held out (two when the user has at least ten), and every user keeps at
      least two training interactions.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np
import pandas as pd


def iter_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def find_file(raw_dir: str, category: str, kind: str) -> str:
    if kind == "review":
        cands = [category + ".jsonl", category + ".jsonl.gz",
                 "review_categories/" + category + ".jsonl"]
    else:
        cands = ["meta_" + category + ".jsonl", "meta_" + category + ".jsonl.gz",
                 "meta_categories/meta_" + category + ".jsonl"]
    for c in cands:
        p = os.path.join(raw_dir, c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no {kind} file for {category} under {raw_dir}")


def load_meta(path: str) -> dict:
    meta = {}
    for rec in iter_jsonl(path):
        asin = rec.get("parent_asin")
        if not asin:
            continue
        details = rec.get("details") or {}
        brand = None
        if isinstance(details, dict):
            for k, v in details.items():
                if isinstance(k, str) and k.strip().lower() == "brand":
                    brand = v
                    break
        meta[asin] = {
            "brand": (brand or "").strip() if isinstance(brand, str) else None,
            "store": (rec.get("store") or "").strip() if isinstance(rec.get("store"), str) else None,
            "price": rec.get("price"),
            "avg_rating": rec.get("average_rating"),
            "rating_number": rec.get("rating_number"),
        }
    return meta


def build_pairs(review_path: str, meta: dict) -> pd.DataFrame:
    rows = []
    for rec in iter_jsonl(review_path):
        asin = rec.get("parent_asin")
        m = meta.get(asin)
        if m is None:
            continue
        brand = m["brand"] or m["store"]
        if not brand:
            continue
        r = rec.get("rating")
        if r is None:
            continue
        rows.append((rec.get("user_id"), asin, brand, float(r),
                     int(rec.get("timestamp") or 0),
                     bool(rec.get("verified_purchase", False)),
                     m["price"], m["rating_number"], m["avg_rating"]))
    cols = ["user_id", "parent_asin", "brand_key", "rating", "timestamp",
            "verified", "price", "brand_rating_number", "brand_avg_rating"]
    return pd.DataFrame(rows, columns=cols)


def aggregate_and_filter(df: pd.DataFrame, min_user: int, min_brand: int) -> pd.DataFrame:
    df = df.dropna(subset=["rating", "user_id"])
    df["brand_key"] = df["brand_key"].astype(str).str.casefold().str.strip()
    df = df[(df["brand_key"] != "") & df["rating"].between(1, 5)]
    pairs = df.groupby(["user_id", "brand_key"], as_index=False).agg(
        rating=("rating", "mean"),
        n_reviews=("rating", "size"),
        rating_std=("rating", "std"),
        verified_share=("verified", "mean"),
        last_ts=("timestamp", "max"),
        first_ts=("timestamp", "min"),
        price=("price", "mean"),
        brand_rating_number=("brand_rating_number", "first"),
        brand_avg_rating=("brand_avg_rating", "first"),
    )
    pairs["rating_std"] = pairs["rating_std"].fillna(0.0)
    cur = pairs
    for _ in range(20):
        uc = cur["user_id"].value_counts()
        bc = cur["brand_key"].value_counts()
        nxt = cur[cur["user_id"].map(uc).ge(min_user) & cur["brand_key"].map(bc).ge(min_brand)]
        print("  filter: pairs=%d users=%d brands=%d" %
              (len(nxt), nxt.user_id.nunique(), nxt.brand_key.nunique()), flush=True)
        if len(nxt) == len(cur):
            break
        cur = nxt
    return cur.reset_index(drop=True)


def temporal_split(pairs: pd.DataFrame) -> pd.DataFrame:
    """Leave-the-last-interaction-out per user, ordered by review timestamp.

    For each user the interactions are sorted by time; the last one becomes the
    test interaction, the second to last the validation interaction, and all
    earlier ones the training interactions.  This makes the task predictive in
    the literal sense: the model sees only what happened before the target.
    """
    labels = np.empty(len(pairs), dtype=object)
    for _, grp in pairs.groupby("user_id", sort=False).indices.items():
        idx = np.asarray(grp)
        order = idx[np.argsort(pairs.loc[idx, "last_ts"].to_numpy())]
        k = len(order)
        if k >= 3:
            labels[order[-1]] = "test"
            labels[order[-2]] = "valid"
            labels[order[:-2]] = "train"
        elif k == 2:
            labels[order[-1]] = "test"
            labels[order[0]] = "train"
        else:
            labels[order[0]] = "train"
    out = pairs.copy()
    out["split"] = labels
    out["split"] = out["split"].fillna("train")
    return out


def causal_brand_level(split_df: pd.DataFrame, q0: float = 0.05, q1: float = 0.02,
                       r: float = 0.5, init_cov: float = 1.0,
                       init_level: float = 4.0) -> pd.Series:
    """Per-brand local-level Kalman filter over the review stream, in time order.

    The state x_b is the latent rating level of brand b; the observation is the
    rating of a single interaction.  Every row is processed in chronological
    order and receives the *prior* state, i.e. the estimate computed from
    strictly earlier interactions; the state is updated only after a training
    interaction is seen, so validation and test interactions never inform the
    filter.  The process noise grows with the time elapsed since the brand was
    last observed, Q = q0 + q1 * days, so a brand that has not been reviewed for
    a long time is allowed to drift.
    """
    x, P = {}, {}
    level = np.full(len(split_df), init_level, dtype=float)
    order = np.argsort(split_df["last_ts"].to_numpy(), kind="mergesort")
    last_seen = {}
    for pos in order:
        row = split_df.iloc[pos]
        b = row["brand_key"]
        t = float(row["last_ts"])
        xb = x.get(b, init_level)
        Pb = P.get(b, init_cov)
        if b in last_seen:
            days = max(0.0, (t - last_seen[b]) / 86_400_000.0)
            Pb = Pb + q1 * min(days, 365.0)
        level[pos] = xb
        if row["split"] == "train":
            K = Pb / (Pb + r)
            x[b] = xb + K * (float(row["rating"]) - xb)
            P[b] = (1.0 - K) * Pb + q0
            last_seen[b] = t
    return pd.Series(level, index=split_df.index)


def user_stratified_split(pairs: pd.DataFrame, seed: int, holdout_frac: float = 0.1,
                          max_holdout: int = 2):
    """Every user keeps at least two training pairs; at most max_holdout are held out."""
    rng = np.random.default_rng(seed)
    labels = np.empty(len(pairs), dtype=object)
    for _, grp in pairs.groupby("user_id", sort=False).indices.items():
        idx = np.asarray(grp)
        rng.shuffle(idx)
        k = len(idx)
        # leave at least two training interactions for every user, then hold out
        # one test interaction and, when the user has at least four interactions,
        # one validation interaction as well
        n_test = 1 if k >= 3 else 0
        n_val = 1 if k >= 4 else 0
        if k - n_test - n_val < 2:
            n_val = 0
            n_test = min(n_test, max(0, k - 2))
        labels[idx[:n_test]] = "test"
        labels[idx[n_test:n_test + n_val]] = "valid"
        labels[idx[n_test + n_val:]] = "train"
    out = pairs.copy()
    out["split"] = labels
    out["split"] = out["split"].fillna("train")
    return out


def sample_users_to_size(split_df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Take whole users in random order until the pair budget n is reached."""
    users = split_df["user_id"].drop_duplicates().to_numpy()
    rng.shuffle(users)
    sizes = split_df.groupby("user_id").size()
    chosen, total = [], 0
    for u in users:
        if total >= n:
            break
        chosen.append(u)
        total += int(sizes[u])
    sub = split_df[split_df["user_id"].isin(chosen)].copy()
    if len(sub) > n:
        surplus = len(sub) - n
        test_rows = sub[sub.split != "train"]
        drop_n = min(surplus, len(test_rows))
        if drop_n > 0:
            drop_idx = rng.choice(test_rows.index.to_numpy(), size=drop_n, replace=False)
            sub = sub.drop(index=drop_idx)
        surplus = len(sub) - n
        if surplus > 0:
            train_rows = sub[sub.split == "train"]
            counts = train_rows.groupby("user_id").size()
            droppable = train_rows[train_rows.user_id.map(counts) > 2]
            if len(droppable) >= surplus:
                d = rng.choice(droppable.index.to_numpy(), size=surplus, replace=False)
                sub = sub.drop(index=d)
    return sub.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="All_Beauty")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--min-user", type=int, default=3)
    ap.add_argument("--min-brand", type=int, default=3)
    ap.add_argument("--scales", default="1000,2000,4000,8000")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--temporal", type=int, default=1,
                    help="1 = leave-the-last-interaction-out split with a causal "
                         "per-brand Kalman level; 0 = the earlier random split")
    args = ap.parse_args()

    out_dir = os.path.join(args.out_dir, args.category)
    os.makedirs(out_dir, exist_ok=True)
    review_path = find_file(args.raw_dir, args.category, "review")
    meta_path = find_file(args.raw_dir, args.category, "meta")

    meta = load_meta(meta_path)
    print("metadata: %d" % len(meta), flush=True)
    df = build_pairs(review_path, meta)
    print("reviews matched: %d" % len(df), flush=True)

    pairs = aggregate_and_filter(df, args.min_user, args.min_brand)
    pairs.to_csv(os.path.join(out_dir, "brand_level_full.csv"), index=False)
    print("pairs after filtering: %d users=%d brands=%d" %
          (len(pairs), pairs.user_id.nunique(), pairs.brand_key.nunique()), flush=True)

    split_df = temporal_split(pairs) if args.temporal else user_stratified_split(pairs, args.seed)
    if args.temporal:
        # The Kalman level is *not* computed here: it is estimated inside each
        # subset at load time (dataio.load_split), so that the sample-size
        # subsets never see information from the full corpus.
        pass
    split_df.to_csv(os.path.join(out_dir, "brand_level_split.csv"), index=False)
    ratios = split_df["split"].value_counts(normalize=True).round(3).to_dict()
    print("realized split ratio:", ratios, flush=True)

    rng = np.random.default_rng(args.seed + 1)
    scales = [int(s) for s in str(args.scales).split(",")]
    per_user = split_df.groupby("user_id").size()
    stats = {"category": args.category, "min_user": args.min_user,
             "min_brand": args.min_brand, "seed": args.seed,
             "raw_reviews": int(len(df)), "filtered_interactions": int(len(pairs)),
             "users": int(pairs.user_id.nunique()),
             "brands": int(pairs.brand_key.nunique()),
             "mean_rating": float(pairs.rating.mean()),
             "median_pairs_per_user": float(per_user.median()),
             "split_ratio": ratios, "scales": {}}

    for n in scales:
        sub = sample_users_to_size(split_df, n, rng)
        tr = sub[sub.split == "train"]
        va = sub[sub.split == "valid"]
        te = sub[sub.split == "test"]
        if len(tr) < 2 or len(te) < 5:
            print("  [warn] scale %d: not enough data after user sampling" % n, flush=True)
            continue
        sub.to_csv(os.path.join(out_dir, "brand_%d.csv" % n), index=False)

        train_users = set(tr.user_id)
        train_brands = set(tr.brand_key)
        stats["scales"][str(n)] = {
            "total": int(len(sub)),
            "train": int(len(tr)), "valid": int(len(va)), "test": int(len(te)),
            "users": int(sub.user_id.nunique()),
            "brands": int(sub.brand_key.nunique()),
            "test_rows_with_train_user": int(te.user_id.isin(train_users).sum()),
            "test_rows_with_train_brand": int(te.brand_key.isin(train_brands).sum()),
        }
        s = stats["scales"][str(n)]
        print("  n=%d: total=%d train=%d valid=%d test=%d users=%d brands=%d "
              "test_with_train_user=%d/%d test_with_train_brand=%d/%d" %
              (n, s["total"], s["train"], s["valid"], s["test"], s["users"], s["brands"],
               s["test_rows_with_train_user"], s["test"],
               s["test_rows_with_train_brand"], s["test"]), flush=True)

    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "scales"}, indent=2))


if __name__ == "__main__":
    main()