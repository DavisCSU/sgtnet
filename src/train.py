
"""Single-run training / evaluation engine shared by every experiment.

Usage
-----
    python -m src.train --method SGTNet --scale 4000 --seed 42
    python -m src.train --method LightGBM --scale 4000 --seed 42
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .dataio import (SplitData, load_split, inject_rating_noise, covariates, COV_COLS,
                     with_kf_level)
from .metrics import regression_metrics
from .optim import build_optimizer, is_custom
from .utils import RunSpec, set_seed, get_device, save_run, count_parameters

TORCH_METHODS = {"SGTNet", "NCF", "SKP", "Sparse", "SE", "CA", "CBAM", "TA", "MHA", "NoAttn", "SMA", "WMA", "KFBrand", "KFGDA", "GDA", "TPO", "SGTNet-noTPO",
                 "DNN", "DeepFM", "xDeepFM", "MF", "LightGCN"}
TABULAR_METHODS = {"XGBoost", "LightGBM", "LightGBM-native"}
OTHER_METHODS = {"LightFM"}


@dataclass
class TrainConfig:
    dim: int = 16
    hidden: tuple = (64, 32)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-5
    optimizer: str = "TPO"
    population: int = 5
    sigma: float = 1e-3
    pop_every: int = 1
    trust: float = 0.05
    tpo_local: str = "adam"
    tpo_mode: str = "linesearch"
    betas: tuple = (0.9, 0.99)
    score_min: float = 1.0
    score_max: float = 5.0
    sparsity: float = 0.5
    process_noise: float = 0.01
    observation_noise: float = 0.1
    init_cov: float = 10.0
    ema_decay: float = 0.95
    skp_writeback: str = "additive"
    kf_beta: float = 0.0
    kf_freeze: int = 0
    kf_gain: int = 0
    kf_q0: float = 0.05
    kf_q1: float = 0.02
    kf_R: float = 0.5
    kf_P0: float = 1.0
    kf_cap: float = 365.0
    step_scales: tuple = (0.5, 0.75, 1.0, 1.5, 2.0)
    kf_q: float = 0.01
    kf_r: float = 0.1
    kf_p0: float = 1.0
    kf_target: str = "emb"
    freeze_brand_emb: int = 0
    freeze_user_emb: int = 0
    gate_threshold: float = 0.5
    gate_alpha: float = 0.1
    gda_variant: str = "safe"
    use_covariates: int = 0
    kf_level: int = 1
    torch_threads: int = 4


def _tensor_frame(df: pd.DataFrame, device):
    uid = torch.as_tensor(df["uid"].to_numpy(), dtype=torch.long, device=device)
    bid = torch.as_tensor(df["bid"].to_numpy(), dtype=torch.long, device=device)
    y = torch.as_tensor(df["rating"].to_numpy(), dtype=torch.float32, device=device)
    return uid, bid, y


def make_model(method: str, split: SplitData, cfg: TrainConfig, seed: int):
    from .models.sgtnet import SGTNet
    skp_kwargs = dict(sparsity=cfg.sparsity, process_noise=cfg.process_noise,
                      observation_noise=cfg.observation_noise,
                      init_cov=cfg.init_cov, ema_decay=cfg.ema_decay,
                      writeback=cfg.skp_writeback,
                      beta_init=cfg.kf_beta, freeze_beta=bool(cfg.kf_freeze))
    gda_kwargs = dict(gate_threshold=cfg.gate_threshold, alpha=cfg.gate_alpha,
                      variant=cfg.gda_variant)

    n_cov = (len(COV_COLS) if getattr(cfg, "kf_level", 1)
             else len(COV_COLS) - 1) if cfg.use_covariates else 0
    if method in {"SGTNet", "TPO"}:
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=True, brand_branch="linear", n_cov=n_cov,
                      gda_kwargs=gda_kwargs, skp_kwargs=skp_kwargs)
    if method == "SGTNet-noTPO":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False, brand_branch="kf_brand", n_cov=n_cov,
                      gda_kwargs=gda_kwargs, skp_kwargs=skp_kwargs)
    if method == "KFGDA":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=True, brand_branch="kf_brand", n_cov=n_cov,
                      gda_kwargs=gda_kwargs, skp_kwargs=skp_kwargs)
    if method == "NCF":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False, brand_branch="linear", n_cov=n_cov)
    if method == "KFBrand":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False, brand_branch="kf_brand", n_cov=n_cov,
                      skp_kwargs=skp_kwargs)
    if method == "Sparse":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False, brand_branch="sparse", n_cov=n_cov,
                      skp_kwargs={"sparsity": cfg.sparsity})
    if method in {"SMA", "WMA"}:
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False,
                      brand_branch=method.lower(), n_cov=n_cov,
                      skp_kwargs=skp_kwargs)
    if method == "SKP":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=False, brand_branch="skp", n_cov=n_cov,
                      skp_kwargs=skp_kwargs)
    if method in {"SE", "CA", "CBAM", "TA", "MHA", "NoAttn"}:
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=True, brand_branch="linear", n_cov=n_cov,
                      user_attn={"SE": "se", "CA": "ca", "CBAM": "cbam", "TA": "ta",
                                 "MHA": "mha", "NoAttn": "none"}[method])
    if method == "GDA":
        return SGTNet(split.n_users, split.n_brands, dim=cfg.dim, hidden=cfg.hidden,
                      dropout=cfg.dropout, use_gda=True, brand_branch="linear", n_cov=n_cov,
                      gda_kwargs=gda_kwargs)
    try:
        from .baselines import build_torch_model
    except ImportError as exc:  # baseline implementations are not distributed here
        raise SystemExit(
            f"method {method!r} needs the baseline implementations, which are not "
            "distributed with this repository"
        ) from exc
    # the factory also installs the propagation graph for LightGCN
    return build_torch_model(method, split, dim=cfg.dim, hidden=cfg.hidden,
                             dropout=cfg.dropout, n_cov=n_cov)


class _BranchGain:
    """Per-brand Kalman gain applied to the gradient of the brand embedding.

    Each brand carries a scalar variance P_b.  After every iteration in which the
    brand occurs, P_b is predicted (P+Q), the gain K_b = P/(P+R) scales the
    gradient of that embedding row, and the variance is updated as (1-K)P.  A
    brand observed many times therefore has a small gain and a stable
    representation, while a brand observed once or twice keeps a gain close to
    one and can still move.  The scaling acts on the update, not on the feature,
    so it cannot be absorbed by a downstream linear layer.
    """

    def __init__(self, n_brands: int, process_noise: float = 0.01,
                 observation_noise: float = 0.1, init_cov: float = 1.0):
        self.n = int(n_brands)
        self.q = float(process_noise)
        self.r = float(observation_noise)
        self.p0 = float(init_cov)
        self.P = None

    @torch.no_grad()
    def gains(self, bid: torch.Tensor):
        """Return the brand ids and their current Kalman gains (no update)."""
        if self.P is None:
            return None, None
        uniq = torch.unique(bid)
        P = self.P[uniq] + self.q
        return uniq, P / (P + self.r)

    @torch.no_grad()
    def commit(self, uniq, K) -> None:
        self.P[uniq] = (1.0 - K) * (self.P[uniq] + self.q)

    @torch.no_grad()
    def blend(self, emb: torch.nn.Embedding, uniq, K, pre) -> None:
        """Keep only a fraction K_b of the step taken by the optimizer for brand b."""
        post = emb.weight[uniq]
        if pre.dim() == 1:
            emb.weight[uniq] = pre + K * (post.squeeze(-1) - pre)
        else:
            emb.weight[uniq] = pre + K.unsqueeze(-1) * (post - pre)


def _evaluate(model, df: pd.DataFrame, device, cfg: TrainConfig,
              cov: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    model.eval()
    with torch.no_grad():
        uid, bid, y = _tensor_frame(df, device)
        preds = []
        for i in range(0, len(uid), 4096):
            sl = slice(i, i + 4096)
            if cov is not None:
                c = torch.as_tensor(cov[sl], dtype=torch.float32, device=device)
                out = model(uid[sl], bid[sl], c)
            else:
                out = model(uid[sl], bid[sl])
            preds.append(out.detach().cpu())
        pred = torch.cat(preds).numpy().astype(np.float64)
    return regression_metrics(df["rating"].to_numpy(), pred), pred


def train_torch(model, split: SplitData, cfg: TrainConfig, seed: int,
                noise_rho: float = 0.0) -> dict:
    device = next(model.parameters()).device
    train_df = inject_rating_noise(split.train, noise_rho, seed) if noise_rho > 0 else split.train

    opt = build_optimizer(cfg.optimizer, model, lr=cfg.lr,
                          weight_decay=cfg.weight_decay,
                          max_steps=cfg.epochs * max(1, len(train_df) // cfg.batch_size + 1),
                          population=cfg.population, sigma=cfg.sigma,
                          pop_every=cfg.pop_every, betas=cfg.betas, trust=cfg.trust,
                          local=cfg.tpo_local, mode=cfg.tpo_mode,
                          step_scales=tuple(cfg.step_scales))
    criterion = nn.MSELoss()

    n = len(train_df)
    bs = min(cfg.batch_size, n)
    steps_per_epoch = max(1, n // bs)
    drop_last = n > bs

    gain_ctrl = None
    if getattr(cfg, "kf_gain", 0) and hasattr(model, "brand_emb"):
        gain_ctrl = _BranchGain(model.brand_emb.weight.shape[0],
                                process_noise=cfg.kf_q, observation_noise=cfg.kf_r,
                                init_cov=cfg.kf_p0)
        gain_ctrl.P = torch.full((model.brand_emb.weight.shape[0],), float(cfg.kf_p0),
                                 device=model.brand_emb.weight.device)
    use_cov = (bool(getattr(cfg, "use_covariates", 0)) and len(COV_COLS) > 0
               and getattr(model, "n_cov", 0) > 0)
    if use_cov:
        if getattr(cfg, "kf_level", 1):
            split = with_kf_level(split, q0=cfg.kf_q0, q1=cfg.kf_q1, r=cfg.kf_R,
                                  p0=cfg.kf_P0, cap=cfg.kf_cap)
        cov_tr, cov_va, cov_te = covariates(split, bool(getattr(cfg, "kf_level", 1)))
    train_t = torch.as_tensor(train_df["uid"].to_numpy(), dtype=torch.long)
    train_b = torch.as_tensor(train_df["bid"].to_numpy(), dtype=torch.long)
    train_y = torch.as_tensor(train_df["rating"].to_numpy(), dtype=torch.float32)
    if use_cov:
        train_c = torch.as_tensor(cov_tr, dtype=torch.float32)

    best = {"valid_mse": float("inf"), "epoch": 0, "state": None}
    iter_times = []
    history = []
    epoch = 0
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss, epoch_batches = 0.0, 0
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            if len(idx) < 2:
                continue
            uid = train_t[idx].to(device)
            bid = train_b[idx].to(device)
            y = train_y[idx].to(device)
            c = train_c[idx].to(device) if use_cov else None

            t0 = time.perf_counter()
            opt.zero_grad()
            pred = model(uid, bid, c) if use_cov else model(uid, bid)
            loss = criterion(pred, y)
            epoch_loss += float(loss.detach())
            epoch_batches += 1
            loss.backward()

            gain_uniq = gain_K = gain_pre = None
            gain_param = None
            if gain_ctrl is not None:
                gain_uniq, gain_K = gain_ctrl.gains(bid)
                if gain_uniq is not None:
                    gain_param = (getattr(model, "brand_bias", None)
                                  if cfg.kf_target == "bias" and hasattr(model, "brand_bias")
                                  else model.brand_emb)
                    gain_pre = gain_param.weight[gain_uniq].detach().clone()

            if is_custom(opt):
                def _eval(uid=uid, bid=bid, y=y, c=c):
                    model.eval()
                    with torch.no_grad():
                        p = model(uid, bid, c) if use_cov else model(uid, bid)
                        v = criterion(p, y).item()
                    model.train()
                    return v
                opt.step(_eval)
            else:
                opt.step()
            if gain_ctrl is not None and gain_uniq is not None:
                gain_ctrl.blend(gain_param, gain_uniq, gain_K, gain_pre)
                gain_ctrl.commit(gain_uniq, gain_K)
            if hasattr(model, "post_step"):
                model.post_step()
            iter_times.append(time.perf_counter() - t0)

        valid_metrics, _ = _evaluate(model, split.valid, device, cfg,
                                     cov_va if use_cov else None)
        history.append({"epoch": epoch,
                        "train_loss": epoch_loss / max(1, epoch_batches),
                        "valid_mse": valid_metrics["MSE"]})
        if valid_metrics["MSE"] < best["valid_mse"] - cfg.min_delta:
            best = {"valid_mse": valid_metrics["MSE"], "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break

    train_time = time.perf_counter() - start
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    test_metrics, pred_test = _evaluate(model, split.test, device, cfg,
                                        cov_te if use_cov else None)
    valid_metrics, _ = _evaluate(model, split.valid, device, cfg,
                                 cov_va if use_cov else None)

    ms_per_iter = float(np.median(iter_times) * 1000.0) if iter_times else float("nan")
    payload = {
        "method": cfg.optimizer if False else None,
        "test": test_metrics,
        "valid": valid_metrics,
        "best_epoch": int(best["epoch"]),
        "epochs_run": int(epoch),
        "train_time_s": float(train_time),
        "ms_per_iter": ms_per_iter,
        "iterations": int(len(iter_times)),
        "n_params": int(count_parameters(model)),
        "peak_mem_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
        "pred_test": pred_test.tolist()[:2000],
        "history": history,
    }
    return payload


def run_tabular(method: str, split: SplitData, seed: int, mode: str = "target") -> dict:
    try:
        from .baselines import (fit_predict_lgbm, fit_predict_lgbm_native,
                                fit_predict_lightfm, fit_predict_xgb)
    except ImportError as exc:  # baseline implementations are not distributed here
        raise SystemExit(
            f"method {method!r} needs the baseline implementations, which are not "
            "distributed with this repository"
        ) from exc
    if method == "XGBoost":
        return fit_predict_xgb(split, mode=mode, seed=seed)
    if method == "LightGBM":
        return fit_predict_lgbm(split, mode=mode, seed=seed)
    if method == "LightGBM-native":
        return fit_predict_lgbm_native(split, seed=seed)
    if method == "LightFM":
        return fit_predict_lightfm(split, seed=seed)
    raise ValueError(method)


def run_one(method: str, scale: int, seed: int, category: str = "All_Beauty",
            cfg: TrainConfig | None = None, noise_rho: float = 0.0,
            tag: str = "", data_dir: str = "data/processed",
            device_str: str = "auto", extra: dict | None = None,
            gbdt_mode: str = "target") -> dict:
    cfg = cfg or TrainConfig()
    set_seed(seed)
    torch.set_num_threads(cfg.torch_threads)
    split = load_split(category, scale, data_dir)

    if method in TABULAR_METHODS or method in OTHER_METHODS:
        result = run_tabular(method, split, seed, mode=gbdt_mode)
    else:
        device = get_device() if device_str == "auto" else torch.device(device_str)
        model = make_model(method, split, cfg, seed).to(device)
        if getattr(cfg, "freeze_brand_emb", 0) and hasattr(model, "brand_emb"):
            model.brand_emb.weight.requires_grad_(False)
        if getattr(cfg, "freeze_user_emb", 0) and hasattr(model, "user_emb"):
            model.user_emb.weight.requires_grad_(False)
        result = train_torch(model, split, cfg, seed, noise_rho=noise_rho)

    spec = RunSpec(method=method, scale=scale, seed=seed, category=category,
                   tag=tag, params=dict(cfg=asdict(cfg), noise_rho=noise_rho,
                                        **(extra or {})))
    result["method"] = method
    result["split"] = split.summary()
    if method in TORCH_METHODS:
        result["optimizer"] = cfg.optimizer
    save_run(spec, result)
    return result


def _limit_torch_threads(n: int) -> None:
    try:
        torch.set_num_threads(max(1, int(n)))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--scale", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--category", default="All_Beauty")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--optimizer", default=None)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--gbdt-mode", default="target", choices=["target", "onehot"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any TrainConfig field, e.g. --set population=7")
    args = ap.parse_args()

    _limit_torch_threads(args.threads)
    cfg = TrainConfig(epochs=args.epochs, patience=args.patience, lr=args.lr,
                      weight_decay=args.wd, batch_size=args.batch, dim=args.dim,
                      torch_threads=args.threads)
    if args.optimizer:
        cfg.optimizer = args.optimizer
    elif args.method in {"TPO"}:
        cfg.optimizer = "TPO"
    elif args.method in TORCH_METHODS:
        cfg.optimizer = "Adam"

    apply_overrides(cfg, args.set)

    res = run_one(args.method, args.scale, args.seed, args.category, cfg,
                  noise_rho=args.noise, tag=args.tag, data_dir=args.data_dir,
                  device_str=args.device, gbdt_mode=args.gbdt_mode)
    print(json.dumps({k: v for k, v in res.items() if k != "pred_test"}, indent=2))


def _coerce(value: str, template):
    if isinstance(template, bool):
        return value.lower() in {"1", "true", "yes", "y"}
    if isinstance(template, int):
        return int(value)
    if isinstance(template, float):
        return float(value)
    if isinstance(template, tuple):
        return tuple(float(v) for v in value.replace(" ", "").split(","))
    return value


def apply_overrides(cfg: TrainConfig, pairs) -> TrainConfig:
    """Apply KEY=VALUE overrides to a TrainConfig, coercing to the field type."""
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"bad --set argument: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not hasattr(cfg, key):
            raise SystemExit(f"unknown TrainConfig field: {key}")
        setattr(cfg, key, _coerce(value, getattr(cfg, key)))
    return cfg



if __name__ == "__main__":
    main()