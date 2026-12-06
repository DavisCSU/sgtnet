
"""SGTNet: dual-branch neural collaborative filtering for brand preference.

    p_u = E_u[u]                     q_b = E_b[b]
    h_u = Linear(GDA(p_u))           h_b = Linear(BRANCH(q_b))
    s   = 1 + 4 * sigmoid( MLP([h_u || h_b]) )

BRANCH is SKP in the full model and is replaced by the ablation variants
(plain linear / sparse projection / sparse + SMA / sparse + WMA) when running
the component study.  The model exposes post_step(), which the training loop
calls right after optimizer.step() so that SKP can apply its Kalman/EMA
write-back exactly once per iteration.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .gda import GDA, IdentityGate
from .attention import CA, CBAM, IdentityGate, MHABlock, SEBlock, TA
from .kalman_brand import KalmanBrandSmoother
from .skp import SKP, SparseMLP, MovingAverageProjection


def _mlp(in_dim: int, hidden: tuple, dropout: float) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers += [nn.Linear(prev, 1)]
    return nn.Sequential(*layers)


class SGTNet(nn.Module):
    def __init__(self, n_users: int, n_brands: int, dim: int = 16,
                 hidden: tuple = (64, 32), dropout: float = 0.2,
                 use_gda: bool = True, brand_branch: str = "skp",
                 gda_kwargs: dict | None = None, skp_kwargs: dict | None = None,
                 score_range: tuple = (1.0, 5.0), n_cov: int = 0,
                 user_attn: str = "gda"):
        super().__init__()
        self.dim = dim
        self.n_cov = int(n_cov)
        self.score_min, self.score_max = score_range
        self.user_emb = nn.Embedding(n_users, dim, padding_idx=0)
        self.brand_emb = nn.Embedding(n_brands, dim, padding_idx=0)
        # explicit bias terms: the dominant part of a brand-level rating is the
        # user's rating level and the brand's level, and the interaction tower
        # should model only the residual
        self.user_bias = nn.Embedding(n_users, 1, padding_idx=0)
        self.brand_bias = nn.Embedding(n_brands, 1, padding_idx=0)

        gda_kwargs = dict(gda_kwargs or {})
        skp_kwargs = dict(skp_kwargs or {})
        if not use_gda:
            self.gda = IdentityGate(dim)
        elif user_attn == "se":
            self.gda = SEBlock(dim)
        elif user_attn == "ca":
            self.gda = CA(dim)
        elif user_attn == "cbam":
            self.gda = CBAM(dim)
        elif user_attn == "ta":
            self.gda = TA(dim)
        elif user_attn == "mha":
            self.gda = MHABlock(dim)
        elif user_attn == "none":
            self.gda = IdentityGate(dim)
        else:
            self.gda = GDA(dim, **gda_kwargs)

        if brand_branch == "kf_brand":
            allowed = {k: v for k, v in skp_kwargs.items()
                       if k in ("process_noise", "observation_noise", "init_cov",
                                "beta_init", "freeze_beta")}
            self.brand = KalmanBrandSmoother(n_brands, dim, **allowed)
        elif brand_branch == "skp":
            self.brand = SKP(dim, **skp_kwargs)
        elif brand_branch == "sparse":
            self.brand = SparseMLP(dim, sparsity=skp_kwargs.get("sparsity", 0.5))
        elif brand_branch in ("sma", "wma"):
            self.brand = MovingAverageProjection(
                dim, sparsity=skp_kwargs.get("sparsity", 0.5),
                weighted=(brand_branch == "wma"),
                decay=skp_kwargs.get("ema_decay", 0.95))
        elif brand_branch == "linear":
            self.brand = nn.Linear(dim, dim)
        else:
            raise ValueError(f"unknown brand branch: {brand_branch}")

        self.user_proj = nn.Linear(dim, dim)
        self.brand_proj = nn.Linear(dim, dim)
        self.mlp = _mlp(2 * dim + self.n_cov, hidden, dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.brand_emb.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.brand_bias.weight)
        with torch.no_grad():
            self.user_emb.weight[0].zero_()
            self.brand_emb.weight[0].zero_()

    def forward(self, uid: torch.Tensor, bid: torch.Tensor,
                cov: torch.Tensor | None = None) -> torch.Tensor:
        p_u = self.user_emb(uid)
        q_b = self.brand_emb(bid)
        h_u = self.user_proj(self.gda(p_u))
        if isinstance(self.brand, KalmanBrandSmoother):
            h_b = self.brand_proj(self.brand(q_b, bid))
        else:
            h_b = self.brand_proj(self.brand(q_b))
        feats = [h_u, h_b]
        if self.n_cov > 0 and cov is not None:
            feats.append(cov)
        logit = self.mlp(torch.cat(feats, dim=-1)).squeeze(-1)
        base = self.score_min + (self.score_max - self.score_min) * torch.sigmoid(logit)
        score = base + self.user_bias(uid).squeeze(-1) + self.brand_bias(bid).squeeze(-1)
        return torch.clamp(score, self.score_min, self.score_max)

    def post_step(self) -> None:
        if isinstance(self.brand, KalmanBrandSmoother):
            self.brand.post_step(self.brand_emb.weight)
        elif hasattr(self.brand, "post_step"):
            self.brand.post_step()

    def skp_state(self) -> dict:
        if isinstance(self.brand, SKP):
            return {"x_hat": self.brand.kf.x_hat.detach().cpu().tolist(),
                    "P": self.brand.kf.P.detach().cpu().tolist()}
        return {}

    def extra_repr(self) -> str:
        return f"dim={self.dim}, gda={type(self.gda).__name__}, brand={type(self.brand).__name__}"


def build_sgtnet(split, variant: str = "full", **kwargs) -> SGTNet:
    """Factory used by the ablation study.

    variant in {full, no_skp, no_gda, no_tpo(handled by the trainer), skp_only,
                gda_only, skp_gda, skp_tpo, gda_tpo, ncf}
    """
    use_gda = variant in {"full", "gda_only", "gda_tpo", "skp_gda"}
    brand = "skp" if variant in {"full", "skp_only", "skp_tpo", "skp_gda"} else "linear"
    return SGTNet(
        n_users=split.n_users, n_brands=split.n_brands,
        dim=kwargs.get("dim", 16), hidden=kwargs.get("hidden", (64, 32)),
        dropout=kwargs.get("dropout", 0.2),
        use_gda=use_gda, brand_branch=brand,
        gda_kwargs=kwargs.get("gda_kwargs"), skp_kwargs=kwargs.get("skp_kwargs"),
    )