"""LightGCN (He et al., SIGIR 2020) adapted to explicit rating prediction.

LightGCN removes the feature transformation and the non-linear activation of
NGCF and keeps only neighbourhood aggregation on the user-brand bipartite graph:

    E^(k+1) = A_hat E^(k),      A_hat = D^(-1/2) A D^(-1/2)
    E_final = mean(E^(0), ..., E^(L))

Because the main task is rating regression rather than top-N ranking, the final
user/brand representations are fed to a small MLP scorer (2 * dim -> hidden -> 1)
instead of an inner product; the output logit is squashed to [1, 5] exactly like
the other neural baselines.

The graph is built from the training interactions only (build_edge_index), which
keeps the evaluation protocol identical to SGTNet: no validation/test edge is
ever visible during training.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Single dot works for both src.baselines.* and baselines.*; the fallback only
# covers direct script execution, where __package__ is empty.
if __package__:
    from .torch_models import predict, predict_split, squash_rating
else:  # pragma: no cover - flat sys.path / direct script execution
    from torch_models import predict, predict_split, squash_rating  # type: ignore

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..dataio import SplitData

__all__ = ["LightGCN", "build_edge_index", "predict", "predict_split"]

SCORER_HIDDEN = 32          # width of the rating head on top of the propagated embeddings
EMB_INIT_STD = 0.1          # LightGCN reference implementation initialisation


class LightGCN(nn.Module):
    """LightGCN with a symmetric-normalised sparse propagation operator.

    Parameters
    ----------
    n_users, n_brands:
        Sizes of the id spaces (index 0 is the shared OOV bucket).
    dim:
        Embedding width.
    n_layers:
        Number of propagation hops L; the final embedding averages layers 0..L.
    dropout:
        Input dropout on the layer-0 embeddings (the only regulariser LightGCN
        uses; the propagation itself has no weight matrices).

    The graph must be installed with set_graph (or through
    src.baselines.build_torch_model) before forward is called.
    """

    name = "LightGCN"

    def __init__(
        self,
        n_users: int,
        n_brands: int,
        dim: int = 16,
        n_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_users < 1 or n_brands < 1:
            raise ValueError("n_users and n_brands must be >= 1")
        if n_layers < 0:
            raise ValueError("n_layers must be >= 0")
        self.n_users = int(n_users)
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)

        n_nodes = self.n_users + self.n_brands
        self.embedding = nn.Embedding(n_nodes, self.dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=EMB_INIT_STD)
        self.scorer = nn.Sequential(
            nn.Linear(2 * self.dim, SCORER_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Linear(SCORER_HIDDEN, 1),
        )
        # non-persistent: the graph is a property of the dataset, not of the weights
        self.register_buffer("_adj", None, persistent=False)

    # ------------------------------------------------------------------ #
    # graph
    # ------------------------------------------------------------------ #
    @property
    def has_graph(self) -> bool:
        """True once set_graph has installed a propagation operator."""
        return self._adj is not None

    def set_graph(self, edge_index: torch.LongTensor, edge_weight: torch.Tensor | None = None) -> None:
        """Install the bipartite graph and build A_hat = D^(-1/2) A D^(-1/2).

        edge_index has shape (2, E): row 0 holds user ids in [0, n_users), row 1
        holds brand ids already offset by n_users (this is what
        build_edge_index returns).  The graph is treated as undirected, so both
        directions are inserted; duplicated (u, i) pairs are summed by
        coalesce() and the diagonal degree is recomputed from the resulting
        structure.  No self-loops are added: the layer-0 embedding that enters
        the final mean already carries the self-information, as in the original
        LightGCN.
        """
        if not torch.is_tensor(edge_index):
            edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}")

        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        n_nodes = self.n_users + self.n_brands
        rows = edge_index[0].to(device=device, dtype=torch.long)
        cols = edge_index[1].to(device=device, dtype=torch.long)

        if rows.numel() > 0:
            low = int(torch.minimum(rows.min(), cols.min()))
            high = int(torch.maximum(rows.max(), cols.max()))
            if low < 0 or high >= n_nodes:
                raise ValueError(
                    f"edge endpoints must lie in [0, {n_nodes}); got [{low}, {high}]. "
                    "Brand ids must be offset by n_users."
                )

        if edge_weight is None:
            values = torch.ones(rows.numel(), dtype=dtype, device=device)
        else:
            values = torch.as_tensor(edge_weight, dtype=dtype, device=device).reshape(-1)
            if values.numel() != rows.numel():
                raise ValueError(
                    f"edge_weight has {values.numel()} entries for {rows.numel()} edges"
                )

        # symmetrise: user -> brand and brand -> user carry the same weight
        src = torch.cat([rows, cols], dim=0)
        dst = torch.cat([cols, rows], dim=0)
        vals = torch.cat([values, values], dim=0)
        adj = torch.sparse_coo_tensor(torch.stack([src, dst], dim=0), vals, (n_nodes, n_nodes)).coalesce()

        index = adj.indices()
        values = adj.values()
        degree = torch.zeros(n_nodes, dtype=dtype, device=device)
        degree.index_add_(0, index[0], values)
        deg_inv_sqrt = degree.clamp_min(1e-8).pow(-0.5)
        norm_values = values * deg_inv_sqrt[index[0]] * deg_inv_sqrt[index[1]]
        self._adj = torch.sparse_coo_tensor(index, norm_values, (n_nodes, n_nodes)).coalesce()

    # ------------------------------------------------------------------ #
    # propagation / scoring
    # ------------------------------------------------------------------ #
    def compute_embeddings(self) -> torch.Tensor:
        """Return the layer-averaged embeddings of all [n_users + n_brands] nodes.

        The propagation is recomputed on every call (it is a handful of sparse
        matmuls of size (nnz x dim), far cheaper than the dense optimiser step),
        which keeps the gradients of the embedding table exact.
        """
        if self._adj is None:
            raise RuntimeError(
                "LightGCN graph is not set: call set_graph(build_edge_index(split, split.n_users)) "
                "before running forward, or build the model via src.baselines.build_torch_model."
            )
        x = F.dropout(self.embedding.weight, p=self.dropout, training=self.training)
        out = x
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self._adj, x)
            out = out + x
        return out / (self.n_layers + 1)

    def forward(self, uid: torch.LongTensor, bid: torch.LongTensor) -> torch.Tensor:
        """Return (B,) ratings in [1, 5]."""
        emb = self.compute_embeddings()
        user_vec = emb.index_select(0, uid.reshape(-1))
        brand_vec = emb.index_select(0, bid.reshape(-1) + self.n_users)
        return squash_rating(self.scorer(torch.cat([user_vec, brand_vec], dim=-1)).squeeze(-1))


# --------------------------------------------------------------------------- #
# graph construction from a SplitData
# --------------------------------------------------------------------------- #
def build_edge_index(split: "SplitData", n_users: int | None = None) -> torch.LongTensor:
    """Deduplicated training graph in the layout expected by LightGCN.set_graph.

    Only the train split is used.  Rows whose uid or bid is 0 (the OOV bucket)
    are dropped because node 0 is a shared placeholder rather than an entity.
    Brand ids are offset by n_users so that the whole graph lives in one id
    space of size n_users + n_brands.

    Returns
    -------
    torch.LongTensor of shape (2, E), E = number of distinct train pairs.
    """
    n_users = int(split.n_users if n_users is None else n_users)
    if n_users < 1:
        raise ValueError("n_users must be >= 1")
    train = split.train
    uids = np.asarray(train["uid"].to_numpy(), dtype=np.int64)
    bids = np.asarray(train["bid"].to_numpy(), dtype=np.int64)
    keep = (uids > 0) & (bids > 0)
    if not np.any(keep):
        return torch.zeros((2, 0), dtype=torch.long)
    pairs = np.unique(np.stack([uids[keep], bids[keep]], axis=1), axis=0)   # [E, 2], sorted
    edge_index = np.stack([pairs[:, 0], pairs[:, 1] + n_users], axis=0)     # [2, E]
    return torch.from_numpy(np.ascontiguousarray(edge_index, dtype=np.int64))
