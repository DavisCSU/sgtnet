
"""Optimizer registry.

Every entry returns an object exposing .step(...) and .zero_grad(); the custom
optimizers (TPO, PSO, SSA) take an evaluate() callable, the torch ones do not.
"""
from __future__ import annotations

import torch

from .tpo import TPO, Lion
from .swarm import PSO, SSA

CUSTOM = {"TPO", "PSO", "SSA"}


def build_optimizer(name: str, model, lr: float = 1e-3, weight_decay: float = 1e-5,
                    max_steps: int = 1000, population: int = 5, sigma: float = 1e-3,
                    pop_every: int = 1, trust: float = 0.1, local: str = "lion",
                    mode: str = "pack", step_scales: tuple = (0.5, 0.75, 1.0, 1.5, 2.0),
                    betas: tuple = (0.9, 0.99), **kwargs):
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "TPO":
        return TPO(params, lr=lr, betas=betas, weight_decay=weight_decay,
                   population=population, sigma=sigma, max_steps=max_steps,
                   pop_every=pop_every, trust=trust, local=local, mode=mode,
                   step_scales=step_scales)
    if name == "Lion":
        return Lion(params, lr=lr, betas=betas, weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "PSO":
        return PSO(params, population=population, max_steps=max_steps)
    if name == "SSA":
        return SSA(params, population=population, max_steps=max_steps)
    raise ValueError(f"unknown optimizer: {name}")


def is_custom(opt) -> bool:
    return isinstance(opt, (TPO, PSO, SSA))