
"""Triad Pack Optimizer (TPO).

One TPO iteration = one *search* stage followed by one *local* stage.

Search stage (every pop_every-th iteration)
    sample M candidate perturbations of the current parameter vector
        X_i = theta + sigma * eps_i ,   eps_i ~ N(0, I)
    evaluate the training loss of every candidate on the *same* mini-batch,
    keep the three best individuals alpha, beta, delta and move the incumbent
    towards them with the grey-wolf rule
        a     = a0 * (1 - t / T)
        A_k   = 2 a r1 - a ,   C_k = 2 r2 ,   r1, r2 ~ U(0,1)
        D_k   = | C_k . X_k - X_i |
        X_k'  = X_k - A_k . D_k
        theta_search = (X_alpha' + X_beta' + X_delta') / 3

Local stage (Lion rule, always applied)
        m_t   = beta1 m_{t-1} + (1 - beta1) g_t
        u_t   = sign(beta1 m_t + (1 - beta1) g_t)
        theta = theta_search - lr * (u_t + lambda * theta_search)

Cost: (M + 1) forward passes and 1 backward pass per search iteration; with
pop_every = k the amortised cost drops to roughly 1 + M/k forward passes.  The
lazy variant (k > 1) is reported in the efficiency table of the manuscript.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable

import torch
from torch.optim import Optimizer


class TPO(Optimizer):
    def __init__(self, params: Iterable, lr: float = 1e-3,
                 betas: tuple = (0.9, 0.99), weight_decay: float = 1e-5,
                 population: int = 5, sigma: float = 1e-3, a0: float = 2.0,
                 max_steps: int = 1000, pop_every: int = 1, trust: float = 0.1,
                 local: str = "lion", beta2: float = 0.999, eps: float = 1e-8,
                 mode: str = "pack", step_scales: tuple = (0.5, 0.75, 1.0, 1.5, 2.0)):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if population < 1:
            raise ValueError("population must be >= 1")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay,
                        population=population, sigma=sigma, a0=a0,
                        max_steps=max_steps, pop_every=pop_every, trust=trust,
                        local=local, beta2=beta2, eps=eps, mode=mode,
                        step_scales=tuple(step_scales))
        super().__init__(params, defaults)
        self.t = 0
        self.loss_evals = 0

    @torch.no_grad()
    def step(self, evaluate: Callable[[], float] | None = None):
        self.t += 1
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            local = group.get("local", "lion")
            mode = group.get("mode", "pack")
            eps = float(group.get("eps", 1e-8))
            scales = list(group.get("step_scales", (0.5, 0.75, 1.0, 1.5, 2.0)))
            wd = group["weight_decay"]
            pop = int(group["population"])
            sigma = float(group["sigma"])
            a0 = float(group["a0"])
            every = max(1, int(group["pop_every"]))
            trust = float(group.get("trust", 0.1))
            T = max(1, int(group["max_steps"]))
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue

            base = [p.detach().clone() for p in params]

            do_search = (evaluate is not None) and (pop > 1) and (self.t % every == 0)

            if do_search and mode == "linesearch":
                # direction from the adaptive local rule
                dirs = []
                for p in params:
                    state = self.state[p]
                    if len(state) == 0:
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                        state["t"] = 0
                    m, v = state["m"], state["v"]
                    g = p.grad
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    t_ = state["t"] + 1
                    m_hat = m / (1.0 - beta1 ** t_)
                    v_hat = v / (1.0 - beta2 ** t_)
                    if local in ("lion", "lion_scale"):
                        # sign direction of the interpolated momentum
                        sign = (beta1 * m + (1.0 - beta1) * g).sign()
                        ratio = ((m_hat / (v_hat.sqrt() + eps)).pow(2).mean().sqrt()
                                 / (sign.pow(2).mean().sqrt() + eps))
                        dirs.append(sign * float(ratio))
                    else:
                        dirs.append(m_hat / (v_hat.sqrt() + eps))
                fits = []
                for s in scales:
                    for p, b, d in zip(params, base, dirs):
                        p.copy_(b).add_(d, alpha=-lr * s)
                    fits.append(float(evaluate()))
                    self.loss_evals += 1
                order = sorted(range(len(scales)), key=lambda i: fits[i])[:3]
                s_star = sum(scales[i] for i in order) / 3.0
                for j, p in enumerate(params):
                    p.copy_(base[j]).add_(dirs[j], alpha=-lr * s_star)
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    self.state[p]["t"] += 1
                continue
            if do_search:
                eps = [[torch.randn_like(p) for p in params] for _ in range(pop)]
                fitness = []
                for i in range(pop):
                    for p, b, e in zip(params, base, eps[i]):
                        p.copy_(b + sigma * e)
                    fitness.append(float(evaluate()))
                    self.loss_evals += 1
                for p, b in zip(params, base):
                    p.copy_(b)

                order = sorted(range(pop), key=lambda i: fitness[i])[:3]
                a = a0 * max(0.0, 1.0 - self.t / T)
                targets = [[] for _ in params]
                for k in order:
                    for j, p in enumerate(params):
                        A = 2.0 * a * torch.rand_like(p) - a
                        C = 2.0 * torch.rand_like(p)
                        Xk = base[j] + sigma * eps[k][j]
                        D = (C * Xk - base[j]).abs()
                        targets[j].append(Xk - A * D)
                # trust region: move only a fraction of the way to the
                # leader-directed target, otherwise the search stage can
                # teleport the parameters out of the good region
                for j, p in enumerate(params):
                    target = sum(targets[j]) / 3.0
                    p.copy_(base[j] + trust * (target - base[j]))
                base = [p.detach().clone() for p in params]

            # local update from the (possibly searched) base point
            for p, b in zip(params, base):
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["t"] = 0
                m, v = state["m"], state["v"]
                state["t"] += 1
                g = p.grad
                p.copy_(b)
                p.mul_(1.0 - lr * wd)
                if local == "adam":
                    # adaptive-moment local step; the pack then only decides
                    # *where* in parameter space the step starts
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    t_ = state["t"]
                    m_hat = m / (1.0 - beta1 ** t_)
                    v_hat = v / (1.0 - beta2 ** t_)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
                elif local == "lion_scale":
                    # sign update rescaled per tensor by a LAMB-style trust
                    # ratio: the sign step keeps the direction, the ratio keeps
                    # the magnitude comparable across embedding and dense layers
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    t_ = state["t"]
                    m_hat = m / (1.0 - beta1 ** t_)
                    v_hat = v / (1.0 - beta2 ** t_)
                    adam_step = m_hat / (v_hat.sqrt() + eps)
                    update = (beta1 * m + (1.0 - beta1) * g).sign_()
                    denom = update.pow(2).mean().sqrt() + eps
                    ratio = adam_step.pow(2).mean().sqrt() / denom
                    p.add_(update, alpha=-lr * float(ratio))
                else:
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    update = (beta1 * m + (1.0 - beta1) * g).sign_()
                    p.add_(update, alpha=-lr)
        return None


class Lion(Optimizer):
    """Lion (Chen et al., 2023), used as a baseline and inside TPO."""

    def __init__(self, params: Iterable, lr: float = 1e-3,
                 betas: tuple = (0.9, 0.99), weight_decay: float = 1e-5):
        if lr <= 0:
            raise ValueError("lr must be positive")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                m.mul_(beta1).add_(p.grad, alpha=1.0 - beta1)
                update = (beta1 * m + (1.0 - beta1) * p.grad).sign_()
                p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss