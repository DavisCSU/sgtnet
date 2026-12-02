
"""Gradient-free swarm baselines (PSO and SSA) operating on the whole parameter
vector of the network, used in the optimizer comparison of the manuscript.

Both optimizers follow the same protocol: at every iteration the population is
evaluated on the *same* mini-batch, the best particle is tracked, and particles
are moved according to their own rule.  No gradient information is used, so
their cost is population-forward passes per iteration, exactly like the search
stage of TPO.
"""
from __future__ import annotations

from typing import Callable, Iterable

import torch


class _SwarmBase:
    def __init__(self, params: Iterable, population: int = 5,
                 max_steps: int = 1000, init_sigma: float = 1e-2):
        self.param_groups = [{"params": list(params)}]
        self.params = self.param_groups[0]["params"]
        self.pop = int(population)
        self.max_steps = int(max_steps)
        self.t = 0
        self.loss_evals = 0
        self._init_sigma = init_sigma
        self._initialised = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @torch.no_grad()
    def _init_population(self) -> None:
        base = [p.detach().clone() for p in self.params]
        self.pos = [[b.clone() for b in base] for _ in range(self.pop)]
        for i in range(self.pop):
            for j, p in enumerate(self.params):
                self.pos[i][j] += self._init_sigma * torch.randn_like(p)
        self._initialised = True

    @torch.no_grad()
    def _set(self, idx: int) -> None:
        for p, v in zip(self.params, self.pos[idx]):
            p.copy_(v)

    @torch.no_grad()
    def _get(self) -> list:
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def _fitness(self, evaluate: Callable[[], float]) -> list:
        out = []
        for i in range(self.pop):
            self._set(i)
            out.append(float(evaluate()))
            self.loss_evals += 1
        return out


class PSO(_SwarmBase):
    """Particle swarm optimisation (global-best topology)."""

    def __init__(self, params, population: int = 5, max_steps: int = 1000,
                 w: float = 0.6, c1: float = 1.6, c2: float = 1.6,
                 init_sigma: float = 5e-3, v_max: float = 3e-3):
        super().__init__(params, population, max_steps, init_sigma)
        self.w, self.c1, self.c2, self.v_max = w, c1, c2, v_max
        self.vel = None
        self.pbest = None
        self.pbest_fit = None
        self.gbest = None
        self.gbest_fit = float("inf")

    @torch.no_grad()
    def step(self, evaluate: Callable[[], float] | None = None):
        if evaluate is None:
            raise ValueError("PSO requires an evaluate() callable")
        self.t += 1
        if not self._initialised:
            self._init_population()
            self.vel = [[torch.zeros_like(p) for p in self.pos[i]] for i in range(self.pop)]
            self.pbest = [[v.clone() for v in self.pos[i]] for i in range(self.pop)]
            self.pbest_fit = [float("inf")] * self.pop
        fit = self._fitness(evaluate)
        for i in range(self.pop):
            if fit[i] < self.pbest_fit[i]:
                self.pbest_fit[i] = fit[i]
                self.pbest[i] = [v.clone() for v in self.pos[i]]
            if fit[i] < self.gbest_fit:
                self.gbest_fit = fit[i]
                self.gbest = [v.clone() for v in self.pos[i]]
        for i in range(self.pop):
            for j in range(len(self.params)):
                r1, r2 = torch.rand_like(self.pos[i][j]), torch.rand_like(self.pos[i][j])
                self.vel[i][j] = (self.w * self.vel[i][j]
                                  + self.c1 * r1 * (self.pbest[i][j] - self.pos[i][j])
                                  + self.c2 * r2 * (self.gbest[j] - self.pos[i][j]))
                # velocity clamp: without it the swarm explodes and the model
                # predicts far outside the rating range
                self.vel[i][j].clamp_(-self.v_max, self.v_max)
                self.pos[i][j] = self.pos[i][j] + self.vel[i][j]
        self._set(0)
        for j, p in enumerate(self.params):
            p.copy_(self.gbest[j])


class SSA(_SwarmBase):
    """Sparrow search algorithm (producer / scrounger / vigilance)."""

    def __init__(self, params, population: int = 5, max_steps: int = 1000,
                 p_producer: float = 0.2, st: float = 0.8, init_sigma: float = 1e-2):
        super().__init__(params, population, max_steps, init_sigma)
        self.p_producer = max(1, int(round(p_producer * population)))
        self.st = st

    @torch.no_grad()
    def step(self, evaluate: Callable[[], float] | None = None):
        if evaluate is None:
            raise ValueError("SSA requires an evaluate() callable")
        self.t += 1
        if not self._initialised:
            self._init_population()
        fit = self._fitness(evaluate)
        order = sorted(range(self.pop), key=lambda i: fit[i])
        best = order[0]
        worst = order[-1]
        fx_best, fx_worst = fit[best], fit[worst] + 1e-12
        n = self.pop
        for rank, i in enumerate(order):
            if rank < self.p_producer:
                # producer: random walk with alarm value
                r2 = torch.rand(1).item()
                if r2 < self.st:
                    alpha = torch.rand(1).item()
                    for j in range(len(self.params)):
                        self.pos[i][j] = self.pos[i][j] * torch.exp(
                            torch.tensor(-(i + 1) / (alpha * self.max_steps + 1e-12)))
                else:
                    for j in range(len(self.params)):
                        self.pos[i][j] = self.pos[i][j] + torch.randn_like(self.pos[i][j])
            elif rank > n // 2:
                # scrounger in poor position: move towards the global best
                for j in range(len(self.params)):
                    r = torch.rand_like(self.pos[i][j])
                    self.pos[i][j] = (r * torch.exp((self.pos[worst][j] - self.pos[i][j])
                                                   / ((i + 1) ** 2))
                                      + torch.randn_like(self.pos[i][j]))
            else:
                # scrounger following the producer
                direction = 1.0 if fx_best < fx_worst else -1.0
                for j in range(len(self.params)):
                    self.pos[i][j] = (self.pos[best][j]
                                      + direction * torch.rand_like(self.pos[i][j])
                                      * (self.pos[i][j] - self.pos[best][j]))
            if rank == n - 1:
                # vigilance: worst individual moves randomly around the best
                for j in range(len(self.params)):
                    self.pos[i][j] = (self.pos[best][j]
                                      + torch.randn_like(self.pos[i][j]))
        for j, p in enumerate(self.params):
            p.copy_(self.pos[best][j])
        self._initialised = True