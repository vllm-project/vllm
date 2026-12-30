# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded online kernel ridge regression (arXiv:2612.35758, §§3–4)."""

import torch


class OnlineKernelRidge:
    def __init__(self, budget: int, hidden_size: int, device: torch.device):
        self.capacity = budget
        # Empty slots are independent unit pivots with zero coefficients.
        self.p = torch.empty(budget, budget, dtype=torch.float64, device=device)
        self.c = self.p.new_empty(budget, hidden_size)
        self.z = self.p.new_empty(budget, 2 * hidden_size)
        self.norm2 = self.p.new_empty(budget)
        self.age = torch.empty(budget, dtype=torch.long, device=device)
        self.accepted = torch.empty(budget, dtype=torch.bool, device=device)

    def features(self, hidden: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        return torch.cat((hidden.double(), self.beta * embeddings.double()), dim=1)

    def kernel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dot = x @ y.T
        x2 = self.norm2 if x is self.z else x.square().sum(1)
        y2 = self.norm2 if y is self.z else y.square().sum(1)
        dist = x2[:, None] + y2 - 2 * dot
        return dot + self.alpha * torch.exp(-dist.clamp_min_(0) / (2 * self.sigma2))

    def fit(self, hidden: torch.Tensor, embeddings: torch.Tensor) -> None:
        """Fit transitions on the retained prompt suffix, including a cold start."""
        h, e = hidden.double(), embeddings.double()
        n = len(h) - 1
        assert 0 <= n <= self.capacity // 2
        self.beta = (
            h.square().sum(1).mean() / e.square().sum(1).mean().clamp_min(1e-12)
        ).sqrt()
        self.z.zero_()
        self.norm2.zero_()
        self.c.zero_()
        self.p.zero_().diagonal().fill_(1)
        self.age.zero_()
        self.accepted.zero_()
        self.clock = n
        if n == 0:
            self.alpha = self.sigma2 = 2 * h.square().sum().clamp_min(1)
            return
        z = self.features(h[:-1], e[1:])
        self.alpha = z.square().sum(1).mean()
        variance = (z - z.mean(0)).square().sum(1).mean()
        self.sigma2 = torch.where(variance > 0, variance, self.alpha.clamp_min(1))
        gram = self.kernel(z, z)
        gram.diagonal().add_(100)
        inv, _ = torch.linalg.inv_ex(gram)
        self.z[:n] = z
        self.norm2[:n] = z.square().sum(1)
        self.p[:n, :n] = inv
        self.c[:n] = inv @ h[1:]
        self.age[:n] = torch.arange(1, n + 1, device=h.device)
        self.accepted[:n] = True

    def _victims(self, accepted: torch.Tensor) -> torch.Tensor:
        # Only the oldest accepted rows beyond their quota are evictable.
        k = len(accepted)
        overflow = self.accepted.sum() + accepted.sum() - self.capacity // 2
        oldest = (
            self.age.masked_fill(~self.accepted, self.clock + 1)
            .topk(k, largest=False)
            .indices
        )
        priority = self.age.masked_fill(self.accepted, self.clock + 1)
        ranks = torch.arange(k, device=self.age.device)
        priority[oldest] = torch.where(ranks < overflow, -1, priority[oldest])
        return priority.topk(k, largest=False).indices

    def update(
        self, z: torch.Tensor, targets: torch.Tensor, accepted: torch.Tensor
    ) -> None:
        """Downdate the evicted block, then reuse its slots for new samples."""
        slots = self._victims(accepted)
        g = self.p.index_select(1, slots)
        inv, _ = torch.linalg.inv_ex(g.index_select(0, slots))
        projection = g @ inv
        self.p.addmm_(projection, g.T, alpha=-1)
        self.c.addmm_(projection, self.c.index_select(0, slots), alpha=-1)
        self.p.index_fill_(0, slots, 0)
        self.p.index_fill_(1, slots, 0)
        self.c.index_fill_(0, slots, 0)

        cross = self.kernel(self.z, z)
        cross.masked_fill_((self.age == 0)[:, None], 0)
        u = self.p @ cross
        schur = self.kernel(z, z) - cross.T @ u
        schur.diagonal().add_(100)
        inv, _ = torch.linalg.inv_ex(schur)
        error = targets.double() - cross.T @ self.c
        u[slots] = -torch.eye(len(z), device=z.device, dtype=z.dtype)
        correction = u @ inv
        self.p.addmm_(correction, u.T)
        self.c.addmm_(correction, error, alpha=-1)
        self.z[slots] = z
        self.norm2[slots] = z.square().sum(1)
        self.accepted[slots] = accepted
        self.age[slots] = self.clock + torch.arange(1, len(z) + 1, device=z.device)
        self.clock += len(z)

    def predict(self, hidden: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        if not self.clock:
            return hidden
        x = self.features(hidden, embeddings)
        return (self.kernel(x, self.z) @ self.c).to(hidden.dtype)
