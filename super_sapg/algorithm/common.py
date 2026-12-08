"""MLP and running normalizers adapted from the SuperMimic reference implementation
(MIT License, Chong Zhang / ETH Zurich); see ``rotations.py`` for provenance.
"""

from typing import List, Optional

from contextlib import contextmanager

import torch
import torch.nn as nn


@contextmanager
def freeze_parameters(*modules: nn.Module):
    """Freeze weights while preserving gradients through module inputs."""
    params = [p for module in modules for p in module.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


def mlp(inp: int, hidden: List[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, optionally frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: Optional[float] = None, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Merge the finite, eligible rows without materializing a variable-size tensor."""
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0:
            return
        valid = torch.isfinite(x).all(-1)
        if mask is not None:
            valid = valid & mask.reshape(-1)
        if self.max_count is not None:
            valid = valid & (valid.long().cumsum(0) <= (self.max_count - self.count).floor())
        n = valid.sum()
        safe = torch.where(valid[:, None], x, 0.0)
        m = safe.sum(0) / n.clamp_min(1)
        centered = torch.where(valid[:, None], safe - m, 0.0)
        v = centered.square().sum(0) / n.clamp_min(1)
        self._merge(n, m, v)

    def _merge(self, n, m, v):
        tot = self.count + n
        delta = m - self.mean
        denominator = tot.clamp_min(1)
        next_mean = self.mean + delta * n / denominator
        next_var = (self.var * self.count + v * n + delta**2 * self.count * n / denominator) / denominator
        self.mean.copy_(torch.where(n > 0, next_mean, self.mean))
        self.var.copy_(torch.where(n > 0, next_var, self.var))
        self.count.copy_(tot)

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


class EmpiricalNorm(nn.Module):
    """Exact rsl-rl empirical normalization (what the PPO/SAPG actor of this task uses)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(dim).unsqueeze(0))
        self.register_buffer("_var", torch.ones(dim).unsqueeze(0))
        self.register_buffer("_std", torch.ones(dim).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update(self, x, mask=None):
        """World-model collection path; invalid rows are excluded from the statistics."""
        x = x.reshape(-1, x.shape[-1])
        valid = torch.isfinite(x).all(-1)
        if mask is not None:
            valid = valid & mask.reshape(-1)
        count_x = valid.sum()
        safe = torch.where(valid[:, None], x, 0.0)
        mean_x = safe.sum(0, keepdim=True) / count_x.clamp_min(1)
        centered = torch.where(valid[:, None], safe - mean_x, 0.0)
        var_x = centered.square().sum(0, keepdim=True) / count_x.clamp_min(1)
        self.count += count_x
        rate = count_x / self.count.clamp_min(1)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        self._std.copy_(torch.sqrt(self._var))

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)


class PolicyEMA:
    """Graph-safe parameter EMA of the actor; playback/evaluation use the averaged weights."""

    def __init__(self, actor: nn.Module, decay: float):
        if not 0 <= decay < 1:
            raise ValueError("pi_ema must satisfy 0 <= pi_ema < 1")
        self.decay = decay
        self.actor = _deepcopy_eval(actor)
        self.updates = torch.zeros((), dtype=torch.long, device=next(actor.parameters()).device)

    @torch.no_grad()
    def update(self, actor: nn.Module, applied: torch.Tensor):
        """Average optimizer-owned trainable weights and buffers after a successful actor step."""
        first = self.updates == 0
        live = list(actor.parameters()) + list(actor.buffers())
        averaged = list(self.actor.parameters()) + list(self.actor.buffers())
        for target, source in zip(averaged, live):
            if target.is_floating_point():
                source = torch.where(first, source, torch.lerp(target, source, 1 - self.decay))
            target.copy_(torch.where(applied, source, target))
        self.updates.add_(applied)

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), decay=self.decay, updates=int(self.updates.item()))

    @torch.no_grad()
    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.updates.fill_(state["updates"])
        self.decay = state["decay"]


def _deepcopy_eval(module: nn.Module) -> nn.Module:
    from copy import deepcopy

    return deepcopy(module).requires_grad_(False).eval()
