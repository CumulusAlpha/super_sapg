"""Device-resident time/environment replay with reset-aware training masks."""

import torch
from torch.nn import functional as F


class ReplayBuffer:
    def __init__(self, capacity, num_envs, device, holdout_fraction):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = torch.device(device)
        holdout = max(1, int(num_envs * holdout_fraction)) if holdout_fraction else 0
        self.train_end = max(4, num_envs - holdout)
        self.ptr = 0
        self.size = 0
        self.data = {}
        self.failure_pools = {}

    def add(self, **transition):
        if not self.data:
            self.data = {key: value.new_empty((self.capacity, *value.shape)) for key, value in transition.items()}
        self.failure_pools.clear()
        for key, value in transition.items():
            if value.is_floating_point():
                value = torch.where(torch.isfinite(value), value, 0.0)
            self.data[key][self.ptr].copy_(value)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_starts(self, source_groups, num_groups, history_len=1):
        """Draw valid starts from each requested group; holdout environments stay eligible."""
        row = torch.randint(self.size, (len(source_groups),), device=self.device)
        num_slots = (self.num_envs + num_groups - 1) // num_groups
        slot = torch.randint(num_slots, (len(source_groups),), device=self.device)
        env = slot * num_groups + source_groups
        # Reject padding in the last slot for groups with one fewer environment.
        valid = (env < self.num_envs) & self.data["valid"][row, env.clamp_max(self.num_envs - 1)]
        invalid = (~valid).nonzero().flatten()
        for group in range(num_groups):
            spots = invalid[source_groups[invalid] == group]
            if spots.numel():
                candidates = self.data["valid"][:self.size, group::num_groups].nonzero()
                if not len(candidates):
                    raise RuntimeError(f"Environment group {group} contains no valid imagination starts")
                replacement = candidates[torch.randint(len(candidates), (len(spots),), device=self.device)]
                row[spots], env[spots] = replacement[:, 0], replacement[:, 1] * num_groups + group
        starts = {key: self.data[key][row, env] for key in ("x", "memory", "obs")}
        # Build the window in chronological order so it cannot wrap past the oldest row.
        oldest = (self.ptr - self.size) % self.capacity
        slots = torch.arange(history_len, device=self.device)
        times = (row[:, None] - oldest) % self.capacity + slots - (history_len - 1)
        rows = (oldest + times.clamp_min(0)) % self.capacity
        lanes = env[:, None]
        previous = slots < history_len - 1
        boundary = (times < 0) | (previous & (self.data["done"][rows, lanes] | ~self.data["valid"][rows, lanes]))
        # A done on the sampled transition ends the episode after its observation.
        first = torch.where(boundary, slots + 1, 0).amax(dim=1, keepdim=True)
        history_rows = rows.gather(1, torch.maximum(slots, first))
        starts["obs_history"] = self.data["obs"][history_rows, lanes]
        starts["env"] = env
        return starts

    def _failures(self, horizon, count, lo, hi):
        key = (horizon, count, lo, hi)
        if key not in self.failure_pools:
            rows = (self.ptr - self.size + torch.arange(self.size, device=self.device)) % self.capacity
            end = self.data["done"][rows, lo:hi]
            valid = self.data["valid"][rows, lo:hi]
            fail = self.data["terminated"][rows, lo:hi] & valid
            t = torch.arange(self.size, device=self.device)[:, None]
            boundary = torch.where(end | ~valid, t, self.size)
            next_boundary = boundary.flip(0).cummin(0).values.flip(0)[:count]
            safe = next_boundary.clamp_max(self.size - 1)
            before_failure = ((next_boundary < self.size) & (next_boundary - t[:count] < horizon)
                              & fail.gather(0, safe)).flatten()
            self.failure_pools[key] = (before_failure, before_failure.cumsum(0))
        return self.failure_pools[key]

    def sample(self, batch, window, holdout=False, failure_frac=0.0, failure_horizon=16):
        lo, hi = (self.train_end, self.num_envs) if holdout else (0, self.train_end)
        count, width = self.size - window + 1, hi - lo
        if count <= 0 or width <= 0:
            raise ValueError("Replay split is empty or does not contain a full window")
        total = count * width
        ids = torch.randint(total, (batch,), device=self.device)
        importance = torch.ones(batch, device=self.device)
        oversample = int(batch * failure_frac)
        if oversample:
            failure, prefix = self._failures(failure_horizon, count, lo, hi)
            n = prefix[-1]
            ranks = (torch.rand(oversample, device=self.device, dtype=torch.float64) * n).long() + 1
            selected = torch.searchsorted(prefix, ranks).clamp_max(total - 1)
            ids[:oversample] = torch.where(n > 0, selected, ids[:oversample])
            q = (n > 0).float() * (oversample / batch)
            importance = ((1 - q) + q * total * failure[ids].float() / n.clamp_min(1)).reciprocal()
        t, env = ids // width, ids % width + lo
        rows = (self.ptr - self.size + t[:, None] + torch.arange(window, device=self.device)) % self.capacity
        keys = ("x", "x1", "memory", "target", "done", "terminated", "valid")
        out = {key: self.data[key][rows, env[:, None]] for key in keys}
        alive = F.pad(~out["done"][:, :-1], (1, 0), value=True)
        out["mask"] = (alive & out["valid"]).cumprod(1).float()
        out["importance"] = importance[:, None]
        return out

    def state_dict(self):
        return {
            "size": self.size, "ptr": self.ptr,
            "data": {key: value[:self.size].detach().cpu() for key, value in self.data.items()},
        }

    def load_state_dict(self, state):
        self.size, self.ptr = state["size"], state["ptr"]
        self.failure_pools.clear()
        self.data = {}
        for key, value in state["data"].items():
            storage = torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self.device)
            storage[:self.size].copy_(value)
            self.data[key] = storage
