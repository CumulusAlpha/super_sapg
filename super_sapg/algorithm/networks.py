"""State-only world model and anchored SAPG policy networks."""

import torch
from torch import nn

from ..tasks.state import ACTION_DIM, DELTA_DIM, DYNAMICS_DIM, NUM_JOINTS, STATE_DIM, integrate
from .common import EmpiricalNorm, RunningNorm, mlp


def init_obs_history(obs, history_len):
    return obs[:, None, :].repeat(1, history_len, 1)


def push_obs_history(history, obs, done=None):
    frame = obs[:, None, :]
    shifted = torch.cat((history[:, 1:], frame), dim=1)
    return shifted if done is None else torch.where(done[:, None, None], frame, shifted)


class WorldModel(nn.Module):
    def __init__(self, hidden, amp):
        super().__init__()
        self.amp = amp
        dim = DYNAMICS_DIM + ACTION_DIM
        self.norm = RunningNorm(dim)
        self.net = mlp(dim, hidden, DELTA_DIM, act=nn.SiLU, layer_norm=True)
        self.delta_norm = RunningNorm(DELTA_DIM, eps=1e-4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("error_floor", torch.tensor(
            [0.003] * NUM_JOINTS + [0.05] * NUM_JOINTS + [0.001] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3
        ))

    def forward(self, x, target, dynamics):
        features = self.norm(torch.cat((dynamics, target), -1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            delta = self.net(features)
        return integrate(x, delta.float() * self.delta_norm.std() + self.delta_norm.mean)


class FailureHead(nn.Module):
    def __init__(self, amp=False):
        super().__init__()
        self.amp = amp
        dim = STATE_DIM + ACTION_DIM + 4
        self.norm = RunningNorm(dim)
        self.net = mlp(dim, [256, 128], 1)

    @staticmethod
    def features(x, memory, target):
        return torch.cat((x, target, memory["scales"], memory["object_init_z"]), -1)

    def forward(self, features):
        normed = self.norm(features)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and normed.is_cuda):
            logits = self.net(normed)
        return logits.float().squeeze(-1)


class AnchoredSapgActor(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg):
        super().__init__()
        self.amp = getattr(cfg, "amp", False)
        self.norm = EmpiricalNorm(obs_dim)
        self.network = cfg.actor_network
        self.history_len = cfg.actor_history_len
        self.obs_dim = obs_dim
        dim = cfg.sapg_group_embedding_dim
        if self.network == "lstm":
            self.rnn = nn.LSTMCell(obs_dim + dim, cfg.actor_rnn_units)
            self.rnn_norm = nn.LayerNorm(cfg.actor_rnn_units)
            features = cfg.actor_rnn_units
        else:
            features = obs_dim * self.history_len + dim
        layer_norm = getattr(cfg, "actor_layer_norm", True)
        self.net = mlp(features, cfg.actor_mlp_hidden, action_dim, act=nn.ELU, layer_norm=layer_norm)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.leader = nn.Parameter(torch.randn(dim))
        n_followers = cfg.sapg_num_groups - 1
        axes = torch.linalg.qr(torch.randn(dim, n_followers)).Q.T.contiguous()
        scales = torch.linspace(cfg.sapg_follower_emb_scale, cfg.sapg_follower_emb_scale_low, n_followers)
        self.register_buffer("follower_offsets", axes * scales[:, None])

    def group_embeddings(self):
        return torch.cat((self.leader.detach() + self.follower_offsets, self.leader[None]), dim=0)

    def init_state(self, batch_size, device=None, dtype=None):
        """Allocate recurrent tensors or a history with all lanes awaiting their first frame."""
        if self.network == "lstm":
            shape = (batch_size, self.rnn.hidden_size)
            return (self.leader.new_zeros(shape, device=device, dtype=dtype),
                    self.leader.new_zeros(shape, device=device, dtype=dtype))
        history = self.leader.new_zeros((batch_size, self.history_len, self.obs_dim), device=device, dtype=dtype)
        initialized = torch.zeros(batch_size, device=history.device, dtype=torch.bool)
        return history, initialized

    def reset_state(self, state, done):
        if self.network == "lstm":
            h, c = state
            return h.masked_fill(done[:, None], 0), c.masked_fill(done[:, None], 0)
        history, initialized = state
        return history, initialized & ~done

    def action_mean(self, obs, groups=None, state=None, done=None):
        if state is None:
            state = self.init_state(len(obs), obs.device, obs.dtype)
        if done is not None:
            state = self.reset_state(state, done)
        embedding = self.leader.expand(len(obs), -1) if groups is None else self.group_embeddings()[groups]
        if self.network == "lstm":
            h, c = self.rnn(torch.cat((self.norm(obs), embedding), -1), state)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and obs.is_cuda):
                mean = self.net(self.rnn_norm(h))
            return mean.float(), (h, c)
        history, initialized = state
        history = push_obs_history(history, obs, ~initialized)
        features = torch.cat((self.norm(history).flatten(1), embedding), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and obs.is_cuda):
            mean = self.net(features)
        return mean.float(), (history, torch.ones_like(initialized))

    def forward(self, obs, state=None, done=None):
        mean, state = self.action_mean(obs, state=state, done=done)
        return mean.tanh(), state

    @torch.no_grad()
    def prepare_imagination_state(self, obs_history):
        """Prepare the state immediately before consuming the last frame."""
        if self.network == "mlp":
            # Keep the state shape fixed. The first slot is dropped on the first step.
            history = torch.cat((obs_history[:, :1], obs_history[:, :-1]), dim=1)
            initialized = torch.ones(len(history), device=history.device, dtype=torch.bool)
            return history, initialized
        state = self.init_state(len(obs_history), obs_history.device, obs_history.dtype)
        prefix = self.norm(obs_history[:, :-1])
        embedding = self.leader.expand(*prefix.shape[:2], -1)
        for frame in torch.cat((prefix, embedding), -1).unbind(dim=1):
            state = self.rnn(frame, state)
        return state

    def embedding_weights(self):
        weights = self.rnn.weight_ih if self.network == "lstm" else self.net[0].weight
        return weights[:, -self.leader.numel():]


class Critic(nn.Module):
    """Value function for the leader on clean observations with value normalization."""

    def __init__(self, dim, amp, layer_norm=True):
        super().__init__()
        self.amp = amp
        self.norm = RunningNorm(dim)
        self.value_norm = RunningNorm(1)
        self.net = mlp(dim, [512, 512, 256, 128], 1, layer_norm=layer_norm)

    def forward_normalized(self, normed_features):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and normed_features.is_cuda):
            raw = self.net(normed_features).float().squeeze(-1)
        return raw * self.value_norm.std().squeeze(-1) + self.value_norm.mean.squeeze(-1)

    def forward(self, features):
        return self.forward_normalized(self.norm(features))
