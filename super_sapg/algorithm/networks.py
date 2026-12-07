"""State-only world model and anchored SAPG policy networks."""

import torch
from torch import nn

from ..tasks.state import ACTION_DIM, DELTA_DIM, DYNAMICS_DIM, NUM_JOINTS, STATE_DIM, integrate
from .common import EmpiricalNorm, RunningNorm, mlp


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
    def __init__(self):
        super().__init__()
        dim = STATE_DIM + ACTION_DIM + 4
        self.norm = RunningNorm(dim)
        self.net = mlp(dim, [256, 128], 1)

    @staticmethod
    def features(x, memory, target):
        return torch.cat((x, target, memory["scales"], memory["object_init_z"]), -1)

    def forward(self, features):
        return self.net(self.norm(features)).squeeze(-1)


class AnchoredSapgActor(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg):
        super().__init__()
        self.norm = EmpiricalNorm(obs_dim)
        dim = cfg.sapg_group_embedding_dim
        self.net = mlp(obs_dim + dim, [512, 256, 128], action_dim)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.leader = nn.Parameter(torch.randn(dim))
        n_followers = cfg.sapg_num_groups - 1
        axes = torch.linalg.qr(torch.randn(dim, n_followers)).Q.T.contiguous()
        scales = torch.linspace(cfg.sapg_follower_emb_scale, cfg.sapg_follower_emb_scale_low, n_followers)
        self.register_buffer("follower_offsets", axes * scales[:, None])

    def group_embeddings(self):
        return torch.cat((self.leader.detach() + self.follower_offsets, self.leader[None]), dim=0)

    def action_mean(self, obs, groups=None):
        embedding = self.leader.expand(*obs.shape[:-1], -1) if groups is None else self.group_embeddings()[groups]
        return self.net(torch.cat((self.norm(obs), embedding), -1))

    def forward(self, obs):
        return self.action_mean(obs).tanh()


class Critic(nn.Module):
    """Value function for the leader on clean observations with value normalization."""

    def __init__(self, dim, amp):
        super().__init__()
        self.amp = amp
        self.norm = RunningNorm(dim)
        self.value_norm = RunningNorm(1)
        self.net = mlp(dim, [512, 512, 256, 128], 1)

    def forward(self, features):
        features = self.norm(features)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and features.is_cuda):
            raw = self.net(features).float().squeeze(-1)
        return raw * self.value_norm.std().squeeze(-1) + self.value_norm.mean.squeeze(-1)
