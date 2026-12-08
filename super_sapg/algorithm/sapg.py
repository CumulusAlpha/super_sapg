"""Four-group exploration and leader-only imagination start sampling."""

import torch


class SapgGroups:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.leader = cfg.sapg_num_groups - 1
        self.env_groups = torch.arange(cfg.num_envs, device=device) % cfg.sapg_num_groups
        self.env_counts = torch.bincount(self.env_groups, minlength=cfg.sapg_num_groups)
        self.follower_stds = torch.linspace(cfg.sapg_follower_std_high, cfg.sapg_follower_std_low,
                                            self.leader, device=device)

    def exploration_stds(self, iteration):
        cfg = self.cfg
        progress = min(iteration / max(cfg.max_iterations - 1, 1), 1.0)
        leader = (1 - progress) * cfg.sapg_leader_std_init + progress * cfg.sapg_leader_std_final
        ratio = (1 - progress) + progress * cfg.sapg_follower_std_final_ratio
        return torch.cat((ratio * self.follower_stds, self.follower_stds.new_full((1,), leader)))

    def collect_raw_actions(self, actor, obs, stds, state=None, done=None):
        mean, state = actor.action_mean(obs, self.env_groups, state=state, done=done)
        std = stds[self.env_groups, None]
        return mean + std * torch.randn_like(mean), state

    def imagination_starts(self, buffer):
        half = self.cfg.pi_batch // 2
        leader = torch.full((half,), self.leader, device=self.device, dtype=torch.long)
        follower = torch.randint(self.leader, (), device=self.device)
        return buffer.sample_starts(torch.cat((leader, follower.expand(half))), self.cfg.sapg_num_groups,
                                    history_len=self.cfg.actor_history_len)

    @torch.no_grad()
    def embedding_stats(self, actor):
        embedding_weights = actor.embedding_weights()
        projection = actor.follower_offsets @ embedding_weights.T
        return {f"sapg/emb_proj_diff_group_{g}": value for g, value in enumerate(projection.norm(dim=-1))}
