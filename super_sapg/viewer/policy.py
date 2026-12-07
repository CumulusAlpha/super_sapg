"""Checkpoint policy selection and open-loop world model tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch

from ..algorithm.checkpoint import read_checkpoint
from ..algorithm.config import SuperSapgCfg
from ..algorithm.networks import AnchoredSapgActor, FailureHead, WorldModel
from ..tasks.mdp import OBS_DIM
from ..tasks.rotations import so3_log
from ..tasks.sim import SimReader
from ..tasks.state import ACTION_DIM, dynamics_state, unpack

EMA = "EMA Actor"
LIVE = "Live Actor"


@dataclass
class PlaybackPolicy:
    cfg: SuperSapgCfg
    actors: Dict[str, AnchoredSapgActor]
    wm: Optional[WorldModel]
    failure: Optional[FailureHead]

    @classmethod
    def load(cls, path: Path, device: str, actor_only: bool) -> PlaybackPolicy:
        state = read_checkpoint(path)
        cfg = SuperSapgCfg(**{**state["cfg"], "device": device})
        modules = state["modules"]

        def restore(model: torch.nn.Module, weights: dict) -> torch.nn.Module:
            model.load_state_dict(weights)
            return model.to(device).requires_grad_(False).eval()

        with torch.random.fork_rng(devices=[]):
            actors = {}
            ema = (state.get("ema") or {}).get("actor")
            if ema is not None:
                actors[EMA] = restore(AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg), ema)
            if "actor" in modules:
                actors[LIVE] = restore(AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg), modules["actor"])
            if not actors:
                raise ValueError(f"{path} contains no actor")
            wm = None if actor_only or "wm" not in modules else restore(
                WorldModel(cfg.wm_hidden, amp=False), modules["wm"])
            failure = None if actor_only or "failure" not in modules else restore(
                FailureHead(), modules["failure"])
        return cls(cfg, actors, wm, failure)


class WorldModelTracker:
    def __init__(self, reader: SimReader, wm: WorldModel, horizon: int):
        self.reader = reader
        self.wm = wm
        self.horizon = horizon
        self.prediction = reader.state()
        self.age = torch.zeros(len(self.prediction), dtype=torch.long, device=self.prediction.device)

    def reseed(self, env_ids: Optional[torch.Tensor] = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prediction[ids] = self.reader.state()[ids]
        self.age[ids] = 0

    def before_step(self) -> None:
        reseed = self.age >= self.horizon
        self.prediction = torch.where(reseed[:, None], self.reader.state(), self.prediction)
        self.age.masked_fill_(reseed, 0)
        self.dynamics = dynamics_state(self.prediction, self.reader.memory())

    def after_step(self, target: torch.Tensor, prev_done: torch.Tensor, real: torch.Tensor) -> None:
        # The terminal frame still belongs to the old episode. The following
        # pre_physics_step resets PhysX, so that transition has no WM target.
        predicted = self.wm(self.prediction, target, self.dynamics)
        self.prediction = torch.where(prev_done[:, None], real, predicted)
        self.age = torch.where(prev_done, 0, self.age + 1)

    def errors(self, real: torch.Tensor) -> Dict[str, torch.Tensor]:
        q, _, p, rot, _, _ = unpack(self.prediction)
        real_q, _, real_p, real_rot, _, _ = unpack(real)
        return {
            "wm_obj_pos_err": (p - real_p).norm(dim=-1),
            "wm_obj_rot_err_deg": torch.rad2deg(so3_log(rot.transpose(-1, -2) @ real_rot).norm(dim=-1)),
            "wm_joint_pos_err": (q - real_q).square().mean(dim=-1).sqrt(),
        }
