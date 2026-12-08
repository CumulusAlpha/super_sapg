"""Unit and smoke tests for the Viser playback viewer, URDF FK, and World Model tracker."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from super_sapg.tasks.env import prepare_isaacgym

prepare_isaacgym()

import numpy as np
import torch
from hydra import compose, initialize_config_module

from super_sapg.algorithm.checkpoint import CHECKPOINT_VERSION
from super_sapg.algorithm.config import SuperSapgCfg
from super_sapg.algorithm.networks import AnchoredSapgActor, WorldModel
from super_sapg.tasks.kinematics import AllegroKukaFK, URDF
from super_sapg.tasks.mdp import OBS_DIM
from super_sapg.tasks.rotations import mat_to_quat
from super_sapg.tasks.state import ACTION_DIM, STATE_DIM, pack
from super_sapg.viewer.geometry import RobotGeometry, render_quaternions, resolve_mesh, xyzw_to_wxyz
from super_sapg.viewer.playback import REWARDS, Playback
from super_sapg.viewer.policy import EMA, LIVE, WorldModelTracker

DEFAULT_DOFS = (
    "iiwa7_joint_1", "iiwa7_joint_2", "iiwa7_joint_3", "iiwa7_joint_4",
    "iiwa7_joint_5", "iiwa7_joint_6", "iiwa7_joint_7",
    "index_joint_0", "index_joint_1", "index_joint_2", "index_joint_3",
    "middle_joint_0", "middle_joint_1", "middle_joint_2", "middle_joint_3",
    "ring_joint_0", "ring_joint_1", "ring_joint_2", "ring_joint_3",
    "thumb_joint_0", "thumb_joint_1", "thumb_joint_2", "thumb_joint_3",
)


class ViewerGeometryAndTrackerTest(unittest.TestCase):
    def test_urdf_mesh_resolution_and_full_link_fk_parity(self) -> None:
        p1 = resolve_mesh(URDF, "kuka_allegro_description/meshes/iiwa7/visual/link_0.obj")
        p2 = resolve_mesh(URDF, "meshes/touchsensor/visual/touch_sensor_base.obj")
        self.assertTrue(p1.is_file())
        self.assertTrue(p2.is_file())

        geom = RobotGeometry(DEFAULT_DOFS)
        visuals = geom.visuals()
        self.assertGreaterEqual(len(visuals), 25)
        for vis in visuals:
            self.assertGreater(len(vis.vertices), 0)
            self.assertGreater(len(vis.faces), 0)

        fk = AllegroKukaFK(DEFAULT_DOFS, (0.0, 0.0, 0.0), torch.device("cpu"))
        q = 0.25 * torch.randn(4, 23)
        qd = torch.zeros_like(q)
        ref_palm, ref_palm_rot, _, _, ref_tips = fk.forward(q, qd)

        poses = geom.transforms(q)
        palm, palm_rot, tips = geom.debug_frames(poses)

        self.assertLess((palm - ref_palm).abs().max().item(), 1e-5)
        self.assertLess((palm_rot - ref_palm_rot).abs().max().item(), 1e-5)
        self.assertLess((tips - ref_tips).abs().max().item(), 1e-5)

        # Verify xyzw -> wxyz quaternion conversion.
        q_xyzw = mat_to_quat(palm_rot)
        q_wxyz = render_quaternions(palm_rot)
        np.testing.assert_allclose(q_wxyz, xyzw_to_wxyz(q_xyzw.numpy()), atol=1e-6)
        np.testing.assert_allclose(q_wxyz[:, 0], q_xyzw[:, 3].numpy(), atol=1e-6)

    def test_world_model_tracker_step_and_done_reseed(self) -> None:
        batch = 3
        eye_rot = torch.eye(3).expand(batch, 3, 3)
        state0 = pack(
            torch.zeros(batch, 23),
            torch.zeros(batch, 23),
            torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.7], [0.0, 0.0, 0.7]]),
            eye_rot,
            torch.zeros(batch, 3),
            torch.zeros(batch, 3),
        )
        memory = {"scales": torch.ones(batch, 3)}
        fake_reader = SimpleNamespace(
            _state=state0.clone(),
            state=lambda: fake_reader._state.clone(),
            memory=lambda: {k: v.clone() for k, v in memory.items()},
        )
        wm = WorldModel((32, 32), amp=False).eval()
        tracker = WorldModelTracker(fake_reader, wm, horizon=2)

        # Normal open-loop step: age advances 0 -> 1.
        tracker.before_step()
        target = torch.zeros(batch, ACTION_DIM)
        real1 = state0 + 0.01
        real1[:, 46 + 3 : 46 + 12] = eye_rot.flatten(-2)
        prev_done = torch.tensor([False, True, False])
        tracker.after_step(target, prev_done, real1)

        self.assertTrue(torch.isfinite(tracker.prediction).all())
        self.assertEqual(tracker.age.tolist(), [1, 0, 1])
        # Env 1 had prev_done=True, so prediction must equal real1 exactly.
        self.assertLess((tracker.prediction[1] - real1[1]).abs().max().item(), 1e-6)

        # Next step: age 1 -> 2, then before_step reseeds envs with age >= horizon (2).
        tracker.before_step()
        self.assertEqual(tracker.age.tolist(), [1, 0, 1])
        tracker.after_step(target, torch.zeros(batch, dtype=torch.bool), real1)
        self.assertEqual(tracker.age.tolist(), [2, 1, 2])
        fake_reader._state = real1.clone()
        tracker.before_step()
        self.assertEqual(tracker.age.tolist(), [0, 1, 0])
        self.assertLess((tracker.prediction[0] - real1[0]).abs().max().item(), 1e-6)


class ViewerPlaybackSmokeTest(unittest.TestCase):
    def test_observation_history_tracks_done_reset_and_actor_selection(self):
        cfg = SimpleNamespace(sapg_group_embedding_dim=3, sapg_num_groups=4,
                              sapg_follower_emb_scale=2.0, sapg_follower_emb_scale_low=0.3,
                              actor_network="mlp", actor_history_len=3, actor_mlp_hidden=(8,))
        actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg)
        playback = object.__new__(Playback)
        playback.device = torch.device("cpu")
        playback.obs = torch.zeros(2, OBS_DIM)
        playback.prev_done = torch.zeros(2, dtype=torch.bool)
        playback.episode_return = torch.zeros(2)
        playback.steps = 0
        playback.obs_noise = False
        playback.tracker = None
        playback.policy = SimpleNamespace(actors={EMA: actor, LIVE: actor}, failure=None)
        playback.metric_tensors = lambda selected: {}
        not_done = torch.zeros(2, dtype=torch.bool)
        ends = iter((torch.tensor([True, False]), not_done, not_done))
        frames = iter(torch.full_like(playback.obs, t) for t in range(1, 4))
        rewards = torch.zeros(2)
        playback.env = SimpleNamespace(
            device="cpu", num_envs=2,
            step=lambda action: ({"obs": next(frames)}, rewards, next(ends),
                                 {"episode_cumulative": dict.fromkeys(REWARDS[1:], rewards)}),
            cur_targets=torch.zeros(2, ACTION_DIM), goal_states=torch.zeros(2, 7), rew_buf=rewards,
            keypoints_max_dist=torch.zeros(2), closest_keypoint_max_dist=torch.zeros(2),
            reset_idx=lambda ids: None, reset_target_pose=lambda ids: None,
            set_actor_root_state_tensor_indexed=lambda: None,
        )
        playback.reader = SimpleNamespace(
            state=lambda: torch.zeros(2, STATE_DIM), memory=lambda: {},
            canonical_obs=lambda obs: obs,
            mdp=SimpleNamespace(
                geometry=lambda state, memory: {"kp_dist": state[:, :1], "tip_dist": state[:, :4]},
                observation=lambda state, *args: state.new_zeros((len(state), OBS_DIM)),
            ),
        )
        playback.select_actor(EMA)
        playback.step(0)
        self.assertEqual(playback.actor_state[1].tolist(), [False, True])
        playback.step(0)
        torch.testing.assert_close(playback.actor_state[0][:, :, 0], torch.tensor([[1., 1., 1.], [0., 0., 1.]]))
        playback.step(0)
        torch.testing.assert_close(playback.actor_state[0][:, :, 0], torch.tensor([[2., 2., 2.], [0., 1., 2.]]))

        state = tuple(part.clone() for part in playback.actor_state)
        playback.reset(1, goal_only=True)
        torch.testing.assert_close(playback.actor_state, state)
        playback.reset(1)
        self.assertEqual(playback.actor_state[1].tolist(), [True, False])

        playback.select_actor(LIVE)
        torch.testing.assert_close(playback.actor_state, actor.init_state(2))

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU PhysX")
    def test_viewer_smoke_with_checkpoint(self) -> None:
        for network in ("mlp", "lstm"):
            with self.subTest(network=network):
                self.assert_viewer_playback(network)

    def assert_viewer_playback(self, network):
        with initialize_config_module(config_module="super_sapg.cfg", version_base="1.1"):
            raw = compose(config_name="config", overrides=[
                f"algo.actor_network={network}", "algo.actor_rnn_units=16",
                "algo.actor_mlp_hidden=[16]", "algo.wm_hidden=[16]",
            ])
        cfg = SuperSapgCfg.from_hydra_cfg(raw)
        actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg)
        wm = WorldModel(cfg.wm_hidden, amp=False)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"version": CHECKPOINT_VERSION, "cfg": asdict(cfg),
                        "modules": {"actor": actor.state_dict(), "wm": wm.state_dict()}}, checkpoint)
            # IsaacGym keeps a singleton simulation per process.
            result = subprocess.run(
                [sys.executable, "-m", "super_sapg.scripts.play", f"checkpoint={checkpoint}",
                 "play.num_envs=2", "play.host=127.0.0.1", "play.port=0", "play.max_steps=5",
                 "task.env.episodeLength=4"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
