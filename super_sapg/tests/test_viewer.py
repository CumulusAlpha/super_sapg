"""Unit and smoke tests for the Viser playback viewer, URDF FK, and World Model tracker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

from super_sapg.tasks.env import prepare_isaacgym

prepare_isaacgym()

import numpy as np
import torch

from super_sapg.algorithm.networks import WorldModel
from super_sapg.tasks.kinematics import AllegroKukaFK, URDF
from super_sapg.tasks.rotations import mat_to_quat
from super_sapg.tasks.state import ACTION_DIM, STATE_DIM, pack
from super_sapg.viewer.geometry import RobotGeometry, render_quaternions, resolve_mesh, xyzw_to_wxyz
from super_sapg.viewer.policy import WorldModelTracker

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
    def test_viewer_smoke_with_checkpoint(self) -> None:
        ckpt = Path("runs/super_sapg/2026-12-07_16-30-25-199726/model_7000.pt")
        if not ckpt.is_file():
            self.skipTest(f"Checkpoint not found: {ckpt}")

        from copy import deepcopy
        from hydra import compose, initialize_config_module
        import isaacgymenvs
        from isaacgymenvs.utils.utils import set_seed
        from super_sapg.algorithm.config import SuperSapgCfg
        from super_sapg.viewer import SapgViserViewer

        with initialize_config_module(config_module="super_sapg.cfg", version_base="1.1"):
            cfg = compose(
                config_name="config",
                overrides=[
                    f"checkpoint={ckpt}",
                    "play.num_envs=2",
                    "play.port=18081",
                    "play.max_steps=10",
                ],
            )
        algo = SuperSapgCfg.from_hydra_cfg(cfg)
        set_seed(algo.seed)
        play_cfg = deepcopy(cfg)
        play_cfg.num_envs = 2
        play_cfg.task.env.numEnvs = 2
        env = isaacgymenvs.make(
            seed=algo.seed,
            task=cfg.task.name,
            num_envs=2,
            sim_device=cfg.sim_device,
            rl_device=cfg.rl_device,
            graphics_device_id=cfg.graphics_device_id,
            headless=True,
            force_render=False,
            cfg=play_cfg,
        )
        viewer = SapgViserViewer(env, ckpt, cfg.play)
        try:
            # Exercise pause, single step, env switch, and reset.
            viewer.pause()
            viewer._single_step()
            self.assertEqual(viewer.playback.steps, 1)
            viewer._select_env(1)
            self.assertEqual(viewer.view.selected, 1)
            viewer._reset_env(1, False)
            viewer.resume()
            viewer.run(max_steps=5, catch_signals=False)
            self.assertGreaterEqual(viewer.playback.steps, 5)
        finally:
            pass


if __name__ == "__main__":
    unittest.main()
