"""Real headless GPU parity against the original task and PhysX articulation."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import isaacgym
import torch
from hydra import compose, initialize_config_module
from torch.utils.checkpoint import checkpoint
from isaacgymenvs.utils.utils import set_seed

from super_sapg.algorithm.config import SuperSapgCfg
from super_sapg.algorithm.networks import init_obs_history
from super_sapg.algorithm.runner import WorldModelRunner
from super_sapg.tasks.env import make_env
from super_sapg.tasks.mdp import REWARD_SCALE
from super_sapg.tasks.rotations import mat_to_quat, mv
from super_sapg.tasks.state import apply_action, unpack


class AllegroKukaParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with initialize_config_module(config_module="super_sapg.cfg", version_base="1.1"):
            raw = compose(config_name="config", overrides=[
                "num_envs=16", "task.env.episodeLength=13", "task.env.actionsMovingAverage=0.65",
                "algo.wm_hidden=[64,64]", "algo.actor_mlp_hidden=[64,48,32]",
                "algo.compile=false", "algo.cuda_graph=off",
            ])
        cfg = SuperSapgCfg.from_hydra_cfg(raw)
        set_seed(cfg.seed)
        env = make_env(raw)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.runner = WorldModelRunner(env, cfg, Path(cls.temp.name))
        cls.addClassCleanup(cls.runner.close)
        cls.errors, cls.counts = cls.measure(cls.runner)
        print(f"16 envs x 40 steps: {cls.errors}, {cls.counts}", flush=True)

    @staticmethod
    @torch.no_grad()
    def measure(runner):
        from isaacgym import gymtorch

        env, reader, mdp = runner.env, runner.reader, runner.mdp
        jacobian = gymtorch.wrap_tensor(env.gym.acquire_jacobian_tensor(env.sim, "allegro"))
        errors = {key: 0.0 for key in ("palm_pos", "palm_rot", "tips", "jacobian_velocity",
                                       "rigid_linvel", "rigid_angvel", "action", "obs", "reward")}
        counts = dict(valid=0, terminated=0, truncated=0, success=0, goal_reset=0, reset_mismatch=0)

        def record(name, actual, expected):
            errors[name] = max(errors[name], (actual - expected).abs().max().item())

        for i in range(40):
            # Force a fall and a near-goal pair so reward and reset cases are covered.
            # The real environment still owns all reset handling.
            if i == 3:
                env.root_state_tensor[env.object_indices[0], 2] = 0.05
                indices = env.object_indices[:1].to(dtype=torch.int32)
                env.gym.set_actor_root_state_tensor_indexed(
                    env.sim, gymtorch.unwrap_tensor(env.root_state_tensor), gymtorch.unwrap_tensor(indices), 1,
                )
            if i == 5:
                env.goal_states[1, :7] = env.object_pose[1]
                env.goal_states[2, :7] = env.object_pose[2]
                env.successes[2] = env.max_consecutive_successes - 1

            previous = reader.memory()
            valid = ~env.reset_buf.bool()
            action = 2 * torch.rand_like(env.zero_actions()) - 1
            expected_target = apply_action(previous, action, reader.bounds)
            env.step(action)
            env.gym.refresh_jacobian_tensors(env.sim)
            x = reader.state()
            q, qd, _, _, _, _ = unpack(x)
            palm, rotation, linear, angular, tips = mdp.fk.forward(q, qd)
            quat = mat_to_quat(rotation)
            record("palm_pos", palm, env.palm_center_pos)
            record("palm_rot", quat, reader.canonical_obs(env.obs_buf)[:, 49:53])
            record("tips", tips, env.fingertip_pos_offset)
            velocity_jacobian = mv(jacobian[:, env.allegro_palm_handle - 1], qd)
            record("jacobian_velocity", torch.cat((linear, angular), -1), velocity_jacobian)
            record("rigid_linvel", linear, env._palm_state[:, 7:10])
            record("rigid_angvel", angular, env._palm_state[:, 10:13])
            record("action", expected_target[valid], env.cur_targets[valid])

            latest = reader.memory()
            memory = mdp.command_step(previous, latest["goal_pos"], latest["goal_quat"])
            memory["tolerance"] = latest["tolerance"]
            before, after, info = mdp.tracker_step(x, memory, palm_velocity=reader.palm_velocity())
            reward = mdp.rewards(x, info)
            obs = mdp.observation(x, before, info, reward)
            terminated, truncated = mdp.terminations(x, after, info)
            real_terminated, real_truncated = reader.terminations()
            counts["reset_mismatch"] += ((real_terminated | real_truncated) != env.reset_buf.bool()).sum().item()
            counts["reset_mismatch"] += ((terminated != real_terminated) & valid).sum().item()
            counts["reset_mismatch"] += ((truncated != real_truncated) & valid).sum().item()
            counts["valid"] += valid.sum().item()
            counts["terminated"] += (real_terminated & valid).sum().item()
            counts["truncated"] += (real_truncated & valid).sum().item()
            counts["success"] += (after["goal_reset"].squeeze(-1).bool() & valid).sum().item()
            counts["goal_reset"] += (previous["goal_reset"].squeeze(-1).bool() & valid).sum().item()
            record("obs", obs[valid], reader.canonical_obs(env.obs_buf)[valid])
            record("reward", reward[valid], env.rew_buf[valid] * REWARD_SCALE)
        return errors, counts

    def test_native_mdp_and_kinematic_jacobian(self):
        for key in ("palm_pos", "palm_rot", "tips", "jacobian_velocity", "obs", "reward"):
            self.assertLess(self.errors[key], 1e-4, key)
        self.assertLess(self.errors["action"], 1e-5)
        self.assertEqual(self.counts["reset_mismatch"], 0)
        for key in ("terminated", "truncated", "success", "goal_reset"):
            self.assertGreater(self.counts[key], 0, key)

    def test_rigid_body_velocity_threshold(self):
        # PhysX TGS exports solver-integrated link twists, which can differ from
        # J(q) @ qd evaluated at the reported DOF state. The Jacobian check stays strict.
        for name in ("rigid_linvel", "rigid_angvel"):
            with self.subTest(field=name):
                self.assertLess(self.errors[name], 0.05, name)

    def test_soft_imagination_16_steps(self):
        runner = self.runner
        x0, memory0 = runner.reader.state(), runner.reader.memory()
        obs0 = runner.reader.canonical_obs(runner.env.obs_buf)
        positions, rotations = runner.reader.sample_goals(16, len(obs0))
        # Enable a nonzero action-to-state Jacobian at initialization.
        with torch.no_grad():
            runner.wm.net[-1].weight.normal_(std=1e-4)
        rng = torch.cuda.get_rng_state(runner.device)

        def gradients(checkpointed):
            torch.cuda.set_rng_state(rng, runner.device)
            x, memory = x0, memory0
            history = init_obs_history(obs0, runner.cfg.actor_history_len)
            history = runner.mdp.noisy_observation(history.flatten(0, 1)).reshape_as(history)
            actor_state, actor_obs = runner.actor.prepare_imagination_state(history), history[:, -1]
            rewards = []
            for t in range(16):
                args = (x, memory, actor_obs, actor_state, positions[t], rotations[t], True)
                if checkpointed:
                    step = checkpoint(runner.imagination_step, *args, use_reentrant=False, preserve_rng_state=True)
                else:
                    step = runner.imagination_step(*args)
                x, memory, _, reward, cont, _, _, actor_state, actor_obs = step
                rewards.append((reward * cont).mean())
            rewards = torch.stack(rewards)
            self.assertTrue(torch.isfinite(rewards).all())
            return torch.autograd.grad(rewards.sum(), tuple(runner.actor.parameters()))

        eager, replay = gradients(False), gradients(True)
        for direct, recomputed in zip(eager, replay):
            self.assertTrue(torch.isfinite(recomputed).all())
            torch.testing.assert_close(direct, recomputed, atol=0, rtol=0)
        grads = dict(zip(dict(runner.actor.named_parameters()), replay))
        for name in ("leader", "net.0.weight"):
            self.assertGreater(grads[name].abs().max().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Inductor")
    def test_training_with_fullgraph_compile_and_cuda_graph_replay(self):
        for network in ("mlp", "lstm"):
            with self.subTest(network=network):
                self.assert_compiled_training(network)

    def assert_compiled_training(self, network):
        cfg = replace(
            self.runner.cfg, compile=True, cuda_graph="wm-actor-critic", failure_warmup_iters=5,
            wm_window=2, wm_batch=16, wm_batches=1, horizon=3, pi_batch=16, critic_epochs=1,
            actor_network=network, actor_mlp_hidden=(768, 512, 256), profile=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = WorldModelRunner(self.runner.env, cfg, Path(directory))
            try:
                for iteration in range(10):
                    runner.iteration = iteration
                    stats = runner.train_iteration()
                    if iteration == 0:
                        self.assertEqual(runner.buffer.size, cfg.actor_history_len)
                    for key in ("wm_loss", "actor_loss", "critic_loss", "failure_loss", "actor_grad_norm"):
                        self.assertTrue(torch.isfinite(stats[key]), key)
                    if iteration in (4, 9):
                        self.assertEqual(runner._actor_failure_enabled, iteration >= cfg.failure_warmup_iters)
                        for update in (runner._wm_update, runner._actor_graph, runner._critic_update):
                            self.assertIsNotNone(update.graph)
                self.assertEqual(sum(runner.nonfinite.values()).item(), 0)
                self.assertEqual(runner.policy_ema.updates.item(), 10)
            finally:
                runner.close()
                torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
