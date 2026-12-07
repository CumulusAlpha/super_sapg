"""Hydra, anchored exploration, replay, gradients, and checkpoint invariants."""

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_module
from torch.utils.checkpoint import checkpoint

from super_sapg.algorithm.acceleration import CudaUpdateGraph
from super_sapg.algorithm.buffer import ReplayBuffer
from super_sapg.algorithm.checkpoint import load_actor, read_checkpoint, restore_training, save_training
from super_sapg.algorithm.common import PolicyEMA
from super_sapg.algorithm.config import SuperSapgCfg
from super_sapg.algorithm.networks import AnchoredSapgActor, Critic
from super_sapg.algorithm.runner import WorldModelRunner, lambda_returns
from super_sapg.algorithm.sapg import SapgGroups
from super_sapg.tasks.mdp import AllegroKukaMDP, KEYPOINTS_GOAL, KEYPOINTS_PALM, OBJECT_QUAT, OBS_DIM
from super_sapg.tasks.state import ACTION_DIM, MEMORY_DIMS, STATE_DIM, flatten_memory


def config(*overrides):
    with initialize_config_module(config_module="super_sapg.cfg", version_base="1.1"):
        return compose(config_name="config", overrides=list(overrides))


def clean_obs(batch):
    obs = torch.zeros(batch, OBS_DIM)
    obs[:, 52] = obs[:, 62] = 1
    corners = torch.tensor([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]]).flatten() * 0.04
    obs[:, KEYPOINTS_PALM] = corners + 0.1
    obs[:, KEYPOINTS_GOAL] = corners - 0.3
    return obs


class SuperSapgTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.cfg = SuperSapgCfg.from_hydra_cfg(config(
            "num_envs=16", "rl_device=cpu", "algo.horizon=2", "algo.pi_batch=16",
            "algo.critic_epochs=1", "algo.critic_minibatches=2", "algo.compile=false", "algo.cuda_graph=off",
            "algo.actor_rnn_units=32", "algo.actor_mlp_hidden=[32,24,16]",
        ))

    def setUp(self):
        torch.manual_seed(42)
        self.actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, self.cfg)
        self.mdp = object.__new__(AllegroKukaMDP)
        self.mdp.cfg = self.cfg

    def test_hydra_composition_and_validation(self):
        raw = config("task=AllegroKuka", "algo=wide_noisy_obs", "num_envs=264", "eval.num_envs=64", "algo.horizon=20",
                     "algo.imagination_obs_noise=False", "seed=78", "algo.wm_hidden=[128,64]")
        cfg = SuperSapgCfg.from_hydra_cfg(raw)
        self.assertEqual((raw.task.name, raw.task.env.subtask), ("AllegroKuka", "reorientation"))
        self.assertEqual((raw.task.env.numEnvs, cfg.num_envs), (264, 264))
        self.assertEqual(raw.eval.num_envs, 64)
        self.assertEqual((cfg.horizon, cfg.imagination_obs_noise, cfg.seed, cfg.wm_hidden), (20, False, 78, (128, 64)))
        self.assertEqual(cfg.cuda_graph, "wm-actor-critic")
        self.assertEqual((cfg.actor_rnn_units, cfg.actor_mlp_hidden), (768, (768, 512, 256)))
        self.assertEqual(SuperSapgCfg.from_hydra_cfg(config("algo.compile=false")).cuda_graph, "wm-critic")
        self.assertFalse(cfg.save_replay)
        self.assertTrue(SuperSapgCfg.from_hydra_cfg(config("algo.save_replay=true")).save_replay)
        with self.assertRaises(ValueError):
            SuperSapgCfg.from_hydra_cfg(config("algo.sapg_num_groups=3"))
        with self.assertRaises(ValueError):
            SuperSapgCfg.from_hydra_cfg(config("algo.imagination_obs_noise=invalid"))
        with self.assertRaises(ValueError):
            SuperSapgCfg.from_hydra_cfg(config("algo.actor_mlp_hidden=[0]"))
        with self.assertRaises(ValueError):
            SuperSapgCfg.from_hydra_cfg(config("algo.v_max=0"))

    def test_anchored_offsets_and_leader_gradient(self):
        offsets = self.actor.follower_offsets.clone()
        torch.testing.assert_close(offsets @ offsets.T, torch.diag(torch.tensor([2.0, 1.15, 0.3]).square()))
        self.actor.group_embeddings()[:3].sum().backward()
        torch.testing.assert_close(self.actor.leader.grad, torch.zeros_like(self.actor.leader))
        opt = torch.optim.Adam(self.actor.parameters(), lr=0.01)
        opt.zero_grad()
        previous_leader = self.actor.leader.detach().clone()
        self.actor(clean_obs(16))[0].sum().backward()
        opt.step()
        self.assertFalse(torch.equal(previous_leader, self.actor.leader))
        self.assertTrue(torch.equal(offsets, self.actor.follower_offsets))
        self.assertNotIn("follower_offsets", dict(self.actor.named_parameters()))
        projections = SapgGroups(self.cfg, "cpu").embedding_stats(self.actor)
        input_weights = self.actor.rnn.weight_ih[:, OBS_DIM:]
        for g, offset in enumerate(offsets):
            torch.testing.assert_close(projections[f"sapg/emb_proj_diff_group_{g}"], (input_weights @ offset).norm())

    def test_collect_group_noise_and_observation(self):
        cfg = self.cfg
        groups = SapgGroups(cfg, "cpu")
        std = groups.exploration_stds(0)
        torch.testing.assert_close(std, torch.tensor([2.0, 1.2, 0.4, 0.8]))
        torch.testing.assert_close(groups.exploration_stds(cfg.max_iterations - 1),
                                   torch.tensor([1.0, 0.6, 0.2, 0.15]))
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.actor, runner.mdp, runner.groups = cfg, self.actor, self.mdp, groups
        runner.device, runner.iteration, runner.sim_steps = torch.device("cpu"), 0, 0
        runner.obs = clean_obs(16)
        runner.done = torch.arange(16) == 0
        initial_state = tuple(torch.ones_like(part) for part in self.actor.init_state(16))
        runner.actor_state = initial_state
        runner.episode_length = torch.zeros(16)
        runner.episode_return = torch.zeros(16)
        runner.completed_episodes = torch.zeros(4)
        runner.group_totals = torch.zeros(2, cfg.sapg_num_groups)
        runner.group_sample_steps = 0
        runner.buffer = ReplayBuffer(8, 16, "cpu", 0.1)
        state = torch.zeros(16, STATE_DIM)
        memory = {key: torch.zeros(16, size) for key, size in MEMORY_DIMS.items()}
        done = torch.arange(16) == 3
        seen = {}

        def step(action):
            seen["action"] = action.clone()
            return {"obs": runner.obs}, torch.ones(16), done, {}

        runner.env = SimpleNamespace(
            device="cpu", step=step, cur_targets=torch.zeros(16, ACTION_DIM),
            successes=torch.zeros(16), lifted_object=torch.arange(16) % 4 == 2,
        )
        runner.reader = SimpleNamespace(state=lambda: state, memory=lambda: memory,
                                        terminations=lambda: (done, torch.zeros_like(done)), canonical_obs=lambda obs: obs)
        self.assertNotIn("ep_return", runner.collection_log_stats())
        runner.env.successes[3] = 2
        noise = torch.linspace(-2, 2, 16 * ACTION_DIM).reshape(16, ACTION_DIM)
        mean_fn = self.actor.action_mean

        def mean(obs, group_ids, actor_state):
            seen["obs"], seen["groups"] = obs.clone(), group_ids.clone()
            seen["state"] = actor_state
            seen["mean"], seen["next_state"] = mean_fn(obs, group_ids, actor_state)
            return seen["mean"], seen["next_state"]

        orig_randn_like = torch.randn_like

        def randn_like(tensor):
            return noise if tensor.shape == noise.shape else orig_randn_like(tensor)

        with patch.object(self.actor, "action_mean", side_effect=mean), patch("torch.randn_like", side_effect=randn_like):
            stats = runner.collect(1)
        torch.testing.assert_close(stats["reward"], torch.tensor(0.01))
        torch.testing.assert_close(seen["groups"], torch.arange(16) % 4)
        torch.testing.assert_close(seen["action"], (seen["mean"] + std[seen["groups"], None] * noise).tanh())
        self.assertFalse(torch.equal(seen["obs"], runner.obs))
        self.assertFalse(runner.buffer.data["valid"][0, 0])
        self.assertTrue(runner.buffer.data["valid"][0, 3])
        self.assertTrue(runner.buffer.data["terminated"][0, 3])
        for key, state_in, state_out, carried in zip(
                ("actor_h", "actor_c"), seen["state"], seen["next_state"], runner.actor_state):
            self.assertEqual(state_in[0].count_nonzero().item(), 0)
            torch.testing.assert_close(state_in[1:], torch.ones_like(state_in[1:]))
            self.assertEqual(carried[[0, 3]].count_nonzero().item(), 0)
            torch.testing.assert_close(carried[1:3], state_out[1:3])
            self.assertEqual(runner.buffer.data[key].dtype, torch.bfloat16)
            torch.testing.assert_close(runner.buffer.data[key][0].float(), state_in)
        raw = seen["mean"] + std[seen["groups"], None] * noise
        torch.testing.assert_close(runner.collection_log_stats()["sapg/pre_tanh_abs_gt_one_group_0"],
                                   (raw[::4].abs() > 1).float().mean())

        done = torch.zeros_like(done)
        self.assertNotIn("ep_return", runner.collect(1))
        done = torch.arange(16) == 7
        runner.env.successes[7] = 4
        runner.collect(1)

        logged = {}
        runner.cfg = replace(cfg, max_iterations=1)
        runner.log_dir = Path("unused")
        runner.writer = SimpleNamespace(add_scalar=lambda name, value, it: logged.update({name: float(value)}))
        runner.save = lambda path: None
        runner.train_iteration = lambda: dict(
            wm_loss=0.0, imag_reward=0.0, actor_loss=0.0, critic_loss=0.0, nonfinite=0,
            sim_steps=runner.sim_steps, **runner.collection_log_stats(),
        )
        runner.learn()
        self.assertEqual((logged["done_count"], logged["ep_len"], logged["successes"]), (2, 2, 3))
        self.assertAlmostEqual(logged["ep_return"], 0.02)
        self.assertEqual(logged["sapg/lifted_rate_group_2"], 1)
        self.assertNotIn("done_count", runner.collection_log_stats())
        self.assertEqual(runner.group_sample_steps, 0)

    def test_noise_preserves_keypoint_geometry(self):
        obs = clean_obs(16).requires_grad_()
        self.mdp.cfg = replace(self.cfg, object_rotation_outlier_prob=1.0)
        noisy = self.mdp.noisy_observation(obs)
        noisy.sum().backward()
        self.assertTrue(torch.isfinite(obs.grad).all())
        self.assertTrue((noisy[:, OBJECT_QUAT][:, 3] >= 0).all())
        torch.testing.assert_close(noisy[:, OBJECT_QUAT].norm(dim=-1), torch.ones(16))
        palm_delta = noisy[:, KEYPOINTS_PALM] - obs[:, KEYPOINTS_PALM]
        goal_delta = noisy[:, KEYPOINTS_GOAL] - obs[:, KEYPOINTS_GOAL]
        torch.testing.assert_close(palm_delta, goal_delta)
        torch.testing.assert_close(noisy[:, 23:59], obs[:, 23:59])

    def test_soft_goal_bonus_requires_a_goal_completion(self):
        mdp = self.mdp
        mdp.keypoint_scale = 1
        mdp.success_steps = 2
        mdp.max_successes = 0
        mdp.goal_bonus = 1000
        mdp.lift_threshold = 0.15
        mdp.tip_scale = mdp.lift_scale = mdp.lift_bonus = mdp.keypoint_reward_scale = 0
        mdp.arm_penalty = mdp.finger_penalty = 0
        distance = torch.tensor([[0.051], [0.049]])
        mdp.geometry = lambda x, memory: {"tip_dist": torch.zeros(2, 4), "kp_dist": distance}
        x = torch.zeros(2, STATE_DIM)
        memory = {name: torch.zeros(2, width) for name, width in MEMORY_DIMS.items()}
        memory["tolerance"].fill_(0.05)
        for index in range(4):
            _, memory, info = mdp.tracker_step(x, memory, soft=True)
            expected_reward = 10.0 if index == 1 else 0.0
            torch.testing.assert_close(mdp.rewards(x, info), torch.tensor([0.0, expected_reward]))
            self.assertEqual(memory["goal_reset"][0, 0].item(), 0)
            if index == 1:
                self.assertEqual(memory["goal_reset"][1, 0].item(), 1)

    def test_imagination_keeps_critic_clean_and_checkpoint_matches_gradients(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.mdp, runner.actor = self.cfg, self.mdp, self.actor
        runner.critic = Critic(OBS_DIM, False)
        clean = clean_obs(16)
        critic_obs, actor_obs, applied = [], [], []
        self.actor.norm.register_forward_pre_hook(lambda module, args: actor_obs.append(args[0].detach().clone()))
        runner.critic.norm.register_forward_pre_hook(lambda module, args: critic_obs.append(args[0].detach().clone()))

        def transition(x, memory, action, goal_pos, goal_quat, failure_enabled):
            applied.append(action.detach().clone())
            next_obs = torch.cat((action, clean[:, ACTION_DIM:]), -1)
            done = torch.zeros(16, dtype=torch.bool)
            return x, memory, next_obs, action.sum(-1), (~done).float(), done

        runner.imagination_transition = transition

        def imagine(checkpointed):
            obs = clean
            state = self.actor.init_state(len(obs))
            objective = torch.zeros(())
            torch.manual_seed(121)
            for _ in range(2):
                args = (None, {}, obs, state, None, None, False)
                if checkpointed:
                    step = checkpoint(runner.imagination_step, *args, use_reentrant=False, preserve_rng_state=True)
                else:
                    step = runner.imagination_step(*args)
                _, _, obs, reward, _, _, bounds, state = step
                objective = objective + reward.mean() + runner.critic(obs).mean() + bounds.mean()
            return torch.autograd.grad(objective, tuple(self.actor.parameters()))

        eager = imagine(False)
        initial_actor_obs, initial_critic_obs, initial_actions = actor_obs[:], critic_obs[:], applied[:]
        actor_obs.clear()
        critic_obs.clear()
        applied.clear()
        replay = imagine(True)
        for left, right in zip(eager, replay):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        grads = dict(zip(dict(self.actor.named_parameters()), replay))
        for name in ("leader", "rnn.weight_ih", "rnn.weight_hh"):
            self.assertGreater(grads[name].norm().item(), 0)
        self.assertEqual(len(actor_obs), 4)
        torch.testing.assert_close(actor_obs[0], actor_obs[3], rtol=0, atol=0)
        torch.testing.assert_close(actor_obs[1], actor_obs[2], rtol=0, atol=0)
        self.assertFalse(torch.equal(initial_actor_obs[0], clean))
        state = self.actor.init_state(len(clean))
        for i, action in enumerate(initial_actions):
            torch.testing.assert_close(action, applied[i], rtol=0, atol=0)
            mean, state = self.actor.action_mean(initial_actor_obs[i], state=state)
            torch.testing.assert_close(action, mean.tanh(), rtol=0, atol=0)
            torch.testing.assert_close(initial_critic_obs[i][:, :ACTION_DIM], action, rtol=0, atol=0)
            torch.testing.assert_close(critic_obs[i][:, ACTION_DIM:OBS_DIM], clean[:, ACTION_DIM:], rtol=0, atol=0)
        runner.cfg = replace(self.cfg, imagination_obs_noise=False)
        runner.imagination_step(None, {}, clean, state, None, None, False)
        torch.testing.assert_close(actor_obs[-1], clean, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Inductor")
    def test_compiled_checkpoint_reuses_forward_noise(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.mdp = self.cfg, self.mdp
        gain = torch.tensor(0.8, device="cuda", requires_grad=True)
        runner.actor = SimpleNamespace(action_mean=lambda obs, state: (gain * obs[:, :1], state))

        def transition(x, memory, action, goal_pos, goal_quat, failure_enabled):
            return x, memory, action, action.squeeze(-1), x, x

        runner.imagination_transition = transition
        step = torch.compile(runner.checkpoint_imagination_step, fullgraph=True, dynamic=False)
        obs = clean_obs(16).cuda()

        def action_and_gradient(obs):
            action = step(obs, {}, obs, (obs[:, :1], obs[:, :1]), None, None, False)[3]
            return action.detach(), torch.autograd.grad(action.sum(), gain)[0]

        update = CudaUpdateGraph(action_and_gradient, obs.device)
        while update.warmup_steps:
            update(obs)
        first, second = update(obs), update(obs)
        self.assertIsNotNone(update.graph)
        self.assertFalse(torch.equal(first[0], second[0]))
        for action, actual in (first, second):
            self.assertGreater(action.abs().max().item(), 0)
            # Recover the realized noisy scalar from the forward tanh output.
            expected = ((1 - action.square()) * action.atanh() / gain.detach()).sum()
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_replay_holdout_mask_failure_and_starts(self):
        replay = ReplayBuffer(7, 16, "cpu", 0.25)
        for t in range(8):
            # env 0 truncates at t=2 and fails at t=4. Its t=3 reset jump is invalid.
            ends, failures, valid = [torch.full((16,), flag, dtype=torch.bool) for flag in (False, False, True)]
            ends[0], failures[0], valid[0] = t in (2, 4), t == 4, t not in (3, 5)
            indices = torch.arange(16)[:, None]
            replay.add(x=indices, x1=indices, memory=indices, target=indices, obs=indices,
                       actor_h=indices.bfloat16(), actor_c=(indices + t).bfloat16(),
                       done=ends, terminated=failures, valid=valid)
        w = replay.sample(256, 4, holdout=False, failure_frac=0.25, failure_horizon=16)
        self.assertTrue((w["x"] < replay.train_end).all())
        for prefix in w["mask"]:
            self.assertTrue((prefix[:-1] >= prefix[1:]).all())
        expected = ((~w["done"][:, :-1] & w["valid"][:, :-1]).cumprod(1) * w["valid"][:, 1:]).float()
        torch.testing.assert_close(w["mask"][:, 1:], expected)
        failures = replay._failures(16, 4, 0, replay.train_end)[0].reshape(4, -1)
        self.assertEqual(failures[:, 0].tolist(), [False, False, False, True])
        holdout = replay.sample(256, 4, holdout=True, failure_frac=0.25)
        self.assertTrue((holdout["x"] >= replay.train_end).all())
        groups = SapgGroups(self.cfg, "cpu")
        starts = groups.imagination_starts(replay)["env"]
        self.assertTrue((starts[:8] % 4 == 3).all())
        self.assertEqual((starts[8:] % 4).unique().numel(), 1)
        self.assertLess((starts[8:] % 4).max().item(), 3)
        self.assertTrue((starts < replay.num_envs).all())
        # Imagination starts may come from holdout environments: with every training
        # environment of the leader group invalidated, starts still resolve to the
        # holdout environment of that group.
        replay.data["valid"][:, 3:replay.train_end:4] = False
        starts = replay.sample_starts(torch.full((8,), 3, dtype=torch.long), 4)
        self.assertTrue((starts["env"] == 15).all())
        self.assertTrue((starts["x"].squeeze(-1) == 15).all())
        torch.testing.assert_close(starts["actor_h"], starts["x"].float())
        self.assertEqual(starts["actor_c"].dtype, torch.float32)
        self.assertTrue(((starts["actor_c"] - starts["actor_h"]) >= 1).all())

        # An incomplete final slot must have the same weight as a complete one.
        replay = ReplayBuffer(1, 17, "cpu", 0.25)
        indices = torch.arange(17)[:, None]
        valid = torch.isin(indices[:, 0], torch.tensor([0, 16]))
        replay.add(x=indices, memory=indices, obs=indices, valid=valid)
        starts = replay.sample_starts(torch.zeros(4096, dtype=torch.long), 4)["env"]
        self.assertEqual(starts.unique().tolist(), [0, 16])
        self.assertAlmostEqual((starts == 16).float().mean().item(), 0.5, delta=0.04)

    def test_lambda_return_bootstraps_timeout(self):
        values = torch.tensor([[1.0, 1.0], [10.0, float("nan")], [30.0, 30.0]])
        rewards = torch.tensor([[2.0, 2.0], [100.0, float("nan")]])
        continues = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        trunc = torch.tensor([[True, False], [False, False]])
        torch.testing.assert_close(lambda_returns(values, rewards, continues, trunc, 0.9, 0.95)[0],
                                   torch.tensor([11.0, 2.0]))

    def test_policy_bootstraps_once_and_masks_post_truncation_nans(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg = replace(self.cfg, gamma=0.5, horizon=3, pi_batch=2)
        runner.iteration = 0
        runner.capture_actor = False
        runner.wm = runner.fail_head = torch.nn.Identity()
        gain = torch.tensor(1.0, requires_grad=True)
        starts = {
            "x": torch.zeros(2, STATE_DIM), "obs": clean_obs(2),
            "memory": flatten_memory({name: torch.zeros(2, width) for name, width in MEMORY_DIMS.items()}),
            "actor_h": torch.ones(2, 3, requires_grad=True),
            "actor_c": torch.full((2, 3), 2.0, requires_grad=True),
        }
        runner.buffer = None
        runner.groups = SimpleNamespace(imagination_starts=lambda buffer: starts)
        runner.reader = SimpleNamespace(sample_goals=lambda *shape: (torch.arange(3), torch.zeros(3)))
        runner.mdp = SimpleNamespace(geometry=lambda x, memory: None)

        critic_calls = []

        class CountingCritic(torch.nn.Module):
            def forward(self, inputs):
                critic_calls.append(inputs[:, 0].detach())
                return inputs[:, 0]

        runner.critic = CountingCritic()
        nan = float("nan")
        zero_survival = False

        def rollout(x, memory, obs, actor_state, t, rotation, failure):
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.isfinite(obs).all())
            self.assertTrue(all(torch.isfinite(value).all() for value in memory.values()))
            i = int(t)
            for part, key in zip(actor_state, ("actor_h", "actor_c")):
                self.assertTrue(torch.isfinite(part).all())
                torch.testing.assert_close(part[0], starts[key][0])
                torch.testing.assert_close(part[1], starts[key][1] + i)
                self.assertFalse(part.requires_grad)
            ongoing = torch.tensor([i == 0, True])
            # The parameter-dependent calculation would have a nonfinite gradient
            # if the previously stopped lane's nonfinite state reached this step.
            values = (torch.tensor([3, 5 + 2 * i]) + x[:, 0]) * gain
            values = torch.where(ongoing, values, nan)
            if zero_survival and i == 2:
                values = torch.where(torch.tensor([True, False]), values, nan)
            next_obs = torch.cat((values[:, None], obs[:, 1:]), -1)
            next_x = torch.where(ongoing[:, None], x, nan)
            reward = torch.where(ongoing, torch.tensor([2, 4 + 2 * i]) * gain, nan)
            cont = torch.where(ongoing, 0.5, nan)
            if zero_survival:
                cont[1] = 0.0 if i == 0 else nan
            bounds = torch.where(ongoing, 0.0, nan)
            truncated = torch.tensor([i == 0, False])
            next_state = tuple(torch.where(ongoing[:, None], part + 1, nan) for part in actor_state)
            return next_x, memory, next_obs, reward, cont, truncated, bounds, next_state

        runner._rollout_step = rollout
        runner.optimize = lambda name, loss: torch.autograd.grad(loss, gain)[0]
        runner._critic_update = lambda inputs, rewards, *rest: {}
        stats = runner.policy_update()
        self.assertEqual(len(critic_calls), 1)
        torch.testing.assert_close(critic_calls[0], torch.tensor([3.0, 9.0]))
        self.assertAlmostEqual(stats["actor_grad_norm"].item(), -4.4453125)
        self.assertEqual(stats["imag_reward"].item(), 5.0)
        self.assertEqual(stats["survival"].item(), 0.3125)

        zero_survival = True
        critic_calls.clear()
        stats = runner.policy_update()
        self.assertEqual(len(critic_calls), 1)
        torch.testing.assert_close(critic_calls[0], torch.tensor([3.0, 0.0]))
        self.assertEqual(stats["actor_grad_norm"].item(), -3.375)
        self.assertEqual(stats["imag_reward"].item(), 5.0)
        self.assertEqual(stats["survival"].item(), 0.25)

        runner.cfg = replace(runner.cfg, v_max=1.0)
        stats = runner.policy_update()
        self.assertEqual(stats["actor_grad_norm"].item(), -3.0)
        self.assertEqual(stats["leader_imag_return"].item(), 3.125)

    def test_critic_ignores_nonfinite_rows_after_truncation(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.device = self.cfg, torch.device("cpu")
        runner.critic = Critic(OBS_DIM, False)
        forward = runner.critic.forward

        def critic_with_nonfinite_padding(inputs):
            return forward(inputs) + torch.where((inputs == 0).all(-1), float("nan"), 0.0)

        runner.critic.forward = critic_with_nonfinite_padding
        gradients = []

        def optimize(name, loss):
            gradients.extend(torch.autograd.grad(loss, tuple(runner.critic.parameters())))

        runner.optimize = optimize
        inputs = torch.randn(3, 2, OBS_DIM)
        inputs[2, 0] = float("nan")
        rewards = torch.tensor([[1.0, 2.0], [float("nan"), 3.0]])
        continues = torch.tensor([[1.0, 1.0], [float("nan"), 1.0]])
        truncated = torch.tensor([[True, False], [False, False]])
        active = torch.tensor([[True, True], [False, True]])
        stats = runner.critic_update(inputs, rewards, continues, truncated, active)
        self.assertTrue(torch.isfinite(stats["critic_loss"]))
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
        self.assertEqual(runner.critic.value_norm.count.item(), 3.0)
        self.assertTrue(torch.isfinite(runner.critic.value_norm.mean).all())

    def test_critic_clamps_bootstrap_and_targets_before_normalizing(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg = replace(self.cfg, v_max=10.0, gamma=0.5)
        runner.device = torch.device("cpu")
        runner.critic = Critic(OBS_DIM, False)
        runner.critic.forward = lambda obs: torch.full_like(obs[..., 0], 200.0)
        runner.optimize = lambda name, loss: None
        inputs = torch.zeros(2, 2, OBS_DIM)
        rewards = torch.tensor([[1.0, 50.0]])
        active = torch.ones_like(rewards, dtype=torch.bool)
        runner.critic_update(inputs, rewards, active.float(), ~active, active)
        # Bootstrap 200 -> 10, giving a return of 6; the other return caps at 10.
        torch.testing.assert_close(runner.critic.value_norm.mean, torch.tensor([8.0]))

    def test_live_ema_checkpoint_roundtrip(self):
        cfg = self.cfg
        actor = self.actor
        ema = PolicyEMA(actor, cfg.pi_ema)
        obs = clean_obs(16)
        opt = torch.optim.Adam(actor.parameters())
        for _ in range(2):
            opt.zero_grad()
            actor(obs)[0].sum().backward()
            opt.step()
            ema.update(actor, torch.tensor(True))
        buffer = ReplayBuffer(8, 16, "cpu", 0.1)
        actor_state = tuple(torch.randn_like(part) for part in actor.init_state(len(obs)))
        buffer.add(valid=torch.ones(16, dtype=torch.bool),
                   actor_h=actor_state[0].bfloat16(), actor_c=actor_state[1].bfloat16())
        env = SimpleNamespace(get_env_state=lambda: {}, set_env_state=lambda state: None,
                              obs_buf=obs.clone(), control_steps=3)
        runner = SimpleNamespace(
            cfg=cfg, actor=actor, policy_ema=ema, buffer=buffer, env=env, modules={"actor": actor},
            optimizers={"actor": opt}, iteration=8, sim_steps=128, collect_credit=0.25, device=torch.device("cpu"),
            nonfinite={"actor": torch.zeros((), dtype=torch.long)}, episode_return=torch.zeros(16),
            episode_length=torch.zeros(16), obs=obs, done=torch.zeros(16, dtype=torch.bool),
            actor_state=actor_state,
            completed_episodes=torch.tensor([2.0, 3.0, 1.0, 1.0]),
            group_totals=torch.ones(2, cfg.sapg_num_groups), group_sample_steps=2,
        )
        original, average = actor(obs, actor_state), ema.actor(obs, actor_state)
        self.assertFalse(torch.equal(actor.rnn.weight_ih, ema.actor.rnn.weight_ih))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            full_path = Path(directory) / "model_with_replay.pt"
            save_training(runner, path)
            save_training(runner, full_path, include_replay=True)
            self.assertNotIn("replay", read_checkpoint(path))
            self.assertIn("replay", read_checkpoint(full_path))
            with torch.no_grad():
                actor.leader.zero_()
                ema.actor.leader.zero_()
            runner.iteration = 0
            runner.completed_episodes.zero_()
            runner.group_totals.zero_()
            runner.group_sample_steps = 0
            runner.actor_state = actor.init_state(len(obs))
            restore_training(runner, path)
            self.assertEqual((runner.iteration, runner.buffer.ptr, runner.buffer.size, runner.sim_steps, runner.collect_credit),
                             (8, 0, 0, 128, 0.25))
            torch.testing.assert_close(runner.completed_episodes, torch.tensor([2.0, 3.0, 1.0, 1.0]))
            torch.testing.assert_close(runner.group_totals, torch.ones(2, cfg.sapg_num_groups))
            self.assertEqual(runner.group_sample_steps, 2)
            torch.testing.assert_close(runner.actor_state, actor_state)
            torch.testing.assert_close(actor(obs, runner.actor_state), original)
            torch.testing.assert_close(ema.actor(obs, runner.actor_state), average)
            torch.testing.assert_close(load_actor(path, "cpu", ema=False)(obs, actor_state), original)
            torch.testing.assert_close(load_actor(path, "cpu", ema=True)(obs, actor_state), average)
            restore_training(runner, full_path)
            self.assertEqual((runner.buffer.ptr, runner.buffer.size), (1, 1))
            self.assertTrue(runner.buffer.data["valid"][0].all())
            torch.testing.assert_close(runner.buffer.data["actor_h"][0], actor_state[0].bfloat16())


if __name__ == "__main__":
    unittest.main()
