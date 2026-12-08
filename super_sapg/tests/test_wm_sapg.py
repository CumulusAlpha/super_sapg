"""Hydra, anchored exploration, replay, gradients, and checkpoint invariants."""

from dataclasses import replace
from pathlib import Path
from runpy import run_path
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
from super_sapg.algorithm.networks import AnchoredSapgActor, Critic, FailureHead, WorldModel, init_obs_history
from super_sapg.algorithm.optimizers import build_optimizers
from super_sapg.algorithm.runner import WorldModelRunner, lambda_returns, learning_rate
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
            "algo.actor_history_len=4", "algo.actor_mlp_hidden=[32,24,16]",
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
        self.assertTrue(cfg.actor_layer_norm and cfg.critic_layer_norm)
        self.assertEqual(cfg.hidden_weight_decay, 0.01)
        self.assertEqual((cfg.actor_network, cfg.actor_history_len, cfg.actor_rnn_units, cfg.actor_mlp_hidden),
                         ("mlp", 16, 768, (768, 512, 256)))
        self.assertEqual(SuperSapgCfg.from_hydra_cfg(config("algo.actor_network=lstm")).actor_network, "lstm")
        with self.assertRaisesRegex(ValueError, "actor_network"):
            replace(cfg, actor_network="gru")
        with self.assertRaisesRegex(ValueError, "actor_history_len"):
            replace(cfg, actor_history_len=0)
        with self.assertRaisesRegex(ValueError, "buffer_steps"):
            replace(cfg, buffer_steps=cfg.actor_history_len - 1)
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
        with self.assertRaisesRegex(ValueError, "hidden_weight_decay"):
            replace(cfg, hidden_weight_decay=-0.01)

    def test_learning_rate_tracks_max_iterations(self):
        cfg = replace(self.cfg, max_iterations=11)
        self.assertAlmostEqual(learning_rate(cfg, 0), cfg.lr)
        self.assertAlmostEqual(learning_rate(cfg, 5), cfg.lr * (1 + cfg.lr_final_ratio) / 2)
        self.assertAlmostEqual(learning_rate(cfg, 10), cfg.lr * cfg.lr_final_ratio)
        self.assertAlmostEqual(learning_rate(cfg, 20), cfg.lr * cfg.lr_final_ratio)
        self.assertAlmostEqual(learning_rate(replace(cfg, max_iterations=1), 0), cfg.lr)
        self.assertAlmostEqual(learning_rate(replace(cfg, lr_final_ratio=1.0), 10), cfg.lr)

    def test_policy_mlps_normalize_only_hidden_layers(self):
        nn = torch.nn
        for net in (self.actor.net, Critic(OBS_DIM, False).net):
            self.assertIsInstance(net[-1], nn.Linear)
            for linear, norm, activation in zip(net[:-1:3], net[1::3], net[2::3]):
                self.assertIsInstance(linear, nn.Linear)
                self.assertIsInstance(norm, nn.LayerNorm)
                self.assertEqual(norm.normalized_shape, (linear.out_features,))
                self.assertIsInstance(activation, nn.ELU)
        torch.testing.assert_close(self.actor.embedding_weights(), self.actor.net[0].weight[:, -self.actor.leader.numel():])
        legacy_actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, replace(self.cfg, actor_layer_norm=False))
        self.assertFalse(any(isinstance(layer, nn.LayerNorm) for layer in legacy_actor.net))
        self.assertFalse(any(isinstance(layer, nn.LayerNorm) for layer in Critic(OBS_DIM, False, layer_norm=False).net))

    def test_adamw_owns_only_intermediate_linear_weights(self):
        for module in (self.actor, Critic(OBS_DIM, False), WorldModel([32, 24, 16], False), FailureHead()):
            with self.subTest(module=type(module).__name__):
                betas = (0.9, 0.95) if module is self.actor else (0.9, 0.999)
                opts = build_optimizers(module, self.cfg.lr, capturable=False,
                                        hidden_weight_decay=self.cfg.hidden_weight_decay, betas=betas)
                hidden = {layer.weight for layer in module.net if isinstance(layer, torch.nn.Linear)}
                hidden.difference_update((module.net[0].weight, module.net[-1].weight))
                self.assertEqual(set(opts), {"adam", "adamw"} if hidden else {"adam"})
                adam = opts["adam"].param_groups[0]
                self.assertEqual(set(adam["params"]), set(module.parameters()) - hidden)
                self.assertEqual((adam["betas"], adam["weight_decay"]), (betas, 0.0))
                if hidden:
                    adamw = opts["adamw"].param_groups[0]
                    self.assertEqual(set(adamw["params"]), hidden)
                    self.assertEqual((adamw["betas"], adamw["weight_decay"]), (betas, self.cfg.hidden_weight_decay))

    def test_anchored_offsets_and_leader_gradient(self):
        offsets = self.actor.follower_offsets.clone()
        torch.testing.assert_close(offsets @ offsets.T, torch.diag(torch.tensor([2.0, 1.15, 0.3]).square()))
        self.actor.group_embeddings()[:3].sum().backward()
        torch.testing.assert_close(self.actor.leader.grad, torch.zeros_like(self.actor.leader))
        opt = torch.optim.Adam(self.actor.parameters(), lr=0.01)
        opt.zero_grad()
        previous_leader = self.actor.leader.detach().clone()
        obs = clean_obs(16)
        action, state = self.actor(obs)
        self.assertEqual(action.shape, (16, ACTION_DIM))
        torch.testing.assert_close(state[0], init_obs_history(obs, self.cfg.actor_history_len))
        action.sum().backward()
        opt.step()
        self.assertFalse(torch.equal(previous_leader, self.actor.leader))
        self.assertTrue(torch.equal(offsets, self.actor.follower_offsets))
        self.assertNotIn("follower_offsets", dict(self.actor.named_parameters()))
        projections = SapgGroups(self.cfg, "cpu").embedding_stats(self.actor)
        input_weights = self.actor.net[0].weight[:, OBS_DIM * self.cfg.actor_history_len:]
        for g, offset in enumerate(offsets):
            torch.testing.assert_close(projections[f"sapg/emb_proj_diff_group_{g}"], (input_weights @ offset).norm())

    def test_lstm_burn_in_uses_current_leader_and_preserves_rollout_gradients(self):
        cfg = replace(self.cfg, actor_network="lstm", actor_rnn_units=12)
        actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg)
        history = torch.randn(3, cfg.actor_history_len, OBS_DIM, requires_grad=True)

        def unroll(groups=None):
            state = actor.init_state(len(history))
            for frame in history[:, :-1].unbind(1):
                _, state = actor.action_mean(frame, groups=groups, state=state)
            return state

        before = actor.prepare_imagination_state(history)
        torch.testing.assert_close(before, unroll())
        self.assertFalse(torch.allclose(before[0], unroll(torch.zeros(len(history), dtype=torch.long))[0]))
        with torch.no_grad():
            actor.leader.add_(1)
        state = actor.prepare_imagination_state(history)
        torch.testing.assert_close(state, unroll())
        self.assertFalse(torch.equal(state[0], before[0]))
        self.assertTrue(all(not part.requires_grad for part in state))
        torch.testing.assert_close(actor.prepare_imagination_state(history[:, -1:]), actor.init_state(len(history)))
        torch.testing.assert_close(actor.embedding_weights(), actor.rnn.weight_ih[:, OBS_DIM:])

        _, state = actor(history[:, -1], state)
        action, _ = actor(torch.zeros_like(history[:, -1]), state)
        history_grad, recurrent_grad = torch.autograd.grad(action.sum(), (history, actor.rnn.weight_hh))
        self.assertGreater(history_grad[:, -1].abs().sum().item(), 0)
        self.assertEqual(history_grad[:, :-1].count_nonzero().item(), 0)
        self.assertGreater(recurrent_grad.abs().sum().item(), 0)

    def make_collection_runner(self):
        cfg = self.cfg
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.actor, runner.mdp = cfg, self.actor, self.mdp
        runner.device, runner.iteration, runner.sim_steps = torch.device("cpu"), 0, 0
        runner.groups = SapgGroups(cfg, runner.device)
        runner.obs = clean_obs(16)
        runner.done = torch.zeros(16, dtype=torch.bool)
        runner.actor_state = self.actor.init_state(16, runner.device, runner.obs.dtype)
        runner.episode_length = torch.zeros(16)
        runner.episode_return = torch.zeros(16)
        runner.completed_episodes = torch.zeros(5)
        runner.group_totals = torch.zeros(2, cfg.sapg_num_groups)
        runner.group_sample_steps = 0
        runner.buffer = ReplayBuffer(8, 16, "cpu", 0.1)
        state = torch.zeros(16, STATE_DIM)
        memory = {key: torch.zeros(16, size) for key, size in MEMORY_DIMS.items()}
        env = runner.env = SimpleNamespace(
            device="cpu", cur_targets=torch.zeros(16, ACTION_DIM),
            successes=torch.zeros(16), lifted_object=torch.arange(16) % 4 == 2,
            reward=torch.ones(16), done=torch.zeros(16, dtype=torch.bool),
        )
        env.step = lambda action: ({"obs": runner.obs}, env.reward, env.done, {})
        runner.reader = SimpleNamespace(state=lambda: state, memory=lambda: memory,
                                        terminations=lambda: (env.done, torch.zeros_like(env.done)),
                                        canonical_obs=lambda obs: obs)
        return runner

    def test_collect_group_noise_and_observation(self):
        cfg = self.cfg
        runner = self.make_collection_runner()
        std = runner.groups.exploration_stds(0)
        torch.testing.assert_close(std, torch.tensor([2.0, 1.2, 0.4, 0.8]))
        torch.testing.assert_close(runner.groups.exploration_stds(cfg.max_iterations - 1),
                                   torch.tensor([1.0, 0.6, 0.2, 0.15]))
        runner.done[0] = True
        runner.actor_state = (init_obs_history(torch.ones_like(runner.obs), cfg.actor_history_len),
                              torch.ones_like(runner.done))
        runner.env.done[3] = True
        runner.env.success_tolerance = 0.15
        seen = {}
        env_step = runner.env.step

        def record_step(action):
            seen["action"] = action.clone()
            return env_step(action)

        runner.env.step = record_step
        self.assertNotIn("ep_return", runner.collection_log_stats())
        runner.env.successes[3] = 2
        noise = torch.linspace(-2, 2, 16 * ACTION_DIM).reshape(16, ACTION_DIM)
        mean_fn = self.actor.action_mean

        def mean(obs, group_ids, state, done):
            mean, state = mean_fn(obs, group_ids, state=state, done=done)
            seen["history"], seen["groups"], seen["mean"] = state[0], group_ids.clone(), mean
            return mean, state

        orig_randn_like = torch.randn_like

        def randn_like(tensor):
            return noise if tensor.shape == noise.shape else orig_randn_like(tensor)

        with patch.object(self.actor, "action_mean", side_effect=mean), patch("torch.randn_like", side_effect=randn_like):
            stats = runner.collect(1)
        torch.testing.assert_close(stats["reward"], torch.tensor(0.01))
        torch.testing.assert_close(seen["groups"], torch.arange(16) % 4)
        torch.testing.assert_close(seen["action"], (seen["mean"] + std[seen["groups"], None] * noise).tanh())
        history = seen["history"]
        self.assertFalse(torch.equal(history[:, -1], runner.obs))
        torch.testing.assert_close(history[0], history[0, -1:].expand_as(history[0]))
        torch.testing.assert_close(history[1:, :-1], torch.ones_like(history[1:, :-1]))
        torch.testing.assert_close(runner.actor_state[0], history)
        self.assertFalse(runner.actor_state[1][[0, 3]].any())
        torch.testing.assert_close(runner.buffer.data["obs"][0], runner.obs)
        self.assertFalse(runner.buffer.data["valid"][0, 0])
        self.assertTrue(runner.buffer.data["valid"][0, 3])
        self.assertTrue(runner.buffer.data["terminated"][0, 3])
        raw = seen["mean"] + std[seen["groups"], None] * noise
        torch.testing.assert_close(runner.collection_log_stats()["sapg/pre_tanh_abs_gt_one_group_0"],
                                   (raw[::4].abs() > 1).float().mean())

        runner.env.done = torch.zeros_like(runner.env.done)
        self.assertNotIn("ep_return", runner.collect(1))
        torch.testing.assert_close(runner.actor_state[0][1, :-1], history[1, 1:])
        reset_history = runner.actor_state[0][[0, 3]]
        torch.testing.assert_close(reset_history, reset_history[:, -1:].expand_as(reset_history))
        runner.env.done = torch.arange(16) == 7
        runner.env.successes[7] = 4
        runner.collect(1)
        reset_history = runner.actor_state[0][3]
        torch.testing.assert_close(reset_history, reset_history[-1:].expand_as(history[3]))

        logged = {}
        runner.cfg = replace(cfg, max_iterations=1)
        runner.log_dir = Path("unused")
        runner.writer = SimpleNamespace(add_scalar=lambda name, value, it: logged.update({name: float(value)}))
        runner.save = lambda path: None
        runner.train_iteration = lambda: dict(
            wm_loss=0.0, imag_reward=0.0, survival=1.0, actor_loss=0.0, critic_loss=0.0, nonfinite=0,
            sim_steps=runner.sim_steps, **runner.collection_log_stats(),
        )
        with patch("builtins.print") as print_log:
            runner.learn()
        self.assertEqual((logged["done_count"], logged["ep_len"], logged["successes"]), (2, 2, 3))
        self.assertAlmostEqual(logged["ep_return"], 0.02)
        self.assertEqual((logged["true_objective"], logged["tolerance"], logged["tolerance_progress"]), (3, 0.15, 0))
        self.assertIn("true_objective=3  |  tolerance=0.15", print_log.call_args.args[0])
        self.assertEqual(logged["sapg/lifted_rate_group_2"], 1)
        self.assertNotIn("done_count", runner.collection_log_stats())
        self.assertEqual(runner.group_sample_steps, 0)

    def test_collect_leader_objective_matches_original_sapg(self):
        # Load the reference without initializing the IsaacGym task package in this CPU test.
        utils_path = Path(__file__).resolve().parents[2] / "isaacgymenvs/tasks/allegro_kuka/allegro_kuka_utils.py"
        objective = run_path(str(utils_path))["tolerance_successes_objective"]
        runner = self.make_collection_runner()
        env = runner.env
        env.initial_tolerance, env.target_tolerance, env.success_tolerance = 0.3, 0.1, 0.2
        env.reward[[0, 1]] = 100
        env.successes[[0, 1, 3, 7]] = torch.tensor([30., 50., 2., 4.])

        env.done[0] = True
        runner.collect(1)
        stats = runner.collection_log_stats()
        self.assertTrue({"successes", "true_objective", "done_count", "ep_return", "ep_len"}.isdisjoint(stats))
        self.assertAlmostEqual(stats["tolerance_progress"], 0.5)

        env.done = (torch.arange(16) == 1) | (torch.arange(16) == 3)
        runner.collect(1)
        before_target = objective(env.success_tolerance, env.initial_tolerance, env.target_tolerance, env.successes[3])
        stats = runner.collection_log_stats()
        torch.testing.assert_close(stats["true_objective"], before_target, rtol=0, atol=0)
        self.assertEqual((stats["successes"].item(), stats["done_count"].item(), stats["ep_len"].item()), (2, 1, 2))
        self.assertAlmostEqual(stats["ep_return"].item(), 0.02)

        env.success_tolerance = env.target_tolerance
        stats = runner.collection_log_stats()
        torch.testing.assert_close(stats["true_objective"], before_target, rtol=0, atol=0)
        self.assertEqual(stats["tolerance_progress"], 1.0)

        env.done = torch.arange(16) == 7
        runner.collect(1)
        at_target = objective(env.success_tolerance, env.initial_tolerance, env.target_tolerance, env.successes[7])
        stats = runner.collection_log_stats()
        torch.testing.assert_close(stats["true_objective"], (before_target + at_target) / 2, rtol=0, atol=0)
        self.assertEqual((stats["successes"].item(), stats["done_count"].item()), (3, 2))
        runner.completed_episodes.zero_()
        env.done = torch.arange(16) == 11
        env.successes[11] = 4
        runner.collect(1)
        torch.testing.assert_close(runner.collection_log_stats()["true_objective"], at_target, rtol=0, atol=0)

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

    def test_soft_goal_bonus_is_smooth_and_has_a_per_goal_budget(self):
        mdp = self.mdp
        mdp.keypoint_scale = 1
        mdp.success_steps = 2
        mdp.max_successes = 0
        mdp.goal_bonus = 1000
        mdp.lift_threshold = 0.15
        mdp.tip_scale = mdp.lift_scale = mdp.lift_bonus = mdp.keypoint_reward_scale = 0
        mdp.arm_penalty = mdp.finger_penalty = 0
        distance = torch.tensor([[0.051], [0.049]], requires_grad=True)
        mdp.geometry = lambda x, memory: {"tip_dist": torch.zeros(2, 4), "kp_dist": distance}
        x = torch.zeros(2, STATE_DIM)
        memory = {name: torch.zeros(2, width) for name, width in MEMORY_DIMS.items()}
        memory["tolerance"].fill_(0.05)
        clean_memory = memory
        total = torch.zeros(2)
        expected = torch.sigmoid((memory["tolerance"] - distance) / 0.008).squeeze(-1)
        for index in range(20):
            _, memory, info = mdp.tracker_step(x, memory, soft=True)
            reward = mdp.rewards(x, info)
            total = total + reward
            if index == 0:
                torch.testing.assert_close(reward, 10 * expected)
                self.assertTrue((torch.autograd.grad(reward.sum(), distance, retain_graph=True)[0] < 0).all())
            self.assertEqual(memory["goal_reset"].squeeze(-1).tolist(), [0, int(index >= 1)])
        torch.testing.assert_close(total, 10 * memory["goal_paid"].squeeze(-1))
        self.assertTrue((total <= 10 + 1e-6).all())
        torch.testing.assert_close(total, torch.full_like(total, 10), atol=5e-5, rtol=0)

        switched = mdp.command_step(memory, memory["goal_pos"], memory["goal_quat"])
        torch.testing.assert_close(switched["goal_paid"][:, 0], torch.stack((memory["goal_paid"][0, 0], total.new_zeros(()))))
        _, _, info = mdp.tracker_step(x, switched, soft=True)
        torch.testing.assert_close(info["goal_reward"][1, 0], mdp.goal_bonus * expected[1])
        _, after_hard, info = mdp.tracker_step(x, clean_memory)
        torch.testing.assert_close(mdp.rewards(x, info), torch.tensor([0.0, 5.0]))
        torch.testing.assert_close(after_hard["goal_paid"], clean_memory["goal_paid"])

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
            objective = torch.zeros(())
            torch.manual_seed(121)
            history = init_obs_history(clean, self.cfg.actor_history_len)
            history = self.mdp.noisy_observation(history.flatten(0, 1)).reshape_as(history)
            state, actor_obs = self.actor.prepare_imagination_state(history), history[:, -1]
            for _ in range(2):
                args = (None, {}, actor_obs, state, None, None, False)
                if checkpointed:
                    step = checkpoint(runner.imagination_step, *args, use_reentrant=False, preserve_rng_state=True)
                else:
                    step = runner.imagination_step(*args)
                _, _, obs, reward, _, _, bounds, state, actor_obs = step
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
        for name in ("leader", "net.0.weight"):
            self.assertGreater(grads[name].norm().item(), 0)
        self.assertEqual(len(actor_obs), 4)
        torch.testing.assert_close(actor_obs[0], actor_obs[3], rtol=0, atol=0)
        torch.testing.assert_close(actor_obs[1], actor_obs[2], rtol=0, atol=0)
        self.assertFalse(torch.equal(initial_actor_obs[0][:, -1], clean))
        self.assertFalse(torch.equal(initial_actor_obs[0][:, 0], initial_actor_obs[0][:, 1]))
        torch.testing.assert_close(initial_actor_obs[1][:, :-1], initial_actor_obs[0][:, 1:])
        for i, action in enumerate(initial_actions):
            torch.testing.assert_close(action, applied[i], rtol=0, atol=0)
            history = initial_actor_obs[i]
            mean, _ = self.actor.action_mean(history[:, -1], state=self.actor.prepare_imagination_state(history))
            torch.testing.assert_close(action, mean.tanh(), rtol=0, atol=0)
            torch.testing.assert_close(initial_critic_obs[i][:, :ACTION_DIM], action, rtol=0, atol=0)
            torch.testing.assert_close(critic_obs[i][:, ACTION_DIM:OBS_DIM], clean[:, ACTION_DIM:], rtol=0, atol=0)
        runner.cfg = replace(self.cfg, imagination_obs_noise=False)
        history = init_obs_history(clean, self.cfg.actor_history_len)
        state = self.actor.prepare_imagination_state(history)
        _, _, obs, _, _, _, _, _, actor_obs_out = runner.imagination_step(None, {}, clean, state, None, None, False)
        torch.testing.assert_close(actor_obs[-1], history, rtol=0, atol=0)
        torch.testing.assert_close(actor_obs_out, obs, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Inductor")
    def test_compiled_checkpoint_reuses_forward_noise(self):
        runner = object.__new__(WorldModelRunner)
        runner.cfg, runner.mdp = self.cfg, self.mdp
        gain = torch.tensor(0.8, device="cuda", requires_grad=True)
        runner.actor = SimpleNamespace(action_mean=lambda obs, state: (gain * obs[:, :1], state))

        def transition(x, memory, action, goal_pos, goal_quat, failure_enabled):
            obs = torch.cat((action, x[:, 1:]), dim=1)
            return x, memory, obs, action.squeeze(-1), x, x

        runner.imagination_transition = transition
        step = torch.compile(runner.checkpoint_imagination_step, fullgraph=True, dynamic=False)
        obs = clean_obs(16).cuda()

        def action_and_gradient(obs):
            next_obs = step(obs, {}, obs, (), None, None, False)[-1]
            action = step(obs, {}, next_obs, (), None, None, False)[3]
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

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_adam_and_adamw_share_lr_schedule_and_skip_nonfinite_step(self):
        device = torch.device("cuda")

        def make_runner():
            runner = object.__new__(WorldModelRunner)
            runner.device = device
            runner.actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, self.cfg).to(device)
            runner.modules = {"actor": runner.actor}
            runner.optimizers = {"actor": build_optimizers(
                runner.actor, self.cfg.lr, capturable=True, hidden_weight_decay=self.cfg.hidden_weight_decay,
                betas=(0.9, 0.95),
            )}
            runner.nonfinite = {"actor": torch.zeros((), device=device, dtype=torch.long)}
            runner.policy_ema = PolicyEMA(runner.actor, self.cfg.pi_ema)
            return runner

        def update(runner, obs, scale):
            return runner.optimize("actor", runner.actor(obs)[0].square().mean() * scale)

        eager, captured = make_runner(), make_runner()
        captured.actor.load_state_dict(eager.actor.state_dict())
        captured.policy_ema.actor.load_state_dict(eager.actor.state_dict())
        graph = CudaUpdateGraph(lambda obs, scale: update(captured, obs, scale), device)
        obs = clean_obs(16).to(device)
        rates = (self.cfg.lr,) * graph.warmup_steps + (0.0, 0.05, 0.01, 0.02)
        for i, lr in enumerate(rates):
            invalid = i == len(rates) - 2
            scale = torch.tensor(float("nan") if invalid else 1.0, device=device)
            previous = {name: value.clone() for name, value in captured.actor.state_dict().items()}
            captured.update_learning_rates(lr)
            eager.update_learning_rates(lr)
            for optimizer in captured.optimizers["actor"].values():
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"].item(), lr)
            torch.testing.assert_close(graph(obs, scale), update(eager, obs, scale), equal_nan=True)
            torch.testing.assert_close(captured.actor.state_dict(), eager.actor.state_dict())
            torch.testing.assert_close(captured.policy_ema.actor.state_dict(), eager.policy_ema.actor.state_dict())
            if invalid or lr == 0:
                torch.testing.assert_close(captured.actor.state_dict(), previous, rtol=0, atol=0)
        self.assertIsNotNone(graph.graph)
        self.assertEqual(captured.nonfinite["actor"].item(), 1)
        self.assertEqual(captured.policy_ema.updates.item(), len(rates) - 1)
        for name, optimizer in captured.optimizers["actor"].items():
            expected = eager.optimizers["actor"][name]
            torch.testing.assert_close(optimizer.state_dict(), expected.state_dict())
            for state in optimizer.state.values():
                self.assertEqual(state["step"].item(), len(rates) - 1)

    def test_replay_holdout_mask_failure_and_starts(self):
        replay = ReplayBuffer(7, 16, "cpu", 0.25)
        for t in range(8):
            # env 0 truncates at t=2 and fails at t=4. Its t=3 reset jump is invalid.
            ends, failures, valid = [torch.full((16,), flag, dtype=torch.bool) for flag in (False, False, True)]
            ends[0], failures[0], valid[0] = t in (2, 4), t == 4, t not in (3, 5)
            indices = torch.arange(16)[:, None]
            replay.add(x=indices, x1=indices, memory=indices, target=indices, obs=indices,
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
        torch.testing.assert_close(starts["obs_history"], starts["obs"][:, None])

        # An incomplete final slot must have the same weight as a complete one.
        replay = ReplayBuffer(1, 17, "cpu", 0.25)
        indices = torch.arange(17)[:, None]
        valid = torch.isin(indices[:, 0], torch.tensor([0, 16]))
        replay.add(x=indices, memory=indices, obs=indices, done=torch.zeros_like(valid), valid=valid)
        starts = replay.sample_starts(torch.zeros(4096, dtype=torch.long), 4)["env"]
        self.assertEqual(starts.unique().tolist(), [0, 16])
        self.assertAlmostEqual((starts == 16).float().mean().item(), 0.5, delta=0.04)

    def test_replay_history_pads_after_latest_boundary_and_wraps(self):
        replay = ReplayBuffer(6, 4, "cpu", 0)

        def add(t):
            obs = (100 * torch.arange(4) + t)[:, None]
            done = torch.tensor([t in (1, 6), False, False, False])
            valid = torch.tensor([True, t not in (2, 7), True, True])
            replay.add(x=obs, memory=obs, obs=obs, done=done, valid=valid)

        def sample(rows, groups, expected):
            group_ids = torch.tensor(groups)
            with patch("torch.randint", side_effect=(torch.tensor(rows), torch.zeros_like(group_ids))):
                starts = replay.sample_starts(group_ids, 4, history_len=4)
            torch.testing.assert_close(starts["env"], group_ids)
            torch.testing.assert_close(starts["obs_history"].squeeze(-1), torch.tensor(expected))
            torch.testing.assert_close(starts["obs_history"][:, -1], starts["obs"])

        for t in range(4):
            add(t)
        sample([0, 3, 3, 1], [0, 0, 1, 0], [[0, 0, 0, 0], [2, 2, 2, 3], [103, 103, 103, 103], [0, 0, 0, 1]])
        for t in range(4, 9):
            add(t)
        sample([3, 0, 2, 2], [0, 0, 0, 1], [[3, 3, 3, 3], [3, 4, 5, 6], [7, 7, 7, 8], [108, 108, 108, 108]])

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
        runner.actor = self.actor
        gain = torch.tensor(1.0, requires_grad=True)
        obs = clean_obs(2)
        history = init_obs_history(obs, runner.cfg.actor_history_len).requires_grad_()
        starts = {
            "x": torch.zeros(2, STATE_DIM), "obs": obs, "obs_history": history,
            "memory": flatten_memory({name: torch.zeros(2, width) for name, width in MEMORY_DIMS.items()}),
        }
        runner.buffer = None
        runner.groups = SimpleNamespace(imagination_starts=lambda buffer: starts)
        runner.reader = SimpleNamespace(sample_goals=lambda *shape: (torch.arange(3), torch.zeros(3)))
        frame_ids = torch.arange(history.shape[0] * history.shape[1], dtype=history.dtype)[:, None]

        def noise(frames):
            self.assertEqual(frames.shape, (len(frame_ids), OBS_DIM))
            return frames + frame_ids

        runner.mdp = SimpleNamespace(noisy_observation=noise)
        initial_history = history.detach() + frame_ids.view(*history.shape[:2], 1)
        initial_actor_obs = initial_history[:, -1]
        initial_state = self.actor.prepare_imagination_state(initial_history)

        critic_calls = []

        class CountingCritic(torch.nn.Module):
            def forward(self, inputs):
                critic_calls.append(inputs[:, 0].detach())
                return inputs[:, 0]

        runner.critic = CountingCritic()
        nan = float("nan")
        zero_survival = False

        def rollout(x, memory, actor_obs, actor_state, t, rotation, failure):
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(all(torch.isfinite(value).all() for value in memory.values()))
            i = int(t)
            torch.testing.assert_close(actor_obs[0], initial_actor_obs[0])
            torch.testing.assert_close(actor_obs[1], initial_actor_obs[1] + i)
            history, initialized = actor_state
            torch.testing.assert_close(history[0], initial_state[0][0])
            torch.testing.assert_close(history[1], initial_state[0][1] + i)
            self.assertEqual(initialized.tolist(), [True, True])
            self.assertFalse(history.requires_grad)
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
            next_state = (torch.where(ongoing[:, None, None], history + 1, nan), ongoing)
            next_actor_obs = torch.where(ongoing[:, None], actor_obs + 1, nan)
            return next_x, memory, next_obs, reward, cont, truncated, bounds, next_state, next_actor_obs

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
        for network in ("mlp", "lstm"):
            with self.subTest(network=network):
                self.assert_checkpoint_roundtrip(replace(self.cfg, actor_network=network, actor_rnn_units=12))

    def test_legacy_checkpoints_keep_original_network_and_optimizer(self):
        cfg = replace(self.cfg, actor_layer_norm=False, critic_layer_norm=False, hidden_weight_decay=0.0)
        self.assert_checkpoint_roundtrip(cfg, legacy=True)

    def assert_checkpoint_roundtrip(self, cfg, legacy=False):
        actor = AnchoredSapgActor(OBS_DIM, ACTION_DIM, cfg)
        ema = PolicyEMA(actor, cfg.pi_ema)
        obs = clean_obs(16)
        opts = build_optimizers(actor, cfg.lr, capturable=False, hidden_weight_decay=cfg.hidden_weight_decay,
                                betas=(0.9, 0.95))
        self.assertEqual(set(opts), {"adam"} if legacy else {"adam", "adamw"})
        for _ in range(2):
            for optimizer in opts.values():
                optimizer.zero_grad()
            actor(obs)[0].sum().backward()
            for optimizer in opts.values():
                optimizer.step()
            ema.update(actor, torch.tensor(True))
        buffer = ReplayBuffer(8, 16, "cpu", 0.1)
        with torch.no_grad():
            _, actor_state = actor(torch.randn_like(obs))
            actor_state = actor.reset_state(actor_state, torch.arange(16) % 3 == 0)
        buffer.add(valid=torch.ones(16, dtype=torch.bool), obs=obs)
        env = SimpleNamespace(get_env_state=lambda: {}, set_env_state=lambda state: None,
                              obs_buf=obs.clone(), control_steps=3)
        episode_return, episode_length = torch.linspace(0, 1, 16), torch.arange(16, dtype=torch.float32)
        completed_episodes = torch.tensor([2.0, 3.0, 1.0, 1.0, 1.5])
        runner = SimpleNamespace(
            cfg=cfg, actor=actor, policy_ema=ema, buffer=buffer, env=env, modules={"actor": actor},
            optimizers={"actor": opts}, iteration=8, sim_steps=128, collect_credit=0.25, device=torch.device("cpu"),
            nonfinite={"actor": torch.zeros((), dtype=torch.long)}, episode_return=episode_return.clone(),
            episode_length=episode_length.clone(), obs=obs, done=torch.zeros(16, dtype=torch.bool),
            actor_state=actor_state,
            completed_episodes=completed_episodes.clone(),
            group_totals=torch.ones(2, cfg.sapg_num_groups), group_sample_steps=2,
        )
        original, average = actor(obs, actor_state), ema.actor(obs, actor_state)
        self.assertFalse(torch.equal(actor.net[0].weight, ema.actor.net[0].weight))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            full_path = Path(directory) / "model_with_replay.pt"
            save_training(runner, path)
            save_training(runner, full_path, include_replay=True)
            saved = read_checkpoint(path)
            self.assertNotIn("replay", saved)
            self.assertIn("replay", read_checkpoint(full_path))
            with torch.no_grad():
                actor.leader.zero_()
                ema.actor.leader.zero_()
            runner.iteration = 0
            runner.completed_episodes.zero_()
            runner.group_totals.zero_()
            runner.group_sample_steps = 0
            runner.actor_state = actor.init_state(len(obs))
            for optimizer in opts.values():
                optimizer.state.clear()
            restore_training(runner, path)
            for name, optimizer in opts.items():
                torch.testing.assert_close(optimizer.state_dict(), saved["optimizers"]["actor"][name])
            self.assertEqual((runner.iteration, runner.buffer.ptr, runner.buffer.size, runner.sim_steps, runner.collect_credit),
                             (8, 0, 0, 128, 0.25))
            torch.testing.assert_close(runner.completed_episodes, completed_episodes)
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
            torch.testing.assert_close(runner.buffer.data["obs"][0], obs)
            if legacy:
                for version in (3, 4):
                    legacy_path = path.with_name(f"model_v{version}.pt")
                    state = read_checkpoint(full_path)
                    state["version"] = version
                    state["completed_episodes"] = completed_episodes[:4]
                    state["optimizers"]["actor"] = state["optimizers"]["actor"]["adam"]
                    for name in ("actor_layer_norm", "critic_layer_norm", "hidden_weight_decay"):
                        state["cfg"].pop(name)
                    state["cfg"]["lr_decay_iters"] = 250000
                    if version == 3:
                        state["cfg"].pop("actor_network")
                        state["cfg"].pop("actor_rnn_units")
                        state["obs_history"], initialized = state.pop("actor_state")
                        state["history_reset"] = ~initialized
                    torch.save(state, legacy_path)
                    restore_training(runner, legacy_path)
                    torch.testing.assert_close(runner.completed_episodes, torch.zeros_like(completed_episodes))
                    torch.testing.assert_close(runner.actor_state, actor_state)
                    torch.testing.assert_close(load_actor(legacy_path, "cpu")(obs, actor_state), average)
            else:
                for missing in (False, True):
                    legacy_path = path.with_name(f"old_v5_{missing}.pt")
                    state = read_checkpoint(full_path)
                    self.assertEqual(state["version"], 5)
                    if missing:
                        state.pop("completed_episodes")
                    else:
                        state["completed_episodes"] = completed_episodes[:4]
                    torch.save(state, legacy_path)
                    runner.completed_episodes.fill_(7)
                    runner.episode_return.zero_()
                    runner.episode_length.zero_()
                    restore_training(runner, legacy_path)
                    torch.testing.assert_close(runner.completed_episodes, torch.zeros_like(completed_episodes))
                    torch.testing.assert_close(runner.episode_return, episode_return)
                    torch.testing.assert_close(runner.episode_length, episode_length)
                    torch.testing.assert_close(runner.group_totals, torch.ones(2, cfg.sapg_num_groups))


if __name__ == "__main__":
    unittest.main()
