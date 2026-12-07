# AGENTS.md

## Project Overview

This repository (`super_sapg`) implements World-Model-based SAPG on top of NVIDIA IsaacGym (`isaacgymenvs`, `AllegroKuka` reorientation) and `rl_games`, with a Viser-based interactive viewer.

Key directories:
- `super_sapg/algorithm/`: World model runner (`runner.py`), SAPG group exploration (`sapg.py`), replay buffer (`buffer.py`), networks (`networks.py`), checkpointing (`checkpoint.py`), CUDA graph acceleration (`acceleration.py`), and config dataclasses (`config.py`).
- `super_sapg/cfg/`: Hydra configs (`config.yaml`, `algo/wide_noisy_obs.yaml`).
- `super_sapg/tasks/`: IsaacGym environment wrapper (`env.py`), kinematics, MDP/noise/rewards (`mdp.py`), state reader (`state.py`).
- `super_sapg/scripts/`: Entrypoints for `train.py`, `eval.py`, and `play.py`.
- `super_sapg/viewer/`: Viser-based 3D playback and world-model overlay viewer.
- `super_sapg/tests/`: `unittest` test suite.
- `isaacgymenvs/` and `rl_games/`: Local editable packages used by the environment and RL utilities.

---

## Environment & Dependency Management (`uv`)

This project is managed with **`uv`**. Follow these rules for all Python execution and dependency changes:

- **Python version**: `3.8` (`3.8.20`), required by NVIDIA IsaacGym Preview 4 (`isaacgym 1.0rc4`). Do not upgrade Python past 3.8.
- **PyTorch / CUDA**: Uses PyTorch CUDA 12.4 wheels (`torch==2.4.1+cu124`, `torchvision==0.19.1+cu124` via the PyTorch `cu124` index).
- **Running commands**: Always use `uv run ...` (e.g., `uv run python -m ...`) instead of calling system `python`, `pip`, or `conda`.
- **Managing dependencies**: Declare dependencies in `pyproject.toml`, keep `uv.lock` in sync via `uv lock` / `uv sync`, and avoid ad-hoc `pip install` mutations outside `pyproject.toml`.
- **Local / vendored packages**:
  - `isaacgym` (`1.0rc4`), `rl_games` (`./rl_games`), and the root package (`isaacgymenvs` / `super_sapg`) are local editable dependencies.
  - Extract Isaac Gym Preview 4 into `vendor/isaacgym` before running `uv sync`. The editable source is `vendor/isaacgym/python`. Preserve `vendor/` when recreating `.venv`.
- **IsaacGym import order**: `import isaacgym` **must** execute before `import torch` (handled via `super_sapg.tasks.env.prepare_isaacgym()`).

---

## Core Algorithmic Rules (Noise Policy)

**Unless the user explicitly specifies otherwise, strictly preserve the following noise separation:**

1. **World Model Imagination (`imagination_step` in `super_sapg/algorithm/runner.py`)**:
   - **ONLY add noise to `obs`** (via `self.mdp.noisy_observation(obs)` when `imagination_obs_noise` is enabled).
   - **Do NOT add noise to `action`** — imagined rollouts must use deterministic actor actions (`mean.tanh()`).
2. **Real Simulator Data Collection (`collect` in `super_sapg/algorithm/runner.py`)**:
   - **Add noise to BOTH `obs` AND `action`**:
     - Observation noise via `self.mdp.noisy_observation(self.obs)`.
     - Action exploration noise via `self.groups.collect_raw_actions(self.actor, noisy_obs, stds)`.

Do not introduce action noise into WM imagination or remove obs/action noise from real simulator collection unless explicitly instructed by the user.

---

## Common Commands

```bash
# Sync environment
uv sync

# Train
bash scripts/train_super_sapg.sh
# or directly:
uv run python -m super_sapg.scripts.train

# Evaluate
uv run python -m super_sapg.scripts.eval checkpoint=/path/to/checkpoint.pt

# Play / Visualize (Viser)
uv run python -m super_sapg.scripts.play checkpoint=/path/to/model_XXXX.pt
# Actor-only playback (without World Model overlay)
uv run python -m super_sapg.scripts.play checkpoint=/path/to/model_XXXX.pt play.actor_only=true

# Run unit tests
uv run python -m unittest discover -s super_sapg/tests
```

---

## Working Conventions

- Keep Hydra defaults in `super_sapg/cfg/config.yaml` and `super_sapg/cfg/algo/wide_noisy_obs.yaml` clean and well-documented.
- After modifying `super_sapg/` code or dependencies, run the unit tests (`uv run python -m unittest discover -s super_sapg/tests`) and verify `isaacgym` + `torch` import cleanly via `uv run python`.
- Never commit training outputs (`runs/`, `logs*`, `wandb/`), `.venv/`, or `vendor/`.
