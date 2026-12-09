# setup

Extract Isaac Gym Preview 4 under `vendor/` so `vendor/isaacgym/python/setup.py` is available, then run the following commands from the repository root.

```bash
uv python install 3.8.20
uv sync
```

# train

```bash
bash scripts/train_super_sapg.sh
```

# eval

```bash
uv run python -m super_sapg.scripts.eval checkpoint=/home/irobot/wxy/sapg/runs/super_sapg/mlp_2026-12-08_13-59-13/model_23000.pt
```

# play (Viser)

```bash
# Default (1 env, port 8080, EMA actor + World Model overlay)
uv run python -m super_sapg.scripts.play checkpoint=/home/irobot/wxy/sapg/runs/super_sapg/ablation_ln_only_50k_2026-12-09_10-46/model_final.pt

```
