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
uv run python -m super_sapg.scripts.eval checkpoint=/path/to/checkpoint.pt
```

# play (Viser)

```bash
# Default (1 env, port 8080, EMA actor + World Model overlay)
uv run python -m super_sapg.scripts.play checkpoint=/home/irobot/wxy/sapg/runs/super_sapg/2026-12-07_18-53-17-368312/model_25000.pt

# Actor-only playback (without World Model overlay)
uv run python -m super_sapg.scripts.play checkpoint=/path/to/model_XXXX.pt play.actor_only=true

```
