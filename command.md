# train

```bash
bash scripts/train_super_sapg.sh
```

# eval

```bash
python -m super_sapg.scripts.eval checkpoint=/path/to/checkpoint.pt
```

# play (Viser)

```bash
# Default (4 envs, port 8080, EMA actor + World Model overlay)
.venv/bin/python -m super_sapg.scripts.play checkpoint=/home/irobot/wxy/sapg/runs/super_sapg/2026-12-07_18-53-17-368312/model_25000.pt

# Actor-only playback (without World Model overlay)
.venv/bin/python -m super_sapg.scripts.play checkpoint=/path/to/model_XXXX.pt play.actor_only=true

```
