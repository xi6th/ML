#!/bin/bash
# Launches (or resumes) the config-B wiki training run. Idempotent: if
# checkpoints/wiki_model_B.pt already exists, passes --resume-from so a
# restart (crash, reboot, systemd Restart=always) continues instead of
# starting over. See train.py's --resume-from docs for what gets restored.
set -euo pipefail
cd "$(dirname "$0")"

CKPT="checkpoints/wiki_model_B.pt"
ARGS=(
  --train-bin data/wikipedia/train.bin --val-bin data/wikipedia/val.bin
  --tokenizer data/wikipedia/tokenizer.json --out "$CKPT"
  --n-layer 8 --n-head 8 --n-embd 512
  --max-iters 49566 --warmup-iters 500 --eval-interval 500 --eval-batches 15
)
if [ -f "$CKPT" ]; then
  ARGS+=(--resume-from "$CKPT")
fi

exec systemd-inhibit --what=sleep:idle:handle-lid-switch \
  --why="wiki GPT training (multi-day run)" --mode=block \
  .venv/bin/python train.py "${ARGS[@]}"
