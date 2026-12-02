#!/bin/bash
# Watches checkpoints/wiki_model_B.pt for new saves (train.py writes it after
# every eval, i.e. every 500 iters) and appends a text sample to
# data/wikipedia/sample_progress.log each time, tagged with the iteration
# number, so training quality can be tracked over the multi-day run without
# interrupting train.py (sample.py only reads the checkpoint).
set -uo pipefail
cd "$(dirname "$0")"

CKPT="checkpoints/wiki_model_B.pt"
TRAIN_LOG="data/wikipedia/train_wiki_B.log"
OUTLOG="data/wikipedia/sample_progress.log"
PROMPT="The history of"
POLL_SECONDS=300

last_mtime=""
while true; do
  if [ -f "$CKPT" ]; then
    mtime=$(stat -c %Y "$CKPT")
    if [ "$mtime" != "$last_mtime" ]; then
      last_mtime="$mtime"
      iter=$(grep "^iter" "$TRAIN_LOG" 2>/dev/null | tail -1 | awk '{print $2}')
      {
        echo "=== $(date '+%Y-%m-%d %H:%M:%S') | iter ${iter:-unknown} ==="
        .venv/bin/python sample.py --checkpoint "$CKPT" --prompt "$PROMPT" \
          --max-new-tokens 150 --seed 42
        echo
      } >> "$OUTLOG" 2>&1
    fi
  fi
  sleep "$POLL_SECONDS"
done
