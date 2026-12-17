#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="/content/work"
rm -f "${WORK_DIR}/pipeline.done"
trap 'rc=$?; echo "$rc" > "${WORK_DIR}/pipeline.done"' EXIT

echo "=== [1/4] prepare_s16k.py --resume started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/prepare_s16k.py" --work-dir "${WORK_DIR}" --text-batch-size 512 --resume

echo "=== [2/4] train_audio_rec.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/train_audio_rec.py" \
  --work-dir "${WORK_DIR}" \
  --epochs 20 \
  --steps-per-epoch 450 \
  --pair-bs 224 \
  --aux-bs 96 \
  --eval-every 3

echo "=== [3/4] eval_audio_rec.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/eval_audio_rec.py" --work-dir "${WORK_DIR}"

echo "=== [4/4] export_index.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/export_index.py" --work-dir "${WORK_DIR}"

echo "=== ALL DONE at $(date -u +%FT%TZ) ==="
