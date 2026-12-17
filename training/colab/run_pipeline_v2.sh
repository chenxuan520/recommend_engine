#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="/content/work_v2"
rm -f "${WORK_DIR}/pipeline.done"
trap 'rc=$?; echo "$rc" > "${WORK_DIR}/pipeline.done"' EXIT

export PYTHONPATH="${WORK_DIR}/colab:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

if ! python3 -c "import opencc" >/dev/null 2>&1; then
  echo "Installing opencc-python-reimplemented..."
  pip install -q opencc-python-reimplemented
fi

if [[ -f "${WORK_DIR}/data/audio_stats_v2.json" && -f "${WORK_DIR}/data/songs_v2.parquet" && -f "${WORK_DIR}/data/splits_v2.npz" ]]; then
  echo "=== [1/4] Skipping prepare_v2_zh.py (prepared data already present) ==="
else
  echo "=== [1/4] prepare_v2_zh.py --resume started at $(date -u +%FT%TZ) ==="
  python3 -u "${WORK_DIR}/colab/prepare_v2_zh.py" --work-dir "${WORK_DIR}" --text-batch-size 512 --resume
fi

echo "=== [2/4] train_v2_zh.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/train_v2_zh.py" --work-dir "${WORK_DIR}" --eval-every 3

echo "=== [3/4] eval_v2_zh.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/eval_v2_zh.py" --work-dir "${WORK_DIR}"

echo "=== [4/4] export_v2_zh.py started at $(date -u +%FT%TZ) ==="
python3 -u "${WORK_DIR}/colab/export_v2_zh.py" --work-dir "${WORK_DIR}"

echo "=== ALL DONE V2 at $(date -u +%FT%TZ) ==="
