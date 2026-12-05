#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
VENV="${QWEN_VENV:-/root/autodl-tmp/.venvs/qwen3vl}"
test -f "$VENV/bin/activate"
source "$VENV/bin/activate"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/.cache/huggingface}"
export PYTHONUNBUFFERED=1

test -f data/cloud_qwen3vl/test.jsonl
test -d outputs/qwen3vl_qlora_continue2_stable/epoch_01
test -f configs/nutrition5k_final_test_freeze.json
export QWEN_EVAL_BATCH_SIZE=4

python scripts/qwen3vl_infer.py \
  --split test --allow-test --predictions-only --require-bf16 --local-files-only \
  --run-name B2-ZeroShot \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --data-dir data/cloud_qwen3vl --image-root .. \
  --output-dir outputs/final_task2_test/predictions \
  --min-pixels 200704 --max-pixels 401408 --max-new-tokens 256

python scripts/qwen3vl_infer.py \
  --split test --allow-test --predictions-only --require-bf16 --local-files-only \
  --run-name B3-E4 \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter outputs/qwen3vl_qlora_continue2_stable/epoch_01 \
  --data-dir data/cloud_qwen3vl --image-root .. \
  --output-dir outputs/final_task2_test/predictions \
  --min-pixels 200704 --max-pixels 401408 --max-new-tokens 256

mkdir -p outputs/final_task2_test
tar -czf outputs/final_task2_test/qwen_predictions_cloud.tar.gz \
  -C outputs/final_task2_test/predictions \
  B2-ZeroShot/test B3-E4/test
sha256sum outputs/final_task2_test/qwen_predictions_cloud.tar.gz \
  > outputs/final_task2_test/qwen_predictions_cloud.tar.gz.sha256
echo "B2/B3 frozen BF16 inference complete. Predictions contain no target fields."
echo "Archive: $PROJECT_ROOT/outputs/final_task2_test/qwen_predictions_cloud.tar.gz"
