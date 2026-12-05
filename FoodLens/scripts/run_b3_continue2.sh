#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${QWEN_VENV:-/root/autodl-tmp/.venvs/qwen3vl}"
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "Missing Qwen environment: $VENV" >&2
  exit 2
fi
source "$VENV/bin/activate"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/.cache/huggingface}"
export PYTHONUNBUFFERED=1
export QWEN_EVAL_BATCH_SIZE=4

CONFIG="configs/qwen3vl_qlora_continue2_stable.yaml"
OUT="outputs/qwen3vl_qlora_continue2_stable"
BASELINE="outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl"
VAL="data/cloud_qwen3vl/val.jsonl"
VOCAB="data/cloud_qwen3vl/ingredient_vocab_train.json"

python - <<'PY'
import json
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/qwen3vl_qlora_continue2_stable.yaml").read_text(encoding="utf-8"))
expected = {
    "output_dir": "outputs/qwen3vl_qlora_continue2_stable",
    "initial_adapter": "outputs/qwen3vl_qlora/epoch_03",
    "epochs": 2,
    "learning_rate": 0.00001,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "grad_accum_steps": 16,
    "warmup_ratio": 0.03,
    "skip_training_validation": True,
}
for key, value in expected.items():
    if config.get(key) != value:
        raise SystemExit(f"Unexpected continuation config {key}: {config.get(key)!r}; expected {value!r}")

adapter = Path(config["initial_adapter"])
if not (adapter / "adapter_config.json").is_file() or not any(
        (adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    raise SystemExit(f"Epoch 3 adapter is incomplete: {adapter}")

val_rows = [json.loads(line) for line in Path("data/cloud_qwen3vl/val.jsonl").read_text(encoding="utf-8").splitlines() if line]
if len(val_rows) != 414 or len({row["dish_id"] for row in val_rows}) != 414:
    raise SystemExit("Expected the fixed 414-dish validation manifest")
vocab = json.loads(Path("data/cloud_qwen3vl/ingredient_vocab_train.json").read_text(encoding="utf-8"))
if vocab.get("source_split") != "train":
    raise SystemExit("Ingredient vocabulary must come from train only")

prediction_path = Path("outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl")
metadata_path = prediction_path.parent / "run_metadata.json"
if not prediction_path.is_file() or not metadata_path.is_file():
    raise SystemExit("Required Epoch 3 BF16 predictions/metadata are missing; this script will not rerun the baseline")
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
for key, value in {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "quantized": False,
                   "split": "val", "samples": 414}.items():
    if metadata.get(key) != value:
        raise SystemExit(f"Epoch 3 BF16 metadata mismatch: {key}={metadata.get(key)!r}")
adapter_meta = str(metadata.get("adapter") or "").replace("\\", "/").rstrip("/")
if not adapter_meta.endswith("outputs/qwen3vl_qlora/epoch_03"):
    raise SystemExit(f"Epoch 3 prediction adapter mismatch: {adapter_meta!r}")
if metadata.get("decoding", {}).get("do_sample") is not False or metadata.get("decoding", {}).get("max_new_tokens") != 256:
    raise SystemExit("Epoch 3 BF16 decoding differs from frozen deterministic 256-token protocol")
preproc = metadata.get("preprocessing")
batch_size = metadata.get("evaluation_batch_size")
if preproc is None or batch_size is None:
    print("NOTE: legacy Epoch 3 metadata omits preprocessing/batch fields; using the recorded inference defaults: min_pixels=200704, max_pixels=401408, batch=4")
if preproc is not None and preproc != {"min_pixels": 200704, "max_pixels": 401408}:
    raise SystemExit(f"Epoch 3 preprocessing mismatch: {preproc}")
if batch_size is not None and batch_size != 4:
    raise SystemExit(f"Epoch 3 evaluation batch mismatch: {batch_size}")
dtype = metadata.get("inference_dtype")
if dtype is not None and dtype != "bfloat16":
    raise SystemExit(f"Epoch 3 inference was not BF16: {dtype}")

baseline_rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line]
expected_ids = {row["dish_id"] for row in val_rows}
pred_ids = [row.get("dish_id") for row in baseline_rows]
if len(pred_ids) != 414 or len(set(pred_ids)) != 414 or set(pred_ids) != expected_ids:
    raise SystemExit("Epoch 3 predictions do not exactly cover the fixed validation split")
print("Epoch 3 BF16 baseline confirmed: 414 validation predictions; no baseline inference will be run.")
PY

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable"
assert torch.cuda.is_bf16_supported(), "BF16 is required for continuation candidate validation"
print(f"GPU: {torch.cuda.get_device_name(0)}; BF16: supported")
PY

python -m py_compile scripts/qwen3vl_sft.py scripts/qwen3vl_infer.py scripts/evaluate_b3_continue2.py

E1_STATE="$OUT/epoch_01/trainer_state.pt"
E2_STATE="$OUT/epoch_02/trainer_state.pt"
if [[ -f "$E2_STATE" ]]; then
  echo "Both continuation epochs already have a final state; skipping training."
elif [[ -f "$E1_STATE" ]]; then
  echo "Resuming continuation from the completed epoch 1 checkpoint."
  echo "Any epoch_02 files without trainer_state.pt are an uncommitted partial save and will be replaced by the resumed epoch."
  python scripts/qwen3vl_sft.py --config "$CONFIG" --resume "$OUT/epoch_01" --skip-training-validation
else
  if [[ -d "$OUT" ]] && [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Continuation output exists but has no complete epoch checkpoint; refusing to overwrite: $OUT" >&2
    exit 3
  fi
  echo "Starting the isolated two-epoch continuation from the existing Epoch 3 adapter (peak LR=1e-5)."
  python scripts/qwen3vl_sft.py --config "$CONFIG" --skip-training-validation
fi

for epoch in 01 02; do
  adapter="$OUT/epoch_${epoch}"
  if [[ ! -f "$adapter/trainer_state.pt" || ! -f "$adapter/adapter_config.json" ]] || \
     [[ ! -f "$adapter/adapter_model.safetensors" && ! -f "$adapter/adapter_model.bin" ]]; then
    echo "Epoch $epoch checkpoint is incomplete: $adapter" >&2
    exit 4
  fi
done

run_bf16_validation() {
  local epoch="$1"
  local adapter="$OUT/epoch_${epoch}"
  local run_name="b3_continue2_stable_epoch${epoch}_bf16"
  local val_out="outputs/qwen3vl_inference/$run_name/val"
  local predictions="$val_out/predictions.jsonl"
  local metadata="$val_out/run_metadata.json"

  if [[ -f "$predictions" && -f "$metadata" ]]; then
    PREDICTIONS="$predictions" METADATA="$metadata" ADAPTER_SUFFIX="outputs/qwen3vl_qlora_continue2_stable/epoch_${epoch}" python - <<'PY'
import json, os
from pathlib import Path
prediction_path = Path(os.environ["PREDICTIONS"])
meta_path = Path(os.environ["METADATA"])
meta = json.loads(meta_path.read_text(encoding="utf-8"))
adapter = str(meta.get("adapter") or "").replace("\\", "/").rstrip("/")
expected_suffix = os.environ["ADAPTER_SUFFIX"]
expected = {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "quantized": False,
            "split": "val", "samples": 414, "inference_dtype": "bfloat16",
            "preprocessing": {"min_pixels": 200704, "max_pixels": 401408},
            "evaluation_batch_size": 4,
            "decoding": {"do_sample": False, "max_new_tokens": 256}}
for key, value in expected.items():
    if meta.get(key) != value:
        raise SystemExit(f"Existing BF16 validation metadata mismatch for {key}: {meta.get(key)!r}")
if not adapter.endswith(expected_suffix):
    raise SystemExit(f"Existing BF16 adapter mismatch: {adapter!r}")
rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line]
val = [json.loads(line) for line in Path("data/cloud_qwen3vl/val.jsonl").read_text(encoding="utf-8").splitlines() if line]
ids = [row.get("dish_id") for row in rows]
if len(ids) != 414 or len(set(ids)) != 414 or set(ids) != {row["dish_id"] for row in val}:
    raise SystemExit("Existing BF16 candidate predictions do not cover validation exactly")
print(f"Reusing completed BF16 validation: {prediction_path}")
PY
    return
  fi
  if [[ -d "$val_out" ]] && [[ -n "$(find "$val_out" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Incomplete BF16 output exists; refusing to overwrite: $val_out" >&2
    return 5
  fi
  echo "Running BF16 validation for continuation epoch $epoch."
  python scripts/qwen3vl_infer.py \
    --run-name "$run_name" --split val --adapter "$adapter" \
    --image-root .. --output-dir outputs/qwen3vl_inference \
    --min-pixels 200704 --max-pixels 401408 --max-new-tokens 256
}

run_bf16_validation 01
run_bf16_validation 02

python scripts/evaluate_b3_continue2.py \
  --baseline "$BASELINE" \
  --val-manifest "$VAL" \
  --train-vocab "$VOCAB" \
  --candidate "B3-Continue2-Stable-E1=outputs/qwen3vl_inference/b3_continue2_stable_epoch01_bf16/val/predictions.jsonl" \
  --candidate "B3-Continue2-Stable-E2=outputs/qwen3vl_inference/b3_continue2_stable_epoch02_bf16/val/predictions.jsonl" \
  --output-dir "$OUT/bf16_validation_comparison"

echo "B3 stable continuation, BF16 validation, and frozen-standard comparison completed."
cat "$OUT/bf16_validation_comparison/comparison.json"
