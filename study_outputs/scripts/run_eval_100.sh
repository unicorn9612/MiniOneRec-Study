#!/bin/bash
set -e
set -o pipefail

cd /workspace/MiniOneRec

export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/workspace/hf_cache
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export PYTHONPATH=/workspace/MiniOneRec:$PYTHONPATH

MODEL_PATH="/workspace/checkpoints/day13_pilot/final_checkpoint"
RESULT_DIR="/workspace/experiment_results/day15_16"
LOG_DIR="/workspace/logs/day15_16"

INFO_FILE="data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt"

mkdir -p "$RESULT_DIR" "$LOG_DIR"

time python -u evaluate.py \
    --base_model="$MODEL_PATH" \
    --info_file="$INFO_FILE" \
    --category=Industrial_and_Scientific \
    --test_data_path="$RESULT_DIR/test_sample_100.csv" \
    --result_json_data="$RESULT_DIR/predictions_100.json" \
    --batch_size=1 \
    --num_beams=10 \
    --max_new_tokens=32 \
    --length_penalty=0.0 \
    --K=0 \
    --seed=42 \
    2>&1 | tee "$LOG_DIR/eval_100.log"