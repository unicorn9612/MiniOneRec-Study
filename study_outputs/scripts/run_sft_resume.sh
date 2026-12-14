#!/bin/bash
set -e
set -o pipefail

cd /workspace/MiniOneRec

export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/workspace/hf_cache
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled

BASE_MODEL="/workspace/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"

DATA_ROOT="/workspace/MiniOneRec/data/Amazon"

OUTPUT_DIR="/workspace/checkpoints/day14_resume"
LOG_DIR="/workspace/logs/day14_resume"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

python -u sft.py \
    --base_model="$BASE_MODEL" \
    --train_file="$DATA_ROOT/train/Industrial_and_Scientific_5_2016-10-2018-11.csv" \
    --eval_file="$DATA_ROOT/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv" \
    --output_dir="$OUTPUT_DIR" \
    --category=Industrial_and_Scientific \
    --sample=128 \
    --batch_size=4 \
    --micro_batch_size=1 \
    --num_epochs=1 \
    --learning_rate=3e-4 \
    --cutoff_len=512 \
    --freeze_LLM=True \
    --train_from_scratch=False \
    --sid_index_path="$DATA_ROOT/index/Industrial_and_Scientific.index.json" \
    --item_meta_path="$DATA_ROOT/index/Industrial_and_Scientific.item.json" \
    --resume_from_checkpoint="/workspace/checkpoints/day13_pilot/checkpoint-95" \
    --seed=42 \
    2>&1 | tee "$LOG_DIR/sft_resume.log"
