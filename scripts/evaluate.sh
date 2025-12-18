#!/bin/bash
set -ex

export CUDA_VISIBLE_DEVICES=3

# 配置参数
CHECKPOINT="data/output/config_1/checkpoint_241/model.safetensors"
LPIPS_MODEL_PATH="data/evaluation_model/alexnet-owt-7be5be79.pth"
TEST_DIR="data/raw_dataset/dataset/dataset/testset"
OUTPUT_DIR="data/evaluation/config_1"

mkdir -p logs/evaluate

python code/evaluate.py \
    --checkpoint ${CHECKPOINT} \
    --time_steps 1000 \
    --lpips_model_path ${LPIPS_MODEL_PATH} \
    --test_dir ${TEST_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --image_size 224 \
    --device cuda \
    --batch_size 64 \
    --max_samples 64 \
    2>&1 | tee logs/evaluate/config_1.log
