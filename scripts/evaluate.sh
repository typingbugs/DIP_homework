#!/bin/bash
set -ex

export CUDA_VISIBLE_DEVICES=2

# 配置参数
CHECKPOINT="data/output/config_1/checkpoint_6001/diffusion_model.safetensors"
LPIPS_MODEL_PATH="data/evaluation_model/alexnet-owt-7be5be79.pth"
TEST_DIR="data/raw_dataset/dataset/dataset/testset"
OUTPUT_DIR="data/output/config_1/evaluation"
IMAGE_SIZE=224
TIME_STEPS=2000

python code/evaluate.py \
    --checkpoint ${CHECKPOINT} \
    --lpips_model_path ${LPIPS_MODEL_PATH} \
    --test_dir ${TEST_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --image_size ${IMAGE_SIZE} \
    --time_steps ${TIME_STEPS} \
    --device cuda
