#!/bin/bash
set -ex

export CUDA_VISIBLE_DEVICES=0,1,2,3

mkdir -p logs/train

accelerate launch \
    --multi_gpu \
    --num_processes 4 \
    --mixed_precision fp16 \
    code/train.py \
    --config configs/config_1.yaml \
    2>&1 | tee logs/train/config_1.log