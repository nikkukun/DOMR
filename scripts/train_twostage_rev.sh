#!/bin/bash

# 设置可见的 GPU
# export CUDA_VISIBLE_DEVICES="0"
# export CUDA_VISIBLE_DEVICES="0,1,2,3"
export MASTER_PORT=29992

# 提取 --exp-name 参数的值
WORK_DIR=exps
EXP_NAME=$(basename "$0" .sh)
CURRENT_TIME=$(date +"%Y%m%d_%H%M%S")

# 生成日志文件名
LOG_DIR="${WORK_DIR}/${EXP_NAME}"
LOG_FILE="${LOG_DIR}/${CURRENT_TIME}.log"

mkdir -p "$LOG_DIR"

# 运行训练脚本，并将输出重定向到日志文件
python -m torch.distributed.launch --nproc_per_node=4 --master_port=$MASTER_PORT train_twostage.py \
    --work-dir "$WORK_DIR" \
    --exp-name "$EXP_NAME" \
    --batch-size 4 \
    --epochs 12 \
    --lr-drops 8 11 \
    --num-train 66667 \
    --num-val 2000 \
    --lr 5e-5 \
    --dim-mask 256 \
    --n-heads 8 \
    --num-layers 6 \
    --use-text \
    --dim-text 512 \
    --dim-fuse 256 \
    --text-embed-path text_embed.pt \
    --clip-max-norm 1.0 \
    --num-proposals 160 \
    --freeze-match-params \
    --reverse-in-mask-head \
    --topk-in-mask-head 1 \
    --load-from exps/onestage_saca_12e/checkpoints/11-last.pth \
    --use-intermediate \
    2>&1 | tee "$LOG_FILE"
