#!/bin/bash

# =========================
# Global 数据集 - 特调优化版
# 针对当前结果重新调整
# =========================

DATA_PATH="Global.csv"
TARGET="temp_mean"
MODEL_NAME="MGTUMamba_JMoE"

SEQ_LEN=96
LABEL_LEN=96
ENC_IN=8
DEC_IN=8
C_OUT=1

PRED_LENS=(12 24 36 48)

echo "开始 Global 数据集步长测试 - Tuned Global Config"

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "正在测试: Pred_Len = $PRED"
    echo "------------------------------------------------"

    python -u run.py \
      --is_training 1 \
      --model_id "Global_96_${PRED}_MGTUMamba_JMoE_tuned_v2" \
      --model $MODEL_NAME \
      --data custom \
      --root_path ./dataset/ \
      --data_path $DATA_PATH \
      --features M \
      --target $TARGET \
      --freq h \
      --seq_len $SEQ_LEN \
      --label_len $LABEL_LEN \
      --pred_len $PRED \
      --enc_in $ENC_IN \
      --dec_in $DEC_IN \
      --c_out $C_OUT \
      --d_model 512 \
      --d_ff 1024 \
      --e_layers 3 \
      --learning_rate 0.00008 \
      --batch_size 32 \
      --train_epochs 60 \
      --patience 10 \
      --num_workers 16 \
      --d_state 64 \
      --num_experts 16 \
      --top_k 4 \
      --use_gpu True \
      --gpu 0 \
      --dropout 0.05
done

echo "所有步长测试完成！"