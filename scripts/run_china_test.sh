#!/bin/bash

# =========================
# China 数据集 - 推荐版调参
# =========================

DATA_PATH="China.csv"
TARGET="OT"
MODEL_NAME="MGTUMamba_JMoE"

SEQ_LEN=96
LABEL_LEN=96
ENC_IN=9
DEC_IN=9
C_OUT=1

PRED_LENS=(12 24 36 48)

echo "开始 China 数据集步长测试 - Recommended Config"

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "正在测试: Pred_Len = $PRED"
    echo "------------------------------------------------"

    python -u run.py \
      --is_training 1 \
      --model_id "China_96_${PRED}_MGTUMamba_JMoE_recommended" \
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
      --d_model 256 \
      --d_ff 512 \
      --e_layers 4 \
      --learning_rate 0.0001 \
      --batch_size 48 \
      --train_epochs 40 \
      --patience 5 \
      --num_workers 16 \
      --d_state 32 \
      --num_experts 16 \
      --top_k 2 \
      --use_gpu True \
      --gpu 0 \
      --dropout 0.1
done

echo "所有步长测试完成！"
