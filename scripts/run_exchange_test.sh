#!/bin/bash

# 基本数据集参数
DATA_PATH="exchange_rate.csv"
TARGET="OT"
MODEL_NAME="MGTUMamba_JMoE"
SEQ_LEN=96
LABEL_LEN=48
ENC_IN=8
DEC_IN=8
C_OUT=8  # 注意：Exchange数据集通常采用多对多预测，c_out与enc_in保持一致

# 步长列表
PRED_LENS=(96 192 336 720)

echo "开始 Exchange Rate 数据集多步长测试 (比较实验配置)..."

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "正在测试: Pred_Len = $PRED"
    echo "------------------------------------------------"
    
    python -u run.py \
      --is_training 1 \
      --model_id "exchange_rate_96_$PRED" \
      --model $MODEL_NAME \
      --data custom \
      --root_path ./dataset/ \
      --data_path $DATA_PATH \
      --features M \
      --target $TARGET \
      --freq d \
      --seq_len $SEQ_LEN \
      --label_len $LABEL_LEN \
      --pred_len $PRED \
      --enc_in $ENC_IN \
      --dec_in $DEC_IN \
      --c_out $C_OUT \
      --d_model 64 \
      --d_ff 64 \
      --e_layers 2 \
      --learning_rate 0.0001 \
      --batch_size 32 \
      --train_epochs 10 \
      --patience 3 \
      --num_workers 2 \
      --d_state 8 \
      --num_experts 8 \
      --top_k 2 \
      --use_gpu True \
      --gpu 0
done

echo "Exchange Rate 数据集所有步长测试完成！"
