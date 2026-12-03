#!/bin/bash

# 基本数据集参数 (基于你提供的 DATA_ARGS)
DATA_PATH="weather.csv"
TARGET="OT"
MODEL_NAME="MGTUMamba_JMoE"
SEQ_LEN=96
LABEL_LEN=48      # 通常设为 SEQ_LEN 的一半或 48，提供辅助信息
ENC_IN=21         # Weather 数据集通常包含 21 个气象指标
DEC_IN=21
C_OUT=21

# 步长列表
PRED_LENS=(96 192 336 720)

echo "开始 Weather 数据集多步长测试..."

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "正在测试: Pred_Len = $PRED"
    echo "------------------------------------------------"
    
    python -u run.py \
      --is_training 1 \
      --model_id "weather_96_$PRED" \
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
      --d_ff 256 \
      --e_layers 2 \
      --learning_rate 0.0001 \
      --batch_size 32 \
      --train_epochs 20 \
      --patience 5 \
      --num_workers 4 \
      --d_state 8 \
      --num_experts 8 \
      --top_k 2 \
      --use_gpu True \
      --gpu 0
done

echo "Weather 数据集所有步长测试完成！"
