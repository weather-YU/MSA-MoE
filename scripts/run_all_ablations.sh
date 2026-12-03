#!/bin/bash

# 1. 定义公共参数 (大幅调优)
# 将 batch_size 提高到 32，学习率适当调大
DATA_ARGS="--data custom --root_path ./dataset/ --data_path weather.csv --features M --target OT --seq_len 96 --pred_len 96 --enc_in 21 --dec_in 21 --c_out 21"
MODEL_ARGS="--d_model 256 --d_ff 256 --e_layers 2 --d_state 8 --num_experts 8 --top_k 2"
TRAIN_ARGS="--learning_rate 0.0001 --batch_size 32 --train_epochs 20 --patience 5 --num_workers 4"

# 2. 实验列表
MODELS=("JMambaMoE" "wo_VPR" "wo_MGTU" "wo_Dual" "wo_Router")

for MODEL_NAME in "${MODELS[@]}"
do
    echo "================================================================"
    echo "正在启动消融实验: $MODEL_NAME"
    echo "使用 Batch Size: 32 | Learning Rate: 0.0001"
    echo "================================================================"
    
    python run_ablation.py --model $MODEL_NAME $DATA_ARGS $MODEL_ARGS $TRAIN_ARGS
    
    echo "实验 $MODEL_NAME 完成！"
    sleep 5
done
