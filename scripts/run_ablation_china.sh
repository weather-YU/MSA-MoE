#!/bin/bash

# ================================================================
# China 数据集消融实验脚本
# ================================================================

# 1. 定义公共参数
# 使用 China.csv 数据集
# 注意：如果 China.csv 是 7 个变量，则 enc_in、dec_in、c_out 设置为 7
DATA_ARGS="--data custom \
--root_path ./dataset/ \
--data_path China.csv \
--features M \
--target OT \
--seq_len 96 \
--label_len 48 \
--pred_len 96 \
--enc_in 7 \
--dec_in 7 \
--c_out 7"

# 2. 模型参数
MODEL_ARGS="--d_model 256 \
--d_ff 256 \
--e_layers 2 \
--d_state 8 \
--num_experts 8 \
--top_k 2"

# 3. 训练参数
TRAIN_ARGS="--learning_rate 0.0001 \
--batch_size 32 \
--train_epochs 20 \
--patience 5 \
--num_workers 4"

# 4. 实验列表
MODELS=("JMambaMoE" "wo_VPR" "wo_MGTU" "wo_Dual" "wo_Router")

# 5. 循环运行消融实验
for MODEL_NAME in "${MODELS[@]}"
do
    echo "================================================================"
    echo "正在启动 China 数据集消融实验: $MODEL_NAME"
    echo "数据集: ./dataset/China.csv"
    echo "输入变量数: 7 | 输出变量数: 7"
    echo "Batch Size: 32 | Learning Rate: 0.0001"
    echo "================================================================"
    
    python run_ablation.py --model $MODEL_NAME $DATA_ARGS $MODEL_ARGS $TRAIN_ARGS
    
    echo "实验 $MODEL_NAME 完成！"
    sleep 5
done

echo "================================================================"
echo "所有 China 数据集消融实验已完成！"
echo "================================================================"
