#!/bin/bash

# ==============================================================================
# Weather 数据集 - 论文级别公平对比脚本 
# 针对 MGTUMamba_JMoE 模型在 Weather 数据集上优化 MSE/MAE
# ==============================================================================

# 数据集特定参数
DATA_PATH="weather.csv"
TARGET="OT"          # 目标变量
FREQ="h"             # 保持 'h' 与基线对齐
ENC_IN=21            # Weather 数据集特征数
DEC_IN=21
C_OUT=21             # 通常采用多对多预测，c_out 与 enc_in 保持一致

# 模型名称 (保持不变)
MODEL_NAME="MGTUMamba_JMoE"

# 通用参数 (保持不变)
SEQ_LEN=96           # 统一输入序列长度
LABEL_LEN=48         # 统一标签长度
NUM_WORKERS=8        # 数据加载进程数
USE_GPU=True
GPU_ID=0

# 预测步长列表
PRED_LENS=(336 720)

echo "================================================"
echo "Weather 数据集 - MGTUMamba_JMoE "
echo "目标: MSE/MAE"
echo "SEQ_LEN: ${SEQ_LEN}, LABEL_LEN: ${LABEL_LEN}"
echo "Pred_Lens: ${PRED_LENS[@]}"
echo "================================================"

# ==============================================================================
#           针对每个 pred_len 的精细超参数配置
# ------------------------------------------------------------------------------
# 字段顺序: D_MODEL D_FF E_LAYERS D_STATE NUM_EXPERTS TOP_K DROPOUT LEARNING_RATE BATCH_SIZE TRAIN_EPOCHS PATIENCE
# ==============================================================================
declare -A CONFIGS
# P96: 重点优化MAE, MSE差距较大。尝试更大的容量和更长的训练
CONFIGS[96]="128 256 3 16 6 2 0.12 0.0004 32 40 15"
# P192: 容量适中，学习率微调
CONFIGS[192]="128 256 3 16 6 2 0.15 0.0003 32 45 15"
# P336: 增强容量，降低学习率，提升正则化，增加专家数以捕获复杂模式
CONFIGS[336]="256 512 4 32 8 3 0.20 0.0002 32 50 6"
# P720: 进一步增强容量和Mamba记忆，更低的学习率，更长的训练和耐心，增加batch_size (如果显存允许)
CONFIGS[720]="256 512 4 64 8 3 0.25 0.0001 64 60 6" # 批次大小 64 强烈推荐，如果显存允许

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "测试: Pred_Len = $PRED"
    echo "------------------------------------------------"
    
    # 解析配置
    read -r D_MODEL D_FF E_LAYERS D_STATE NUM_EXPERTS TOP_K DROPOUT LEARNING_RATE BATCH_SIZE TRAIN_EPOCHS PATIENCE <<< "${CONFIGS[$PRED]}"
    
    # 打印当前配置
    echo "  D_MODEL: $D_MODEL, D_FF: $D_FF, E_LAYERS: $E_LAYERS, D_STATE: $D_STATE"
    echo "  NUM_EXPERTS: $NUM_EXPERTS, TOP_K: $TOP_K, DROPOUT: $DROPOUT"
    echo "  LR: $LEARNING_RATE, BATCH_SIZE: $BATCH_SIZE, EPOCHS: $TRAIN_EPOCHS, PATIENCE: $PATIENCE"

    python -u run.py \
      --is_training 1 \
      --model_id "weather_${MODEL_NAME}_${PRED}_tuned" \
      --model $MODEL_NAME \
      --data custom \
      --root_path ./dataset/ \
      --data_path $DATA_PATH \
      --features M \
      --target $TARGET \
      --freq $FREQ \
      --seq_len $SEQ_LEN \
      --label_len $LABEL_LEN \
      --pred_len $PRED \
      --enc_in $ENC_IN \
      --dec_in $DEC_IN \
      --c_out $C_OUT \
      --d_model $D_MODEL \
      --d_ff $D_FF \
      --e_layers $E_LAYERS \
      --learning_rate $LEARNING_RATE \
      --lradj "cosine" \
      --batch_size $BATCH_SIZE \
      --train_epochs $TRAIN_EPOCHS \
      --patience $PATIENCE \
      --num_workers $NUM_WORKERS \
      --d_state $D_STATE \
      --num_experts $NUM_EXPERTS \
      --top_k $TOP_K \
      --dropout $DROPOUT \
      --use_gpu $USE_GPU \
      --gpu $GPU_ID
done

echo "================================================"
echo "Weather 数据集实验完成！"
echo "================================================"
