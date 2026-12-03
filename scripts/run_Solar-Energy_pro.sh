#!/bin/bash

# ==============================================================================
# 论文级别公平对比脚本 - Solar-Energy 数据集
# 遵循时序预测论文的标准实验设置
# ==============================================================================

# 数据集特定参数
DATA_PATH="solar_AL.txt"
TARGET="OT"          # 目标变量
FREQ="t"             # Solar-Energy 数据集是 10 分钟频率（minutely）
ENC_IN=137           # Solar-Energy 数据集特征数（137 个光伏发电站）
DEC_IN=137
C_OUT=137            # 通常采用多对多预测，c_out 与 enc_in 保持一致

# 通用模型参数（所有数据集保持一致）
MODEL_NAME="MGTUMamba_JMoE"
SEQ_LEN=96           # 统一输入序列长度
LABEL_LEN=48         # 统一标签长度
D_MODEL=256          # 隐藏维度（中大规模数据集使用 256）
D_FF=512             # 前馈层维度（相应增加以适应较多特征）
E_LAYERS=3           # Encoder 层数（增加到 3 层以捕捉复杂时序依赖）
D_STATE=16           # Mamba 状态维度（保持一致）
NUM_EXPERTS=8        # MoE 专家数量
TOP_K=2              # MoE 激活专家数量
DROPOUT=0.2          # Dropout 比率（增加以防止过拟合）

# 通用训练参数（所有数据集保持一致）
LEARNING_RATE=0.001  # 初始学习率，配合余弦退火
BATCH_SIZE=32        # 批次大小（保持一致）
TRAIN_EPOCHS=20      # 训练轮数（增加以充分利用数据）
PATIENCE=5           # 早停耐心值（增加以避免过早停止）
NUM_WORKERS=8        # 数据加载进程数（增加以提高数据加载效率）
USE_GPU=True
GPU_ID=0

# 预测步长列表
PRED_LENS=(96 192 336 720)

echo "================================================"
echo "Solar-Energy 数据集 - 论文级别公平对比实验"
echo "中大规模数据集优化版"
echo "模型: ${MODEL_NAME}"
echo "SEQ_LEN: ${SEQ_LEN}, LABEL_LEN: ${LABEL_LEN}"
echo "D_MODEL: ${D_MODEL}, E_LAYERS: ${E_LAYERS}"
echo "Pred_Lens: ${PRED_LENS[@]}"
echo "================================================"

for PRED in "${PRED_LENS[@]}"
do
    echo "------------------------------------------------"
    echo "测试: Pred_Len = $PRED"
    echo "------------------------------------------------"
    
    python -u run.py \
      --is_training 1 \
      --model_id "solar_${SEQ_LEN}_${PRED}" \
      --model $MODEL_NAME \
      --data Solar \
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
echo "Solar-Energy 数据集实验完成！"
echo "================================================"
