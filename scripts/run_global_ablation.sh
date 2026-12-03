#!/bin/bash

# ================================================================
# Global_processed 数据集消融实验脚本
# ================================================================

COMMON_ARGS="--data custom \
--root_path ./dataset/ \
--data_path Global_processed.csv \
--features M \
--target uv_index \
--seq_len 96 \
--label_len 48 \
--pred_len 96"

MODEL_ARGS="--d_model 256 \
--d_ff 256 \
--e_layers 2 \
--d_state 8 \
--num_experts 8 \
--top_k 2"

TRAIN_ARGS="--learning_rate 0.0001 \
--batch_size 32 \
--train_epochs 20 \
--patience 5 \
--num_workers 4"

MODELS=("JMambaMoE" "wo_VPR" "wo_MGTU" "wo_Dual" "wo_Router")

for MODEL_NAME in "${MODELS[@]}"
do
    if [ "$MODEL_NAME" = "wo_VPR" ]; then
        ENC_IN=7
        DEC_IN=7
        C_OUT=7
    elif [ "$MODEL_NAME" = "wo_MGTU" ]; then
        ENC_IN=7
        DEC_IN=7
        C_OUT=7
    else
        ENC_IN=8
        DEC_IN=8
        C_OUT=8
    fi

    echo "================================================================"
    echo "正在启动 Global_processed 数据集消融实验: $MODEL_NAME"
    echo "数据集: ./dataset/Global_processed.csv"
    echo "输入维度: $ENC_IN | 输出维度: $C_OUT"
    echo "Target: uv_index"
    echo "Batch Size: 32 | Learning Rate: 0.0001"
    echo "================================================================"

    python run_ablation.py \
        --model $MODEL_NAME \
        $COMMON_ARGS \
        --enc_in $ENC_IN \
        --dec_in $DEC_IN \
        --c_out $C_OUT \
        $MODEL_ARGS \
        $TRAIN_ARGS

    echo "实验 $MODEL_NAME 完成！"
    sleep 5
done

echo "================================================================"
echo "所有 Global_processed 数据集消融实验已完成！"
echo "================================================================"
