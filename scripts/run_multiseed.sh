#!/bin/bash
cd /root/autodl-tmp/MambaClimateNet_MoE
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mgtu

for SEED in 2023 2024 2025; do
  export SEED
  echo "############ SEED=$SEED ############"
  for PRED in 12 24 36 48; do
    echo "===== China pred_len=$PRED seed=$SEED ====="
    python -u run.py --is_training 1 --model_id "China_96_${PRED}_seed${SEED}" --model MGTUMamba_JMoE --data custom --root_path ./dataset/ --data_path China.csv --features M --target OT --freq h --seq_len 96 --label_len 96 --pred_len $PRED --enc_in 9 --dec_in 9 --c_out 1 --d_model 256 --d_ff 512 --e_layers 4 --learning_rate 0.0001 --batch_size 48 --train_epochs 40 --patience 5 --num_workers 16 --d_state 32 --num_experts 16 --top_k 2 --use_gpu True --gpu 0 --dropout 0.1
  done
  for PRED in 12 24 36 48; do
    echo "===== Global pred_len=$PRED seed=$SEED ====="
    python -u run.py --is_training 1 --model_id "Global_96_${PRED}_seed${SEED}" --model MGTUMamba_JMoE --data custom --root_path ./dataset/ --data_path Global.csv --features M --target temp_mean --freq h --seq_len 96 --label_len 96 --pred_len $PRED --enc_in 8 --dec_in 8 --c_out 1 --d_model 512 --d_ff 1024 --e_layers 3 --learning_rate 0.00008 --batch_size 32 --train_epochs 60 --patience 10 --num_workers 16 --d_state 64 --num_experts 16 --top_k 4 --use_gpu True --gpu 0 --dropout 0.05
  done
done
echo "ALL MULTISEED DONE"
