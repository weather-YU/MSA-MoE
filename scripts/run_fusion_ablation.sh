#!/bin/bash
cd /root/autodl-tmp/MambaClimateNet_MoE
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mgtu

run_ab() {
  echo "======== $1  $2 ========"
  python run_ablation.py --model $1 --data custom --root_path ./dataset/ --data_path $2 --features M --target $3 --seq_len 96 --label_len 48 --pred_len 96 --enc_in $4 --dec_in $4 --c_out $4 --d_model 256 --d_ff 256 --e_layers 2 --d_state 8 --num_experts 8 --top_k 2 --learning_rate 0.0001 --batch_size 32 --train_epochs 20 --patience 5 --num_workers 4
}

# China (7 vars, target OT)
run_ab JMambaMoE China.csv OT 7
run_ab wo_Fusion China.csv OT 7
# Global (8 vars, target uv_index)
run_ab JMambaMoE Global_processed.csv uv_index 8
run_ab wo_Fusion Global_processed.csv uv_index 8

echo "===== ALL DONE ====="
