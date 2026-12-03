#!/bin/bash
cd /root/autodl-tmp/MambaClimateNet_MoE
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mgtu

for RT in hidden vol mmd; do
  echo "===== China router=$RT ====="
  python run_router_ablation.py --router_type $RT --data custom --root_path ./dataset/ --data_path China.csv --features M --target OT --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --d_model 256 --d_ff 256 --e_layers 2 --d_state 8 --num_experts 8 --top_k 2 --learning_rate 0.0001 --batch_size 32 --train_epochs 20 --patience 5 --num_workers 4
  echo "===== Global router=$RT ====="
  python run_router_ablation.py --router_type $RT --data custom --root_path ./dataset/ --data_path Global_processed.csv --features M --target uv_index --seq_len 96 --label_len 48 --pred_len 96 --enc_in 8 --dec_in 8 --c_out 8 --d_model 256 --d_ff 256 --e_layers 2 --d_state 8 --num_experts 8 --top_k 2 --learning_rate 0.0001 --batch_size 32 --train_epochs 20 --patience 5 --num_workers 4
done
echo "ROUTER DONE"
