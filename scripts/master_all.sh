#!/bin/bash
cd /root/autodl-tmp/MambaClimateNet_MoE
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mgtu
echo "=== ROUTER START ==="
bash router_run.sh 2>&1 | tee router_master.log
echo "=== MULTISEED START ==="
bash run_multiseed.sh 2>&1 | tee multiseed_master.log
echo "ALL EXPERIMENTS DONE"
