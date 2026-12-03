# MSA-MoE

**Multi-Scale Adaptive Mixture-of-Experts Model for Forecasting Meteorological Time Series with Coexisting Seasonality and Abrupt Changes**

Official implementation of the MSA-MoE model.

## Abstract

Meteorological time series simultaneously contain long-range seasonal rhythms and short-term abrupt changes induced by strong convection, and the coupled multi-scale dynamics make forecasting difficult for both statistical and deep models. This paper proposes MSA-MoE, a multi-scale adaptive mixture-of-experts model that decouples the two classes of dynamics and reassembles them through situation-aware fusion. The global trend branch stacks parameter-shared MGTU-Mamba blocks, in which a multi-scale gated unit (MGTU) filters non-stationary noise with depthwise-separable convolutions of kernel sizes {3, 5, 7} before a selective-scan state-space backbone models long-range dependencies in O(L) time. The local abrupt-change branch consists of eight structurally heterogeneous experts and a non-stationary-aware (NSA) router, which takes the local volatility of the input window as a prior and selects the Top-K experts most suitable for the current situation. A situation-aware fusion hub finally blends the two branches with an adaptive coefficient, so that the trend branch dominates in stationary periods and the expert branch responds to abrupt events. On two meteorological datasets, MSA-MoE improves the average MSE by 21.5% (China-Daily) and 12.5% (Global-HF) over the best baseline, and it generalizes to five standard benchmarks with an average 7.9% MSE reduction. Under an ultra-long window (L = 5760), MSA-MoE reduces inference time by 11.07x (26.93 ms vs. 298.07 ms) and peak memory by 32.9% relative to Transformer.

## Model Overview

~~~text
                   Meteorological series (L x C)
                             |
             Variable Physical Representation (VPR) layer
                 (variable-wise inverted embedding)
                             |
         +-------------------+-------------------+
         |                                       |
  Global trend branch                 Local abrupt-change branch
  (shared MGTU-Mamba blocks)          (8 sparse experts + NSA router)
  Fscale = sum tanh(DWConv_k(E))      Hpool = GlobalAvgPool(H)
  Gmask  = sigmoid(LN(Linear(F)))     r = LayerNorm[Hpool; Var(X)]
  H = Gmask (x) tanh(Mamba(E))        Wgate = Softmax(TopK(W_r r, K))
  Y_TC = MGTU-Mamba_global(H)         Y_AE = Hpool + sum omega_j E_j(Hpool)
         \                                       /
          +-----------------+-------------------+
                             |
         Situation-Aware Fusion Hub
         alpha = sigma(GlobalAvgPool(Hfuse) W_saf + b_saf)
         Y = alpha Y_TC + (1 - alpha) Y_AE
~~~

- **MGTU (Multi-Scale Gated Unit)**: depthwise-separable convolutions with kernel sizes {3, 5, 7} (padding preserves sequence length) fused into multi-scale features; a learned gate masks non-stationary noise before the Mamba backbone.
- **NSA router**: computes gating weights from pooled hidden features concatenated with the local volatility of the input window - element-wise, O(L), no cross-sample statistics or kernel bandwidth.
- **Situation-aware fusion**: a scalar coefficient alpha in (0, 1) switches smoothly between the two branches as the window slides.
- **Load balancing**: a load-balancing loss regularizes the routing distribution to prevent expert collapse.

## Main Results

| Dataset | Metric | MSA-MoE | Best baseline |
|---|---|---|---|
| China-Daily | MSE / MAE | **0.749 +/- 0.002 / 0.613 +/- 0.002** | 0.957 / 0.785 (iTransformer) |
| Global-HF | MSE / MAE | **0.458 / 0.440** | 0.513 / 0.472 (iTransformer) |
| Five benchmarks (avg) | MSE | **+7.9%** relative improvement | - |

- Ablations: removing the multi-scale gating (-21.5% MSE), the local branch (-12.5%), the volatility routing (-7.9%), and the situation-aware fusion (-17.4%) on China-Daily all degrade performance.
- Efficiency (ultra-long window L = 5760): inference **26.93 ms** (Transformer 298.07 ms, 11.07x) and peak memory **502.8 MB** (Transformer 749.3 MB).

## Directory Structure

~~~text
MSA-MoE/
|-- model/               # MSA-MoE (MGTUMamba_JMoE.py) and baselines
|-- layers/              # Embedding, Mamba encoder, MoE layer, attention modules
|-- utils/               # Masking, metrics, time features, tools
|-- data_provider/       # Data loaders (China-Daily, Global-HF, five benchmarks)
|-- experiments/         # Experiment wrappers (train / validate / test) and data loaders
|-- ablation_study/      # Ablation variants (wo-MGTU, wo-VPR, wo-Dual, wo-Router, wo-Hetero, wo-Fusion, router models)
|-- run.py               # Main training entry (multi-dataset)
|-- run_ablation.py      # Ablation entry
|-- run_router_ablation.py  # Routing-signal comparisons (vol / MMD / hidden)
|-- run_final_probe_matched.py  # Multi-seed evaluation
|-- scripts/             # Bash scripts for every experiment
|-- analysis/
|   |-- efficiency/      # Inference-time / memory benchmark and Fig. 3
|   \-- vpr/             # VPR extraction and expert-activation visualization (Figs. 1, 4-6)
|-- data/                # China-Daily / Global-HF source CSV files
\-- figures/             # Paper figures (Figs. 1, 3-6)
~~~

## Installation

~~~bash
conda create -n mgtu python=3.10 -y
conda activate mgtu
pip install -r requirements.txt
~~~

## Data Preparation

The two meteorological datasets (already in `data/`) are compiled from public sources:

- **China-Daily** (temperature, precipitation, wind speed, sunshine duration): Kaggle *Weather Data (2000-2023)* - https://www.kaggle.com/datasets/shivamshinde1904/weather-data2000-2023
- **Global-HF** (temperature, precipitation, wind speed, humidity, pressure): Kaggle *Global Weather Repository* - https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository

The five general benchmarks (ECL, Exchange, Traffic, Weather, Solar) follow the standard Time-Series-Library splits and should be downloaded from the corresponding public sources and placed under `data/` with the conventional file names.

## Quick Start

~~~bash
# China-Daily, prediction length 24 (main meteorological result)
bash scripts/run_china_test.sh

# Global-HF, prediction length 24
bash scripts/run_global_test.sh

# Ablations
bash scripts/run_all_ablations.sh

# Routing-signal comparison
bash scripts/run_fusion_ablation.sh

# Efficiency test and Fig. 3
cd analysis/efficiency && python efficiency_test.py

# Expert-activation visualization and Figs. 4-6
cd analysis/vpr && python plot_china_expert_activation.py
~~~

## Citation

A bibtex entry will be added here after the paper is accepted.

## License

This project is released for research purposes. The code is based on the Time-Series-Library framework.
