import os
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

from model.MGTUMamba_JMoE import JMambaMoEForecast


# =========================================================
# 配置
# =========================================================
# 1. 修改为China数据集路径和对应的模型权重
CSV_PATH = "./dataset/China.csv" 
CHECKPOINT_PATH = "./checkpoints/china_model_checkpoint.pth" # 请替换为实际的权重路径
OUTPUT_DIR = "./probe_outputs_wind_temp"

TIME_COL = "date"
WIND_COL = "windspeed_max"  # 探究的起因：风速
TEMP_COL = "temp_mean"      # 探究的结果：温度

SEQ_LEN = 96
PRED_LEN = 192
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
BATCH_SIZE = 16

# 2. 修改扰动值（风速的扰动幅度，假设单位为 m/s 或相应风速单位）
DELTA_WIND_LIST = [1.0, 2.0, 5.0, 10.0]
MAX_GRAD_BATCHES = 20

CFG = SimpleNamespace(
    seq_len=SEQ_LEN,
    pred_len=PRED_LEN,
    enc_in=None,              # 稍后根据数据自动设置
    d_model=256,
    d_state=16,
    d_ff=512,
    e_layers=3,
    num_experts=8,
    top_k=2,
    mamba_scales=(1, 3, 5, 7),
    dropout=0.1,
    use_norm=True,
    aux_loss_weight=1e-2,
)


# =========================================================
# 工具函数
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def read_table(data_path):
    ext = os.path.splitext(data_path)[1].lower()
    if ext in [".csv", ".txt"]:
        try:
            df = pd.read_csv(data_path)
            if df.shape[1] == 1:
                df = pd.read_csv(data_path, sep="\t")
            return df
        except Exception:
            return pd.read_csv(data_path, sep="\t")
    elif ext in [".xlsx", ".xls"]:
        return pd.read_excel(data_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def split_train_val_test(df, train_ratio=0.7, val_ratio=0.1):
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train:n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val:].copy()
    return train_df, val_df, test_df

def standardize_fit(train_values):
    mean = np.nanmean(train_values, axis=0)
    std = np.nanstd(train_values, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std

def standardize_transform(values, mean, std):
    return (values - mean) / std

class SlidingWindowDataset(Dataset):
    def __init__(self, values, seq_len, pred_len):
        self.values = values.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.length = len(values) - seq_len - pred_len + 1
        if self.length <= 0:
            raise ValueError("Data length is too short for seq_len + pred_len.")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        x = self.values[idx: idx + self.seq_len]
        y = self.values[idx + self.seq_len: idx + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

def build_model(cfg, device):
    model = JMambaMoEForecast(cfg).to(device)
    return model

def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, nn.Module):
        model = ckpt.to(device)
        model.eval()
        return model

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k[len("module."):]] = v
            else:
                new_state_dict[k] = v

        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        print("Checkpoint loaded.")
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)
        model.eval()
        return model

    raise ValueError(f"Unsupported checkpoint format: {type(ckpt)}")

def plot_hexbin(x, y, xlabel, ylabel, title, save_path):
    plt.figure(figsize=(6, 5))
    plt.hexbin(x, y, gridsize=60, cmap="viridis", mincnt=1)
    plt.colorbar(label="Count")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_perturbation_curve(results, save_path):
    deltas = sorted(results.keys())
    neg_ratios = [results[d]["neg_ratio"] for d in deltas]
    mean_diffs = [results[d]["mean_diff"] for d in deltas]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(deltas, neg_ratios, marker="o", color="tab:blue")
    ax1.set_xlabel("Wind Speed Perturbation (+)")
    ax1.set_ylabel("Negative Temp Response Ratio", color="tab:blue")
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(deltas, mean_diffs, marker="s", color="tab:red")
    ax2.set_ylabel("Mean Predicted Temp Change", color="tab:red")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Wind Speed → Temperature Probe")
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_gradient_hist(grads, save_path):
    plt.figure(figsize=(7, 5))
    plt.hist(grads, bins=120, density=True, alpha=0.8, color="steelblue")
    plt.axvline(0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("d(Temp_pred) / d(Wind_input)")
    plt.ylabel("Density")
    plt.title("Gradient Sensitivity (Wind -> Temp)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

@torch.no_grad()
def perturbation_test(model, dataloader, wind_idx, temp_idx, wind_std, device, deltas):
    model.eval()
    results = {}

    for delta_w in deltas:
        delta_norm = delta_w / wind_std
        all_diffs = []

        for x, _ in dataloader:
            x = x.to(device).float()

            y_base, _ = model(x)

            x_pert = x.clone()
            x_pert[..., wind_idx] += delta_norm

            y_pert, _ = model(x_pert)

            temp_base = y_base[..., temp_idx]
            temp_pert = y_pert[..., temp_idx]
            diff = (temp_pert - temp_base).detach().cpu().numpy().reshape(-1)
            all_diffs.append(diff)

        all_diffs = np.concatenate(all_diffs, axis=0)

        results[delta_w] = {
            "delta_w": float(delta_w),
            "neg_ratio": float(np.mean(all_diffs < 0)),
            "mean_diff": float(np.mean(all_diffs)),
            "median_diff": float(np.median(all_diffs)),
            # 物理上，风速增大往往会加速散热或带来冷平流，导致温度下降。可以视情况调整违背物理常识的判断标准。
            "physical_violation_score": float(np.mean(np.maximum(0, all_diffs))), 
            "num_points": int(len(all_diffs)),
        }

        print(f"ΔWind = {delta_w:+.2f}")
        print(f"  negative response ratio  = {results[delta_w]['neg_ratio']:.4f}")
        print(f"  mean Temp change         = {results[delta_w]['mean_diff']:.6f}")
        print(f"  physical violation score = {results[delta_w]['physical_violation_score']:.6f}")

    return results

def gradient_test(model, dataloader, wind_idx, temp_idx, device, max_batches=20):
    model.eval()
    all_grads = []

    for i, (x, _) in enumerate(dataloader):
        if i >= max_batches:
            break

        x = x.to(device).float()
        x.requires_grad_(True)

        y_hat, _ = model(x)
        # 目标是预测的温度
        target = y_hat[..., temp_idx].mean()

        model.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad.zero_()
        target.backward()

        # 关注温度对风速输入的梯度
        grad_wind = x.grad[..., wind_idx].detach().cpu().numpy().reshape(-1)
        all_grads.append(grad_wind)

    all_grads = np.concatenate(all_grads, axis=0)

    result = {
        "neg_ratio": float(np.mean(all_grads < 0)),
        "mean_grad": float(np.mean(all_grads)),
        "median_grad": float(np.median(all_grads)),
        "grads": all_grads,
    }

    print("Gradient test:")
    print(f"  negative gradient ratio = {result['neg_ratio']:.4f}")
    print(f"  mean gradient           = {result['mean_grad']:.8f}")
    print(f"  median gradient         = {result['median_grad']:.8f}")

    return result

def main():
    ensure_dir(OUTPUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 读取数据
    df = read_table(CSV_PATH)
    print("Original columns:")
    print(list(df.columns))

    # 按时间排序
    if TIME_COL in df.columns:
        try:
            df[TIME_COL] = pd.to_datetime(df[TIME_COL])
            df = df.sort_values(TIME_COL).reset_index(drop=True)
        except Exception:
            pass

    # 只保留数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TIME_COL in numeric_cols:
        numeric_cols.remove(TIME_COL)

    feature_cols = numeric_cols
    if WIND_COL not in feature_cols:
        raise ValueError(f"Wind column not found: {WIND_COL}")
    if TEMP_COL not in feature_cols:
        raise ValueError(f"Temperature column not found: {TEMP_COL}")

    # 去除异常值与缺失值
    df_num = df[feature_cols].copy()
    df_num = df_num.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    # 自动设置 enc_in
    CFG.enc_in = len(feature_cols)

    print("\nUsing feature columns:")
    print(feature_cols)
    print(f"Number of features: {len(feature_cols)}")
    print(f"CFG.enc_in        : {CFG.enc_in}")

    wind_idx = feature_cols.index(WIND_COL)
    temp_idx = feature_cols.index(TEMP_COL)

    # 数据划分
    train_df, val_df, test_df = split_train_val_test(df_num, TRAIN_RATIO, VAL_RATIO)
    train_values = train_df.values.astype(np.float32)
    test_values = test_df.values.astype(np.float32)

    # 标准化
    mean, std = standardize_fit(train_values)
    train_norm = standardize_transform(train_values, mean, std)
    test_norm = standardize_transform(test_values, mean, std)

    wind_std = float(std[wind_idx])

    print(f"Wind index: {wind_idx}")
    print(f"Temp index: {temp_idx}")
    print(f"Wind std  : {wind_std:.6f}")

    # 保存特征信息
    save_json(
        {
            "feature_cols": feature_cols,
            "wind_idx": wind_idx,
            "temp_idx": temp_idx,
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        os.path.join(OUTPUT_DIR, "feature_info.json"),
    )

    # 构建测试集
    test_dataset = SlidingWindowDataset(test_norm, SEQ_LEN, PRED_LEN)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 构建模型
    model = build_model(CFG, device)
    model = load_checkpoint(model, CHECKPOINT_PATH, device)

    # =====================================================
    # 数据层面分析
    # =====================================================
    print("\n=== Data-level analysis ===")
    raw_W = df_num[WIND_COL].values
    raw_T = df_num[TEMP_COL].values
    corr_wt = float(np.corrcoef(raw_W, raw_T)[0, 1])

    raw_dW = np.diff(raw_W)
    raw_dT = np.diff(raw_T)
    corr_dwt = float(np.corrcoef(raw_dW, raw_dT)[0, 1])

    plot_hexbin(
        raw_W, raw_T,
        xlabel=WIND_COL,
        ylabel=TEMP_COL,
        title=f"Data-level Wind-Temp relation, corr={corr_wt:.3f}",
        save_path=os.path.join(OUTPUT_DIR, "data_wind_temp_hexbin.png"),
    )

    plot_hexbin(
        raw_dW, raw_dT,
        xlabel=f"Δ{WIND_COL}",
        ylabel=f"Δ{TEMP_COL}",
        title=f"Data-level ΔWind-ΔTemp relation, corr={corr_dwt:.3f}",
        save_path=os.path.join(OUTPUT_DIR, "data_delta_wind_delta_temp_hexbin.png"),
    )

    # =====================================================
    # 扰动实验 (人为增加风速，观察预测的温度变化)
    # =====================================================
    print("\n=== Perturbation test ===")
    pert_results = perturbation_test(
        model=model,
        dataloader=test_loader,
        wind_idx=wind_idx,
        temp_idx=temp_idx,
        wind_std=wind_std,
        device=device,
        deltas=DELTA_WIND_LIST,
    )

    pd.DataFrame(list(pert_results.values())).to_csv(
        os.path.join(OUTPUT_DIR, "perturbation_results.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plot_perturbation_curve(pert_results, os.path.join(OUTPUT_DIR, "perturbation_curve.png"))

    # =====================================================
    # 梯度实验 (计算温度关于风速的梯度)
    # =====================================================
    print("\n=== Gradient test ===")
    grad_results = gradient_test(
        model=model,
        dataloader=test_loader,
        wind_idx=wind_idx,
        temp_idx=temp_idx,
        device=device,
        max_batches=MAX_GRAD_BATCHES,
    )

    np.save(os.path.join(OUTPUT_DIR, "wind_to_temp_gradients.npy"), grad_results["grads"])
    plot_gradient_hist(grad_results["grads"], os.path.join(OUTPUT_DIR, "gradient_hist.png"))

    # =====================================================
    # 汇总
    # =====================================================
    summary = {
        "data_corr_wind_temp": corr_wt,
        "data_corr_delta_wind_delta_temp": corr_dwt,
        "wind_std": wind_std,
        "gradient_negative_ratio": grad_results["neg_ratio"],
        "gradient_mean": grad_results["mean_grad"],
        "gradient_median": grad_results["median_grad"],
        "perturbation": pert_results,
    }

    save_json(summary, os.path.join(OUTPUT_DIR, "summary.json"))

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
