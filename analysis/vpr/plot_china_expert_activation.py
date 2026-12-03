import os
import json
import torch
import pandas as pd
import numpy as np
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

from MGTUMamba_JMoE import JMambaMoEForecast

# =========================================================
# 0. environment fix & Matplotlib 中文配置
# =========================================================
os.environ["OMP_NUM_THREADS"] = "1"

# 配置 Matplotlib 正常显示中文标题和负号
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


# =========================================================
# 1. Dataset
# =========================================================
class WindowDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# =========================================================
# 2. Load China CSV
# =========================================================
def read_csv_auto_encoding(csv_path):
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312"]
    last_error = None

    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"[INFO] CSV loaded with encoding: {enc}")
            return df
        except Exception as e:
            last_error = e

    raise RuntimeError(f"无法读取 CSV 文件: {csv_path}, last error: {last_error}")


def load_china_csv(csv_path):
    df = read_csv_auto_encoding(csv_path)

    print("[INFO] Raw columns:")
    print(list(df.columns))

    df.columns = [str(c).strip() for c in df.columns]

    time_col_candidates = [
        "date", "datetime", "time", "timestamp",
        "Date", "Datetime", "Time", "Timestamp",
        "日期", "时间", "年份", "年", "year", "Year"
    ]

    time_col = None
    for c in time_col_candidates:
        if c in df.columns:
            time_col = c
            break

    if time_col is None and df.shape[1] > 0:
        first_col = df.columns[0]
        try:
            parsed_time = pd.to_datetime(df[first_col], errors="coerce")
            valid_ratio = parsed_time.notna().mean()
            if valid_ratio > 0.8:
                time_col = first_col
        except Exception:
            pass

    if time_col is not None:
        print(f"[INFO] Detected time column: {time_col}")
        try:
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            df = df.sort_values(time_col).reset_index(drop=True)
        except Exception as e:
            print(f"[WARN] Time column parse failed: {e}")
    else:
        print("[WARN] No time column detected. Use original row order.")

    if time_col is not None:
        feature_df = df.drop(columns=[time_col], errors="ignore").copy()
    else:
        feature_df = df.copy()

    for col in feature_df.columns:
        if not pd.api.types.is_numeric_dtype(feature_df[col]):
            feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    feature_df = feature_df.select_dtypes(include=[np.number]).copy()
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.shape[1] == 0:
        raise ValueError("China.csv 中没有找到可用的数值列。请检查数据格式。")

    feature_df = feature_df.ffill().bfill()
    feature_df = feature_df.fillna(0)

    print("[INFO] Final feature columns:")
    print(list(feature_df.columns))
    print(f"[INFO] Feature shape: {feature_df.shape}")

    return df, feature_df, time_col


def prepare_data(csv_path, seq_len, pred_len, train_ratio=0.7, val_ratio=0.1):
    raw_df, feature_df, time_col = load_china_csv(csv_path)
    data = feature_df.values

    T = len(data)
    min_required = seq_len + pred_len

    if T < min_required:
        raise ValueError(
            f"数据长度不足。当前 China.csv 有 {T} 行，"
            f"但 seq_len + pred_len = {seq_len} + {pred_len} = {min_required}。"
        )

    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    pad = seq_len + pred_len - 1
    train_data = data[:train_end]
    val_data = data[max(0, train_end - pad):val_end]
    test_data = data[max(0, val_end - pad):]

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    train_ds = WindowDataset(train_scaled, seq_len, pred_len)
    val_ds = WindowDataset(val_scaled, seq_len, pred_len)
    test_ds = WindowDataset(test_scaled, seq_len, pred_len)

    return raw_df, feature_df, time_col, scaler, train_ds, val_ds, test_ds


# =========================================================
# 3. Plot utils
# =========================================================
def plot_heatmap(mat, xlabels, ylabels, title, save_path, cmap="YlOrRd"):
    plt.figure(figsize=(12, 6))
    sns.heatmap(
        mat,
        xticklabels=xlabels,
        yticklabels=ylabels,
        cmap=cmap,
        cbar=True
    )
    plt.title(title, fontsize=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_bar(values, labels, title, save_path):
    plt.figure(figsize=(10, 4))
    x = np.arange(len(values))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.title(title, fontsize=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {save_path}")


# =========================================================
# 4. Hook router outputs
# =========================================================
class RouterCollector:
    def __init__(self):
        self.records = []

    def hook_fn(self, module, inputs, outputs):
        if not isinstance(outputs, (tuple, list)) or len(outputs) < 2:
            return
        topk_w, topk_i = outputs[0], outputs[1]
        if torch.is_tensor(topk_w) and torch.is_tensor(topk_i):
            self.records.append({
                "topk_w": topk_w.detach().cpu(),
                "topk_i": topk_i.detach().cpu(),
            })


def reduce_router_batch(topk_w, topk_i, num_experts):
    usage = torch.zeros(num_experts, dtype=torch.float32)
    flat_w = topk_w.reshape(-1)
    flat_i = topk_i.reshape(-1)
    for w, i in zip(flat_w, flat_i):
        expert_id = int(i)
        if 0 <= expert_id < num_experts:
            usage[expert_id] += float(w)
    return usage.numpy()


# =========================================================
# 5. Main
# =========================================================
def main():
    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=48,
        enc_in=0,
        d_model=64,
        d_state=16,
        d_ff=256,
        e_layers=3,
        num_experts=8,
        top_k=2,
        mamba_scales=(1, 3, 5, 7),
        dropout=0.1,
        use_norm=True,
        aux_loss_weight=1e-2,
    )

    csv_path = "./China.csv"
    save_dir = "./China_expert_activation_hook"
    batch_size = 16

    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    raw_df, feature_df, time_col, scaler, train_ds, val_ds, test_ds = prepare_data(
        csv_path, cfg.seq_len, cfg.pred_len
    )

    cfg.enc_in = feature_df.shape[1]
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = JMambaMoEForecast(cfg).to(device)
    model.eval()

    collector = RouterCollector()
    hook_handles = []
    router_names = []
    for name, module in model.named_modules():
        if "router" in name.lower():
            hook_handles.append(module.register_forward_hook(collector.hook_fn))
            router_names.append(name)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            _ = model(x, return_vpr=True)

    for h in hook_handles:
        h.remove()

    num_layers = len(router_names)
    batch_num = len(collector.records) // num_layers
    
    all_usage = []
    for b in range(batch_num):
        layer_usages = []
        for l in range(num_layers):
            rec = collector.records[b * num_layers + l]
            usage = reduce_router_batch(rec["topk_w"], rec["topk_i"], cfg.num_experts)
            layer_usages.append(usage)
        all_usage.append(np.stack(layer_usages, axis=0))

    all_usage = np.stack(all_usage, axis=0)  # [B, L, E]

    # =====================================================
    # 绘图部分：使用中文标题
    # =====================================================
    
    # 1) 按批次统计 (所有层平均)
    batch_expert = all_usage.mean(axis=1)
    plot_heatmap(
        batch_expert.T,
        [f"批次{i}" for i in range(batch_expert.shape[0])],
        [f"专家{i}" for i in range(batch_expert.shape[1])],
        "专家激活热力图 - 批次维度 (各层平均)",
        os.path.join(save_dir, "China_expert_heatmap_batch_avg_layers.png"),
        cmap="YlOrRd"
    )

    # 2) 按层统计 (所有批次平均)
    layer_expert = all_usage.mean(axis=0)
    plot_heatmap(
        layer_expert.T,
        [f"第{i}层" for i in range(layer_expert.shape[0])],
        [f"专家{i}" for i in range(layer_expert.shape[1])],
        "专家激活热力图 - 层维度 (各批次平均)",
        os.path.join(save_dir, "China_expert_heatmap_layer_avg_batches.png"),
        cmap="viridis"
    )

    # 3) 专家平均激活度
    avg_expert = all_usage.mean(axis=(0, 1))
    plot_bar(
        avg_expert,
        [f"专家{i}" for i in range(cfg.num_experts)],
        "中国数据集 - 专家平均激活度分布",
        os.path.join(save_dir, "China_avg_expert_activation.png")
    )

    # 保存数据和元数据逻辑保持不变...
    np.save(os.path.join(save_dir, "China_all_usage.npy"), all_usage)
    with open(os.path.join(save_dir, "China_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"info": "success"}, f, indent=2, ensure_ascii=False)

    print("[OK] Done.")
    print(f"[OK] Results saved to: {save_dir}")


if __name__ == "__main__":
    main()
