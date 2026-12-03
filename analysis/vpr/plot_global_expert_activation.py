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
# 0. environment fix
# =========================================================
os.environ["OMP_NUM_THREADS"] = "1"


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
# 2. Load Global CSV
# =========================================================
def read_csv_auto_encoding(csv_path):
    """
    自动尝试常见编码，适配 Global.csv 可能存在的不同编码。
    """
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


def load_global_csv(csv_path):
    """
    适配 Global.csv 数据集。

    功能：
    1. 自动识别时间列；
    2. 按时间排序；
    3. 自动选择数值列作为模型输入；
    4. 处理缺失值；
    5. 删除全为空或无法使用的列。
    """
    df = read_csv_auto_encoding(csv_path)

    print("[INFO] Raw columns:")
    print(list(df.columns))

    # 去除列名前后空格
    df.columns = [str(c).strip() for c in df.columns]

    # 常见时间列候选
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

    # 如果没找到明确时间列，也尝试第一列是否可以解析为时间
    if time_col is None and df.shape[1] > 0:
        first_col = df.columns[0]
        try:
            parsed_time = pd.to_datetime(df[first_col], errors="coerce")
            valid_ratio = parsed_time.notna().mean()
            if valid_ratio > 0.8:
                time_col = first_col
        except Exception:
            pass

    # 时间列处理
    if time_col is not None:
        print(f"[INFO] Detected time column: {time_col}")
        try:
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            df = df.sort_values(time_col).reset_index(drop=True)
        except Exception as e:
            print(f"[WARN] Time column parse failed: {e}")
    else:
        print("[WARN] No time column detected. Use original row order.")

    # 去掉时间列，保留候选特征
    if time_col is not None:
        feature_df = df.drop(columns=[time_col], errors="ignore").copy()
    else:
        feature_df = df.copy()

    # 尝试将非数值列转换成数值
    for col in feature_df.columns:
        if not pd.api.types.is_numeric_dtype(feature_df[col]):
            feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    # 只保留数值列
    feature_df = feature_df.select_dtypes(include=[np.number]).copy()

    # 删除全 NaN 列
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.shape[1] == 0:
        raise ValueError("Global.csv 中没有找到可用的数值列。请检查数据格式。")

    # 处理缺失值
    feature_df = feature_df.ffill().bfill()

    # 如果仍有 NaN，用 0 填充
    feature_df = feature_df.fillna(0)

    print("[INFO] Final feature columns:")
    print(list(feature_df.columns))
    print(f"[INFO] Feature shape: {feature_df.shape}")

    return df, feature_df, time_col


def prepare_data(csv_path, seq_len, pred_len, train_ratio=0.7, val_ratio=0.1):
    raw_df, feature_df, time_col = load_global_csv(csv_path)
    data = feature_df.values

    T = len(data)
    min_required = seq_len + pred_len

    if T < min_required:
        raise ValueError(
            f"数据长度不足。当前 Global.csv 有 {T} 行，"
            f"但 seq_len + pred_len = {seq_len} + {pred_len} = {min_required}。"
            f"请减小 seq_len 或 pred_len。"
        )

    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    pad = seq_len + pred_len - 1

    train_data = data[:train_end]
    val_data = data[max(0, train_end - pad):val_end]
    test_data = data[max(0, val_end - pad):]

    if len(train_data) < min_required:
        raise ValueError(
            f"训练集长度不足。train_data 长度为 {len(train_data)}，"
            f"需要至少 {min_required}。请调大 train_ratio 或减小 seq_len/pred_len。"
        )

    if len(val_data) < min_required:
        print(
            f"[WARN] 验证集长度可能不足。val_data 长度为 {len(val_data)}，"
            f"需要至少 {min_required}。"
        )

    if len(test_data) < min_required:
        print(
            f"[WARN] 测试集长度可能不足。test_data 长度为 {len(test_data)}，"
            f"需要至少 {min_required}。"
        )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    train_ds = WindowDataset(train_scaled, seq_len, pred_len)
    val_ds = WindowDataset(val_scaled, seq_len, pred_len)
    test_ds = WindowDataset(test_scaled, seq_len, pred_len)

    print(f"[INFO] Dataset sizes:")
    print(f"       train windows: {len(train_ds)}")
    print(f"       val windows:   {len(val_ds)}")
    print(f"       test windows:  {len(test_ds)}")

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
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_bar(values, labels, title, save_path):
    plt.figure(figsize=(10, 4))
    x = np.arange(len(values))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.title(title)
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
        """
        outputs from TopKRouter:
            topk_w, topk_i, lb_loss
        """
        if not isinstance(outputs, (tuple, list)) or len(outputs) < 2:
            return

        topk_w, topk_i = outputs[0], outputs[1]

        if torch.is_tensor(topk_w) and torch.is_tensor(topk_i):
            self.records.append({
                "topk_w": topk_w.detach().cpu(),
                "topk_i": topk_i.detach().cpu(),
            })


def reduce_router_batch(topk_w, topk_i, num_experts):
    """
    topk_w: [B, L, K]
    topk_i: [B, L, K]

    return:
        expert_usage: [E]
    """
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

    # =====================================================
    # Global 数据集路径
    # =====================================================
    csv_path = "./Global.csv"
    save_dir = "./Global_expert_activation_hook"
    batch_size = 16

    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    raw_df, feature_df, time_col, scaler, train_ds, val_ds, test_ds = prepare_data(
        csv_path,
        cfg.seq_len,
        cfg.pred_len,
        train_ratio=0.7,
        val_ratio=0.1
    )

    cfg.enc_in = feature_df.shape[1]

    print(f"[INFO] Time column: {time_col}")
    print(f"[INFO] Feature columns: {list(feature_df.columns)}")
    print(f"[INFO] Feature dimension: {cfg.enc_in}")

    if len(test_ds) <= 0:
        raise ValueError(
            "测试集窗口数量为 0。请减小 seq_len/pred_len，或调整 train_ratio/val_ratio。"
        )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    model = JMambaMoEForecast(cfg).to(device)
    model.eval()

    # =====================================================
    # register hooks
    # =====================================================
    collector = RouterCollector()
    hook_handles = []
    router_names = []

    for name, module in model.named_modules():
        if "router" in name.lower():
            hook_handles.append(module.register_forward_hook(collector.hook_fn))
            router_names.append(name)

    print(f"[INFO] Hooked routers: {router_names}")

    if len(router_names) == 0:
        print("[ERROR] 没有在模型中找到名字包含 router 的模块。")
        return

    # =====================================================
    # infer once on test set
    # =====================================================
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            _ = model(x, return_vpr=True)

    # remove hooks
    for h in hook_handles:
        h.remove()

    if len(collector.records) == 0:
        print("[ERROR] 没有从 router 中捕获到输出。")
        return

    # =====================================================
    # collect by batch
    # =====================================================
    num_layers = len(router_names)
    batch_num = len(collector.records) // num_layers

    print(
        f"[INFO] Captured records: {len(collector.records)}, "
        f"num_layers={num_layers}, batch_num={batch_num}"
    )

    if batch_num == 0:
        print("[ERROR] 捕获到的 router record 数量不足。")
        return

    all_usage = []

    for b in range(batch_num):
        layer_usages = []

        for l in range(num_layers):
            rec_idx = b * num_layers + l
            rec = collector.records[rec_idx]

            usage = reduce_router_batch(
                rec["topk_w"],
                rec["topk_i"],
                cfg.num_experts
            )

            layer_usages.append(usage)

        all_usage.append(np.stack(layer_usages, axis=0))

    all_usage = np.stack(all_usage, axis=0)  # [B, L, E]

    print(f"[INFO] all_usage shape = {all_usage.shape}")

    # =====================================================
    # 1) average over layers -> [B, E]
    # =====================================================
    batch_expert = all_usage.mean(axis=1)

    plot_heatmap(
        batch_expert.T,
        [f"B{i}" for i in range(batch_expert.shape[0])],
        [f"E{i}" for i in range(batch_expert.shape[1])],
        "Global Expert Activation Heatmap - Batch Avg Over Layers",
        os.path.join(save_dir, "Global_expert_heatmap_batch_avg_layers.png"),
        cmap="YlOrRd"
    )

    # =====================================================
    # 2) average over batches -> [L, E]
    # =====================================================
    layer_expert = all_usage.mean(axis=0)

    plot_heatmap(
        layer_expert.T,
        [f"L{i}" for i in range(layer_expert.shape[0])],
        [f"E{i}" for i in range(layer_expert.shape[1])],
        "Global Expert Activation Heatmap - Layer Avg Over Batches",
        os.path.join(save_dir, "Global_expert_heatmap_layer_avg_batches.png"),
        cmap="viridis"
    )

    # =====================================================
    # 3) average over all -> [E]
    # =====================================================
    avg_expert = all_usage.mean(axis=(0, 1))

    plot_bar(
        avg_expert,
        [f"E{i}" for i in range(cfg.num_experts)],
        "Global Average Expert Activation",
        os.path.join(save_dir, "Global_avg_expert_activation.png")
    )

    # =====================================================
    # save numpy results
    # =====================================================
    np.save(os.path.join(save_dir, "Global_all_usage.npy"), all_usage)
    np.save(os.path.join(save_dir, "Global_batch_expert.npy"), batch_expert)
    np.save(os.path.join(save_dir, "Global_layer_expert.npy"), layer_expert)
    np.save(os.path.join(save_dir, "Global_avg.npy"), avg_expert)

    # =====================================================
    # save metadata
    # =====================================================
    meta = {
        "csv_path": csv_path,
        "time_column": time_col,
        "feature_columns": list(feature_df.columns),
        "raw_shape": list(raw_df.shape),
        "feature_shape": list(feature_df.shape),
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "enc_in": cfg.enc_in,
        "d_model": cfg.d_model,
        "d_state": cfg.d_state,
        "d_ff": cfg.d_ff,
        "e_layers": cfg.e_layers,
        "num_experts": cfg.num_experts,
        "top_k": cfg.top_k,
        "mamba_scales": list(cfg.mamba_scales),
        "dropout": cfg.dropout,
        "use_norm": cfg.use_norm,
        "aux_loss_weight": cfg.aux_loss_weight,
        "batch_size": batch_size,
        "hooked_routers": router_names,
        "all_usage_shape": list(all_usage.shape),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
    }

    with open(os.path.join(save_dir, "Global_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[OK] Done.")
    print(f"[OK] Results saved to: {save_dir}")


if __name__ == "__main__":
    main()
