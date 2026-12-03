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
# 2. Load CSV
# =========================================================
def load_exchange_rate_csv(csv_path):
    df = pd.read_csv(csv_path)

    time_col_candidates = ["date", "datetime", "time", "timestamp", "Date", "Datetime"]
    time_col = None
    for c in time_col_candidates:
        if c in df.columns:
            time_col = c
            break

    if time_col is not None:
        try:
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.sort_values(time_col).reset_index(drop=True)
        except Exception:
            pass

    if time_col is not None:
        feature_df = df.drop(columns=[time_col], errors="ignore")
    else:
        feature_df = df.copy()

    feature_df = feature_df.select_dtypes(include=[np.number]).copy()
    if feature_df.shape[1] == 0:
        raise ValueError("没有找到数值列。")

    return df, feature_df, time_col


def prepare_data(csv_path, seq_len, pred_len, train_ratio=0.7, val_ratio=0.1):
    raw_df, feature_df, time_col = load_exchange_rate_csv(csv_path)
    data = feature_df.values

    T = len(data)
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
    sns.heatmap(mat, xticklabels=xlabels, yticklabels=ylabels, cmap=cmap, cbar=True)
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

    # 方案1：按 top-k 权重累计
    flat_w = topk_w.reshape(-1)
    flat_i = topk_i.reshape(-1)

    for w, i in zip(flat_w, flat_i):
        usage[int(i)] += float(w)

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

    csv_path = "./exchange_rate.csv"
    save_dir = "./exchange_rate_expert_activation_hook"
    batch_size = 16
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    raw_df, feature_df, time_col, scaler, train_ds, val_ds, test_ds = prepare_data(
        csv_path, cfg.seq_len, cfg.pred_len
    )
    cfg.enc_in = feature_df.shape[1]

    print(f"[INFO] Feature columns: {list(feature_df.columns)}")
    print(f"[INFO] Feature dimension: {cfg.enc_in}")

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = JMambaMoEForecast(cfg).to(device)
    model.eval()

    # register hooks
    collector = RouterCollector()
    hook_handles = []
    router_names = []

    for name, module in model.named_modules():
        if "router" in name.lower():
            hook_handles.append(module.register_forward_hook(collector.hook_fn))
            router_names.append(name)

    print(f"[INFO] Hooked routers: {router_names}")

    # infer once on test set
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

    # collect by batch
    # 这里假设每个 batch 会经过多个 router layer
    # 我们把所有 router 的结果做平均
    num_layers = len(router_names)
    batch_num = len(collector.records) // num_layers

    print(f"[INFO] Captured records: {len(collector.records)}, num_layers={num_layers}, batch_num={batch_num}")

    # reshape: [batch, layer, expert]
    all_usage = []
    for b in range(batch_num):
        layer_usages = []
        for l in range(num_layers):
            rec = collector.records[b * num_layers + l]
            usage = reduce_router_batch(rec["topk_w"], rec["topk_i"], cfg.num_experts)
            layer_usages.append(usage)
        all_usage.append(np.stack(layer_usages, axis=0))

    all_usage = np.stack(all_usage, axis=0)  # [B, L, E]
    print(f"[INFO] all_usage shape = {all_usage.shape}")

    # 1) average over layers -> [B, E]
    batch_expert = all_usage.mean(axis=1)
    plot_heatmap(
        batch_expert.T,
        [f"B{i}" for i in range(batch_expert.shape[0])],
        [f"E{i}" for i in range(batch_expert.shape[1])],
        "Exchange Rate Expert Activation Heatmap (batch avg over layers)",
        os.path.join(save_dir, "expert_heatmap_batch_avg_layers.png"),
        cmap="YlOrRd"
    )

    # 2) average over batches -> [L, E]
    layer_expert = all_usage.mean(axis=0)
    plot_heatmap(
        layer_expert.T,
        [f"L{i}" for i in range(layer_expert.shape[0])],
        [f"E{i}" for i in range(layer_expert.shape[1])],
        "Exchange Rate Expert Activation Heatmap (layer avg over batches)",
        os.path.join(save_dir, "expert_heatmap_layer_avg_batches.png"),
        cmap="viridis"
    )

    # 3) global average -> [E]
    global_avg = all_usage.mean(axis=(0, 1))
    plot_bar(
        global_avg,
        [f"E{i}" for i in range(cfg.num_experts)],
        "Global Average Expert Activation",
        os.path.join(save_dir, "global_avg_expert_activation.png")
    )

    meta = {
        "csv_path": csv_path,
        "time_column": time_col,
        "feature_columns": list(feature_df.columns),
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "enc_in": cfg.enc_in,
        "num_experts": cfg.num_experts,
        "top_k": cfg.top_k,
        "hooked_routers": router_names,
        "all_usage_shape": list(all_usage.shape)
    }
    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[OK] Done.")


if __name__ == "__main__":
    main()
