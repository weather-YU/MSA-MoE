import os
import json
import torch
import pandas as pd
import numpy as np
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from MGTUMamba_JMoE import JMambaMoEForecast


# =========================================================
# 1. Dataset
# =========================================================
class WindowDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        """
        data: numpy array, shape [T, C]
        """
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
# 2. Load exchange_rate.csv
# =========================================================
def load_exchange_rate_csv(csv_path):
    df = pd.read_csv(csv_path)

    # 尝试自动识别时间列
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

    # 去掉时间列，只保留数值列
    if time_col is not None:
        feature_df = df.drop(columns=[time_col], errors="ignore")
    else:
        feature_df = df.copy()

    feature_df = feature_df.select_dtypes(include=[np.number]).copy()

    if feature_df.shape[1] == 0:
        raise ValueError("exchange_rate.csv 中没有找到数值列，请检查数据格式。")

    return df, feature_df, time_col


# =========================================================
# 3. Prepare data
# =========================================================
def prepare_data(csv_path, seq_len, pred_len, train_ratio=0.7, val_ratio=0.1):
    raw_df, feature_df, time_col = load_exchange_rate_csv(csv_path)
    data = feature_df.values  # [T, C]

    T = len(data)
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    # 为了保证滑窗连续，验证/测试集前面回退一段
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
# 4. Build model
# =========================================================
def build_model(cfg, device):
    model = JMambaMoEForecast(cfg).to(device)
    model.eval()
    return model


# =========================================================
# 5. Extract features from one loader
# =========================================================
@torch.no_grad()
def extract_loader_features(model, loader, device, save_dir, split_name):
    os.makedirs(save_dir, exist_ok=True)
    summary = []

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)

        out, lb, vpr = model(x, return_vpr=True)

        result = {
            "batch_idx": batch_idx,
            "input": x.detach().cpu(),
            "target": y.detach().cpu(),
            "output": out.detach().cpu(),
            "lb_loss": lb.detach().cpu(),
            "vpr": {
                k: (v.detach().cpu() if torch.is_tensor(v) else v)
                for k, v in vpr.items()
            }
        }

        batch_path = os.path.join(save_dir, f"{split_name}_batch_{batch_idx:04d}.pt")
        torch.save(result, batch_path)
        print(f"[OK] Saved {batch_path}")

        summary.append({
            "batch_idx": batch_idx,
            "input_shape": list(x.shape),
            "output_shape": list(out.shape),
            "lb_loss": float(lb.item()),
            "vpr_keys": list(vpr.keys())
        })

    summary_path = os.path.join(save_dir, f"{split_name}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved summary to {summary_path}")


# =========================================================
# 6. Main
# =========================================================
def main():
    # -------------------------
    # config
    # -------------------------
    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=48,
        enc_in=0,              # 后面自动根据 exchange_rate.csv 数值列数赋值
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
    save_dir = "./vpr_outputs_exchange_rate"
    batch_size = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # -------------------------
    # data
    # -------------------------
    raw_df, feature_df, time_col, scaler, train_ds, val_ds, test_ds = prepare_data(
        csv_path=csv_path,
        seq_len=cfg.seq_len,
        pred_len=cfg.pred_len,
        train_ratio=0.7,
        val_ratio=0.1
    )

    cfg.enc_in = feature_df.shape[1]   # 自动适配特征维度

    print(f"[INFO] Raw columns: {list(raw_df.columns)}")
    print(f"[INFO] Time column: {time_col}")
    print(f"[INFO] Feature columns: {list(feature_df.columns)}")
    print(f"[INFO] Feature dimension: {feature_df.shape[1]}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # -------------------------
    # model
    # -------------------------
    model = build_model(cfg, device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Trainable parameters: {total_params:,}")

    # -------------------------
    # extract features
    # -------------------------
    extract_loader_features(model, train_loader, device, save_dir, "train")
    extract_loader_features(model, val_loader, device, save_dir, "val")
    extract_loader_features(model, test_loader, device, save_dir, "test")

    # -------------------------
    # save meta
    # -------------------------
    meta = {
        "csv_path": csv_path,
        "time_column": time_col,
        "feature_columns": list(feature_df.columns),
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "enc_in": cfg.enc_in,
        "device": str(device),
        "trainable_params": total_params
    }

    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[OK] All done.")


if __name__ == "__main__":
    main()
