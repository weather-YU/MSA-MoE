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
# 2. Load Global.csv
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


def load_global_csv(csv_path):
    """
    适配 Global.csv 数据集：
    1. 自动识别时间列；
    2. 按时间排序；
    3. 自动选择数值列作为特征；
    4. 处理缺失值；
    5. 删除不可用列。
    """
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

    # 如果没找到明确时间列，也尝试第一列是否可解析为时间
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

    # 去掉时间列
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
        raise ValueError("Global.csv 中没有找到可用的数值列，请检查数据格式。")

    # 缺失值处理
    feature_df = feature_df.ffill().bfill()
    feature_df = feature_df.fillna(0)

    print("[INFO] Final feature columns:")
    print(list(feature_df.columns))
    print(f"[INFO] Feature shape: {feature_df.shape}")

    return df, feature_df, time_col


# =========================================================
# 3. Split and standardize
# =========================================================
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
# 4. Build model
# =========================================================
def build_model(cfg, device):
    model = JMambaMoEForecast(cfg).to(device)
    model.eval()
    return model


# =========================================================
# 5. Run one loader and save VPR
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
    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=48,
        enc_in=0,              # 自动根据 Global.csv 数值列数赋值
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

    csv_path = "./Global.csv"
    save_dir = "./vpr_outputs_global"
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

    cfg.enc_in = feature_df.shape[1]

    print(f"[INFO] Time column: {time_col}")
    print(f"[INFO] Raw columns: {list(raw_df.columns)}")
    print(f"[INFO] Feature columns: {list(feature_df.columns)}")
    print(f"[INFO] Feature dimension: {cfg.enc_in}")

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
    # extract
    # -------------------------
    extract_loader_features(model, train_loader, device, save_dir, "train")
    extract_loader_features(model, val_loader, device, save_dir, "val")
    extract_loader_features(model, test_loader, device, save_dir, "test")

    # -------------------------
    # save config and meta
    # -------------------------
    meta = {
        "csv_path": csv_path,
        "time_column": time_col,
        "feature_columns": list(feature_df.columns),
        "raw_columns": list(raw_df.columns),
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "enc_in": cfg.enc_in,
        "device": str(device),
        "trainable_params": total_params,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
    }

    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[OK] All done.")
    print(f"[OK] Results saved to: {save_dir}")


if __name__ == "__main__":
    main()
