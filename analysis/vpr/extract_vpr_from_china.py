import os
import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  # 新增：用于绘图
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from MGTUMamba_JMoE import JMambaMoEForecast

# =========================================================
# 设置Matplotlib中文显示
# =========================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] # 尝试多种中文字体
plt.rcParams['axes.unicode_minus'] = False # 正常显示负号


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
# 2. Load China.csv
# =========================================================
def load_china_csv(csv_path):
    df = pd.read_csv(csv_path)

    # 确保 date 排序
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    # 去掉 date，只保留数值列
    feature_df = df.drop(columns=["date"], errors="ignore")
    feature_df = feature_df.select_dtypes(include=[np.number]).copy()

    if feature_df.shape[1] == 0:
        raise ValueError("CSV 中没有找到数值列，请检查 China.csv。")

    return df, feature_df


# =========================================================
# 3. Split and standardize
# =========================================================
def prepare_data(csv_path, seq_len, pred_len, train_ratio=0.7, val_ratio=0.1):
    raw_df, feature_df = load_china_csv(csv_path)
    data = feature_df.values  # [T, C]

    T = len(data)
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    # 为了滑窗连续，验证/测试集前面要回退 seq_len + pred_len - 1
    train_data = data[:train_end]
    val_data = data[max(0, train_end - seq_len - pred_len + 1):val_end]
    test_data = data[max(0, val_end - seq_len - pred_len + 1):]

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    train_ds = WindowDataset(train_scaled, seq_len, pred_len)
    val_ds = WindowDataset(val_scaled, seq_len, pred_len)
    test_ds = WindowDataset(test_scaled, seq_len, pred_len)

    return raw_df, feature_df, scaler, train_ds, val_ds, test_ds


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
    # -------------------------
    # config
    # -------------------------
    cfg = SimpleNamespace(
        seq_len=96,
        pred_len=48,
        enc_in=8,              # 8个数值特征：temp_max ... OT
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
    save_dir = "./vpr_outputs_china"
    batch_size = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # -------------------------
    # data
    # -------------------------
    raw_df, feature_df, scaler, train_ds, val_ds, test_ds = prepare_data(
        csv_path=csv_path,
        seq_len=cfg.seq_len,
        pred_len=cfg.pred_len,
        train_ratio=0.7,
        val_ratio=0.1
    )

    print(f"[INFO] Raw columns: {list(raw_df.columns)}")
    print(f"[INFO] Feature columns: {list(feature_df.columns)}")
    print(f"[INFO] Feature dimension: {feature_df.shape[1]}")

    if feature_df.shape[1] != cfg.enc_in:
        raise ValueError(
            f"enc_in 不匹配：cfg.enc_in={cfg.enc_in}, 但 CSV 数值列数={feature_df.shape[1]}。"
        )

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
        "feature_columns": list(feature_df.columns),
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "enc_in": cfg.enc_in,
        "device": str(device),
        "trainable_params": total_params
    }

    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # -------------------------
    # 可视化预测结果并使用中文标题
    # -------------------------
    test_batch_path = os.path.join(save_dir, "test_batch_0000.pt")
    if os.path.exists(test_batch_path):
        data_pt = torch.load(test_batch_path)
        # 获取第一个样本的最后一个特征（例如 OT）的真实值和预测值
        target_seq = data_pt["target"][0, :, -1].numpy()
        output_seq = data_pt["output"][0, :, -1].numpy()

        plt.figure(figsize=(10, 5))
        plt.plot(target_seq, label="真实值 (Ground Truth)", color="blue")
        plt.plot(output_seq, label="预测值 (Prediction)", color="red", linestyle="--")
        
        # 确保使用中文标题
        plt.title("模型测试集预测结果对比图", fontsize=16)
        plt.xlabel("预测步数 (Prediction Steps)", fontsize=12)
        plt.ylabel("预测数值 (Values)", fontsize=12)
        plt.legend()
        
        plot_path = os.path.join(save_dir, "test_prediction_plot.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[OK] 预测对比图已保存至: {plot_path}")

    print("[OK] All done.")


if __name__ == "__main__":
    main()
