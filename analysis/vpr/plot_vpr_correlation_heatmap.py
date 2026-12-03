import os
import glob
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# 1. Load one .pt file
# =========================================================
def load_vpr_pt(pt_path):
    obj = torch.load(pt_path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(f"File {pt_path} does not contain a dict.")
    if "vpr" not in obj:
        raise ValueError(f"File {pt_path} does not contain key 'vpr'.")
    return obj["vpr"]


# =========================================================
# 2. Flatten tensor to 1D vector
# =========================================================
def flatten_tensor(t):
    if not torch.is_tensor(t):
        raise ValueError("Input is not a tensor.")
    return t.detach().float().reshape(-1).cpu().numpy()


# =========================================================
# 3. Collect features from all batches
# =========================================================
def collect_vpr_features(input_dir):
    pt_files = sorted(glob.glob(os.path.join(input_dir, "*.pt")))
    if len(pt_files) == 0:
        raise FileNotFoundError(f"No .pt files found in {input_dir}")

    # key -> list of flattened arrays
    feature_bank = {}

    for pt_path in pt_files:
        try:
            vpr = load_vpr_pt(pt_path)
        except Exception as e:
            print(f"[WARN] Skip {pt_path}: {e}")
            continue

        for k, v in vpr.items():
            if torch.is_tensor(v):
                vec = flatten_tensor(v)
                if k not in feature_bank:
                    feature_bank[k] = []
                feature_bank[k].append(vec)

    if len(feature_bank) == 0:
        raise ValueError("No valid VPR tensors collected.")

    return feature_bank, pt_files


# =========================================================
# 4. Build one vector per feature key
#    concatenate all batches into one long vector
# =========================================================
def merge_feature_bank(feature_bank):
    merged = {}
    for k, vec_list in feature_bank.items():
        if len(vec_list) == 0:
            continue
        merged[k] = np.concatenate(vec_list, axis=0)
    return merged


# =========================================================
# 5. Compute Pearson correlation matrix
# =========================================================
def compute_corr_matrix(feature_dict):
    keys = list(feature_dict.keys())
    n = len(keys)

    corr = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        xi = feature_dict[keys[i]]
        for j in range(n):
            xj = feature_dict[keys[j]]

            # 对齐长度
            L = min(len(xi), len(xj))
            if L == 0:
                corr[i, j] = np.nan
                continue

            a = xi[:L]
            b = xj[:L]

            if np.std(a) == 0 or np.std(b) == 0:
                corr[i, j] = 0.0
            else:
                corr[i, j] = np.corrcoef(a, b)[0, 1]

    return keys, corr


# =========================================================
# 6. Plot heatmap
# =========================================================
def plot_heatmap(keys, corr, save_path, title="VPR Feature Correlation Heatmap"):
    plt.figure(figsize=(max(10, len(keys) * 0.8), max(8, len(keys) * 0.7)))
    sns.set(style="white")

    ax = sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        xticklabels=keys,
        yticklabels=keys,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )

    plt.title(title, fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved heatmap to: {save_path}")


# =========================================================
# 7. Save correlation matrix as json/csv
# =========================================================
def save_corr_matrix(keys, corr, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # save json
    corr_json = {
        "keys": keys,
        "corr": corr.tolist()
    }
    json_path = os.path.join(save_dir, "vpr_corr_matrix.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(corr_json, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved correlation matrix JSON to: {json_path}")

    # save csv
    csv_path = os.path.join(save_dir, "vpr_corr_matrix.csv")
    import pandas as pd
    df = pd.DataFrame(corr, index=keys, columns=keys)
    df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"[OK] Saved correlation matrix CSV to: {csv_path}")


# =========================================================
# 8. Main
# =========================================================
def main():
    input_dir = "./vpr_outputs_exchange_rate"
    save_dir = "./vpr_heatmap_outputs"

    print(f"[INFO] Reading VPR files from: {input_dir}")

    feature_bank, pt_files = collect_vpr_features(input_dir)
    print(f"[INFO] Found {len(pt_files)} .pt files")
    print(f"[INFO] Collected {len(feature_bank)} VPR keys")

    merged = merge_feature_bank(feature_bank)

    print("[INFO] VPR keys:")
    for k, v in merged.items():
        print(f"  - {k}: {v.shape}")

    keys, corr = compute_corr_matrix(merged)

    # save matrix
    save_corr_matrix(keys, corr, save_dir)

    # plot
    heatmap_path = os.path.join(save_dir, "vpr_correlation_heatmap.png")
    plot_heatmap(keys, corr, heatmap_path)

    print("[OK] All done.")


if __name__ == "__main__":
    main()
