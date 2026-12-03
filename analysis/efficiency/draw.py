import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ===================== 1. 修复中文乱码：多系统兼容字体配置 =====================
# 按优先级匹配系统中存在的中文字体，覆盖Windows/Mac/Linux主流环境
plt.rcParams['font.sans-serif'] = [
    'Microsoft YaHei',  # Win
    'SimHei',           # Win通用
    'PingFang SC',      # Mac
    'WenQuanYi Micro Hei', # Linux
    'Noto Sans CJK SC'  # 通用开源中文字体
]
plt.rcParams['axes.unicode_minus'] = False  # 修复负号显示异常
plt.rcParams['font.family'] = 'sans-serif'

# ===================== 2. 原始实验数据 =====================
seq_lengths = [96, 336, 720, 1440, 2880, 5760]  # 序列长度（实验离散点）

# 推理时间 (ms)
inference_time = {
    "ClimMamba-MoE":      [26.49, 26.41, 26.39, 26.43, 26.47, 26.93],
    "标准 Transformer":   [0.55, 1.98, 6.63, 21.99, 78.40, 298.07],
    "iTransformer":       [0.56, 1.98, 6.65, 22.04, 78.39, 298.09]
}

# 显存占用 (MB)
vram_usage = {
    "ClimMamba-MoE":      [42.1, 46.0, 70.8, 161.0, 271.5, 502.8],
    "标准 Transformer":   [24.9, 72.9, 138.6, 221.4, 393.6, 749.3],
    "iTransformer":       [24.9, 72.9, 138.6, 202.3, 393.6, 749.3]
}

# ===================== 3. 样式配置 =====================
colors = {
    "ClimMamba-MoE":      "#1f77b4",   # 经典蓝
    "标准 Transformer":   "#ff7f0e",   # 橙色
    "iTransformer":       "#8c564b"    # 棕色（左右图统一）
}
markers = {
    "ClimMamba-MoE":      "o",  # 圆形
    "标准 Transformer":   "s",  # 方形
    "iTransformer":       "^"   # 三角形
}
# 数值标注垂直偏移量：错开重叠的Transformer与iTransformer数值
label_offset_time = {
    "ClimMamba-MoE":      3,
    "标准 Transformer":   5,
    "iTransformer":       10   # 额外上移，避免与标准Transformer重叠
}
label_offset_vram = {
    "ClimMamba-MoE":      8,
    "标准 Transformer":   12,
    "iTransformer":       22
}

# ===================== 4. 创建画布与子图 =====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300, facecolor="white")

# -------------------- 左图：推理时间 vs 序列长度 --------------------
for model_name, data in inference_time.items():
    # 绘制折线与数据点
    ax1.plot(
        seq_lengths, data,
        label=model_name,
        color=colors[model_name],
        marker=markers[model_name],
        linewidth=2,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1
    )
    # 添加数值标注（保留2位小数，与原始数据精度一致）
    for x, y in zip(seq_lengths, data):
        offset = label_offset_time[model_name]
        ax1.text(
            x, y + offset, f"{y:.2f}",
            ha="center", va="bottom",
            fontsize=8.5, color="black"
        )

# 坐标轴与样式设置
ax1.set_title("推理时间 vs 序列长度", fontsize=14, pad=12)
ax1.set_xlabel("序列长度", fontsize=12, labelpad=8)
ax1.set_ylabel("推理时间 (ms)", fontsize=12, labelpad=8)
ax1.set_xticks(seq_lengths)  # x轴使用实验指定的离散序列长度，精度更高
ax1.set_ylim(bottom=0, top=320)  # 预留标注空间
ax1.yaxis.set_minor_locator(AutoMinorLocator(5))  # 添加y轴次刻度，提升精度观感
ax1.tick_params(axis="both", labelsize=11)
ax1.tick_params(which="minor", axis="y", length=3)
ax1.legend(fontsize=11, framealpha=0.95, loc="upper left")
ax1.grid(alpha=0.3, linestyle="--", linewidth=0.8)
ax1.set_facecolor("white")

# -------------------- 右图：显存占用 vs 序列长度 --------------------
for model_name, data in vram_usage.items():
    ax2.plot(
        seq_lengths, data,
        label=model_name,
        color=colors[model_name],
        marker=markers[model_name],
        linewidth=2,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1
    )
    # 添加数值标注（保留1位小数，与原始数据精度一致）
    for x, y in zip(seq_lengths, data):
        offset = label_offset_vram[model_name]
        ax2.text(
            x, y + offset, f"{y:.1f}",
            ha="center", va="bottom",
            fontsize=8.5, color="black"
        )

# 坐标轴与样式设置
ax2.set_title("显存占用 vs 序列长度", fontsize=14, pad=12)
ax2.set_xlabel("序列长度", fontsize=12, labelpad=8)
ax2.set_ylabel("显存占用 (MB)", fontsize=12, labelpad=8)
ax2.set_xticks(seq_lengths)
ax2.set_ylim(bottom=0, top=800)
ax2.yaxis.set_minor_locator(AutoMinorLocator(5))
ax2.tick_params(axis="both", labelsize=11)
ax2.tick_params(which="minor", axis="y", length=3)
ax2.legend(fontsize=11, framealpha=0.95, loc="upper left")
ax2.grid(alpha=0.3, linestyle="--", linewidth=0.8)
ax2.set_facecolor("white")

# ===================== 5. 全局标题与子图编号 =====================
fig.suptitle("长序列效率对比", fontsize=18, y=0.98)
ax1.text(0.02, -0.15, "(a)", transform=ax1.transAxes, fontsize=12, ha="center")
ax2.text(0.02, -0.15, "(b)", transform=ax2.transAxes, fontsize=12, ha="center")

# 自动调整布局，避免标签重叠
plt.tight_layout(rect=[0, 0, 1, 0.95])

# 导出高清无白边图片（可直接插入论文）
plt.savefig("long_sequence_efficiency_cn.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()