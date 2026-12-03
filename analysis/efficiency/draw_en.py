
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, MultipleLocator

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False

seq_lengths = [96, 336, 720, 1440, 2880, 5760]
inference_time = {
    "MSA-MoE":             [26.49, 26.41, 26.39, 26.43, 26.47, 26.93],
    "Vanilla Transformer": [0.55, 1.98, 6.63, 21.99, 78.40, 298.07],
    "iTransformer":        [0.56, 1.98, 6.65, 22.04, 78.39, 298.09],
}
vram_usage = {
    "MSA-MoE":             [42.1, 46.0, 70.8, 161.0, 271.5, 502.8],
    "Vanilla Transformer": [24.9, 72.9, 138.6, 221.4, 393.6, 749.3],
    "iTransformer":        [24.9, 72.9, 138.6, 202.3, 393.6, 749.3],
}
colors = {"MSA-MoE": "#1f77b4", "Vanilla Transformer": "#ff7f0e", "iTransformer": "#8c564b"}
markers = {"MSA-MoE": "o", "Vanilla Transformer": "s", "iTransformer": "^"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.75), dpi=600, facecolor="white")

for name, data in inference_time.items():
    ax1.plot(seq_lengths, data, label=name, color=colors[name], marker=markers[name],
             linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1,
             zorder=3 if name != "iTransformer" else 4, alpha=1 if name != "iTransformer" else 0.85)
for name, data in vram_usage.items():
    ax2.plot(seq_lengths, data, label=name, color=colors[name], marker=markers[name],
             linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1,
             zorder=3 if name != "iTransformer" else 4, alpha=1 if name != "iTransformer" else 0.85)

panels = [
    (ax1, inference_time, (0, 330), "Inference Time (ms)", "Inference Time vs Sequence Length", "{:.2f}"),
    (ax2, vram_usage, (0, 800), "VRAM Usage (MB)", "VRAM Usage vs Sequence Length", "{:.1f}"),
]
for ax, data, ylim, ylab, title, fmt in panels:
    ax.set_xscale("log")
    ax.set_xticks(seq_lengths)
    ax.set_xticklabels([str(v) for v in seq_lengths])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(72, 8200)
    ax.set_ylim(ylim[0] - 0.12 * ylim[1], ylim[1] * 1.16)
    ax.set_yticks([t for t in range(0, ylim[1] + 1, 50 if ylim[1] <= 350 else 100)])
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.set_xlabel("Sequence Length", fontsize=8.5, labelpad=4)
    ax.set_ylabel(ylab, fontsize=8.5, labelpad=4)
    ax.tick_params(axis="both", labelsize=7.4)
    ax.legend(fontsize=6.9, framealpha=0.95, loc="upper left", handlelength=1.6, borderpad=0.4, labelspacing=0.35)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.8, which="major")
    ax.set_facecolor("white")

LABEL_X = [96, 2880, 5760]

def annotate(ax, data, fmt, ylim_max):
    ylim = ax.get_ylim()
    gap_limit = 0.09 * (ylim[1] - ylim[0])
    for x in LABEL_X:
        i = seq_lengths.index(x)
        pairs = [("MSA-MoE", data["MSA-MoE"][i]), ("Vanilla Transformer", data["Vanilla Transformer"][i])]
        y_hi, y_lo = max(p[1] for p in pairs), min(p[1] for p in pairs)
        gap = y_hi - y_lo
        for name, y in pairs:
            if name == "Vanilla Transformer" and gap < gap_limit:
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, -11),
                            ha="center", va="top", fontsize=7.0, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.85))
            else:
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 8),
                            ha="center", va="bottom", fontsize=7.0, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.85))

annotate(ax1, inference_time, "{:.2f}", 330)
annotate(ax2, vram_usage, "{:.1f}", 800)

ax1.text(0.02, -0.20, "(a)", transform=ax1.transAxes, fontsize=8, ha="center")
ax2.text(0.02, -0.20, "(b)", transform=ax2.transAxes, fontsize=8, ha="center")
plt.tight_layout(rect=[0, 0, 1, 1.0], pad=0.4)
plt.savefig("efficiency_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
print("saved efficiency_comparison.png")
