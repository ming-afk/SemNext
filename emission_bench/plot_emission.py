"""Plot the per-k table written by emission_bench (C++). Plotting only; all measurements come from C++."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

table_path = sys.argv[1] if len(sys.argv) > 1 else \
    "/Users/minghaoli/work/SemNext/figures/cpp_pca64_certificate_vs_hnsw_emission.tsv"
query_count = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
table = np.genfromtxt(table_path, delimiter="\t", names=True)
ranks = table["k"].astype(int)
depth = ranks[-1]
methods = [
    ("hnsw_incremental", "#257de0", "-", "o"),
    ("pca64_certificate_m0", "#f47230", "-", "s"),
    ("pca64_certificate_m20", "#00b894", "--", "^"),
]
ink, muted, grid = "#1b2733", "#4d5b68", "#dde2e7"

figure, axes = plt.subplots(1, 3, figsize=(17, 6))
figure.subplots_adjust(left=0.05, right=0.98, top=0.75, bottom=0.13, wspace=0.22)
figure.text(0.05, 0.94, "Incremental next() in C++: vanilla HNSW vs PCA64 rank certificate",
            fontsize=19, weight="bold", color=ink)
figure.text(0.05, 0.885,
            f"MNIST (60,000 base, 784-d)  ·  {query_count:,} test queries  ·  one result per request, k = 1…{depth}  ·  "
            "hnsw_incremental: hnswlib M=16, result heap k, candidate cap 101 − k  ·  single thread, Apple M2",
            fontsize=11.5, color=muted)

panels = [
    ("Median latency to emit the k-th result", "Cumulative latency (ms)", None),
    ("Exact-rank recall (k-th output = k-th ground truth)", "Share of queries", "{}_exact_rank_recall"),
    ("m = 20 rank contract holds for prefix 1…k", "Share of queries", "{}_contract_m20"),
]
for axis, (title, ylabel, key) in zip(axes, panels):
    for name, color, style, marker in methods:
        if key is None:
            values = table[f"{name}_median_ms"]
            axis.fill_between(ranks, table[f"{name}_p10_ms"], table[f"{name}_p90_ms"], color=color, alpha=0.12,
                              linewidth=0)
        else:
            values = table[key.format(name)]
        axis.plot(ranks, values, color=color, linestyle=style, linewidth=2, label=name,
                  marker=marker, markersize=5, markevery=(0, 11), markeredgecolor="white", markeredgewidth=1)
    axis.set_title(title, loc="left", fontsize=13, weight="bold", color=ink, pad=10)
    axis.set_xlabel("Requested rank k", fontsize=11)
    axis.set_ylabel(ylabel, fontsize=11)
    axis.set_xlim(0, depth + 1)
    axis.set_xticks([1, 20, 40, 60, 80, 100])
    axis.grid(axis="y", color=grid, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#a9b3bc")
    axis.tick_params(colors=muted, labelsize=10)
    if key is not None:
        axis.set_ylim(-0.02, 1.04)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

latency_axis, recall_axis, contract_axis = axes
flat_scan = table["flat_scan_median_ms"][0]
latency_axis.axhline(flat_scan, color=muted, linestyle=":", linewidth=1.5)
latency_axis.text(2, flat_scan - 0.08, f"flat_scan (exact top-100, all at once): {flat_scan:.2f} ms",
                  va="top", fontsize=9.5, color=muted)
latency_axis.set_ylim(0, None)
latency_axis.text(0.98, 0.03, "band: p10–p90", transform=latency_axis.transAxes, ha="right", fontsize=9.5, color=muted)
for name, _, _, _ in methods:
    end = table[f"{name}_median_ms"][-1]
    vertical = -16 if name == "pca64_certificate_m20" else 8
    latency_axis.annotate(f"{end:.2f} ms", (depth, end), xytext=(-4, vertical), textcoords="offset points",
                          ha="right", fontsize=10, color=ink)
hnsw_recall = table["hnsw_incremental_exact_rank_recall"]
recall_axis.annotate(f"mean {hnsw_recall.mean():.1%}", (depth, hnsw_recall[-1]), xytext=(-4, -16),
                     textcoords="offset points", ha="right", fontsize=10, color=ink)
hnsw_contract = table["hnsw_incremental_contract_m20"]
contract_axis.annotate(f"{hnsw_contract[-1]:.1%}", (depth, hnsw_contract[-1]), xytext=(-4, -16),
                       textcoords="offset points", ha="right", fontsize=10, color=ink)
contract_axis.annotate("both pca64_certificate runs: 100%", (depth, 1.0), xytext=(-4, -16),
                       textcoords="offset points", ha="right", fontsize=10, color=ink)
handles, labels = latency_axis.get_legend_handles_labels()
figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.875), ncol=3, frameon=False, fontsize=11)

output = table_path.rsplit(".", 1)[0] + ".png"
figure.savefig(output, dpi=150)
print(output)
