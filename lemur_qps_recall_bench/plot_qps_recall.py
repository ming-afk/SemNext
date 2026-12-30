"""LoTTE lifestyle QPS–recall: HNSW-TA fixed-L sweep vs LEMUR-L2.

The blue curve is the HNSW-TA arm run with a *fixed* HNSW list length L
(`--initial-list L --max-list L`): one HNSW search per query-vector per query,
no l-doubling. Each TSV in results/lemur_region/ is one fixed-L operating point.

The orange star is the measured LEMUR-L2 Glass-HNSW pipeline point
(k'=1000, ef=256); the dashed line is the rerank-only upper bound from exact-MIPS
candidates at k'=1000/5,000/50,000. Those four numbers are fixed measured
constants (see expected/lemur_l2_points.json and LEMUR_L2_BENCH.md); only the
blue curve is recomputed from the sweep TSVs.
"""
import argparse
import glob
import os

import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))

# LEMUR-L2: measured Glass HNSW point, plus rerank-only upper bounds at larger k'
# (exact-MIPS candidates; ignores candidate search and feature time).
LEMUR_ACTUAL = {10: (0.8887, 55.0), 100: (0.7839, 55.0)}
LEMUR_UPPER_BOUND = {
    10: [(0.9439, 1000 / 14.8), (0.9823, 1000 / 73.8), (0.99856, 1000 / 739.0)],
    100: [(0.8373, 1000 / 14.8), (0.9392, 1000 / 73.8), (0.99573, 1000 / 739.0)],
}


def hta(results_dir, k):
    pts = []
    for f in sorted(glob.glob(os.path.join(results_dir, f"k{k}_L*.tsv")),
                    key=lambda x: int(os.path.basename(x).split("_L")[1].split(".")[0])):
        L = int(os.path.basename(f).split("_L")[1].split(".")[0])
        d = pd.read_csv(f, sep="\t")
        pts.append((L, d.recall_vs_ground_truth.mean(), 1000.0 / d.total_ms.mean()))
    if not pts:
        raise SystemExit(
            f"no k{k}_L*.tsv files in {results_dir!r}; run run_hnsw_ta_efsweep_fixed.sbatch first "
            f"or pass --results-dir")
    return pts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results", "lemur_region"),
                        help="directory with k{K}_L{L}.tsv files from the fixed-L sweep")
    parser.add_argument("--out-dir", default=ROOT, help="directory for the PNG/PDF figure")
    args = parser.parse_args()

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    for ax, k in zip(axs, [10, 100]):
        pts = hta(args.results_dir, k)
        ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-", color="#1f77b4", lw=2,
                ms=6, label="HNSW-TA (L sweep)")
        for L, r, q in pts:
            ax.annotate(f"L{L}", (r, q), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7.5, color="#1f77b4")
        ub_x = [p[0] for p in LEMUR_UPPER_BOUND[k]]
        ub_y = [p[1] for p in LEMUR_UPPER_BOUND[k]]
        ax.plot(ub_x, ub_y, "s--", color="#d95f02", lw=1.4, ms=6, mfc="white",
                label="LEMUR-L2, rerank-only upper bound")
        ax.plot([LEMUR_ACTUAL[k][0]], [LEMUR_ACTUAL[k][1]], "*", color="#d95f02",
                ms=14, label="LEMUR-L2 Glass HNSW (measured)")
        ax.set_yscale("log")
        ax.set_xlabel(f"recall@{k}")
        ax.set_title(f"K = {k}")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xlim((0.58 if k == 10 else 0.48), 1.005)
        ax.set_ylim(1, 700)
    axs[0].set_ylabel("QPS (single thread, 417 queries)")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("LoTTE lifestyle: QPS–recall, HNSW-TA vs LEMUR-L2", fontsize=12)
    fig.text(0.5, 0.01,
             "HNSW-TA: 5 concurrent single-thread processes; high-L QPS ~1.3x conservative. "
             "LEMUR-L2 upper bound uses exact-MIPS candidates and rerank time only.",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "qps_recall_lemur_vs_hnsw_ta.png")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".png", ".pdf"))
    print(out)


if __name__ == "__main__":
    main()
