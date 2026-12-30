"""LoTTE K=10 QPS–recall under three l strategies.

Blue: fixed-L HNSW-TA sweep (same TSVs as plot_qps_recall.py, K=10).
Points: the l-doubling run and the per-query oracle-l run (single isolated
single-thread runs, both at 99.856% recall). They are single operating points,
not curves.
"""
import argparse
import glob
import os

import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))


def default_oracle_dir():
    for candidate in (os.path.join(ROOT, "results", "oracle_overhead"),
                      os.path.join(ROOT, "expected", "oracle_overhead")):
        if os.path.exists(os.path.join(candidate, "k10_doubling.tsv")):
            return candidate
    return os.path.join(ROOT, "results", "oracle_overhead")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results", "lemur_region"),
                        help="directory with k10_L*.tsv files from the fixed-L sweep")
    parser.add_argument("--oracle-dir", default=default_oracle_dir(),
                        help="directory with k10_doubling.tsv and k10_oracle.tsv")
    parser.add_argument("--out-dir", default=ROOT, help="directory for the PNG/PDF figure")
    args = parser.parse_args()

    # fixed-L sweep (K=10)
    pts = []
    for f in sorted(glob.glob(os.path.join(args.results_dir, "k10_L*.tsv")),
                    key=lambda x: int(os.path.basename(x).split("_L")[1].split(".")[0])):
        L = int(os.path.basename(f).split("_L")[1].split(".")[0])
        d = pd.read_csv(f, sep="\t")
        pts.append((L, d.recall_vs_ground_truth.mean(), 1000.0 / d.total_ms.mean()))
    if not pts:
        raise SystemExit(f"no k10_L*.tsv files in {args.results_dir!r}")

    # l-doubling and oracle (same recall, different latency)
    b = pd.read_csv(os.path.join(args.oracle_dir, "k10_doubling.tsv"), sep="\t")
    o = pd.read_csv(os.path.join(args.oracle_dir, "k10_oracle.tsv"), sep="\t")
    doubling = (b.recall_vs_ground_truth.mean(), 1000.0 / b.total_ms.mean())
    oracle = (o.recall_vs_ground_truth.mean(), 1000.0 / o.total_ms.mean())

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-", color="#1f77b4", lw=2,
            ms=6, label="fixed L (initial = max = L)")
    for L, r, q in pts:
        ax.annotate(f"L{L}", (r, q), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.5, color="#1f77b4")
    ax.plot([doubling[0]], [doubling[1]], "v", color="#d95f02", ms=12,
            label=f"l-doubling (original run, {doubling[1]:.1f} QPS)")
    ax.plot([oracle[0]], [oracle[1]], "*", color="#2ca02c", ms=16,
            label=f"oracle l (per query, {oracle[1]:.1f} QPS)")
    ax.set_yscale("log")
    ax.set_xlim(0.58, 1.004)
    ax.set_ylim(10, 700)
    ax.set_xlabel("recall@10")
    ax.set_ylabel("QPS (single thread, 417 queries)")
    ax.set_title("LoTTE K=10: QPS–recall under three l strategies", fontsize=12)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.text(0.5, 0.015,
             "QPS = 1000 / mean total ms (Chamfer). Fixed-L sweep: 5 concurrent single-thread processes "
             "(high-L ~1.3x conservative).\nDoubling/oracle: isolated single-thread runs.",
             ha="center", fontsize=7.2, color="#555555")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "qps_recall_l_strategies.png")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".png", ".pdf"))
    print(out)


if __name__ == "__main__":
    main()
