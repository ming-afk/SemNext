#!/usr/bin/env python3
"""A 5-minute demo: why progressive pruning works on a PQ certificate.

Run:  python3 demo/progressive_prune_demo.py
Writes: demo/progressive_prune_demo.png  (optional, requires matplotlib)

The toy uses 4 one-dimensional subspaces and a stop radius t = 1.0.
The real method uses 32 subspaces of 4 dimensions; the arithmetic is the same.

For a candidate v with PQ reconstruction v_hat:
    error e = ||v - v_hat||
    after reading the first b subspaces:
        lower_bound_b = max(0, sqrt(sum_{s<=b} ||q_s - c_s||^2) - e)
If lower_bound_b >= t, the true distance ||q - v|| is also >= t, so the vector
cannot be in the result and we stop reading its code.
"""
import math
from pathlib import Path

RADIUS = 1.0
SUBSPACES = 4
# (name, distance from query to each codebook centroid ||q_s - c_s||, reconstruction error e)
CANDIDATES = [
    ("A", [1.20, 0.10, 0.10, 0.10], 0.10),   # prune after 1
    ("D", [1.00, 0.90, 0.50, 0.40], 0.20),   # prune after 2
    ("C", [0.30, 0.30, 0.30, 1.20], 0.20),   # prune after 4
    ("B", [0.20, 0.20, 0.20, 0.20], 0.25),   # survives all 4
]

# Measured LoTTE numbers from pq32_optimization_report.md (300 queries, 40.9M vectors).
# Median work as % of a linear scan.
MEASURED = {
    10: (31.80, 21.96),
    100: (44.11, 37.67),
    1000: (76.11, 73.02),
}
# Per (query-vector, vector) pair the flat PQ bound costs (32 code bytes + 2 units)/128
# of a 128-d distance, i.e. 34/128 = 26.5625% of a linear scan.
FLAT_BOUND_WORK = 34.0 / 128.0


def partial_bounds(distances, error):
    """Lower bound after 1..B subspaces, capped below at zero."""
    out = []
    partial = 0.0
    for d in distances:
        partial += d * d
        out.append(max(0.0, math.sqrt(partial) - error))
    return out


def toy_rows():
    rows = []
    for name, distances, error in CANDIDATES:
        bounds = partial_bounds(distances, error)
        stop = None
        for index, value in enumerate(bounds, start=1):
            if value >= RADIUS:
                stop = index
                break
        outcome = f"prune at {stop}/{SUBSPACES}" if stop else "survives: exact-check"
        rows.append((name, distances, error, bounds, stop, outcome))
    return rows


def print_toy():
    print("=" * 78)
    print("WHY PROGRESSIVE PRUNING WORKS")
    print("=" * 78)
    print()
    print("Toy setup: 4 subspaces, stop radius t = 1.0.")
    print("A candidate is pruned as soon as its lower bound reaches t.")
    print("If it survives all 4 subspaces, we pay for an exact distance check.")
    print()
    header = (
        f"{'cand':5s} {'e':>4s}  {'lower bounds after 1..4 subspaces':38s} "
        f"{'outcome':24s} {'code read':>9s}"
    )
    print(header)
    print("-" * len(header))
    for name, distances, error, bounds, stop, outcome in toy_rows():
        bound_text = "  ".join(f"{value:5.3f}" for value in bounds)
        reads = f"{stop}/{SUBSPACES}" if stop else f"{SUBSPACES}/{SUBSPACES}"
        print(f"{name:5s} {error:4.2f}  {bound_text:38s} {outcome:24s} {reads:>9s}")
    print()
    print("Reading the table:")
    print("  A: lower bound is 1.100 at the first subspace -> prune immediately (1/4).")
    print("  D: crosses t at the second subspace -> prune after 2/4.")
    print("  C: only crosses t at the end -> still reads all 4/4 code subspaces.")
    print("  B: never crosses t -> must read all 4/4 and then check exactly.")
    print()
    print("Why the bound is safe: every partial sum of squared subspace distances")
    print("is <= the full ||q - v_hat||^2, so sqrt(partial) - e <= ||q - v||.")
    print("If that number already exceeds t, the true distance does too.")
    print()


def measured_rows():
    rows = []
    for k, (flat, progressive) in MEASURED.items():
        reduction = (flat - progressive) / flat * 100.0
        # Delta between the two work numbers is the bound-pass saving.
        delta = (flat - progressive) / 100.0
        ratio = (FLAT_BOUND_WORK - delta) / FLAT_BOUND_WORK
        # The flat pass charges 34 units = 32 code bytes + 2 overhead units.
        average_subspaces = ratio * (32.0 + 2.0) - 2.0
        rows.append((k, flat, progressive, reduction, average_subspaces))
    return rows


def print_measured():
    print("=" * 78)
    print("MEASURED EFFECT ON 40.9M-VECTOR LoTTE (median of 300 queries)")
    print("=" * 78)
    print()
    print(f"{'K':>5s} {'flat PQ32':>11s} {'progressive':>12s} {'less work':>10s} "
          f"{'avg subspaces':>15s}")
    print("-" * 62)
    for k, flat, progressive, reduction, average_subspaces in measured_rows():
        print(f"{k:5d} {flat:10.2f}% {progressive:11.2f}% {reduction:9.1f}% "
              f"{average_subspaces:11.1f}/32")
    print()
    print("Work is the percentage of one full linear scan. All other work in these")
    print("two arms (HNSW candidate search, passage scoring, exact checks) is the")
    print("same, so the difference is the bound pass. The last column is derived as")
    print("  ((26.5625% - work_delta) / 26.5625%) * 34 - 2; it reads 34 units for a")
    print("32-subspace code + 2 overhead units.")
    print()
    print("Takeaway: the more subspaces are ordered by variance and the tighter the")
    print("stop radius, the more candidates are pruned before their last subspace.")
    print("At K=10 the average candidate needs about 19 of 32 subspaces; at K=1000")
    print("the radius is looser and it needs about 28.")
    print()


def draw_toy(ax):
    xs = list(range(1, SUBSPACES + 1))
    colors = {"A": "#1f77b4", "B": "#7f7f7f", "C": "#2ca02c", "D": "#ff7f0e"}
    for name, distances, error in CANDIDATES:
        bounds = partial_bounds(distances, error)
        stop = next((i for i, v in enumerate(bounds, start=1) if v >= RADIUS), None)
        upto = stop if stop else SUBSPACES
        ax.plot(xs[:upto], bounds[:upto], marker="o", linewidth=2.2, color=colors[name])
        if stop:
            ax.scatter([stop], [bounds[stop - 1]], s=130, color=colors[name], edgecolor="black", zorder=5)
            label = f"{name}: stop at {stop}"
        else:
            ax.scatter([xs[-1]], [bounds[-1]], s=130, marker="s", color=colors[name], edgecolor="black", zorder=5)
            label = f"{name}: survives all 4"
        ax.text(xs[upto - 1] + 0.08, bounds[upto - 1], label, fontsize=10,
                color=colors[name], va="center")
    ax.axhline(RADIUS, color="crimson", linestyle="--", linewidth=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("subspaces read (toy: 4 total; production: 32)", fontsize=10)
    ax.set_ylabel("certified lower bound", fontsize=10)
    ax.set_title("Read in variance order; stop when the bound crosses t = 1.0", fontsize=11)
    ax.set_xlim(0.7, 5.3)
    ax.set_ylim(0, 1.35)
    ax.grid(alpha=0.25)


def draw_measured(ax):
    ks = [10, 100, 1000]
    flat = [MEASURED[k][0] for k in ks]
    progressive = [MEASURED[k][1] for k in ks]
    positions = range(len(ks))
    width = 0.35
    bars_flat = ax.bar([p - width / 2 for p in positions], flat, width, label="flat PQ32", color="#9e9e9e")
    bars_prog = ax.bar([p + width / 2 for p in positions], progressive, width, label="progressive", color="#1f9d8a")
    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"K = {k}" for k in ks])
    ax.set_ylabel("work (% of linear scan)", fontsize=10)
    ax.set_title("LoTTE, 40.9M vectors, 300 queries", fontsize=11)
    ax.set_ylim(0, 90)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    for bar in bars_flat:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%",
                ha="center", fontsize=9)
    for bar in bars_prog:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%",
                ha="center", fontsize=9)


def make_figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.patch.set_facecolor("white")
    draw_toy(left)
    draw_measured(right)
    fig.suptitle("Progressive pruning: read the code only until the bound proves it is unnecessary", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_panels():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = [("toy_panel.png", draw_toy, (7.2, 5.0)),
               ("measured_panel.png", draw_measured, (7.2, 5.0))]
    paths = []
    for filename, draw, size in figures:
        fig, ax = plt.subplots(figsize=size)
        fig.patch.set_facecolor("white")
        draw(ax)
        fig.tight_layout()
        path = Path(__file__).with_name(filename)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    print_toy()
    print_measured()
    try:
        path = Path(__file__).with_name("progressive_prune_demo.png")
        make_figure(path)
        print(f"Saved figure: {path}")
        for panel in make_panels():
            print(f"Saved panel: {panel}")
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"(figure not written: {exc})")


if __name__ == "__main__":
    main()
