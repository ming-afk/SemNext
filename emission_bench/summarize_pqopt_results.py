#!/usr/bin/env python3
"""Summarize a chamfer_bench_pqopt TSV into median work-fraction / latency / recall tables.

Usage: python3 summarize_pqopt_results.py results.tsv [results2.tsv ...]
Prints, for each method and K, the median (and mean) of:
  - work_fraction (% of linear scan)
  - total_ms (latency)
  - recall (exactness vs ground truth)
  - certificate_ms (the PQ/PCA certificate pass only)
"""
import sys
from collections import defaultdict
import statistics as st


def load(path):
    rows = defaultdict(lambda: defaultdict(list))  # (k, method) -> metric -> values
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            k = parts[col["k"]]
            method = parts[col["method"]]
            rec = {name: parts[col[name]] for name in
                   ("total_ms", "certificate_ms", "work_fraction", "recall",
                    "passages_scored", "missed_passages", "certificate_survivors",
                    "cluster_skipped_fraction", "max_score_error")}
            rows[(k, method)]["total_ms"].append(float(rec["total_ms"]))
            rows[(k, method)]["certificate_ms"].append(float(rec["certificate_ms"]))
            rows[(k, method)]["work"].append(float(rec["work_fraction"]) * 100.0)
            rows[(k, method)]["recall"].append(float(rec["recall"]))
            rows[(k, method)]["missed"].append(int(rec["missed_passages"]))
            rows[(k, method)]["max_error"].append(float(rec["max_score_error"]))
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: summarize_pqopt_results.py file.tsv [...]")
    merged = defaultdict(lambda: defaultdict(list))
    for path in sys.argv[1:]:
        rows = load(path)
        for key, metrics in rows.items():
            for m, vals in metrics.items():
                merged[key][m].extend(vals)

    ks = sorted({k for (k, _) in merged}, key=int)
    methods = sorted({m for (_, m) in merged})
    for k in ks:
        print(f"\n===== K = {k} =====")
        print(f"{'method':34s} {'work med':>9s} {'work mean':>10s} {'lat med ms':>11s} "
              f"{'cert med ms':>12s} {'recall':>8s} {'missed':>7s} {'max_err':>9s}")
        for m in methods:
            d = merged[(k, m)]
            if not d["work"]:
                continue
            wm = st.median(d["work"])
            wa = st.mean(d["work"])
            tm = st.median(d["total_ms"])
            cm = st.median(d["certificate_ms"])
            rc = min(d["recall"])
            mi = sum(d["missed"])
            me = max(d["max_error"])
            print(f"{m:34s} {wm:9.2f} {wa:10.2f} {tm:11.2f} {cm:12.2f} {rc:8.5f} {mi:7d} {me:9.3g}")


if __name__ == "__main__":
    main()
