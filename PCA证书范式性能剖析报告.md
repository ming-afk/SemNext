# PCA 证书（m-rank error）精确 Chamfer/单向量检索范式 —— 性能剖析报告

日期：2026-12-15
数据来源：本仓库 `figures/` 目录下已有的 C++ 基准日志（`emission_bench/emission_bench.cpp` 产出），本报告为汇总整理，未新增运行。

## 1. 方法与正确性契约

- 下界：`LB(x)² = ||Pq − Px||² + (ρ_q − ρ_x)²`，其中 P 为 64 维 PCA 投影（消融实验用 128 维），ρ 为残差范数。
- 发射顺序按 LB 排序；仅对必要候选计算全距离。
- m-rank 契约：输出位置 i 的真实排名满足 `|rank − i| ≤ m`，且所有真实排名 ≤ i − m 的向量必须已发射。m ∈ {0, 20}。
- 变体：
  - `certificate_m0 / m20`：全量 LB 排序后按序发射；
  - `cutoff_m0 / m20`：先用 UB 选截断点，只对 LB ≤ U 的候选排序（大幅减少排序量）；
  - `cascade_m0 / m20`：簇界 `||q−c|| − r_c` → 环界 → PCA 前缀（L=16/32/48/64）级联过滤。
- 对照：`hnsw_incremental`（HNSW 增量发射，即 l*2 horizon 范式的单向量对应物）与 `flat_scan`（暴力全扫）。

## 2. SIFT1M（1,000,000 × 128 维，2000 查询，单线程，中位延迟）

### 2.1 深度 k=100（日志：`figures/cpp_sift1m_certificate_d100_pca64.log`）

| 方法 | k=1 (ms) | k=50 (ms) | k=100 (ms) | exact-rank recall | m=0 契约达标 | 全距离次数@100 | 排序向量数（中位） |
|---|---|---|---|---|---|---|---|
| flat_scan | — | — | 10.682 | 1.0 | 1.0 | 1,000,000 | — |
| hnsw_incremental | 0.058 | 0.358 | 0.572 | 0.1209 | 0.0090 | NDC 1,816 | — |
| certificate_m0 | 12.168 | 12.315 | 12.385 | 1.0000 | 1.0000 | 832 | 1,000,000 |
| certificate_m20 | 12.227 | 12.268 | 12.304 | 1.0000 | 0.9995 | 832 | 1,000,000 |
| cutoff_m0 | 8.496 | 8.542 | 8.573 | 1.0000 | 1.0000 | 832 | 6,552（p90 16,286） |
| cutoff_m20 | 8.389 | 8.424 | 8.455 | 1.0000 | 0.9995 | 832 | 7,113 |

### 2.2 深度 k=10000（日志：`figures/cpp_sift1m_certificate_d10000_pca64.log`）

| 方法 | k=1 (ms) | k=50 (ms) | k=10000 (ms) | exact-rank recall | 全距离次数@10000 | 排序向量数（中位） |
|---|---|---|---|---|---|---|
| flat_scan | — | — | 14.482 | 1.0 | 1,000,000 | — |
| hnsw_incremental | 0.050 | 0.322 | 19.130 | 0.0877 | NDC 63,009 | — |
| certificate_m0 | 12.127 | 12.199 | 15.073 | 1.0000 | 28,352 | 1,000,000 |
| certificate_m20 | 11.975 | 12.026 | 14.724 | 1.0000 | 28,352 | 1,000,000 |
| cutoff_m0 | 9.178 | 9.216 | 11.757 | 1.0000 | 28,352 | 64,602（p90 108,101） |
| cutoff_m20 | 9.154 | 9.189 | 11.726 | 1.0000 | 28,352 | 64,694 |

正确性核验：两组实验中证书自契约违规均为 0；cutoff 与全排序输出不一致查询数均为 0（m=0 与 m=20）。

## 3. 阶段耗时拆解（均值 ms/查询）

k=100（SIFT1M）：
- certificate_m0 总 12.86：bound_scan 5.12 + sort 6.96 + emission_distance 0.21。瓶颈是全量排序。
- cutoff_m0 总 8.69：bound_scan 5.66 + cutoff_select 2.32 + cutoff_filter 0.38 + sort 0.07。截断把排序量从 100 万降到约 8 千。
- hnsw_incremental 总 0.79：layer0_distance 0.36 + layer0_queue_heap_visited 0.19。

k=10000（SIFT1M）：
- certificate_m0 总 15.78：bound_scan 5.51 + sort 7.08 + emission_distance 2.56 + certify_heap 0.96。
- cutoff_m0 总 11.89：bound_scan 5.77 + cutoff_select 2.43 + sort 0.57 + emission_distance 1.71。
- hnsw_incremental 总 19.30：layer0_distance 8.33 + queue_heap_visited 11.28 + take_one 1.18。深度大时 HNSW 的堆/访问开销反超证书。

要点：bound_scan（约 5.1–5.8 ms）是证书路线的固定成本，与 k 几乎无关；因此浅 k 时证书慢于 HNSW，深 k 时证书（尤其 cutoff/cascade）反超。

## 4. 级联变体（日志：`figures/cpp_sift1m_cascade_d10000_t4.log`，日志内记录为 2000 查询、深度 10000、单线程）

| 方法 | k=1 (ms) | k=10000 (ms) | exact-rank recall | 全距离次数@10000 | 排序向量数（中位） |
|---|---|---|---|---|---|
| flat_scan | — | 17.291 | 1.0 | 1,000,000 | — |
| hnsw_incremental | 0.069 | 22.693 | 0.0877 | NDC（见日志） | — |
| certificate_m0 | 14.345 | 19.408 | 1.0000 | 28,352 | 1,000,000 |
| cutoff_m0 | 11.279 | 13.919 | 1.0000 | 28,352 | 64,602 |
| cascade_m0 | 2.264 | 4.422 | 1.0000 | 58,900 | 41,420（p90 71,107） |
| cascade_m20 | 2.171 | 4.250 | 1.0000 | 58,941 | 41,482 |

级联用更多全距离计算（58,900 vs 28,352）换取更少的排序与扫描，k=10000 时 4.422 ms，比 flat_scan 快约 3.9 倍、比 hnsw_incremental 快约 5.1 倍，且保持 exact-rank recall 1.0。cascade 与全排序输出不一致查询数为 0。

## 5. MNIST 消融（c5 = radix + constant + kmeans + PCA128 + exact cutoff 1.25；日志：`figures/cpp_certificate_ablation_d10000_c5_radix_constant_kmeans_pca128_exact1.25.log`，2000 查询、深度 10000、单线程）

| 方法 | k=1 (ms) | k=10000 (ms) | exact-rank recall | 全距离次数@10000 |
|---|---|---|---|---|
| flat_scan | — | 5.629 | 1.0 | 60,000 |
| hnsw_incremental | 0.053 | 16.391 | 0.1361 | NDC 26,464 |
| pca128_certificate_m0 | 1.119 | 4.234 | 1.0000 | 15,040 |
| pca128_certificate_m20 | 1.079 | 4.077 | 1.0000 | 15,040 |
| pca128_cutoff_m0 | 2.844 | 4.035 | 1.0000 | 15,027 |
| pca128_cutoff_m20 | 2.841 | 4.028 | 1.0000 | 15,021 |

低维（MNIST 784→PCA128 几乎无损）下证书路线优势更明显：k=10000 时 4.234 ms vs HNSW 16.391 ms（约 3.9 倍），全距离次数也更少（15,040 vs 26,464）。

## 6. 结论

1. 证书范式在所有测试配置下 exact-rank recall = 1.0，m=0 契约达标率 1.0，自契约违规 0；m=20 时 m=0 达标率 0.9995（符合 m 容差定义）。
2. HNSW 增量发射浅 k 极快（k=100 时 0.572 ms），但 exact-rank recall 仅 0.12（SIFT）/0.14（MNIST），不满足精确排名契约。
3. 证书路线固定成本为 bound_scan ≈ 5–6 ms；cutoff 把排序量压缩 1–2 个数量级，cascade 进一步把深 k 延迟压到 4.4 ms（SIFT1M, k=10000）。
4. 深 k（10000）场景：cascade（4.42 ms）< cutoff（11.76 ms）< certificate（15.07 ms）< flat（14.48 ms，注意该组 flat 为 14.48）< hnsw（19.13 ms）；证书系在精确性约束下全面优于 HNSW 增量。
5. 与 l*2 horizon HNSW Chamfer 范式的关系：两者都用 TA 思想排序查询节点；证书范式以 PCA 下界替代 HNSW 列表提供可证明的停止/发射条件，代价是每查询一次全量 bound_scan。

## 附：引用日志

- `/Users/minghaoli/work/SemNext/figures/cpp_sift1m_certificate_d100_pca64.log`
- `/Users/minghaoli/work/SemNext/figures/cpp_sift1m_certificate_d10000_pca64.log`
- `/Users/minghaoli/work/SemNext/figures/cpp_sift1m_cascade_d10000_t4.log`
- `/Users/minghaoli/work/SemNext/figures/cpp_certificate_ablation_d10000_c5_radix_constant_kmeans_pca128_exact1.25.log`
- 实现：`/Users/minghaoli/work/SemNext/emission_bench/emission_bench.cpp`；Python 原型：`/Users/minghaoli/work/SemNext/pca64_certificate_vs_hnsw_emission.py`