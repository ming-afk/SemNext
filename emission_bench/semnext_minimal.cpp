// semnext_minimal.cpp — minimal reading extract of the two exact-search arms compared on LoTTE.
//
// Canonical source of truth: emission_bench/chamfer_bench.cpp (md5 524f723aa54534653af25a44df5c261d),
// byte-identical to the Trillium binary source /scratch/liming76/lotte_colbert/src/chamfer_bench_v6.cpp
// that produced the v6_pq32_* results.
//
// Arms compared:
//   hnsw_ta_pq32_m0                 (certificate_kind = 3)  PQ32 lower-bound pass
//   hnsw_ta_pca128_int8_cascade_m0  (certificate_kind = 2)  semantic-next (SemNext) int8 PCA cascade
//
// Both arms execute the same step-1 code below (HNSW lists + threshold algorithm), then differ only
// in the certificate pass. Search behavior for those two arms is copied verbatim from the canonical
// source. Omitted for readability: data loading, index construction, flat_scan, the PCA64 arm, the
// PCA64 certificate_pass and the timing/TSV harness. The only edit to executable code is removing the
// unused certificate_kind == 1 branch from the dispatch in hnsw_ta() (marked "OMITTED ARM" below);
// it is never taken for kinds 2 or 3. This is not a standalone build; use the canonical source to run.
//
// Work model: one work unit = one 128-dim distance. A linear scan = kQueryVectors * n units.
//   work_fraction = result.work.total() / (kQueryVectors * n)
// Both arms report the same metric, so their work_fraction values are directly comparable.

// ---- includes / constants (chamfer_bench.cpp:21-57) ----
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "hnswlib/hnswlib.h"

using Clock = std::chrono::steady_clock;
static double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr int kDimension = 128;
constexpr int kQueryVectors = 32;
constexpr int kLanes = 16;
constexpr int kLevelDimensions = 16;
constexpr int kLevels = 4;  // PCA prefixes 16, 32, 48, 64
constexpr int kProjectedDimensions = kLevels * kLevelDimensions;
constexpr int kInt8Levels = kDimension / kLevelDimensions;  // 8 levels of 16 int8 PCA coordinates
constexpr float kPaddingBeyond = 1e15f;  // padded lanes: beta far from any query, never survive

// ---- scoring kernels and base data (chamfer_bench.cpp:120-233) ----
struct FloatMatrix {
    long long rows = 0;
    int columns = 0;
    float* data = nullptr;
    const float* row(long long r) const { return data + static_cast<size_t>(r) * columns; }
};
struct PreparedQuery {
    alignas(64) float transposed[kDimension][kQueryVectors];
    alignas(64) float squared_norm[kQueryVectors];
    alignas(64) float vectors[kQueryVectors][kDimension];
    alignas(64) float projected[kQueryVectors][kProjectedDimensions];
    alignas(64) float beyond[kQueryVectors][kLevels];
    alignas(64) float projected_full[kQueryVectors][kDimension];  // int8 variant: all 128 PCA coordinates
    alignas(64) float beyond_full[kQueryVectors][kInt8Levels];
};
static float chamfer_score(const PreparedQuery& query, const FloatMatrix& base, const float* base_squared_norms,
                           long long first_row, long long end_row) {
    alignas(64) float minimum[kQueryVectors];
    for (int j = 0; j < kQueryVectors; ++j) minimum[j] = std::numeric_limits<float>::infinity();
    long long row = first_row;
    for (; row + 4 <= end_row; row += 4) {
        alignas(64) float accumulator[4][kQueryVectors] = {};
        const float* x0 = base.row(row);
        const float* x1 = x0 + kDimension;
        const float* x2 = x1 + kDimension;
        const float* x3 = x2 + kDimension;
        for (int d = 0; d < kDimension; ++d) {
            const float* q = query.transposed[d];
            const float a0 = x0[d], a1 = x1[d], a2 = x2[d], a3 = x3[d];
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j) {
                accumulator[0][j] += a0 * q[j];
                accumulator[1][j] += a1 * q[j];
                accumulator[2][j] += a2 * q[j];
                accumulator[3][j] += a3 * q[j];
            }
        }
        for (int u = 0; u < 4; ++u) {
            const float x_squared = base_squared_norms[row + u];
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j)
                minimum[j] = std::min(minimum[j], query.squared_norm[j] + x_squared - 2.0f * accumulator[u][j]);
        }
    }
    for (; row < end_row; ++row) {
        alignas(64) float accumulator[kQueryVectors] = {};
        const float* x = base.row(row);
        for (int d = 0; d < kDimension; ++d) {
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j) accumulator[j] += x[d] * query.transposed[d][j];
        }
#pragma omp simd
        for (int j = 0; j < kQueryVectors; ++j)
            minimum[j] = std::min(minimum[j], query.squared_norm[j] + base_squared_norms[row] - 2.0f * accumulator[j]);
    }
    double sum = 0;
    for (int j = 0; j < kQueryVectors; ++j) sum += std::sqrt(std::max(0.0f, minimum[j]));
    return static_cast<float>(sum / kQueryVectors);
}
static float squared_distance(const float* a, const float* b) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int d = 0; d < kDimension; ++d) {
        float difference = a[d] - b[d];
        sum += difference * difference;
    }
    return sum;
}
struct Dataset {
    FloatMatrix base;
    std::vector<float> base_squared_norms;
    std::vector<long long> passage_offsets;  // passage p owns rows [offsets[p], offsets[p+1])
    std::vector<int> row_to_passage;
    FloatMatrix queries;  // query_count * 32 rows
    int passage_count = 0, query_count = 0;
};
// PCA (re-orthonormalized in double) + k-means layout in 16-lane blocks; each cluster padded to whole blocks.
struct CertificateIndex {
    std::vector<double> mean;                 // [128]
    std::vector<double> components;           // [128 dims][64] orthonormal columns
    int cluster_count = 0;
    std::vector<float> centroids;             // [clusters][128]
    std::vector<float> cluster_radius;        // max ||v - c|| rounded up
    std::vector<long long> cluster_first_block;  // [clusters + 1]
    long long block_count = 0;
    float* level_coordinates[kLevels] = {};   // [blocks][16 dims][16 lanes]
    float* level_beyond[kLevels] = {};        // [blocks][16 lanes]
    float* ring_radius = nullptr;             // ||v - c|| per lane
    int* lane_row = nullptr;                  // base row per lane (-1 = padding)
    int* lane_passage = nullptr;
};

// ---- query preparation shared by both arms (chamfer_bench.cpp:346-376) ----
static void prepare_query(const Dataset& data, const CertificateIndex* certificate, int query_index, PreparedQuery& query) {
    for (int j = 0; j < kQueryVectors; ++j) {
        const float* q = data.queries.row(static_cast<long long>(query_index) * kQueryVectors + j);
        std::memcpy(query.vectors[j], q, sizeof(float) * kDimension);
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) {
            query.transposed[d][j] = q[d];
            norm += static_cast<double>(q[d]) * q[d];
        }
        query.squared_norm[j] = static_cast<float>(norm);
        if (!certificate) continue;
        double centered[kDimension], centered_squared = 0, projected[kProjectedDimensions] = {};
        for (int d = 0; d < kDimension; ++d) {
            centered[d] = static_cast<double>(q[d]) - certificate->mean[d];
            centered_squared += centered[d] * centered[d];
        }
        for (int d = 0; d < kDimension; ++d) {
            const double* component_row = certificate->components.data() + static_cast<size_t>(d) * kProjectedDimensions;
            for (int p = 0; p < kProjectedDimensions; ++p) projected[p] += centered[d] * component_row[p];
        }
        double prefix_squared = 0;
        for (int level = 0; level < kLevels; ++level) {
            for (int d = 0; d < kLevelDimensions; ++d) {
                double value = projected[level * kLevelDimensions + d];
                prefix_squared += value * value;
                query.projected[j][level * kLevelDimensions + d] = static_cast<float>(value);
            }
            query.beyond[j][level] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        }
    }
}

// ---- SemNext int8 PCA certificate index and query preparation (chamfer_bench.cpp:378-395, 420-432, 552-565) ----
// ---------------------------------------------------------------- int8 variant (all 128 PCA coordinates)
// Per vector: code_d = round(p_d / step_d) clipped to [-127, 127], decoded p~_d = code_d * step_d (float).
// error_l = || prefix_{16(l+1)}(p - p~) || (exact, rounded up), beyond_l = || p beyond the first 16(l+1) coordinates ||.
// Bound at level l: a = max(0, ||prefix(q) - prefix(p~)|| - error_l);  LB^2 = a^2 + (beyond_l(q) - beyond_l(x))^2.
struct Int8CertificateIndex {
    std::vector<double> mean, basis;  // basis [128 dims][128 components], orthonormal in double
    alignas(64) float step[kDimension];
    int cluster_count = 0;
    std::vector<float> centroids, cluster_radius;
    std::vector<long long> cluster_first_block;
    long long block_count = 0;
    int8_t* codes = nullptr;    // [blocks][8 levels][16 dims][16 lanes]
    float* beyond = nullptr;    // [blocks][8 levels][16 lanes]
    float* error = nullptr;     // [blocks][8 levels][16 lanes]
    float* ring_radius = nullptr;
    int* lane_row = nullptr;
    int* lane_passage = nullptr;
};
static void project_full(const Int8CertificateIndex& index, const float* x, double* projected, double& centered_squared) {
    double centered[kDimension];
    centered_squared = 0;
    for (int d = 0; d < kDimension; ++d) {
        centered[d] = static_cast<double>(x[d]) - index.mean[d];
        centered_squared += centered[d] * centered[d];
        projected[d] = 0;
    }
    for (int d = 0; d < kDimension; ++d) {
        const double* row = index.basis.data() + static_cast<size_t>(d) * kDimension;
        for (int c = 0; c < kDimension; ++c) projected[c] += centered[d] * row[c];
    }
}
static void prepare_query_int8(const Int8CertificateIndex& index, PreparedQuery& query) {
    for (int j = 0; j < kQueryVectors; ++j) {
        double projected[kDimension], centered_squared, prefix_squared = 0;
        project_full(index, query.vectors[j], projected, centered_squared);
        for (int level = 0; level < kInt8Levels; ++level) {
            for (int dd = 0; dd < kLevelDimensions; ++dd) {
                const int d = level * kLevelDimensions + dd;
                prefix_squared += projected[d] * projected[d];
                query.projected_full[j][d] = static_cast<float>(projected[d]);
            }
            query.beyond_full[j][level] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        }
    }
}

// ---- PQ32 index (chamfer_bench.cpp:567-581) ----
// ---------------------------------------------------------------- PQ32 (paper's exact method, Sec. 6.2-6.3)
// 32 subspaces x 4 dims, 256 centroids each, trained by 25 Lloyd iterations on a 1M-vector random sample (same recipe as
// pq32_check_fraction.py). Per vector: code[32] (uint8) and e_v = ||v - v^|| (v^ = PQ reconstruction).
// Lower bound used by hnsw_ta_pq32_m0: ||q - v|| >= | ||q - v^|| - e_v |, with ||q - v^||^2 = sum_s LUT_s[code_s] (fp32 LUT).
constexpr int kPqSubspaces = 32;
constexpr int kPqSubspaceDimensions = kDimension / kPqSubspaces;  // 4
constexpr int kPqCentroids = 256;

struct Pq32Index {
    // codebook_soa[s][d][c]: structure-of-arrays per subspace for 16-wide nearest-centroid search
    std::vector<float> codebook_soa;  // [32][4][256]
    long long vector_count = 0;
    uint8_t* codes = nullptr;          // [n][32]
    float* reconstruction_error = nullptr;  // [n] e_v
};

// ---- per-query work accounting and result (chamfer_bench.cpp:695-740) ----
// ---------------------------------------------------------------- per-query state and results
struct WorkUnits {  // in 128-dim distance units
    double hnsw = 0, scoring = 0, cluster_bounds = 0, level[kInt8Levels] = {}, exact = 0;
    double total() const {
        double sum = hnsw + scoring + cluster_bounds + exact;
        for (double value : level) sum += value;
        return sum;
    }
};
struct QueryResult {
    std::vector<std::pair<float, int>> top;  // (score, passage) ascending
    double total_ms = 0, search_ms = 0, ta_scoring_ms = 0, certificate_ms = 0, missed_scoring_ms = 0;
    int final_list_length = 0, stop_row = -1, passages_scored = 0, missed_passages = 0, searches = 0;
    bool ta_stopped = false;
    double radius_shift = 0;
    long long certificate_survivors = 0;
    double certificate_bytes = 0;  // int8 pass: bytes of block data read (level 0 always, deeper levels once per block)
    double clusters_skipped_fraction = 0;
    long long pq_survivors_in_unscored_passages = 0;  // hnsw_ta_pq32_m0: LB survivors whose passage step 1 did not score
    WorkUnits work;
};
class TopKHeap {  // max-heap of the K smallest scores
    std::priority_queue<std::pair<float, int>> heap_;
    int k_;

   public:
    explicit TopKHeap(int k) : k_(k) {}
    void push(float score, int passage) {
        if (static_cast<int>(heap_.size()) < k_) heap_.push({score, passage});
        else if (score < heap_.top().first) { heap_.pop(); heap_.push({score, passage}); }
    }
    bool full() const { return static_cast<int>(heap_.size()) == k_; }
    float kth() const { return full() ? heap_.top().first : std::numeric_limits<float>::infinity(); }
    std::vector<std::pair<float, int>> sorted() const {
        auto copy = heap_;
        std::vector<std::pair<float, int>> out;
        while (!copy.empty()) { out.push_back(copy.top()); copy.pop(); }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

struct SearchOptions {
    int initial_list = 1024, max_list = 1 << 20, ta_row_batch = 64;
};

// ---- exact-search core ----
// ChamferSearcher constructor + shared hnsw_ta step 1 (chamfer_bench.cpp:742-748, 768-877)
class ChamferSearcher {
   public:
    ChamferSearcher(const Dataset& data, hnswlib::HierarchicalNSW<float>* hnsw, const CertificateIndex* certificate,
                    const Int8CertificateIndex* int8_certificate, const Pq32Index* pq32_index)
        : data_(data), hnsw_(hnsw), certificate_(certificate), int8_certificate_(int8_certificate), pq32_index_(pq32_index),
          scored_stamp_(data.passage_count, 0),
          missed_stamp_(data.passage_count, 0), first_seen_row_(data.passage_count, 0), passage_score_(data.passage_count, 0.f) {}
    // Step 1 (hnsw_ta). With certify = true, then step 2 (hnsw_ta_pca64_cascade_m0).
    // certificate_kind: 0 = none (hnsw_ta), 1 = hnsw_ta_pca64_cascade_m0, 2 = hnsw_ta_pca128_int8_cascade_m0,
    //                   3 = hnsw_ta_pq32_m0 (paper's PQ32 lower-bound pass over all vectors).
    QueryResult hnsw_ta(int query_index, int k, const SearchOptions& options, int certificate_kind) {
        const bool certify = certificate_kind != 0;
        QueryResult result;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, certificate_kind == 1 ? certificate_ : nullptr, query_index, query_);
        if (certificate_kind == 2) prepare_query_int8(*int8_certificate_, query_);
        TopKHeap heap(k);
        std::vector<std::vector<std::pair<float, int>>> columns(kQueryVectors);  // (distance, row) ascending
        std::vector<float> radii(kQueryVectors, 0.f);
        int list_length = options.initial_list;
        std::vector<int> batch_passages;
        std::vector<long long> distance_counts(omp_get_max_threads(), 0);
        while (true) {
            auto search_start = Clock::now();
            hnsw_->setEf(list_length);
            ++result.searches;
#pragma omp parallel
            {
                thread_hnsw_distance_count = 0;
#pragma omp for schedule(dynamic, 1)
                for (int j = 0; j < kQueryVectors; ++j) {
                    auto found = hnsw_->searchKnn(query_.vectors[j], list_length);
                    auto& column = columns[j];
                    column.resize(found.size());
                    for (int position = static_cast<int>(found.size()) - 1; position >= 0; --position) {
                        column[position] = {std::sqrt(found.top().first), static_cast<int>(found.top().second)};
                        found.pop();
                    }
                }
                distance_counts[omp_get_thread_num()] = thread_hnsw_distance_count;
            }
            for (auto& count : distance_counts) { result.work.hnsw += count; count = 0; }
            result.search_ms += milliseconds_since(search_start);
            auto scoring_start = Clock::now();
            int rows = list_length;
            for (auto& column : columns) rows = std::min(rows, static_cast<int>(column.size()));
            bool stopped = false;
            for (int row_start = 0; row_start < rows && !stopped; row_start += options.ta_row_batch) {
                const int row_end = std::min(rows, row_start + options.ta_row_batch);
                batch_passages.clear();
                for (int row = row_start; row < row_end; ++row)
                    for (int j = 0; j < kQueryVectors; ++j) {
                        int passage = data_.row_to_passage[columns[j][row].second];
                        if (scored_stamp_[passage] != epoch_) {
                            scored_stamp_[passage] = epoch_;
                            first_seen_row_[passage] = row;
                            batch_passages.push_back(passage);
                        }
                    }
                score_passages(batch_passages, result);
                // Sequential TA over the batch's rows: passages enter the heap at the row they were first seen.
                size_t cursor = 0;
                for (int row = row_start; row < row_end; ++row) {
                    while (cursor < batch_passages.size() && first_seen_row_[batch_passages[cursor]] == row) {
                        heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        ++cursor;
                    }
                    double threshold = 0;
                    for (int j = 0; j < kQueryVectors; ++j) threshold += columns[j][row].first;
                    threshold /= kQueryVectors;
                    if (heap.full() && heap.kth() <= threshold) {
                        stopped = true;
                        result.stop_row = row;
                        for (int j = 0; j < kQueryVectors; ++j) radii[j] = columns[j][row].first;
                        // Passages scored beyond the stop row (rest of the batch) stay scored and in the heap.
                        for (; cursor < batch_passages.size(); ++cursor)
                            heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        break;
                    }
                }
            }
            result.ta_scoring_ms += milliseconds_since(scoring_start);
            result.final_list_length = list_length;
            if (stopped) { result.ta_stopped = true; break; }
            if (list_length >= options.max_list || list_length >= data_.base.rows) {
                for (int j = 0; j < kQueryVectors; ++j) radii[j] = columns[j][rows - 1].first;
                result.stop_row = rows - 1;
                break;
            }
            list_length *= 2;
        }
        if (certify) {
            // Radii must satisfy mean_j t_j >= K-th best; if TA did not stop, shift them all up by the deficit.
            double mean_radius = 0;
            for (float r : radii) mean_radius += r;
            mean_radius /= kQueryVectors;
            if (heap.kth() > mean_radius) {
                result.radius_shift = heap.kth() - mean_radius;
                for (float& r : radii) r = std::nextafter(static_cast<float>(r + result.radius_shift), INFINITY);
            }
            auto certificate_start = Clock::now();
            // OMITTED ARM: the canonical source also has a certificate_pass(...) branch for
            // certificate_kind == 1 (PCA64). It is not part of this comparison and is never
            // taken by certificate_kind 2 or 3, so the dispatch is reduced to those two arms.
            std::vector<int> missed = certificate_kind == 2 ? int8_certificate_pass(radii, result)
                                                            : pq32_certificate_pass(radii, result);
            result.certificate_ms = milliseconds_since(certificate_start);
            auto missed_start = Clock::now();
            for (int passage : missed) scored_stamp_[passage] = epoch_;
            score_passages(missed, result);
            for (int passage : missed) heap.push(passage_score_[passage], passage);
            result.missed_passages = static_cast<int>(missed.size());
            result.missed_scoring_ms = milliseconds_since(missed_start);
        }
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        return result;
    }

// score_passages + SemNext int8 cascade pass (chamfer_bench.cpp:879-1042)
   private:
    void score_passages(const std::vector<int>& passages, QueryResult& result) {
        const int count = static_cast<int>(passages.size());
        double vectors = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : vectors)
        for (int i = 0; i < count; ++i) {
            const int p = passages[i];
            passage_score_[p] = chamfer_score(query_, data_.base, data_.base_squared_norms.data(), data_.passage_offsets[p],
                                              data_.passage_offsets[p + 1]);
            vectors += static_cast<double>(data_.passage_offsets[p + 1] - data_.passage_offsets[p]);
        }
        result.passages_scored += count;
        result.work.scoring += vectors * kQueryVectors;
    }

    // Returns the passages not yet scored that own a vector v with ||q_j - v|| < radii[j] for some j.
    // int8 variant: same contract as certificate_pass. Level 0 of each block is decoded once into 16 registers and
    // shared by all active query vectors; deeper levels are decoded lazily (once per block) into an L1 buffer.
    std::vector<int> int8_certificate_pass(const std::vector<float>& radii, QueryResult& result) {
        const Int8CertificateIndex& index = *int8_certificate_;
        const int clusters = index.cluster_count;
        alignas(64) float radius_squared[kQueryVectors], include_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            radius_squared[j] = radii[j] * radii[j];
            include_squared[j] = radius_squared[j] * (1.0f + 1e-5f) + 1e-6f;
        }
        const int threads = omp_get_max_threads();
        std::vector<std::vector<int>> thread_missed(threads);
        std::vector<std::array<double, kInt8Levels + 1>> thread_counts(threads);
        std::vector<double> thread_bytes(threads, 0.0);
        long long skipped_pairs = 0;
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-4f), absolute_slack = _mm512_set1_ps(1e-6f);
#pragma omp parallel reduction(+ : skipped_pairs)
        {
            const int thread = omp_get_thread_num();
            auto& counts = thread_counts[thread];
            counts.fill(0.0);
            auto& missed = thread_missed[thread];
            missed.clear();
            alignas(64) float decoded[kInt8Levels][kLevelDimensions][kLanes];
            float centroid_distance[kQueryVectors];
#pragma omp for schedule(dynamic, 16)
            for (int c = 0; c < clusters; ++c) {
                const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
                int active[kQueryVectors], active_count = 0;
                for (int j = 0; j < kQueryVectors; ++j) {
                    centroid_distance[j] = std::sqrt(squared_distance(query_.vectors[j], centroid));
                    const float gap = centroid_distance[j] - index.cluster_radius[c];
                    if (!(gap > 0 && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active[active_count++] = j;
                }
                const long long first = index.cluster_first_block[c], end = index.cluster_first_block[c + 1];
                skipped_pairs += static_cast<long long>(kQueryVectors - active_count) * (end - first) * kLanes;
                if (active_count == 0) continue;
                for (long long block = first; block < end; ++block) {
                    const long long slot0 = block * kLanes;
                    const int8_t* block_codes = index.codes + block * kDimension * kLanes;
                    const float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
                    const float* block_error = index.error + block * kInt8Levels * kLanes;
                    __m512 level0[kLevelDimensions];
                    for (int d = 0; d < kLevelDimensions; ++d)
                        level0[d] = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(block_codes + d * kLanes)))),
                            _mm512_set1_ps(index.step[d]));
                    const __m512 beyond0 = _mm512_load_ps(block_beyond), error0 = _mm512_load_ps(block_error);
                    const __m512 ring = _mm512_loadu_ps(index.ring_radius + slot0);
                    unsigned decoded_levels = 1;
                    thread_bytes[thread] += kLevelDimensions * kLanes + 3 * kLanes * sizeof(float);  // codes + beyond + error + ring
                    // Level 0 for 4 query vectors at a time: 4 independent FMA chains instead of one 16-long chain.
                    for (int group = 0; group < active_count; group += 4) {
                        const int group_size = std::min(4, active_count - group);
                        int group_j[4];
                        for (int u = 0; u < 4; ++u) group_j[u] = active[group + std::min(u, group_size - 1)];
                        const float* q0 = query_.projected_full[group_j[0]];
                        const float* q1 = query_.projected_full[group_j[1]];
                        const float* q2 = query_.projected_full[group_j[2]];
                        const float* q3 = query_.projected_full[group_j[3]];
                        __m512 level0_sum[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                        for (int d = 0; d < kLevelDimensions; ++d) {
                            const __m512 difference0 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q0[d]));
                            const __m512 difference1 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q1[d]));
                            const __m512 difference2 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q2[d]));
                            const __m512 difference3 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q3[d]));
                            level0_sum[0] = _mm512_fmadd_ps(difference0, difference0, level0_sum[0]);
                            level0_sum[1] = _mm512_fmadd_ps(difference1, difference1, level0_sum[1]);
                            level0_sum[2] = _mm512_fmadd_ps(difference2, difference2, level0_sum[2]);
                            level0_sum[3] = _mm512_fmadd_ps(difference3, difference3, level0_sum[3]);
                        }
                      for (int u = 0; u < group_size; ++u) {
                        const int j = group_j[u];
                        const float* qp = query_.projected_full[j];
                        __m512 sum = level0_sum[u];
                        // Joint bound: (prefix, beyond) is a point in R^17; its distance to (prefix(q), beyond(q)) minus the
                        // prefix quantization error is a lower bound, so survive iff S' < (t + error)^2 (no sqrt).
                        const __m512 radius = _mm512_set1_ps(radii[j]);
                        __m512 gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][0]), beyond0);
                        __m512 joint = _mm512_fmadd_ps(gap, gap, sum);
                        __m512 reach = _mm512_add_ps(radius, error0);
                        __mmask16 mask = _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack),
                                                            _mm512_mul_ps(reach, reach), _CMP_LT_OQ);
                        const __m512 ring_gap = _mm512_sub_ps(_mm512_set1_ps(centroid_distance[j]), ring);
                        mask &= _mm512_cmp_ps_mask(_mm512_fmsub_ps(_mm512_mul_ps(ring_gap, ring_gap), relative_slack, absolute_slack),
                                                   _mm512_set1_ps(radius_squared[j]), _CMP_LT_OQ);
                        counts[0] += kLanes;
                        for (int level = 1; level < kInt8Levels && mask; ++level) {
                            if (!(decoded_levels >> level & 1u)) {
                                for (int d = 0; d < kLevelDimensions; ++d) {
                                    const int dimension = level * kLevelDimensions + d;
                                    _mm512_store_ps(decoded[level][d],
                                                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(
                                                                      reinterpret_cast<const __m128i*>(block_codes + dimension * kLanes)))),
                                                                  _mm512_set1_ps(index.step[dimension])));
                                }
                                decoded_levels |= 1u << level;
                                thread_bytes[thread] += kLevelDimensions * kLanes + 2 * kLanes * sizeof(float);  // codes + beyond + error
                            }
                            __m512 partial[4] = {sum, _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                            for (int d = 0; d < kLevelDimensions; d += 4) {
                                for (int u2 = 0; u2 < 4; ++u2) {
                                    const __m512 difference = _mm512_sub_ps(_mm512_load_ps(decoded[level][d + u2]),
                                                                            _mm512_set1_ps(qp[level * kLevelDimensions + d + u2]));
                                    partial[u2] = _mm512_fmadd_ps(difference, difference, partial[u2]);
                                }
                            }
                            sum = _mm512_add_ps(_mm512_add_ps(partial[0], partial[1]), _mm512_add_ps(partial[2], partial[3]));
                            gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][level]), _mm512_load_ps(block_beyond + level * kLanes));
                            joint = _mm512_fmadd_ps(gap, gap, sum);
                            reach = _mm512_add_ps(radius, _mm512_load_ps(block_error + level * kLanes));
                            mask &= _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack), _mm512_mul_ps(reach, reach),
                                                       _CMP_LT_OQ);
                            counts[level] += kLanes;
                        }
                        unsigned remaining = mask;
                        while (remaining) {
                            const int lane = __builtin_ctz(remaining);
                            remaining &= remaining - 1;
                            const int passage = index.lane_passage[slot0 + lane];
                            if (scored_stamp_[passage] == epoch_ || missed_stamp_[passage] == epoch_) continue;
                            counts[kInt8Levels] += 1;
                            if (squared_distance(query_.vectors[j], data_.base.row(index.lane_row[slot0 + lane])) < include_squared[j]) {
                                missed_stamp_[passage] = epoch_;  // benign race: duplicates removed below
                                missed.push_back(passage);
                            }
                        }
                    }
                      }
                }
            }
        }
        std::vector<int> all_missed;
        for (auto& missed : thread_missed) all_missed.insert(all_missed.end(), missed.begin(), missed.end());
        std::sort(all_missed.begin(), all_missed.end());
        all_missed.erase(std::unique(all_missed.begin(), all_missed.end()), all_missed.end());
        result.work.cluster_bounds = static_cast<double>(clusters) * kQueryVectors;
        for (double bytes : thread_bytes) result.certificate_bytes += bytes;
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;  // 16 dims + error/beyond + ring
            for (int level = 1; level < kInt8Levels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
            result.work.exact += counts[kInt8Levels];
            result.certificate_survivors += static_cast<long long>(counts[kInt8Levels]);
        }
        result.clusters_skipped_fraction =
            static_cast<double>(skipped_pairs) / (static_cast<double>(index.block_count) * kLanes * kQueryVectors);
        return all_missed;
    }

// PQ32 lower-bound pass (chamfer_bench.cpp:1044-1161)
    // hnsw_ta_pq32_m0 step 2 (paper's exact method). Same contract as certificate_pass. For every base vector v and every
    // q_j: LB = | ||q_j - v^|| - e_v |; if LB < t_j, compute the exact ||q_j - v|| (every LB survivor is checked, as in
    // the paper, even if its passage is already scored); if < t_j and the passage is unscored, return it for scoring.
    // Layout: LUT[s][c][j] (fp32, 1 MB), so one vector's 32 bounds are 32 x 2 contiguous 16-lane loads + adds.
    std::vector<int> pq32_certificate_pass(const std::vector<float>& radii, QueryResult& result) {
        const Pq32Index& index = *pq32_index_;
        const long long n = index.vector_count;
        // LUT: squared sub-distance from each q_j's 4-dim subvector to each centroid.
        pq_lookup_table_.resize(static_cast<size_t>(kPqSubspaces) * kPqCentroids * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int s = 0; s < kPqSubspaces; ++s) {
            const float* soa = index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids;
            for (int c = 0; c < kPqCentroids; ++c) {
                float* entry = pq_lookup_table_.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kQueryVectors;
#pragma omp simd
                for (int j = 0; j < kQueryVectors; ++j) entry[j] = 0.f;
                for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                    const float centroid_coordinate = soa[d * kPqCentroids + c];
                    const float* q = query_.transposed[s * kPqSubspaceDimensions + d];
#pragma omp simd
                    for (int j = 0; j < kQueryVectors; ++j) {
                        const float difference = q[j] - centroid_coordinate;
                        entry[j] += difference * difference;
                    }
                }
            }
        }
        alignas(64) float include_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) include_squared[j] = radii[j] * radii[j] * (1.0f + 1e-5f) + 1e-6f;
        const __m512 radius_low = _mm512_loadu_ps(radii.data()), radius_high = _mm512_loadu_ps(radii.data() + 16);
        const __m512 include_low = _mm512_load_ps(include_squared), include_high = _mm512_load_ps(include_squared + 16);
        // Float slack: survive iff LB * (1 - 1e-5) - 1e-6 < t_j (never drops a true LB < t_j pair).
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-5f), absolute_slack = _mm512_set1_ps(1e-6f);
        const float* lookup_table = pq_lookup_table_.data();
        const int threads = omp_get_max_threads();
        std::vector<std::vector<int>> thread_missed(threads);
        long long survivors = 0, survivors_unscored = 0, vectors_with_survivors = 0;
        constexpr long long kChunk = 16384;
        const long long chunks = (n + kChunk - 1) / kChunk;
#pragma omp parallel reduction(+ : survivors, survivors_unscored, vectors_with_survivors)
        {
            auto& missed = thread_missed[omp_get_thread_num()];
            missed.clear();
#pragma omp for schedule(dynamic, 1)
            for (long long chunk = 0; chunk < chunks; ++chunk) {
                const long long row_end = std::min(n, (chunk + 1) * kChunk);
                for (long long row = chunk * kChunk; row < row_end; ++row) {
                    const uint8_t* code = index.codes + static_cast<size_t>(row) * kPqSubspaces;
                    // 4 accumulator pairs to break the add dependency chain.
                    __m512 low[4], high[4];
                    for (int u = 0; u < 4; ++u) {
                        const float* entry = lookup_table + (static_cast<size_t>(u) * kPqCentroids + code[u]) * kQueryVectors;
                        low[u] = _mm512_loadu_ps(entry);
                        high[u] = _mm512_loadu_ps(entry + 16);
                    }
                    for (int s = 4; s < kPqSubspaces; s += 4)
                        for (int u = 0; u < 4; ++u) {
                            const float* entry = lookup_table + (static_cast<size_t>(s + u) * kPqCentroids + code[s + u]) * kQueryVectors;
                            low[u] = _mm512_add_ps(low[u], _mm512_loadu_ps(entry));
                            high[u] = _mm512_add_ps(high[u], _mm512_loadu_ps(entry + 16));
                        }
                    const __m512 reconstruction_low = _mm512_sqrt_ps(_mm512_add_ps(_mm512_add_ps(low[0], low[1]), _mm512_add_ps(low[2], low[3])));
                    const __m512 reconstruction_high = _mm512_sqrt_ps(_mm512_add_ps(_mm512_add_ps(high[0], high[1]), _mm512_add_ps(high[2], high[3])));
                    const __m512 error = _mm512_set1_ps(index.reconstruction_error[row]);
                    const __m512 bound_low = _mm512_abs_ps(_mm512_sub_ps(reconstruction_low, error));
                    const __m512 bound_high = _mm512_abs_ps(_mm512_sub_ps(reconstruction_high, error));
                    const uint32_t mask =
                        static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_fmsub_ps(bound_low, relative_slack, absolute_slack), radius_low, _CMP_LT_OQ)) |
                        static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_fmsub_ps(bound_high, relative_slack, absolute_slack), radius_high, _CMP_LT_OQ)) << 16;
                    if (!mask) continue;
                    const int survivor_count = __builtin_popcount(mask);
                    survivors += survivor_count;
                    ++vectors_with_survivors;
                    const int passage = data_.row_to_passage[row];
                    if (scored_stamp_[passage] != epoch_) survivors_unscored += survivor_count;
                    const float* x = data_.base.row(row);
                    uint32_t hits = 0;
                    if (survivor_count <= 6) {  // few survivors: one 128-dim distance each
                        uint32_t remaining = mask;
                        while (remaining) {
                            const int j = __builtin_ctz(remaining);
                            remaining &= remaining - 1;
                            if (squared_distance(query_.vectors[j], x) < include_squared[j]) hits |= 1u << j;
                        }
                    } else {  // many survivors: all 32 distances at once over the transposed query (direct differences)
                        __m512 sum_low[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
                        __m512 sum_high[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
                        for (int d = 0; d < kDimension; d += 2)
                            for (int u = 0; u < 2; ++u) {
                                const __m512 coordinate = _mm512_set1_ps(x[d + u]);
                                const __m512 difference_low = _mm512_sub_ps(_mm512_load_ps(query_.transposed[d + u]), coordinate);
                                const __m512 difference_high = _mm512_sub_ps(_mm512_load_ps(query_.transposed[d + u] + 16), coordinate);
                                sum_low[u] = _mm512_fmadd_ps(difference_low, difference_low, sum_low[u]);
                                sum_high[u] = _mm512_fmadd_ps(difference_high, difference_high, sum_high[u]);
                            }
                        hits = (static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_add_ps(sum_low[0], sum_low[1]), include_low, _CMP_LT_OQ)) |
                                static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_add_ps(sum_high[0], sum_high[1]), include_high, _CMP_LT_OQ)) << 16) &
                               mask;
                    }
                    if (hits && scored_stamp_[passage] != epoch_ && missed_stamp_[passage] != epoch_) {
                        missed_stamp_[passage] = epoch_;  // benign race: duplicates removed below
                        missed.push_back(passage);
                    }
                }
            }
        }
        std::vector<int> all_missed;
        for (auto& missed : thread_missed) all_missed.insert(all_missed.end(), missed.begin(), missed.end());
        std::sort(all_missed.begin(), all_missed.end());
        all_missed.erase(std::unique(all_missed.begin(), all_missed.end()), all_missed.end());
        result.work.level[0] = static_cast<double>(kQueryVectors) * n * (kPqSubspaces + 2) / kDimension;  // bound pass
        result.work.exact = static_cast<double>(survivors);                                                   // 1 per check
        result.certificate_survivors = survivors;
        result.pq_survivors_in_unscored_passages = survivors_unscored;
        result.certificate_bytes = static_cast<double>(n) * (kPqSubspaces + sizeof(float)) +
                                   static_cast<double>(vectors_with_survivors) * kDimension * sizeof(float);
        return all_missed;
    }

// ---- searcher state (chamfer_bench.cpp:1283-1294) ----
    const Dataset& data_;
    hnswlib::HierarchicalNSW<float>* hnsw_;
    const CertificateIndex* certificate_;
    const Int8CertificateIndex* int8_certificate_;
    const Pq32Index* pq32_index_;
    PreparedQuery query_;
    std::vector<float> pq_lookup_table_;  // [32 subspaces][256 centroids][32 query vectors]
    int epoch_ = 0;
    std::vector<int> scored_stamp_, missed_stamp_, first_seen_row_;
    std::vector<float> passage_score_;
    std::vector<float> cluster_distance_;
};
