// chamfer_bench.cpp: exact Chamfer top-K passage retrieval on LoTTE (ColBERTv2 vectors), x86 + OpenMP.
//
// Score (paper's formulation): chamfer(Q, D) = mean_j min_{v in D} ||q_j - v|| (unsquared L2), smaller is better.
// Work unit (paper Sec. 6.3): one 128-dim distance; a linear scan is 32 * n units (100%).
//
// Methods (all share the same passage scoring kernel, so equal passages get bit-identical scores):
//   flat_scan                 exact: score every passage.
//   hnsw_ta                   paper Sec. 6.1 (approximate): per-query-vector HNSW lists (ef = list length l, l starts
//                             at --initial-list and doubles until the threshold algorithm (TA) stops), TA over them.
//   hnsw_ta_pca64_cascade_m0  exact: hnsw_ta (step 1), then a certificate pass that finds, for every query vector q_j,
//                             every base vector v with ||q_j - v|| < t_j (t_j = TA radius, shifted up if TA did not
//                             stop) and scores its passage. Unscored passages then have chamfer >= mean_j t_j >= K-th
//                             best, so the top-K is exact. The pass runs all 32 query vectors in parallel over k-means
//                             clusters: cluster bound ||q-c|| - r_c, then per vector the ring bound | ||q-c|| - ||v-c|| |
//                             and PCA prefix bounds ||P_L(q-v)||^2 + (beta_L(q) - beta_L(v))^2 for L = 16, 32, 48, 64,
//                             then the exact distance.
//   hnsw_ta_pca128_int8_cascade_m0  same, with int8 codes of all 128 PCA coordinates (8 levels of 16).
//   hnsw_ta_pq32_m0           exact, paper Sec. 6.2-6.3: same step 1 and radii t_j as the cascades, then a PQ32 pass over
//                             every vector: LB = | ||q_j - v^|| - e_v | (fp32 LUT), exact ||q_j - v|| for every LB < t_j,
//                             score the passage if < t_j and unscored. PQ32 is trained/encoded at startup (not timed).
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

// ---------------------------------------------------------------- hnswlib space that counts distance computations
thread_local long long thread_hnsw_distance_count = 0;
static hnswlib::DISTFUNC<float> inner_l2_function = nullptr;
static float counting_l2(const void* a, const void* b, const void* parameter) {
    ++thread_hnsw_distance_count;
    return inner_l2_function(a, b, parameter);
}
class CountingL2Space : public hnswlib::SpaceInterface<float> {
    hnswlib::L2Space inner_;

   public:
    explicit CountingL2Space(size_t dimension) : inner_(dimension) { inner_l2_function = inner_.get_dist_func(); }
    size_t get_data_size() override { return inner_.get_data_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return counting_l2; }
    void* get_dist_func_param() override { return inner_.get_dist_func_param(); }
};

// ---------------------------------------------------------------- file helpers
static void* allocate_aligned(size_t bytes) {
    void* pointer = nullptr;
    if (posix_memalign(&pointer, 64, std::max<size_t>(bytes, 64))) throw std::runtime_error("allocation failed");
    return pointer;
}
static size_t file_size(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    std::fseek(file, 0, SEEK_END);
    size_t size = std::ftell(file);
    std::fclose(file);
    return size;
}
// Parallel pread so each thread first-touches the pages it reads (spreads pages over NUMA nodes).
static void parallel_read(const std::string& path, size_t offset, size_t bytes, void* destination) {
    int descriptor = open(path.c_str(), O_RDONLY);
    if (descriptor < 0) throw std::runtime_error("cannot open " + path);
    const size_t piece = 64ull << 20;
    const long long pieces = static_cast<long long>((bytes + piece - 1) / piece);
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(static)
    for (long long p = 0; p < pieces; ++p) {
        size_t begin = static_cast<size_t>(p) * piece, length = std::min(piece, bytes - begin);
        char* target = static_cast<char*>(destination) + begin;
        size_t done = 0;
        while (done < length) {
            ssize_t got = pread(descriptor, target + done, length - done, offset + begin + done);
            if (got <= 0) { failed = true; break; }
            done += got;
        }
    }
    close(descriptor);
    if (failed) throw std::runtime_error("read failed " + path);
}
template <typename T>
static std::vector<T> read_raw(const std::string& path) {
    size_t bytes = file_size(path);
    std::vector<T> values(bytes / sizeof(T));
    FILE* file = std::fopen(path.c_str(), "rb");
    if (std::fread(values.data(), 1, bytes, file) != bytes) throw std::runtime_error("short read " + path);
    std::fclose(file);
    return values;
}
struct FloatMatrix {
    long long rows = 0;
    int columns = 0;
    float* data = nullptr;
    const float* row(long long r) const { return data + static_cast<size_t>(r) * columns; }
};
static FloatMatrix load_fbin(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    int32_t header[2];
    if (std::fread(header, sizeof(int32_t), 2, file) != 2) throw std::runtime_error("bad header " + path);
    std::fclose(file);
    FloatMatrix matrix;
    matrix.rows = header[0];
    matrix.columns = header[1];
    size_t bytes = static_cast<size_t>(matrix.rows) * matrix.columns * sizeof(float);
    matrix.data = static_cast<float*>(allocate_aligned(bytes));
    parallel_read(path, 8, bytes, matrix.data);
    return matrix;
}

// ---------------------------------------------------------------- scoring kernels
// Chamfer distance of one passage: for each base vector, 32 squared distances via ||q||^2 + ||x||^2 - 2 q.x
// (query transposed to [dimension][32] so the inner loop is two 16-lane FMAs), min over vectors, sqrt, mean over j.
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

// ---------------------------------------------------------------- data set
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

static void build_certificate_index(const Dataset& data, const std::string& pca_mean_path,
                                    const std::string& pca_components_path, const std::string& centroids_path,
                                    const std::string& assignment_path, CertificateIndex& index) {
    auto start = Clock::now();
    std::vector<float> mean_float = read_raw<float>(pca_mean_path);
    std::vector<float> components_float = read_raw<float>(pca_components_path);  // [128 dims][128 components]
    if (mean_float.size() != kDimension || components_float.size() != kDimension * kDimension)
        throw std::runtime_error("bad PCA files");
    index.mean.assign(mean_float.begin(), mean_float.end());
    // Modified Gram-Schmidt on the first 64 columns, in double.
    std::vector<double> columns(static_cast<size_t>(kProjectedDimensions) * kDimension);  // [component][dim]
    for (int c = 0; c < kProjectedDimensions; ++c) {
        double* column = columns.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) column[d] = components_float[static_cast<size_t>(d) * kDimension + c];
        for (int previous = 0; previous < c; ++previous) {
            const double* other = columns.data() + static_cast<size_t>(previous) * kDimension;
            double dot = 0;
            for (int d = 0; d < kDimension; ++d) dot += column[d] * other[d];
            for (int d = 0; d < kDimension; ++d) column[d] -= dot * other[d];
        }
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) norm += column[d] * column[d];
        norm = std::sqrt(norm);
        for (int d = 0; d < kDimension; ++d) column[d] /= norm;
    }
    index.components.resize(static_cast<size_t>(kDimension) * kProjectedDimensions);
    for (int c = 0; c < kProjectedDimensions; ++c)
        for (int d = 0; d < kDimension; ++d)
            index.components[static_cast<size_t>(d) * kProjectedDimensions + c] = columns[static_cast<size_t>(c) * kDimension + d];

    index.centroids = read_raw<float>(centroids_path);
    index.cluster_count = static_cast<int>(index.centroids.size() / kDimension);
    std::vector<int32_t> assignment = read_raw<int32_t>(assignment_path);
    const long long n = data.base.rows;
    if (static_cast<long long>(assignment.size()) != n) throw std::runtime_error("assignment size mismatch");
    const int clusters = index.cluster_count;
    std::vector<long long> cluster_size(clusters, 0);
    for (long long r = 0; r < n; ++r) ++cluster_size[assignment[r]];
    index.cluster_first_block.assign(clusters + 1, 0);
    for (int c = 0; c < clusters; ++c)
        index.cluster_first_block[c + 1] = index.cluster_first_block[c] + (cluster_size[c] + kLanes - 1) / kLanes;
    index.block_count = index.cluster_first_block[clusters];
    const long long lanes = index.block_count * kLanes;
    std::vector<long long> cursor(clusters);
    for (int c = 0; c < clusters; ++c) cursor[c] = index.cluster_first_block[c] * kLanes;
    std::vector<int> lane_of_row_order(lanes, -1);
    for (long long r = 0; r < n; ++r) lane_of_row_order[cursor[assignment[r]]++] = static_cast<int>(r);

    for (int level = 0; level < kLevels; ++level) {
        index.level_coordinates[level] = static_cast<float*>(allocate_aligned(lanes * kLevelDimensions * sizeof(float)));
        index.level_beyond[level] = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    }
    index.ring_radius = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    index.lane_row = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    index.lane_passage = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    std::vector<double> cluster_radius_double(clusters, 0.0);

#pragma omp parallel for schedule(dynamic, 64)
        for (int c = 0; c < clusters; ++c) {
            const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
            for (long long block = index.cluster_first_block[c]; block < index.cluster_first_block[c + 1]; ++block) {
                for (int lane = 0; lane < kLanes; ++lane) {
                    const long long slot = block * kLanes + lane;
                    const int row = lane_of_row_order[slot];
                    index.lane_row[slot] = row;
                    if (row < 0) {
                        index.lane_passage[slot] = -1;
                        index.ring_radius[slot] = kPaddingBeyond;
                        for (int level = 0; level < kLevels; ++level) {
                            index.level_beyond[level][slot] = kPaddingBeyond;
                            for (int d = 0; d < kLevelDimensions; ++d)
                                index.level_coordinates[level][(block * kLevelDimensions + d) * kLanes + lane] = 0.0f;
                        }
                        continue;
                    }
                    index.lane_passage[slot] = data.row_to_passage[row];
                    const float* x = data.base.row(row);
                    double centered[kDimension], centered_squared = 0, ring_squared = 0;
                    for (int d = 0; d < kDimension; ++d) {
                        centered[d] = static_cast<double>(x[d]) - index.mean[d];
                        centered_squared += centered[d] * centered[d];
                        double difference = static_cast<double>(x[d]) - centroid[d];
                        ring_squared += difference * difference;
                    }
                    double ring = std::sqrt(ring_squared);
                    index.ring_radius[slot] = static_cast<float>(ring);
                    cluster_radius_double[c] = std::max(cluster_radius_double[c], ring);
                    double projected[kProjectedDimensions] = {};
                    for (int d = 0; d < kDimension; ++d) {
                        const double* component_row = index.components.data() + static_cast<size_t>(d) * kProjectedDimensions;
                        for (int p = 0; p < kProjectedDimensions; ++p) projected[p] += centered[d] * component_row[p];
                    }
                    double prefix_squared = 0;
                    for (int level = 0; level < kLevels; ++level) {
                        for (int d = 0; d < kLevelDimensions; ++d) {
                            double value = projected[level * kLevelDimensions + d];
                            prefix_squared += value * value;
                            index.level_coordinates[level][(block * kLevelDimensions + d) * kLanes + lane] = static_cast<float>(value);
                        }
                        index.level_beyond[level][slot] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
                    }
                }
            }
        }
    index.cluster_radius.resize(clusters);
    for (int c = 0; c < clusters; ++c)
        index.cluster_radius[c] = std::nextafter(static_cast<float>(cluster_radius_double[c]) * (1.0f + 1e-6f), INFINITY);
    std::printf("certificate index: %d clusters, %lld blocks (%.2f%% padding), built in %.1f s\n", clusters,
                index.block_count, 100.0 * (lanes - n) / n, milliseconds_since(start) / 1000.0);
}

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

static std::vector<double> orthonormal_pca_basis(const std::vector<float>& components_float, int component_count) {
    std::vector<double> columns(static_cast<size_t>(component_count) * kDimension);  // [component][dim]
    for (int c = 0; c < component_count; ++c) {
        double* column = columns.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) column[d] = components_float[static_cast<size_t>(d) * kDimension + c];
        for (int pass = 0; pass < 2; ++pass)  // re-orthogonalize twice
            for (int previous = 0; previous < c; ++previous) {
                const double* other = columns.data() + static_cast<size_t>(previous) * kDimension;
                double dot = 0;
                for (int d = 0; d < kDimension; ++d) dot += column[d] * other[d];
                for (int d = 0; d < kDimension; ++d) column[d] -= dot * other[d];
            }
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) norm += column[d] * column[d];
        norm = std::sqrt(norm);
        for (int d = 0; d < kDimension; ++d) column[d] /= norm;
    }
    std::vector<double> basis(static_cast<size_t>(kDimension) * component_count);  // [dim][component]
    for (int c = 0; c < component_count; ++c)
        for (int d = 0; d < kDimension; ++d) basis[static_cast<size_t>(d) * component_count + c] = columns[static_cast<size_t>(c) * kDimension + d];
    return basis;
}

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

static void build_int8_certificate_index(const Dataset& data, const std::string& pca_mean_path,
                                         const std::string& pca_components_path, const std::string& centroids_path,
                                         const std::string& assignment_path, double clip_deviations, Int8CertificateIndex& index,
                                         int bits_per_dim = 8) {
    auto start = Clock::now();
    std::vector<float> mean_float = read_raw<float>(pca_mean_path);
    index.mean.assign(mean_float.begin(), mean_float.end());
    index.basis = orthonormal_pca_basis(read_raw<float>(pca_components_path), kDimension);
    const long long n = data.base.rows;
    // Per-coordinate standard deviation from every 37th vector; step = clip_deviations * std / 127.
    std::vector<double> variance(kDimension, 0.0);
    long long sampled = 0;
#pragma omp parallel
    {
        std::vector<double> local(kDimension, 0.0);
        long long local_count = 0;
        double projected[kDimension], centered_squared;
#pragma omp for schedule(static)
        for (long long r = 0; r < n; r += 37) {
            project_full(index, data.base.row(r), projected, centered_squared);
            for (int c = 0; c < kDimension; ++c) local[c] += projected[c] * projected[c];
            ++local_count;
        }
#pragma omp critical
        {
            for (int c = 0; c < kDimension; ++c) variance[c] += local[c];
            sampled += local_count;
        }
    }
    const double quant_limit = (bits_per_dim == 4) ? 7.0 : 127.0;
    for (int c = 0; c < kDimension; ++c)
        index.step[c] = static_cast<float>(clip_deviations * std::sqrt(variance[c] / sampled) / quant_limit);

    index.centroids = read_raw<float>(centroids_path);
    index.cluster_count = static_cast<int>(index.centroids.size() / kDimension);
    std::vector<int32_t> assignment = read_raw<int32_t>(assignment_path);
    if (static_cast<long long>(assignment.size()) != n) throw std::runtime_error("assignment size mismatch");
    const int clusters = index.cluster_count;
    std::vector<long long> cluster_size(clusters, 0);
    for (long long r = 0; r < n; ++r) ++cluster_size[assignment[r]];
    index.cluster_first_block.assign(clusters + 1, 0);
    for (int c = 0; c < clusters; ++c)
        index.cluster_first_block[c + 1] = index.cluster_first_block[c] + (cluster_size[c] + kLanes - 1) / kLanes;
    index.block_count = index.cluster_first_block[clusters];
    const long long lanes = index.block_count * kLanes;
    std::vector<long long> cursor(clusters);
    for (int c = 0; c < clusters; ++c) cursor[c] = index.cluster_first_block[c] * kLanes;
    std::vector<int> row_of_slot(lanes, -1);
    for (long long r = 0; r < n; ++r) row_of_slot[cursor[assignment[r]]++] = static_cast<int>(r);

    index.codes = static_cast<int8_t*>(allocate_aligned(lanes * kDimension));
    index.beyond = static_cast<float*>(allocate_aligned(lanes * kInt8Levels * sizeof(float)));
    index.error = static_cast<float*>(allocate_aligned(lanes * kInt8Levels * sizeof(float)));
    index.ring_radius = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    index.lane_row = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    index.lane_passage = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    std::vector<double> cluster_radius_double(clusters, 0.0);
    double clipped_fraction_sum = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : clipped_fraction_sum)
    for (int c = 0; c < clusters; ++c) {
        const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
        for (long long block = index.cluster_first_block[c]; block < index.cluster_first_block[c + 1]; ++block) {
            int8_t* block_codes = index.codes + block * kDimension * kLanes;
            float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
            float* block_error = index.error + block * kInt8Levels * kLanes;
            for (int lane = 0; lane < kLanes; ++lane) {
                const long long slot = block * kLanes + lane;
                const int row = row_of_slot[slot];
                index.lane_row[slot] = row;
                if (row < 0) {  // padding: beyond far from any query, never survives
                    index.lane_passage[slot] = -1;
                    index.ring_radius[slot] = 0;
                    for (int level = 0; level < kInt8Levels; ++level) {
                        block_beyond[level * kLanes + lane] = kPaddingBeyond;
                        block_error[level * kLanes + lane] = 0;
                    }
                    for (int d = 0; d < kDimension; ++d) block_codes[d * kLanes + lane] = 0;
                    continue;
                }
                index.lane_passage[slot] = data.row_to_passage[row];
                const float* x = data.base.row(row);
                double ring_squared = 0;
                for (int d = 0; d < kDimension; ++d) {
                    double difference = static_cast<double>(x[d]) - centroid[d];
                    ring_squared += difference * difference;
                }
                double ring = std::sqrt(ring_squared);
                index.ring_radius[slot] = static_cast<float>(ring);
                cluster_radius_double[c] = std::max(cluster_radius_double[c], ring);
                double projected[kDimension], centered_squared;
                project_full(index, x, projected, centered_squared);
                double prefix_squared = 0, error_squared = 0;
                int clipped = 0;
                for (int level = 0; level < kInt8Levels; ++level) {
                    for (int dd = 0; dd < kLevelDimensions; ++dd) {
                        const int d = level * kLevelDimensions + dd;
                        double scaled = std::nearbyint(projected[d] / index.step[d]);
                        if (std::fabs(scaled) > quant_limit) ++clipped;
                        const int code = static_cast<int>(std::max(-quant_limit, std::min(quant_limit, scaled)));
                        block_codes[d * kLanes + lane] = static_cast<int8_t>(code);
                        const float decoded = static_cast<float>(code) * index.step[d];  // same float op as the kernel
                        const double residual = projected[d] - decoded;
                        error_squared += residual * residual;
                        prefix_squared += projected[d] * projected[d];
                    }
                    block_beyond[level * kLanes + lane] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
                    block_error[level * kLanes + lane] =
                        std::nextafter(static_cast<float>(std::sqrt(error_squared) * (1.0 + 1e-6)), INFINITY);
                }
                clipped_fraction_sum += static_cast<double>(clipped) / kDimension;
            }
        }
    }
    index.cluster_radius.resize(clusters);
    for (int c = 0; c < clusters; ++c)
        index.cluster_radius[c] = std::nextafter(static_cast<float>(cluster_radius_double[c]) * (1.0f + 1e-6f), INFINITY);
    std::printf("int8 certificate index: %d clusters, %lld blocks, clip %.1f std (clipped coordinates %.4f%%), built in %.1f s\n",
                clusters, index.block_count, clip_deviations, 100.0 * clipped_fraction_sum / n, milliseconds_since(start) / 1000.0);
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
    std::array<int, kPqSubspaces> subspace_order{};  // variance-ordered for progressive bound test
};

// Index of the nearest of 256 centroids (4-dim) to point; codebook_soa_subspace = [4][256].
static inline int pq_nearest_centroid(const float* codebook_soa_subspace, const float* point) {
    const __m512 p0 = _mm512_set1_ps(point[0]), p1 = _mm512_set1_ps(point[1]), p2 = _mm512_set1_ps(point[2]),
                 p3 = _mm512_set1_ps(point[3]);
    __m512 best_distance = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512i best_index = _mm512_setzero_si512();
    __m512i centroid_index = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i sixteen = _mm512_set1_epi32(16);
    for (int block = 0; block < kPqCentroids / kLanes; ++block) {
        const float* base = codebook_soa_subspace + block * kLanes;
        __m512 difference = _mm512_sub_ps(_mm512_loadu_ps(base), p0);
        __m512 distance = _mm512_mul_ps(difference, difference);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + kPqCentroids), p1);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + 2 * kPqCentroids), p2);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + 3 * kPqCentroids), p3);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        const __mmask16 better = _mm512_cmp_ps_mask(distance, best_distance, _CMP_LT_OQ);
        best_distance = _mm512_mask_mov_ps(best_distance, better, distance);
        best_index = _mm512_mask_mov_epi32(best_index, better, centroid_index);
        centroid_index = _mm512_add_epi32(centroid_index, sixteen);
    }
    const float minimum = _mm512_reduce_min_ps(best_distance);
    const __mmask16 at_minimum = _mm512_cmp_ps_mask(best_distance, _mm512_set1_ps(minimum), _CMP_EQ_OQ);
    alignas(64) int indices[kLanes];
    _mm512_store_si512(indices, best_index);
    return indices[__builtin_ctz(static_cast<unsigned>(at_minimum))];
}

static void build_pq32_index(const Dataset& data, int training_sample_size, int iterations, Pq32Index& index) {
    auto start = Clock::now();
    const long long n = data.base.rows;
    index.vector_count = n;
    // Random sample (with replacement; duplicates negligible), fixed seed.
    std::vector<long long> sample_rows(std::min<long long>(training_sample_size, n));
    {
        uint64_t state = 0x9E3779B97F4A7C15ull ^ 2;
        for (auto& row : sample_rows) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;  // xorshift64
            row = static_cast<long long>(state % static_cast<uint64_t>(n));
        }
    }
    const long long sample_count = static_cast<long long>(sample_rows.size());
    // Variance order of the 32 subspaces, estimated on the PQ training sample.
    {
        std::vector<double> sum(kDimension, 0.0), sum_squared(kDimension, 0.0);
        for (long long sample_row : sample_rows) {
            const float* x = data.base.row(sample_row);
            for (int d = 0; d < kDimension; ++d) {
                const double value = x[d];
                sum[d] += value;
                sum_squared[d] += value * value;
            }
        }
        std::array<double, kPqSubspaces> variance{};
        for (int s = 0; s < kPqSubspaces; ++s) {
            double value = 0.0;
            for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                const int dimension = s * kPqSubspaceDimensions + d;
                const double mean = sum[dimension] / sample_count;
                value += sum_squared[dimension] / sample_count - mean * mean;
            }
            variance[s] = value;
        }
        std::iota(index.subspace_order.begin(), index.subspace_order.end(), 0);
        std::sort(index.subspace_order.begin(), index.subspace_order.end(),
                  [&](int a, int b) { return variance[a] > variance[b]; });
    }
    index.codebook_soa.assign(static_cast<size_t>(kPqSubspaces) * kPqSubspaceDimensions * kPqCentroids, 0.f);
    // Initial centroids: 256 distinct sample points (first 256 of the random sample), per subspace.
    for (int s = 0; s < kPqSubspaces; ++s)
        for (int c = 0; c < kPqCentroids; ++c) {
            const float* x = data.base.row(sample_rows[(static_cast<long long>(c) * 7919 + s * 104729) % sample_count]);
            for (int d = 0; d < kPqSubspaceDimensions; ++d)
                index.codebook_soa[(static_cast<size_t>(s) * kPqSubspaceDimensions + d) * kPqCentroids + c] = x[s * kPqSubspaceDimensions + d];
        }
    const int threads = omp_get_max_threads();
    const size_t accumulator_size = static_cast<size_t>(kPqSubspaces) * kPqCentroids * (kPqSubspaceDimensions + 1);
    std::vector<std::vector<double>> thread_accumulators(threads, std::vector<double>(accumulator_size));
    for (int iteration = 0; iteration < iterations; ++iteration) {
#pragma omp parallel
        {
            std::vector<double>& accumulator = thread_accumulators[omp_get_thread_num()];
            std::fill(accumulator.begin(), accumulator.end(), 0.0);
#pragma omp for schedule(static)
            for (long long i = 0; i < sample_count; ++i) {
                const float* x = data.base.row(sample_rows[i]);
                for (int s = 0; s < kPqSubspaces; ++s) {
                    const float* point = x + s * kPqSubspaceDimensions;
                    const int c = pq_nearest_centroid(index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids, point);
                    double* slot = accumulator.data() + (static_cast<size_t>(s) * kPqCentroids + c) * (kPqSubspaceDimensions + 1);
                    for (int d = 0; d < kPqSubspaceDimensions; ++d) slot[d] += point[d];
                    slot[kPqSubspaceDimensions] += 1.0;
                }
            }
        }
#pragma omp parallel for schedule(static)
        for (int sc = 0; sc < kPqSubspaces * kPqCentroids; ++sc) {
            double sum[kPqSubspaceDimensions + 1] = {};
            for (int t = 0; t < threads; ++t)
                for (int d = 0; d <= kPqSubspaceDimensions; ++d)
                    sum[d] += thread_accumulators[t][static_cast<size_t>(sc) * (kPqSubspaceDimensions + 1) + d];
            if (sum[kPqSubspaceDimensions] == 0) continue;  // empty cluster keeps its centroid
            const int s = sc / kPqCentroids, c = sc % kPqCentroids;
            for (int d = 0; d < kPqSubspaceDimensions; ++d)
                index.codebook_soa[(static_cast<size_t>(s) * kPqSubspaceDimensions + d) * kPqCentroids + c] =
                    static_cast<float>(sum[d] / sum[kPqSubspaceDimensions]);
        }
    }
    const double training_seconds = milliseconds_since(start) / 1000.0;
    // Encode all vectors; e_v in double.
    index.codes = static_cast<uint8_t*>(allocate_aligned(static_cast<size_t>(n) * kPqSubspaces));
    index.reconstruction_error = static_cast<float*>(allocate_aligned(static_cast<size_t>(n) * sizeof(float)));
    double error_sum = 0;
#pragma omp parallel for schedule(static) reduction(+ : error_sum)
    for (long long r = 0; r < n; ++r) {
        const float* x = data.base.row(r);
        uint8_t* code = index.codes + static_cast<size_t>(r) * kPqSubspaces;
        double error_squared = 0;
        for (int s = 0; s < kPqSubspaces; ++s) {
            const float* soa = index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids;
            const int c = pq_nearest_centroid(soa, x + s * kPqSubspaceDimensions);
            code[s] = static_cast<uint8_t>(c);
            for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                const double residual = static_cast<double>(x[s * kPqSubspaceDimensions + d]) - soa[d * kPqCentroids + c];
                error_squared += residual * residual;
            }
        }
        const double error = std::sqrt(error_squared);
        index.reconstruction_error[r] = static_cast<float>(error);
        error_sum += error;
    }
    std::printf("PQ32 index: trained on %lld vectors x %d iterations in %.1f s, encoded %lld vectors in %.1f s, mean e_v %.4f\n",
                sample_count, iterations, training_seconds, n, milliseconds_since(start) / 1000.0 - training_seconds, error_sum / n);
}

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

class ChamferSearcher {
   public:
    ChamferSearcher(const Dataset& data, hnswlib::HierarchicalNSW<float>* hnsw, const CertificateIndex* certificate,
                    const Int8CertificateIndex* int8_certificate, const Int8CertificateIndex* int4_certificate,
                    const Pq32Index* pq32_index)
        : data_(data), hnsw_(hnsw), certificate_(certificate), int8_certificate_(int8_certificate), int4_certificate_(int4_certificate),
          pq32_index_(pq32_index),
          scored_stamp_(data.passage_count, 0),
          missed_stamp_(data.passage_count, 0), first_seen_row_(data.passage_count, 0), passage_score_(data.passage_count, 0.f) {}

    QueryResult flat_scan(int query_index, int k) {
        QueryResult result;
        auto start = Clock::now();
        prepare_query(data_, nullptr, query_index, query_);
        std::vector<float>& scores = passage_score_;
#pragma omp parallel for schedule(dynamic, 256)
        for (int p = 0; p < data_.passage_count; ++p)
            scores[p] = chamfer_score(query_, data_.base, data_.base_squared_norms.data(), data_.passage_offsets[p],
                                      data_.passage_offsets[p + 1]);
        TopKHeap heap(k);
        for (int p = 0; p < data_.passage_count; ++p) heap.push(scores[p], p);
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        result.passages_scored = data_.passage_count;
        result.work.scoring = static_cast<double>(kQueryVectors) * data_.base.rows;
        return result;
    }

    // Step 1 (hnsw_ta). With certify = true, then step 2 (hnsw_ta_pca64_cascade_m0).
    // certificate_kind: 0 = none (hnsw_ta), 1 = hnsw_ta_pca64_cascade_m0, 2 = hnsw_ta_pca128_int8_cascade_m0,
    //                   3 = hnsw_ta_pq32_m0 (paper's PQ32 lower-bound pass over all vectors).
    QueryResult hnsw_ta(int query_index, int k, const SearchOptions& options, int certificate_kind) {
        const bool certify = certificate_kind != 0;
        QueryResult result;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, certificate_kind == 1 ? certificate_ : nullptr, query_index, query_);
        if (certificate_kind == 2 || certificate_kind == 13 || (certificate_kind >= 7 && certificate_kind <= 12))
            prepare_query_int8(*int8_certificate_, query_);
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
            std::vector<int> missed;
            if (certificate_kind == 1) missed = certificate_pass(radii, result);
            else if (certificate_kind == 2) missed = int8_certificate_pass(radii, result, *int8_certificate_);
            else if (certificate_kind >= 7 && certificate_kind <= 12)
                missed = int8_certificate_pass(radii, result, *int8_certificate_, certificate_kind - 6);
            else if (certificate_kind == 13) missed = int8_certificate_pass(radii, result, *int4_certificate_, 3);
            else if (certificate_kind == 3) missed = pq32_certificate_pass(radii, result);
            else if (certificate_kind == 4) missed = pq32_certificate_pass_v2(radii, result, true, false);
            else if (certificate_kind == 5) missed = pq32_certificate_pass_v2(radii, result, false, true);
            else missed = pq32_certificate_pass_v2(radii, result, true, true);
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
    std::vector<int> int8_certificate_pass(const std::vector<float>& radii, QueryResult& result,
                                           const Int8CertificateIndex& index, int max_level = kInt8Levels - 1) {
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
                        for (int level = 1; level <= max_level && mask; ++level) {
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

    std::vector<int> certificate_pass(const std::vector<float>& radii, QueryResult& result) {
        const CertificateIndex& index = *certificate_;
        const int clusters = index.cluster_count;
        alignas(64) float radius_squared[kQueryVectors], include_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            radius_squared[j] = radii[j] * radii[j];
            include_squared[j] = radius_squared[j] * (1.0f + 1e-5f) + 1e-6f;  // keep borderline vectors
        }
        cluster_distance_.resize(static_cast<size_t>(clusters) * kQueryVectors);
        const int threads = omp_get_max_threads();
        std::vector<std::vector<int>> thread_missed(threads);
        std::vector<std::array<double, kLevels + 2>> thread_counts(threads);
        long long skipped_pairs = 0;
#pragma omp parallel reduction(+ : skipped_pairs)
        {
            const int thread = omp_get_thread_num();
            auto& counts = thread_counts[thread];
            counts.fill(0.0);
            auto& missed = thread_missed[thread];
            missed.clear();
#pragma omp for schedule(dynamic, 16)
            for (int c = 0; c < clusters; ++c) {
                const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
                float* distances = cluster_distance_.data() + static_cast<size_t>(c) * kQueryVectors;
                int active[kQueryVectors], active_count = 0;
                for (int j = 0; j < kQueryVectors; ++j) {
                    distances[j] = std::sqrt(squared_distance(query_.vectors[j], centroid));
                    const float gap = distances[j] - index.cluster_radius[c];
                    if (!(gap > 0 && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active[active_count++] = j;
                }
                const long long first = index.cluster_first_block[c], end = index.cluster_first_block[c + 1];
                skipped_pairs += static_cast<long long>(kQueryVectors - active_count) * (end - first) * kLanes;
                for (long long block = first; block < end; ++block) {
                    const long long slot0 = block * kLanes;
                    for (int a = 0; a < active_count; ++a) {
                        const int j = active[a];
                        const float* qp = query_.projected[j];
                        alignas(64) float prefix[kLanes], bound[kLanes];
                        const float centroid_distance = distances[j];
                        // Level 0: ring bound and PCA-16 bound.
                        {
                            const float* coordinates = index.level_coordinates[0] + block * kLevelDimensions * kLanes;
                            const float* beyond = index.level_beyond[0] + slot0;
                            const float* ring = index.ring_radius + slot0;
                            const float query_beyond = query_.beyond[j][0];
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) prefix[lane] = 0.f;
                            for (int d = 0; d < kLevelDimensions; ++d) {
                                const float q = qp[d];
#pragma omp simd
                                for (int lane = 0; lane < kLanes; ++lane) {
                                    float difference = coordinates[d * kLanes + lane] - q;
                                    prefix[lane] += difference * difference;
                                }
                            }
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) {
                                float gap = query_beyond - beyond[lane];
                                float ring_gap = centroid_distance - ring[lane];
                                bound[lane] = std::max(prefix[lane] + gap * gap, ring_gap * ring_gap);
                            }
                        }
                        counts[0] += kLanes;
                        unsigned mask = 0;
                        for (int lane = 0; lane < kLanes; ++lane)
                            if (bound[lane] * (1.0f - 1e-4f) - 1e-6f < radius_squared[j]) mask |= 1u << lane;
                        for (int level = 1; level < kLevels && mask; ++level) {
                            const float* coordinates = index.level_coordinates[level] + block * kLevelDimensions * kLanes;
                            const float* beyond = index.level_beyond[level] + slot0;
                            const float query_beyond = query_.beyond[j][level];
                            for (int d = 0; d < kLevelDimensions; ++d) {
                                const float q = qp[level * kLevelDimensions + d];
#pragma omp simd
                                for (int lane = 0; lane < kLanes; ++lane) {
                                    float difference = coordinates[d * kLanes + lane] - q;
                                    prefix[lane] += difference * difference;
                                }
                            }
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) {
                                float gap = query_beyond - beyond[lane];
                                bound[lane] = prefix[lane] + gap * gap;
                            }
                            counts[level] += kLanes;
                            unsigned next = 0;
                            for (int lane = 0; lane < kLanes; ++lane)
                                if ((mask >> lane & 1u) && bound[lane] * (1.0f - 1e-4f) - 1e-6f < radius_squared[j]) next |= 1u << lane;
                            mask = next;
                        }
                        while (mask) {
                            const int lane = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const int passage = index.lane_passage[slot0 + lane];
                            if (scored_stamp_[passage] == epoch_ || missed_stamp_[passage] == epoch_) continue;
                            counts[kLevels] += 1;
                            if (squared_distance(query_.vectors[j], data_.base.row(index.lane_row[slot0 + lane])) < include_squared[j]) {
                                missed_stamp_[passage] = epoch_;  // benign race: duplicates removed below
                                missed.push_back(passage);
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
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;  // 16 dims + beyond gap + ring
            for (int level = 1; level < kLevels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
            result.work.exact += counts[kLevels];
            result.certificate_survivors += static_cast<long long>(counts[kLevels]);
        }
        result.clusters_skipped_fraction =
            static_cast<double>(skipped_pairs) / (static_cast<double>(index.block_count) * kLanes * kQueryVectors);
        return all_missed;
    }

    // Experimental PQ32 variants: optional k-means/ring prefilter and progressive (variance-ordered) bound.
    std::vector<int> pq32_certificate_pass_v2(const std::vector<float>& radii, QueryResult& result,
                                              bool use_clusters, bool progressive) {
        const Pq32Index& index = *pq32_index_;
        const long long n = index.vector_count;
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
        for (int j = 0; j < kQueryVectors; ++j)
            include_squared[j] = radii[j] * radii[j] * (1.0f + 1e-5f) + 1e-6f;
        const float* lookup_table = pq_lookup_table_.data();
        const int threads = omp_get_max_threads();
        struct RowState {
            std::vector<int> missed;
            long long survivors = 0;
            long long survivors_unscored = 0;
            long long vectors_with_survivors = 0;
            long long rows_processed = 0;
            long long bound_terms = 0;
            long long skipped_pairs = 0;
        };
        std::vector<RowState> states(threads);
        auto process_row = [&](long long row, uint32_t active_mask, RowState& state) {
            const uint8_t* code = index.codes + static_cast<size_t>(row) * kPqSubspaces;
            const float* x = data_.base.row(row);
            const float error = index.reconstruction_error[row];
            const int passage = data_.row_to_passage[row];
            uint32_t hits = 0;
            bool any_survivor = false;
            ++state.rows_processed;
            for (int j = 0; j < kQueryVectors; ++j) {
                if (!(active_mask & (1u << j))) continue;
                float partial = 0.f;
                int processed = 0;
                bool pruned = false;
                if (progressive) {
                    for (int position = 0; position < kPqSubspaces; ++position) {
                        const int s = index.subspace_order[position];
                        const float* entry = lookup_table + (static_cast<size_t>(s) * kPqCentroids + code[s]) * kQueryVectors;
                        partial += entry[j];
                        ++processed;
                        float lower = std::sqrt(partial) - error;
                        if (lower < 0.f) lower = 0.f;
                        if (lower * (1.0f - 1e-5f) - 1e-6f >= radii[j]) { pruned = true; break; }
                    }
                    state.bound_terms += processed + 2;
                } else {
                    for (int s = 0; s < kPqSubspaces; ++s) {
                        const float* entry = lookup_table + (static_cast<size_t>(s) * kPqCentroids + code[s]) * kQueryVectors;
                        partial += entry[j];
                    }
                    processed = kPqSubspaces;
                    state.bound_terms += processed + 2;
                }
                if (pruned) continue;
                const float reconstruction = std::sqrt(partial);
                const float bound = std::fabs(reconstruction - error);
                if (bound * (1.0f - 1e-5f) - 1e-6f < radii[j]) {
                    ++state.survivors;
                    any_survivor = true;
                    if (scored_stamp_[passage] != epoch_) ++state.survivors_unscored;
                    if (squared_distance(query_.vectors[j], x) < include_squared[j]) hits |= 1u << j;
                }
            }
            if (any_survivor) ++state.vectors_with_survivors;
            if (hits && scored_stamp_[passage] != epoch_ && missed_stamp_[passage] != epoch_) {
                missed_stamp_[passage] = epoch_;
                state.missed.push_back(passage);
            }
        };
        if (use_clusters) {
            const Int8CertificateIndex& clusters_index = *int8_certificate_;
            const int cluster_count = clusters_index.cluster_count;
#pragma omp parallel
            {
                RowState& state = states[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 16)
                for (int c = 0; c < cluster_count; ++c) {
                    const float* centroid = clusters_index.centroids.data() + static_cast<size_t>(c) * kDimension;
                    uint32_t active_mask = 0;
                    for (int j = 0; j < kQueryVectors; ++j) {
                        const float centroid_distance = std::sqrt(squared_distance(query_.vectors[j], centroid));
                        const float gap = centroid_distance - clusters_index.cluster_radius[c];
                        if (!(gap > 0.f && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active_mask |= 1u << j;
                    }
                    const long long first = clusters_index.cluster_first_block[c];
                    const long long end = clusters_index.cluster_first_block[c + 1];
                    state.skipped_pairs += static_cast<long long>(kQueryVectors - __builtin_popcount(active_mask)) * (end - first) * kLanes;
                    if (active_mask == 0) continue;
                    for (long long block = first; block < end; ++block) {
                        for (int lane = 0; lane < kLanes; ++lane) {
                            const long long slot = block * kLanes + lane;
                            const int row = clusters_index.lane_row[slot];
                            if (row < 0) continue;
                            process_row(row, active_mask, state);
                        }
                    }
                }
            }
        } else {
#pragma omp parallel
            {
                RowState& state = states[omp_get_thread_num()];
                const uint32_t all_queries = 0xFFFFFFFFu;
#pragma omp for schedule(dynamic, 64)
                for (long long row = 0; row < n; ++row) process_row(row, all_queries, state);
            }
        }
        long long survivors = 0, survivors_unscored = 0, vectors_with_survivors = 0, rows_processed = 0;
        long long bound_terms = 0, skipped_pairs = 0;
        std::vector<int> all_missed;
        for (auto& state : states) {
            survivors += state.survivors;
            survivors_unscored += state.survivors_unscored;
            vectors_with_survivors += state.vectors_with_survivors;
            rows_processed += state.rows_processed;
            bound_terms += state.bound_terms;
            skipped_pairs += state.skipped_pairs;
            all_missed.insert(all_missed.end(), state.missed.begin(), state.missed.end());
        }
        std::sort(all_missed.begin(), all_missed.end());
        all_missed.erase(std::unique(all_missed.begin(), all_missed.end()), all_missed.end());
        result.work.level[0] = static_cast<double>(bound_terms) / kDimension;
        result.work.cluster_bounds = use_clusters ? static_cast<double>(int8_certificate_->cluster_count) * kQueryVectors : 0.0;
        result.work.exact = static_cast<double>(survivors);
        result.certificate_survivors = survivors;
        result.pq_survivors_in_unscored_passages = survivors_unscored;
        result.certificate_bytes = static_cast<double>(rows_processed) * (kPqSubspaces + sizeof(float)) +
                                   static_cast<double>(vectors_with_survivors) * kDimension * sizeof(float);
        if (use_clusters) {
            const Int8CertificateIndex& clusters_index = *int8_certificate_;
            result.clusters_skipped_fraction =
                static_cast<double>(skipped_pairs) /
                (static_cast<double>(clusters_index.block_count) * kLanes * kQueryVectors);
        }
        return all_missed;
    }

    const Dataset& data_;
    hnswlib::HierarchicalNSW<float>* hnsw_;
    const CertificateIndex* certificate_;
    const Int8CertificateIndex* int8_certificate_;
    const Int8CertificateIndex* int4_certificate_;
    const Pq32Index* pq32_index_;
    PreparedQuery query_;
    std::vector<float> pq_lookup_table_;  // [32 subspaces][256 centroids][32 query vectors]
    int epoch_ = 0;
    std::vector<int> scored_stamp_, missed_stamp_, first_seen_row_;
    std::vector<float> passage_score_;
    std::vector<float> cluster_distance_;
};

// ---------------------------------------------------------------- main
static std::vector<int> parse_integers(const std::string& text) {
    std::vector<int> values;
    size_t start = 0;
    while (start < text.size()) {
        size_t comma = text.find(',', start);
        if (comma == std::string::npos) comma = text.size();
        values.push_back(std::stoi(text.substr(start, comma - start)));
        start = comma + 1;
    }
    return values;
}
static std::vector<std::string> parse_strings(const std::string& text) {
    std::vector<std::string> values;
    size_t start = 0;
    while (start < text.size()) {
        size_t comma = text.find(',', start);
        if (comma == std::string::npos) comma = text.size();
        values.push_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return values;
}

int main(int argc, char** argv) {
    std::string directory = "/scratch/liming76/lotte_colbert", base_path, queries_path, offsets_path, hnsw_path, pca_mean_path,
                pca_components_path, centroids_path, assignment_path, ground_truth_passages_path, ground_truth_scores_path,
                output_path = "chamfer_results.tsv", methods_text = "flat_scan,hnsw_ta_pca64_cascade_m0", k_text = "10,100";
    SearchOptions options;
    int query_limit = -1, flat_scan_queries = -1, warmup_queries = 20, pq_training_sample = 1000000, pq_iterations = 25;
    double int8_clip_deviations = 6.0;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + argument);
            return argv[++i];
        };
        if (argument == "--directory") directory = next();
        else if (argument == "--base") base_path = next();
        else if (argument == "--queries") queries_path = next();
        else if (argument == "--passage-offsets") offsets_path = next();
        else if (argument == "--hnsw") hnsw_path = next();
        else if (argument == "--pca-mean") pca_mean_path = next();
        else if (argument == "--pca-components") pca_components_path = next();
        else if (argument == "--kmeans-centroids") centroids_path = next();
        else if (argument == "--kmeans-assignment") assignment_path = next();
        else if (argument == "--ground-truth-passages") ground_truth_passages_path = next();
        else if (argument == "--ground-truth-scores") ground_truth_scores_path = next();
        else if (argument == "--output") output_path = next();
        else if (argument == "--methods") methods_text = next();
        else if (argument == "--k") k_text = next();
        else if (argument == "--initial-list") options.initial_list = std::stoi(next());
        else if (argument == "--max-list") options.max_list = std::stoi(next());
        else if (argument == "--ta-row-batch") options.ta_row_batch = std::stoi(next());
        else if (argument == "--queries-limit") query_limit = std::stoi(next());
        else if (argument == "--flat-scan-queries") flat_scan_queries = std::stoi(next());
        else if (argument == "--warmup-queries") warmup_queries = std::stoi(next());
        else if (argument == "--int8-clip") int8_clip_deviations = std::stod(next());
        else if (argument == "--pq-training-sample") pq_training_sample = std::stoi(next());
        else if (argument == "--pq-iterations") pq_iterations = std::stoi(next());
        else throw std::runtime_error("unknown argument " + argument);
    }
    auto default_path = [&](std::string& path, const std::string& name) { if (path.empty()) path = directory + "/" + name; };
    default_path(base_path, "hnsw/lotte_base.fbin");
    default_path(queries_path, "hnsw/lotte_queries.fbin");
    default_path(offsets_path, "bench/passage_offsets.i64");
    default_path(hnsw_path, "hnsw/lotte_hnsw_M16_efc200.bin");
    default_path(pca_mean_path, "bench/pca_mean.f32");
    default_path(pca_components_path, "bench/pca_components.f32");
    default_path(centroids_path, "layout/kmeans65536_centroids.f32");
    default_path(assignment_path, "layout/kmeans65536_assignment.i32");
    default_path(ground_truth_passages_path, "bench/ground_truth_passages_top1000.i32");
    default_path(ground_truth_scores_path, "bench/ground_truth_scores_top1000.f32");
    const std::vector<std::string> methods = parse_strings(methods_text);
    const std::vector<int> k_values = parse_integers(k_text);
    auto uses = [&](const std::string& name) { return std::find(methods.begin(), methods.end(), name) != methods.end(); };

    auto load_start = Clock::now();
    Dataset data;
    data.base = load_fbin(base_path);
    data.queries = load_fbin(queries_path);
    data.query_count = static_cast<int>(data.queries.rows / kQueryVectors);
    data.passage_offsets = read_raw<long long>(offsets_path);
    data.passage_count = static_cast<int>(data.passage_offsets.size()) - 1;
    if (data.passage_offsets.back() != data.base.rows || data.base.columns != kDimension)
        throw std::runtime_error("passage offsets / base mismatch");
    data.row_to_passage.resize(data.base.rows);
    data.base_squared_norms.resize(data.base.rows);
#pragma omp parallel for schedule(static)
    for (int p = 0; p < data.passage_count; ++p)
        for (long long r = data.passage_offsets[p]; r < data.passage_offsets[p + 1]; ++r) {
            data.row_to_passage[r] = p;
            const float* x = data.base.row(r);
            double norm = 0;
            for (int d = 0; d < kDimension; ++d) norm += static_cast<double>(x[d]) * x[d];
            data.base_squared_norms[r] = static_cast<float>(norm);
        }
    std::printf("loaded %lld vectors, %d passages, %d queries in %.1f s (threads %d)\n", data.base.rows, data.passage_count,
                data.query_count, milliseconds_since(load_start) / 1000.0, omp_get_max_threads());
    std::fflush(stdout);

    std::unique_ptr<CountingL2Space> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;
    CertificateIndex certificate;
    const bool needs_hnsw = uses("hnsw_ta") || uses("hnsw_ta_pca64_cascade_m0") || uses("hnsw_ta_pca128_int8_cascade_m0") ||
                            uses("hnsw_ta_pq32_m0") || uses("hnsw_ta_pq32_cluster_m0") || uses("hnsw_ta_pq32_prog_m0") ||
                            uses("hnsw_ta_pq32_both_m0") || uses("hnsw_ta_pca32_int8_cascade_m0") ||
                            uses("hnsw_ta_pca48_int8_cascade_m0") || uses("hnsw_ta_pca64_int8_cascade_m0") ||
                            uses("hnsw_ta_pca80_int8_cascade_m0") || uses("hnsw_ta_pca96_int8_cascade_m0") ||
                            uses("hnsw_ta_pca112_int8_cascade_m0") || uses("hnsw_ta_pca64_int4_cascade_m0");
    if (needs_hnsw) {
        auto hnsw_start = Clock::now();
        space = std::make_unique<CountingL2Space>(kDimension);
        hnsw = std::make_unique<hnswlib::HierarchicalNSW<float>>(space.get(), hnsw_path, false, data.base.rows);
        std::printf("loaded HNSW in %.1f s\n", milliseconds_since(hnsw_start) / 1000.0);
        std::fflush(stdout);
    }
    Int8CertificateIndex int8_certificate;
    if (uses("hnsw_ta_pca128_int8_cascade_m0") || uses("hnsw_ta_pq32_cluster_m0") || uses("hnsw_ta_pq32_both_m0") ||
        uses("hnsw_ta_pca32_int8_cascade_m0") || uses("hnsw_ta_pca48_int8_cascade_m0") ||
        uses("hnsw_ta_pca64_int8_cascade_m0") || uses("hnsw_ta_pca80_int8_cascade_m0") ||
        uses("hnsw_ta_pca96_int8_cascade_m0") || uses("hnsw_ta_pca112_int8_cascade_m0"))
        build_int8_certificate_index(data, pca_mean_path, pca_components_path, centroids_path, assignment_path, int8_clip_deviations,
                                     int8_certificate);
    Int8CertificateIndex int4_certificate;
    if (uses("hnsw_ta_pca64_int4_cascade_m0"))
        build_int8_certificate_index(data, pca_mean_path, pca_components_path, centroids_path, assignment_path, int8_clip_deviations,
                                     int4_certificate, 4);
    if (uses("hnsw_ta_pca64_cascade_m0"))
        build_certificate_index(data, pca_mean_path, pca_components_path, centroids_path, assignment_path, certificate);
    Pq32Index pq32_index;
    if (uses("hnsw_ta_pq32_m0") || uses("hnsw_ta_pq32_cluster_m0") || uses("hnsw_ta_pq32_prog_m0") ||
        uses("hnsw_ta_pq32_both_m0"))
        build_pq32_index(data, pq_training_sample, pq_iterations, pq32_index);
    std::fflush(stdout);

    std::vector<int32_t> ground_truth_passages = read_raw<int32_t>(ground_truth_passages_path);
    std::vector<float> ground_truth_scores = read_raw<float>(ground_truth_scores_path);
    const int ground_truth_depth = static_cast<int>(ground_truth_scores.size() / data.query_count);

    const int queries_to_run = query_limit > 0 ? std::min(query_limit, data.query_count) : data.query_count;
    ChamferSearcher searcher(data, hnsw.get(), &certificate, &int8_certificate, &int4_certificate, &pq32_index);
    auto certificate_kind_of = [](const std::string& method) {
        if (method == "hnsw_ta_pca64_cascade_m0") return 1;
        if (method == "hnsw_ta_pca128_int8_cascade_m0") return 2;
        if (method == "hnsw_ta_pca32_int8_cascade_m0") return 7;
        if (method == "hnsw_ta_pca48_int8_cascade_m0") return 8;
        if (method == "hnsw_ta_pca64_int8_cascade_m0") return 9;
        if (method == "hnsw_ta_pca80_int8_cascade_m0") return 10;
        if (method == "hnsw_ta_pca96_int8_cascade_m0") return 11;
        if (method == "hnsw_ta_pca112_int8_cascade_m0") return 12;
        if (method == "hnsw_ta_pca64_int4_cascade_m0") return 13;
        if (method == "hnsw_ta_pq32_m0") return 3;
        if (method == "hnsw_ta_pq32_cluster_m0") return 4;
        if (method == "hnsw_ta_pq32_prog_m0") return 5;
        if (method == "hnsw_ta_pq32_both_m0") return 6;
        return 0;
    };
    FILE* output = std::fopen(output_path.c_str(), "w");
    std::fprintf(output,
                 "query\tk\tmethod\ttotal_ms\tsearch_ms\tta_scoring_ms\tcertificate_ms\tmissed_scoring_ms\tlist_length\tsearches\t"
                 "ta_stopped\tstop_row\tradius_shift\tpassages_scored\tmissed_passages\tcertificate_survivors\tcluster_skipped_fraction\t"
                 "units_hnsw\tunits_scoring\tunits_cluster\tunits_level0\tunits_level1\tunits_level2\tunits_level3\tunits_level4\tunits_level5\tunits_level6\tunits_level7\tunits_exact\t"
                 "work_fraction\trecall_vs_ground_truth\tmax_score_error\tcertificate_bytes\n");
    const double linear_scan_units = static_cast<double>(kQueryVectors) * data.base.rows;
    for (int k : k_values) {
        if (k > ground_truth_depth) throw std::runtime_error("k exceeds ground truth depth");
        for (const std::string& method : methods) {
            double total_ms_sum = 0, work_sum = 0, recall_sum = 0, check_fraction_sum = 0, unscored_fraction_sum = 0;
            std::vector<double> times, works, certificate_times;
            const int method_queries = (method == "flat_scan" && flat_scan_queries > 0) ? std::min(flat_scan_queries, queries_to_run) : queries_to_run;
            for (int w = 0; w < warmup_queries; ++w) {
                if (method == "flat_scan") searcher.flat_scan(w, k);
                else searcher.hnsw_ta(w, k, options, certificate_kind_of(method));
            }
            for (int q = 0; q < method_queries; ++q) {
                QueryResult result = method == "flat_scan" ? searcher.flat_scan(q, k)
                                                           : searcher.hnsw_ta(q, k, options, certificate_kind_of(method));
                // Recall vs the GPU fp32 ground truth: a returned passage counts if its score <= true K-th score (+tolerance).
                const float true_kth = ground_truth_scores[static_cast<size_t>(q) * ground_truth_depth + k - 1];
                int hits = 0;
                double max_error = 0;
                for (auto& [score, passage] : result.top) {
                    if (score <= true_kth + 1e-5f) ++hits;
                }
                for (int r = 0; r < k && r < static_cast<int>(result.top.size()); ++r)
                    max_error = std::max(max_error, std::fabs(static_cast<double>(result.top[r].first) -
                                                              ground_truth_scores[static_cast<size_t>(q) * ground_truth_depth + r]));
                const double recall = static_cast<double>(hits) / k;
                const double work_fraction = result.work.total() / linear_scan_units;
                std::fprintf(output,
                             "%d\t%d\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%d\t%d\t%d\t%d\t%.6f\t%d\t%d\t%lld\t%.5f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.6f\t%.4f\t%.3g\t%.0f\n",
                             q, k, method.c_str(), result.total_ms, result.search_ms, result.ta_scoring_ms, result.certificate_ms,
                             result.missed_scoring_ms, result.final_list_length, result.searches, result.ta_stopped ? 1 : 0,
                             result.stop_row, result.radius_shift, result.passages_scored, result.missed_passages,
                             result.certificate_survivors, result.clusters_skipped_fraction, result.work.hnsw, result.work.scoring,
                             result.work.cluster_bounds, result.work.level[0], result.work.level[1], result.work.level[2],
                             result.work.level[3], result.work.level[4], result.work.level[5], result.work.level[6],
                             result.work.level[7], result.work.exact, work_fraction, recall, max_error, result.certificate_bytes);
                total_ms_sum += result.total_ms;
                work_sum += work_fraction;
                recall_sum += recall;
                times.push_back(result.total_ms);
                works.push_back(work_fraction);
                certificate_times.push_back(result.certificate_ms);
                check_fraction_sum += static_cast<double>(result.certificate_survivors) / linear_scan_units;
                unscored_fraction_sum += static_cast<double>(result.pq_survivors_in_unscored_passages) / linear_scan_units;
            }
            std::fflush(output);
            std::sort(times.begin(), times.end());
            std::sort(works.begin(), works.end());
            std::printf("k=%d %-26s queries %d  time median %.2f ms mean %.2f ms  work median %.2f%% mean %.2f%%  recall %.5f\n", k,
                        method.c_str(), method_queries, times[times.size() / 2], total_ms_sum / method_queries,
                        100 * works[works.size() / 2], 100 * work_sum / method_queries, recall_sum / method_queries);
            std::sort(certificate_times.begin(), certificate_times.end());
            if (method == "hnsw_ta_pq32_m0")
                std::printf("k=%d %-26s certificate median %.2f ms  PQ32 check fraction mean %.2f%% (in passages unscored by step 1: %.2f%%)\n",
                            k, method.c_str(), certificate_times[certificate_times.size() / 2], 100 * check_fraction_sum / method_queries,
                            100 * unscored_fraction_sum / method_queries);
            std::fflush(stdout);
        }
    }
    std::fclose(output);
    return 0;
}
