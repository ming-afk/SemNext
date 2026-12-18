// Multi-vector PCA32 rank certificate for ColBERT passages.
// BF = mean_j min_v ||q_j - v|| (chamfer, unsquared L2).
// PCA32 int8 = 32 PCA coordinates x 8 bits = 32 bytes per base vector (same code bytes as PQ32).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <omp.h>

using Clock = std::chrono::steady_clock;
static double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr int kDimension = 128;
constexpr int kQueryVectors = 32;
constexpr int kPcaDims = 32;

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
    size_t size = static_cast<size_t>(std::ftell(file));
    std::fclose(file);
    return size;
}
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

// ---------------------------------------------------------------- exact chamfer
struct PreparedQuery {
    alignas(64) float transposed[kDimension][kQueryVectors];
    alignas(64) float squared_norm[kQueryVectors];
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

// ---------------------------------------------------------------- PCA32 int8 index (row-major)
static std::vector<double> orthonormal_pca_basis(const std::vector<float>& components_float, int component_count) {
    std::vector<double> columns(static_cast<size_t>(component_count) * kDimension);
    for (int c = 0; c < component_count; ++c) {
        double* column = columns.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) column[d] = components_float[static_cast<size_t>(d) * kDimension + c];
        for (int pass = 0; pass < 2; ++pass)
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
    std::vector<double> basis(static_cast<size_t>(kDimension) * component_count);
    for (int c = 0; c < component_count; ++c)
        for (int d = 0; d < kDimension; ++d) basis[static_cast<size_t>(d) * component_count + c] = columns[static_cast<size_t>(c) * kDimension + d];
    return basis;
}

struct Pca32Index {
    std::vector<float> mean;
    std::vector<double> basis;  // [kDimension][kPcaDims]
    float step[kPcaDims] = {};
    std::vector<int8_t> codes;  // [n][kPcaDims]
    std::vector<float> beyond;  // tail norm after kPcaDims
    std::vector<float> error;   // quantization error in the kPcaDims prefix
    long long vector_count = 0;
};

static void project_vector32(const Pca32Index& index, const float* x, double* projected, double& centered_squared) {
    double centered[kDimension];
    centered_squared = 0;
    for (int d = 0; d < kDimension; ++d) {
        centered[d] = static_cast<double>(x[d]) - index.mean[d];
        centered_squared += centered[d] * centered[d];
    }
    for (int c = 0; c < kPcaDims; ++c) {
        double sum = 0;
        for (int d = 0; d < kDimension; ++d) sum += centered[d] * index.basis[static_cast<size_t>(d) * kPcaDims + c];
        projected[c] = sum;
    }
}

static void build_pca32_index(const FloatMatrix& base, const std::vector<float>& mean,
                              const std::vector<float>& components_float, double clip_deviations, Pca32Index& index) {
    auto start = Clock::now();
    index.mean = mean;
    index.basis = orthonormal_pca_basis(components_float, kPcaDims);
    const long long n = base.rows;
    index.vector_count = n;

    std::vector<double> variance(kPcaDims, 0.0);
    long long sampled = 0;
#pragma omp parallel
    {
        std::vector<double> local(kPcaDims, 0.0);
        long long local_count = 0;
#pragma omp for schedule(static)
        for (long long r = 0; r < n; r += 37) {
            double projected[kPcaDims], centered_squared;
            project_vector32(index, base.row(r), projected, centered_squared);
            for (int c = 0; c < kPcaDims; ++c) local[c] += projected[c] * projected[c];
            ++local_count;
        }
#pragma omp critical
        {
            for (int c = 0; c < kPcaDims; ++c) variance[c] += local[c];
            sampled += local_count;
        }
    }
    for (int c = 0; c < kPcaDims; ++c)
        index.step[c] = static_cast<float>(clip_deviations * std::sqrt(variance[c] / sampled) / 127.0);

    index.codes.resize(static_cast<size_t>(n) * kPcaDims);
    index.beyond.resize(n);
    index.error.resize(n);
#pragma omp parallel for schedule(static)
    for (long long r = 0; r < n; ++r) {
        double projected[kPcaDims], centered_squared;
        project_vector32(index, base.row(r), projected, centered_squared);
        double prefix_squared = 0, error_squared = 0;
        for (int c = 0; c < kPcaDims; ++c) {
            double scaled = std::nearbyint(projected[c] / index.step[c]);
            if (scaled > 127.0) scaled = 127.0;
            if (scaled < -127.0) scaled = -127.0;
            const int code = static_cast<int>(scaled);
            index.codes[static_cast<size_t>(r) * kPcaDims + c] = static_cast<int8_t>(code);
            const float decoded = static_cast<float>(code) * index.step[c];
            const double residual = projected[c] - static_cast<double>(decoded);
            error_squared += residual * residual;
            prefix_squared += projected[c] * projected[c];
        }
        index.beyond[r] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        index.error[r] = std::nextafter(static_cast<float>(std::sqrt(error_squared) * (1.0 + 1e-6)), INFINITY);
    }
    std::printf("PCA32 int8 index: %lld vectors, %d dims (32 B codes), built in %.1f s\n", n, kPcaDims,
                milliseconds_since(start) / 1000.0);
    std::fflush(stdout);
}

struct QueryPca {
    alignas(64) float projected[kPcaDims][kQueryVectors];
    alignas(64) float beyond[kQueryVectors];
    PreparedQuery exact;
};

static void prepare_query_pca(const Pca32Index& index, const FloatMatrix& queries, int query_index, QueryPca& query) {
    for (int j = 0; j < kQueryVectors; ++j) {
        const float* q = queries.row(static_cast<long long>(query_index) * kQueryVectors + j);
        double projected[kPcaDims], centered_squared;
        project_vector32(index, q, projected, centered_squared);
        double prefix_squared = 0;
        for (int c = 0; c < kPcaDims; ++c) {
            query.projected[c][j] = static_cast<float>(projected[c]);
            prefix_squared += projected[c] * projected[c];
        }
        query.beyond[j] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) {
            query.exact.transposed[d][j] = q[d];
            norm += static_cast<double>(q[d]) * q[d];
        }
        query.exact.squared_norm[j] = static_cast<float>(norm);
    }
}

static void compute_passage_bounds(const FloatMatrix& base, const std::vector<long long>& passage_offsets,
                                   const Pca32Index& index, const QueryPca& query,
                                   std::vector<float>& lower, std::vector<float>& upper) {
    const int passage_count = static_cast<int>(passage_offsets.size()) - 1;
    lower.resize(passage_count);
    upper.resize(passage_count);
#pragma omp parallel for schedule(dynamic, 16)
    for (int p = 0; p < passage_count; ++p) {
        float min_lower[kQueryVectors], min_upper[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            min_lower[j] = std::numeric_limits<float>::infinity();
            min_upper[j] = std::numeric_limits<float>::infinity();
        }
        for (long long r = passage_offsets[p]; r < passage_offsets[p + 1]; ++r) {
            const int8_t* code = index.codes.data() + static_cast<size_t>(r) * kPcaDims;
            const float e = index.error[r];
            const float beyond_v = index.beyond[r];
            float decoded[kPcaDims];
            for (int c = 0; c < kPcaDims; ++c) decoded[c] = static_cast<float>(code[c]) * index.step[c];
            alignas(64) float sumsq[kQueryVectors] = {};
            for (int c = 0; c < kPcaDims; ++c) {
                const float dec = decoded[c];
                const float* qc = query.projected[c];
#pragma omp simd
                for (int j = 0; j < kQueryVectors; ++j) {
                    const float difference = qc[j] - dec;
                    sumsq[j] += difference * difference;
                }
            }
            for (int j = 0; j < kQueryVectors; ++j) {
                const float prefix = std::sqrt(sumsq[j]);
                const float a = std::max(0.0f, prefix - e);
                const float b = std::max(0.0f, query.beyond[j] - beyond_v);
                float lb = std::sqrt(a * a + b * b);
                lb = lb * (1.0f - 1e-4f) - 1e-6f;
                if (lb < 0.0f) lb = 0.0f;
                const float sum = prefix + e;
                const float tail_sum = query.beyond[j] + beyond_v;
                float ub = std::sqrt(sum * sum + tail_sum * tail_sum);
                ub = ub * (1.0f + 1e-4f) + 1e-6f;
                if (lb < min_lower[j]) min_lower[j] = lb;
                if (ub < min_upper[j]) min_upper[j] = ub;
            }
        }
        double lower_sum = 0, upper_sum = 0;
        for (int j = 0; j < kQueryVectors; ++j) {
            lower_sum += min_lower[j];
            upper_sum += min_upper[j];
        }
        lower[p] = static_cast<float>(lower_sum / kQueryVectors);
        upper[p] = static_cast<float>(upper_sum / kQueryVectors);
    }
}

// ---------------------------------------------------------------- rank certificate
struct ExactScorer {
    const FloatMatrix& base;
    const std::vector<float>& base_squared_norms;
    const std::vector<long long>& passage_offsets;
    const PreparedQuery& query;
    std::vector<float>& cache;
    long long computed = 0;

    float operator()(int passage) {
        float& value = cache[passage];
        if (!std::isnan(value)) return value;
        value = chamfer_score(query, base, base_squared_norms.data(), passage_offsets[passage], passage_offsets[passage + 1]);
        ++computed;
        return value;
    }
};

struct CertResult {
    int emitted = 0;
    long long sorted_items = 0;
    long long score_calls = 0;
    double solver_first_ms = 0;
    double solver_depth_ms = 0;
    bool first_time_set = false;
    std::vector<int> emitted_ids;
    std::vector<float> emitted_scores;
};

static CertResult run_certificate(const std::vector<float>& lower, const std::vector<float>& upper_sorted,
                                  int depth, int m, int passage_count, ExactScorer& scorer) {
    CertResult output;
    const float max_upper = upper_sorted.back();
    long long D = depth;
    int rank = static_cast<int>(std::min<long long>(D + m, passage_count));
    float U = upper_sorted[rank - 1];
    std::vector<std::pair<float, int>> L;
    L.reserve(passage_count);
    size_t start = 0;

    auto append_range = [&](float lo, float hi) {
        std::vector<std::pair<float, int>> pieces;
        for (int p = 0; p < passage_count; ++p)
            if (lower[p] > lo && lower[p] <= hi) pieces.emplace_back(lower[p], p);
        std::sort(pieces.begin(), pieces.end());
        output.sorted_items += static_cast<long long>(pieces.size());
        L.insert(L.end(), pieces.begin(), pieces.end());
    };
    append_range(-std::numeric_limits<float>::infinity(), U);

    auto increase_to = [&](float target) {
        while (U < max_upper && target > U) {
            D *= 2;
            if (D > passage_count) D = passage_count;
            const long long r = std::min<long long>(D + m, passage_count);
            const float new_U = upper_sorted[r - 1];
            if (new_U <= U) {
                if (r >= passage_count) { U = max_upper; break; }
                continue;
            }
            append_range(U, new_U);
            U = new_U;
        }
    };

    auto count_leq = [&](float tau) -> long long {
        if (tau > U) increase_to(tau);
        auto it = std::upper_bound(L.begin() + static_cast<long long>(start), L.end(), tau,
                                   [](float value, const std::pair<float, int>& entry) { return value < entry.first; });
        return static_cast<long long>(it - (L.begin() + static_cast<long long>(start)));
    };

    std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>>> S;
    std::vector<std::pair<float, int>> E;
    E.reserve(depth);
    output.emitted_ids.reserve(depth);
    output.emitted_scores.reserve(depth);
    auto timer_start = Clock::now();

    auto score_one = [&]() -> bool {
        while (start >= L.size()) {
            if (U >= max_upper) return false;
            increase_to(std::nextafter(U, std::numeric_limits<float>::infinity()));
            if (start < L.size()) break;
        }
        const int passage = L[start].second;
        ++start;
        ++output.score_calls;
        const float exact = scorer(passage);
        S.push({exact, passage});
        return true;
    };

    while (static_cast<int>(E.size()) < depth) {
        if (S.empty()) {
            if (!score_one()) break;
            continue;
        }
        const auto candidate = S.top();
        const int i = static_cast<int>(E.size()) + 1;
        int A = 0;
        for (const auto& entry : E)
            if (entry.first < candidate.first) ++A;
        const long long count_candidate = count_leq(candidate.first);
        const bool ok1 = count_candidate <= static_cast<long long>(i) + m - 1 - A;
        bool ok2 = true;
        if (i > m) {
            std::vector<float> scores;
            scores.reserve(E.size() + 1);
            for (const auto& entry : E) scores.push_back(entry.first);
            scores.push_back(candidate.first);
            std::nth_element(scores.begin(), scores.begin() + (i - m - 1), scores.end());
            const float threshold = scores[i - m - 1];
            ok2 = (count_leq(threshold) == 0);
        }
        if (ok1 && ok2) {
            S.pop();
            E.push_back(candidate);
            if (!output.first_time_set) {
                output.solver_first_ms = milliseconds_since(timer_start);
                output.first_time_set = true;
            }
            if (static_cast<int>(E.size()) == depth) output.solver_depth_ms = milliseconds_since(timer_start);
        } else {
            if (!score_one()) break;
        }
    }
    output.emitted = static_cast<int>(E.size());
    for (const auto& entry : E) {
        output.emitted_scores.push_back(entry.first);
        output.emitted_ids.push_back(entry.second);
    }
    return output;
}

// ---------------------------------------------------------------- main
struct Arguments {
    std::string base, queries, offsets, pca_mean, pca_components, gt_passages, gt_scores, output;
    int depth = 100;
    int m = 20;
    int validate_samples = 0;
};

static Arguments parse_arguments(int argc, char** argv) {
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + argument);
            return argv[++i];
        };
        if (argument == "--base") args.base = next();
        else if (argument == "--queries") args.queries = next();
        else if (argument == "--passage-offsets") args.offsets = next();
        else if (argument == "--pca-mean") args.pca_mean = next();
        else if (argument == "--pca-components") args.pca_components = next();
        else if (argument == "--ground-truth-passages") args.gt_passages = next();
        else if (argument == "--ground-truth-scores") args.gt_scores = next();
        else if (argument == "--output") args.output = next();
        else if (argument == "--depth") args.depth = std::stoi(next());
        else if (argument == "--m") args.m = std::stoi(next());
        else if (argument == "--validate") args.validate_samples = std::stoi(next());
        else throw std::runtime_error("unknown argument " + argument);
    }
    if (args.base.empty() || args.queries.empty() || args.offsets.empty() || args.pca_mean.empty() ||
        args.pca_components.empty() || args.gt_passages.empty() || args.gt_scores.empty() || args.output.empty())
        throw std::runtime_error("missing required input/output path");
    return args;
}

int main(int argc, char** argv) {
    try {
        Arguments args = parse_arguments(argc, argv);
        auto total_start = Clock::now();
        FloatMatrix base = load_fbin(args.base);
        if (base.columns != kDimension) throw std::runtime_error("base columns != 128");
        std::vector<float> base_squared_norms(base.rows);
#pragma omp parallel for schedule(static)
        for (long long r = 0; r < base.rows; ++r) {
            const float* x = base.row(r);
            double norm = 0;
            for (int d = 0; d < kDimension; ++d) norm += static_cast<double>(x[d]) * x[d];
            base_squared_norms[r] = static_cast<float>(norm);
        }
        const std::vector<long long> passage_offsets = read_raw<long long>(args.offsets);
        if (passage_offsets.size() < 2 || passage_offsets.back() != base.rows) throw std::runtime_error("passage offsets mismatch");
        const int passage_count = static_cast<int>(passage_offsets.size()) - 1;
        FloatMatrix queries = load_fbin(args.queries);
        if (queries.columns != kDimension || queries.rows % kQueryVectors) throw std::runtime_error("query shape mismatch");
        const int query_count = static_cast<int>(queries.rows / kQueryVectors);
        const std::vector<float> mean = read_raw<float>(args.pca_mean);
        const std::vector<float> components = read_raw<float>(args.pca_components);
        if (static_cast<int>(mean.size()) != kDimension || components.size() < static_cast<size_t>(kDimension) * kPcaDims)
            throw std::runtime_error("PCA files too small");
        Pca32Index index;
        build_pca32_index(base, mean, components, 6.0, index);
        const std::vector<int32_t> gt_passages = read_raw<int32_t>(args.gt_passages);
        const std::vector<float> gt_scores = read_raw<float>(args.gt_scores);
        if (gt_passages.size() != gt_scores.size()) throw std::runtime_error("ground-truth file sizes differ");
        if (gt_scores.size() % query_count) throw std::runtime_error("ground truth not divisible by query count");
        const int gt_depth = static_cast<int>(gt_scores.size() / query_count);

        FILE* output = std::fopen(args.output.c_str(), "w");
        if (!output) throw std::runtime_error("cannot write " + args.output);
        std::fprintf(output,
                     "query\tm\tdepth\temitted\texact_rank_rate\twithin_m_rate\ttop100_overlap\trank_ok\tprefix_ok\tcontract_ok\t"
                     "missing_gt\tmax_score_diff\texact_score_calls\texact_computed\tsorted_items\tbounds_ms\t"
                     "solver_first_ms\tsolver_depth_ms\ttotal_depth_ms\n");
        std::fflush(output);

        std::vector<float> exact_cache(passage_count);
        long long total_contract_failures = 0;
        for (int query_index = 0; query_index < query_count; ++query_index) {
            QueryPca query;
            prepare_query_pca(index, queries, query_index, query);
            std::vector<float> lower, upper;
            auto bounds_start = Clock::now();
            compute_passage_bounds(base, passage_offsets, index, query, lower, upper);
            const double bounds_ms = milliseconds_since(bounds_start);

            if (args.validate_samples > 0) {
                std::mt19937 rng(12345u + static_cast<unsigned>(query_index));
                std::uniform_int_distribution<int> choose(0, passage_count - 1);
                int violations = 0;
                for (int s = 0; s < args.validate_samples; ++s) {
                    const int p = choose(rng);
                    const float exact = chamfer_score(query.exact, base, base_squared_norms.data(),
                                                      passage_offsets[p], passage_offsets[p + 1]);
                    if (lower[p] > exact + 1e-4f || upper[p] < exact - 1e-4f) {
                        ++violations;
                        if (violations <= 3)
                            std::printf("query %d passage %d bound violation: LB %.6f exact %.6f UB %.6f\n",
                                        query_index, p, lower[p], exact, upper[p]);
                    }
                }
                if (violations) std::printf("query %d: %d bound violations in %d samples\n", query_index, violations, args.validate_samples);
            }

            std::vector<float> upper_sorted = upper;
            std::sort(upper_sorted.begin(), upper_sorted.end());
            std::unordered_map<int, int> ground_truth_rank;
            ground_truth_rank.reserve(static_cast<size_t>(gt_depth) * 2);
            for (int rank = 0; rank < gt_depth; ++rank)
                ground_truth_rank[gt_passages[static_cast<size_t>(query_index) * gt_depth + rank]] = rank + 1;

            std::fill(exact_cache.begin(), exact_cache.end(), std::numeric_limits<float>::quiet_NaN());
            ExactScorer scorer{base, base_squared_norms, passage_offsets, query.exact, exact_cache};
            CertResult result = run_certificate(lower, upper_sorted, args.depth, args.m, passage_count, scorer);

            bool rank_ok = true, prefix_ok = true;
            int missing = 0, exact_match = 0, within = 0, overlap = 0;
            double max_score_diff = 0;
            const int top_n = std::min({args.depth, 100, gt_depth});
            std::vector<char> seen(args.depth + args.m + 2, 0);
            for (int index_emitted = 0; index_emitted < result.emitted; ++index_emitted) {
                const int i = index_emitted + 1;
                const int passage = result.emitted_ids[index_emitted];
                auto found = ground_truth_rank.find(passage);
                if (found == ground_truth_rank.end()) {
                    ++missing;
                    rank_ok = false;
                    continue;
                }
                const int rank = found->second;
                if (rank < static_cast<int>(seen.size())) seen[rank] = 1;
                if (i > args.m) {
                    bool complete = true;
                    for (int r = 1; r <= i - args.m; ++r)
                        if (r >= static_cast<int>(seen.size()) || !seen[r]) { complete = false; break; }
                    if (!complete) prefix_ok = false;
                }
                if (rank > i + args.m || rank < i - args.m) rank_ok = false;
                if (rank == i) ++exact_match;
                if (std::abs(rank - i) <= args.m) ++within;
                if (i <= top_n && rank <= top_n) ++overlap;
                const double gt_score = gt_scores[static_cast<size_t>(query_index) * gt_depth + rank - 1];
                max_score_diff = std::max(max_score_diff, std::abs(gt_score - result.emitted_scores[index_emitted]));
            }
            const bool contract_ok = (result.emitted == args.depth) && rank_ok && prefix_ok && missing == 0;
            if (!contract_ok) ++total_contract_failures;
            const double exact_rank_rate = result.emitted ? static_cast<double>(exact_match) / result.emitted : 0.0;
            const double within_rate = result.emitted ? static_cast<double>(within) / result.emitted : 0.0;
            const double overlap_rate = top_n ? static_cast<double>(overlap) / top_n : 0.0;
            std::fprintf(output,
                         "%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t%d\t%d\t%d\t%d\t%.3g\t%lld\t%lld\t%lld\t%.3f\t%.3f\t%.3f\t%.3f\n",
                         query_index, args.m, args.depth, result.emitted, exact_rank_rate, within_rate, overlap_rate,
                         rank_ok ? 1 : 0, prefix_ok ? 1 : 0, contract_ok ? 1 : 0, missing, max_score_diff,
                         result.score_calls, scorer.computed, result.sorted_items, bounds_ms,
                         result.solver_first_ms, result.solver_depth_ms, bounds_ms + result.solver_depth_ms);
            if (query_index % 5 == 0 || !contract_ok) {
                std::printf("query %d/%d: emitted %d contract %s sorted %lld exact_calls %lld exact_computed %lld bounds %.1f ms depth %.1f ms\n",
                            query_index + 1, query_count, result.emitted, contract_ok ? "OK" : "FAIL", result.sorted_items,
                            result.score_calls, scorer.computed, bounds_ms, bounds_ms + result.solver_depth_ms);
                std::fflush(stdout);
            }
        }
        std::fclose(output);
        std::printf("done: %d queries, contract failures %lld, total %.1f s\n", query_count, total_contract_failures,
                    milliseconds_since(total_start) / 1000.0);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
