// Incremental next() emission benchmark, all methods in C++.
//
// Methods (one result committed per request, k = 1..depth):
//   hnsw_incremental       vanilla HNSW continuation over an hnswlib graph. Port of
//                          pq_next.HNSWBoundedCandidateRanking: at request k the result heap holds k,
//                          the pending-candidate cap is ef = depth + 1 - k, then take(1).
//   pca64_certificate_m<m> deterministic rank-contract certificate. Lower bound
//                          LB(x)^2 = ||P q - P x||^2 + (rho_q - rho_x)^2 (64 PCA coordinates + residual norm);
//                          all LBs are computed and sorted before the first emission; exact distances are
//                          computed in LB order only as needed to certify the next output.
//   flat_scan              reference: exact distances to every base vector, partial sort of the top depth.
//
// Rank contract with budget m: output i has true rank within m of i, and every true rank through i - m
// has been emitted. Ground truth orders by the same float32 squared-L2 function, ties by ascending ID.

#include <Eigen/Dense>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <atomic>
#include <functional>
#include <memory>
#include <thread>
#include <pthread.h>
#include <sys/qos.h>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hnswlib/hnswlib.h"

#include <arm_neon.h>

// Squared L2 with four NEON accumulators; used by every method and by the ground truth so that
// all distances (and hence the exact order) are bit-identical across methods.
static float l2_squared_neon(const void* left_pointer, const void* right_pointer, const void* dimension_pointer) {
    const float* left = static_cast<const float*>(left_pointer);
    const float* right = static_cast<const float*>(right_pointer);
    size_t dimension = *static_cast<const size_t*>(dimension_pointer);
    float32x4_t sum0 = vdupq_n_f32(0), sum1 = vdupq_n_f32(0), sum2 = vdupq_n_f32(0), sum3 = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= dimension; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(left + i), vld1q_f32(right + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(left + i + 4), vld1q_f32(right + i + 4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(left + i + 8), vld1q_f32(right + i + 8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(left + i + 12), vld1q_f32(right + i + 12));
        sum0 = vfmaq_f32(sum0, d0, d0);
        sum1 = vfmaq_f32(sum1, d1, d1);
        sum2 = vfmaq_f32(sum2, d2, d2);
        sum3 = vfmaq_f32(sum3, d3, d3);
    }
    float total = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
    for (; i < dimension; ++i) {
        float delta = left[i] - right[i];
        total += delta * delta;
    }
    return total;
}

using Clock = std::chrono::steady_clock;
using Scored = std::pair<float, int>;  // (squared distance, internal or base id)

static double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// ---------------------------------------------------------------- optional phase profiling (--profile 1)
// Timers run only in the profiling pass, so they do not perturb the main latency measurements.
struct HNSWPhaseProfile { double upper_layer_descent = 0, layer0_distance = 0, layer0_total = 0, take_one = 0; };
struct CertificatePhaseProfile {
    double query_projection = 0, bound_scan = 0, cutoff_select = 0, cutoff_filter = 0, sort = 0,
           emission_distance = 0, emission_total = 0, cutoff_size = 0, cutoff_exact_distance = 0,
           lazy_cluster_bounds = 0, lazy_extension = 0, bounded_count = 0, cascade_prescore = 0, cascade_refine = 0;
    double cascade_level_survivors[8] = {0};
    double speculative_scoring = 0;
    double cascade_prescore_selection = 0, cascade_prescore_select_u = 0;
    double cascade_level0_task_ms = 0, cascade_refine_task_ms = 0, cascade_level1_task_ms = 0;  // summed over chunks (thread time)
};
static bool g_profile_enabled = false;
static double g_flat_scan_distance_ms = 0, g_flat_scan_sort_ms = 0;
static HNSWPhaseProfile g_hnsw_profile;
static CertificatePhaseProfile* g_certificate_profile = nullptr;
static Clock::time_point profile_now() { return g_profile_enabled ? Clock::now() : Clock::time_point(); }
static void profile_add(double& accumulator, Clock::time_point start) {
    if (g_profile_enabled) accumulator += milliseconds_since(start);
}

// ---------------------------------------------------------------- data loading
struct Matrix {
    int rows = 0, cols = 0;
    std::vector<float> values;
    const float* row(int i) const { return values.data() + static_cast<size_t>(i) * cols; }
};

static Matrix load_mnist_images(const std::string& path) {
    gzFile file = gzopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    unsigned char header[16];
    gzread(file, header, 16);
    auto big_endian = [&](int offset) {
        return (header[offset] << 24) | (header[offset + 1] << 16) | (header[offset + 2] << 8) | header[offset + 3];
    };
    Matrix matrix;
    matrix.rows = big_endian(4);
    matrix.cols = big_endian(8) * big_endian(12);
    std::vector<unsigned char> pixels(static_cast<size_t>(matrix.rows) * matrix.cols);
    gzread(file, pixels.data(), pixels.size());
    gzclose(file);
    matrix.values.resize(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) matrix.values[i] = pixels[i] / 255.0f;
    return matrix;
}

static Matrix load_fvecs(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    Matrix matrix;
    int dimension;
    while (input.read(reinterpret_cast<char*>(&dimension), 4)) {
        matrix.cols = dimension;
        size_t old_size = matrix.values.size();
        matrix.values.resize(old_size + dimension);
        input.read(reinterpret_cast<char*>(matrix.values.data() + old_size), 4 * dimension);
        ++matrix.rows;
    }
    return matrix;
}

static Matrix load_vectors(const std::string& path) {
    if (path.size() > 3 && path.substr(path.size() - 3) == ".gz") return load_mnist_images(path);
    return load_fvecs(path);
}

// ---------------------------------------------------------------- vanilla HNSW continuation
// Keeps the closest pending entries active (at most `capacity`) and all others in a saved min-heap.
class BoundedCandidateQueue {
public:
    std::set<Scored> active;
    std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> saved;
    size_t capacity = 0;

    void resize(size_t new_capacity) {
        capacity = new_capacity;
        while (active.size() > capacity) save_farthest();
    }
    void offer(const Scored& candidate) {
        if (saved.empty() && active.size() < capacity) active.insert(candidate);
        else saved.push(candidate);
    }
    const Scored* peek() {
        while (!saved.empty() && active.size() < capacity) {
            active.insert(saved.top());
            saved.pop();
        }
        while (!saved.empty() && !active.empty() && saved.top() < *active.rbegin()) {
            Scored candidate = saved.top();
            saved.pop();
            save_farthest();
            active.insert(candidate);
        }
        return active.empty() ? nullptr : &*active.begin();
    }
    Scored pop() {
        Scored candidate = *active.begin();
        active.erase(active.begin());
        return candidate;
    }

private:
    void save_farthest() {
        auto farthest = std::prev(active.end());
        saved.push(*farthest);
        active.erase(farthest);
    }
};

class HNSWIncrementalEmission {
public:
    HNSWIncrementalEmission(const hnswlib::HierarchicalNSW<float>& graph, const float* query,
                            std::vector<float>& distance_cache, std::vector<unsigned>& scored_tag,
                            std::vector<unsigned>& seen_tag, unsigned tag)
        : graph_(graph), query_(query), distance_cache_(distance_cache), scored_tag_(scored_tag),
          seen_tag_(seen_tag), tag_(tag) {
        auto descent_start = profile_now();
        int entry = graph_.enterpoint_node_;
        float entry_distance = score(entry);
        for (int level = graph_.maxlevel_; level > 0; --level) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int* links = graph_.get_linklist(entry, level);
                int count = graph_.getListCount(links);
                auto* neighbors = reinterpret_cast<hnswlib::tableint*>(links + 1);
                int closest = entry;
                float closest_distance = entry_distance;
                for (int j = 0; j < count; ++j) {
                    int neighbor = neighbors[j];
                    float distance = score(neighbor);
                    if (Scored(distance, neighbor) < Scored(closest_distance, closest)) {
                        closest = neighbor;
                        closest_distance = distance;
                    }
                }
                if (closest != entry) {
                    entry = closest;
                    entry_distance = closest_distance;
                    changed = true;
                }
            }
        }
        profile_add(g_hnsw_profile.upper_layer_descent, descent_start);
        in_layer0_ = true;
        seen_tag_[entry] = tag_;
        overflow_.push({entry_distance, entry});
        candidates_.saved.push({entry_distance, entry});
    }

    void grow(size_t k, size_t ef) {
        auto grow_start = profile_now();
        while (!overflow_.empty() && best_.size() < k) {
            admit(overflow_.top());
            overflow_.pop();
        }
        candidates_.resize(ef);
        const Scored* candidate = candidates_.peek();
        // HNSW stops only when the closest pending distance is strictly worse.
        while (candidate && (best_.size() < k || candidate->first <= best_.top().first)) {
            int node = candidates_.pop().second;
            unsigned int* links = graph_.get_linklist0(node);
            int count = graph_.getListCount(links);
            auto* neighbors = reinterpret_cast<hnswlib::tableint*>(links + 1);
            for (int j = 0; j < count; ++j) {
                int neighbor = neighbors[j];
                if (seen_tag_[neighbor] == tag_) continue;
                seen_tag_[neighbor] = tag_;
                Scored key(score(neighbor), neighbor);
                candidates_.offer(key);
                offer_result(key, k);
            }
            candidate = candidates_.peek();
        }
        profile_add(g_hnsw_profile.layer0_total, grow_start);
    }

    int take_one() {
        auto take_start = profile_now();
        while (true) {
            Scored candidate = ready_.top();
            ready_.pop();
            if (!emitted_.count(candidate.second)) {
                emitted_.insert(candidate.second);
                profile_add(g_hnsw_profile.take_one, take_start);
                return candidate.second;
            }
        }
    }

    size_t distance_count() const { return distance_count_; }

private:
    float score(int node) {
        if (scored_tag_[node] != tag_) {
            scored_tag_[node] = tag_;
            auto distance_start = in_layer0_ ? profile_now() : Clock::time_point();
            distance_cache_[node] = l2_squared_neon(query_, graph_.getDataByInternalId(node), graph_.dist_func_param_);
            ++distance_count_;
            if (in_layer0_) profile_add(g_hnsw_profile.layer0_distance, distance_start);
        }
        return distance_cache_[node];
    }
    void admit(const Scored& candidate) {
        best_.push(candidate);
        if (!emitted_.count(candidate.second)) ready_.push(candidate);
    }
    void offer_result(const Scored& candidate, size_t k) {
        if (best_.size() < k) {
            admit(candidate);
        } else if (candidate < best_.top()) {
            overflow_.push(best_.top());
            best_.pop();
            admit(candidate);
        } else {
            overflow_.push(candidate);
        }
    }

    const hnswlib::HierarchicalNSW<float>& graph_;
    const float* query_;
    std::vector<float>& distance_cache_;
    std::vector<unsigned>& scored_tag_;
    std::vector<unsigned>& seen_tag_;
    unsigned tag_;
    size_t distance_count_ = 0;
    bool in_layer0_ = false;
    std::priority_queue<Scored> best_;  // max-heap result slots
    std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> overflow_, ready_;
    BoundedCandidateQueue candidates_;
    std::set<int> emitted_;
};

// ---------------------------------------------------------------- PCA rank certificate
// Speed options (each one toggled by a command-line flag; all default to the earlier behaviour).
struct CertificateOptions {
    int distance_batch_size = 1;       // --distance-batch: minimum exact distances computed per scoring step
    bool kmeans_layout = false;        // --layout kmeans: store base vectors grouped by k-means cluster (PCA space)
    int kmeans_clusters = 256;         // --kmeans-clusters
    bool radix_sort = false;           // --lb-sort radix: LSD radix sort on the LB float bits, not std::sort
    bool constant_time_check = false;  // --certify-check constant: O(1) certification test per output
    bool exact_cutoff = false;         // --cutoff-bound exact: U from exact distances of the smallest-LB vectors
    double prescore_factor = 1.0;      // --prescore-factor f: exact distances for the f*(depth+m) smallest LBs;
                                       // U = (depth+m)-th smallest of them (f = 1: their maximum)
    bool lazy_cluster_bounds = false;  // --lazy-bounds cluster: add the _lazy variants (needs --layout kmeans)
    bool cascade = false;              // --cascade 1: add the _cascade variants (needs --layout kmeans)
    std::vector<int> cascade_dimensions = {16, 32, 64};  // --cascade-dims: PCA prefix length tested per level
    int cascade_prescore_minimum = 2048;     // --cascade-prescore-min: exact distances for U, at least this many
    double cascade_prescore_factor = 2.0;    // --cascade-prescore-factor: ... and at least f * (depth + m)
    bool cascade_packed = false;             // --cascade-quantize packed: 16B level 0, 64B level 1, float level 2
    bool cascade_int8 = false;               // --cascade-quantize int8: first level from 16 uint8 codes per vector
    int cascade_chunk_size = 16384;          // --cascade-chunk (multiple of 4)
    int packed_prefetch_distance = 8;        // --packed-prefetch: level-1 records prefetched ahead
    bool sorted_run_queue = false;           // --emission-queue runs: merge of sorted scoring batches
    bool packed_key_queue = false;           // --emission-queue packed: uint64-key heap instead of pair heap
    int parallel_emission_minimum = 0;       // --parallel-emission N: thread-pool exact distances for batches >= N
    int cascade_distance_batch_size = 0;     // --cascade-distance-batch: _cascade variants only (0: --distance-batch)
    bool packed_rotation = false;            // --packed-rotation 1: random orthogonal rotation per packed level
    bool table_compaction = false;           // --level0-compact table: branch-free survivor compaction in level 0
    int emission_prefetch_distance = 4;      // --emission-prefetch: _cascade exact scoring prefetch distance
    bool speculative_scoring = false;        // --speculative-scoring 1: parallel exact distances before emission
    bool radix_select_cutoff = false;        // --cutoff-select radix: radix selection for the cascade U
    bool parallel_prescore = false;          // --parallel-prescore 1: U prescore distances on the thread pool
    int threads = 1;                         // --threads: cascade chunks run on this many threads (incl. caller)
    double int8_clip_deviations = 4.0;       // --int8-clip: code range = mean +- this many std of PCA coordinate 0
};

// Squared L2 over `width` floats (width a multiple of 4).
template <int width>
static inline float partial_l2_squared_fixed(const float* left, const float* right) {
    float32x4_t sum0 = vdupq_n_f32(0), sum1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= width; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(left + i), vld1q_f32(right + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(left + i + 4), vld1q_f32(right + i + 4));
        sum0 = vfmaq_f32(sum0, d0, d0);
        sum1 = vfmaq_f32(sum1, d1, d1);
    }
    for (; i + 4 <= width; i += 4) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(left + i), vld1q_f32(right + i));
        sum0 = vfmaq_f32(sum0, d0, d0);
    }
    return vaddvq_f32(vaddq_f32(sum0, sum1));
}
static inline float partial_l2_squared(const float* left, const float* right, int width) {
    switch (width) {
        case 4: return partial_l2_squared_fixed<4>(left, right);
        case 8: return partial_l2_squared_fixed<8>(left, right);
        case 16: return partial_l2_squared_fixed<16>(left, right);
        case 32: return partial_l2_squared_fixed<32>(left, right);
        case 48: return partial_l2_squared_fixed<48>(left, right);
        case 64: return partial_l2_squared_fixed<64>(left, right);
    }
    float32x4_t sum = vdupq_n_f32(0);
    for (int i = 0; i + 4 <= width; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(left + i), vld1q_f32(right + i));
        sum = vfmaq_f32(sum, d, d);
    }
    return vaddvq_f32(sum);
}

// k-means in PCA space; returns layout position -> original base ID. Clusters are chained greedily by
// nearest centroid, and vectors inside a cluster are ordered by their first PCA coordinate.
static std::vector<int> kmeans_layout_order(const Eigen::MatrixXf& points, int cluster_count, int iterations,
                                            std::vector<int>* cluster_offsets = nullptr) {
    const int n = static_cast<int>(points.rows()), dims = static_cast<int>(points.cols());
    std::mt19937 rng(11);
    std::vector<int> shuffled(n);
    for (int i = 0; i < n; ++i) shuffled[i] = i;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    Eigen::MatrixXf centroids(cluster_count, dims);
    for (int c = 0; c < cluster_count; ++c) centroids.row(c) = points.row(shuffled[c]);
    std::vector<int> assignment(n, 0);
    const int assignment_chunk_rows = 16384;  // bounds the n x clusters cross-product memory
    for (int iteration = 0; iteration < iterations; ++iteration) {
        Eigen::VectorXf centroid_norms = centroids.rowwise().squaredNorm();
        for (int chunk_start = 0; chunk_start < n; chunk_start += assignment_chunk_rows) {
            const int chunk_rows = std::min(assignment_chunk_rows, n - chunk_start);
            Eigen::MatrixXf cross = points.middleRows(chunk_start, chunk_rows) * centroids.transpose();
            for (int r = 0; r < chunk_rows; ++r) {
                int best = 0;
                float best_value = std::numeric_limits<float>::infinity();
                for (int c = 0; c < cluster_count; ++c) {
                    float value = centroid_norms[c] - 2 * cross(r, c);
                    if (value < best_value) best_value = value, best = c;
                }
                assignment[chunk_start + r] = best;
            }
        }
        Eigen::MatrixXf sums = Eigen::MatrixXf::Zero(cluster_count, dims);
        std::vector<int> counts(cluster_count, 0);
        for (int i = 0; i < n; ++i) sums.row(assignment[i]) += points.row(i), ++counts[assignment[i]];
        for (int c = 0; c < cluster_count; ++c)
            centroids.row(c) = counts[c] ? Eigen::RowVectorXf(sums.row(c) / counts[c])
                                         : Eigen::RowVectorXf(points.row(shuffled[(c * 7919) % n]));
    }
    std::vector<int> cluster_chain;
    std::vector<char> visited(cluster_count, 0);
    int current = 0;
    for (int c = 1; c < cluster_count; ++c)
        if (centroids(c, 0) < centroids(current, 0)) current = c;
    for (int step = 0; step < cluster_count; ++step) {
        visited[current] = 1;
        cluster_chain.push_back(current);
        int next = -1;
        float next_distance = std::numeric_limits<float>::infinity();
        for (int c = 0; c < cluster_count; ++c)
            if (!visited[c]) {
                float distance = (centroids.row(c) - centroids.row(current)).squaredNorm();
                if (distance < next_distance) next_distance = distance, next = c;
            }
        current = next;
    }
    std::vector<std::vector<int>> members(cluster_count);
    for (int i = 0; i < n; ++i) members[assignment[i]].push_back(i);
    std::vector<int> layout_to_original;
    if (cluster_offsets) cluster_offsets->assign(1, 0);
    for (int c : cluster_chain) {
        if (members[c].empty()) continue;
        std::sort(members[c].begin(), members[c].end(),
                  [&](int a, int b) { return points(a, 0) < points(b, 0) || (points(a, 0) == points(b, 0) && a < b); });
        layout_to_original.insert(layout_to_original.end(), members[c].begin(), members[c].end());
        if (cluster_offsets) cluster_offsets->push_back(static_cast<int>(layout_to_original.size()));
    }
    return layout_to_original;
}

// Persistent workers that spin (then yield) on a generation counter; run() hands out task indices through an
// atomic counter and the calling thread works too. Avoids the wake-up latency of condition variables.
class SpinThreadPool {
public:
    explicit SpinThreadPool(int thread_count) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (int worker = 0; worker + 1 < thread_count; ++worker) workers_.emplace_back([this] { worker_loop(); });
    }
    ~SpinThreadPool() {
        stop_.store(true);
        generation_.fetch_add(1, std::memory_order_release);
        for (auto& worker : workers_) worker.join();
    }
    template <typename Task>
    void run(int task_count, Task&& task) {
        task_ = std::function<void(int)>(std::forward<Task>(task));
        task_count_ = task_count;
        next_task_.store(0, std::memory_order_relaxed);
        remaining_workers_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
        work();
        while (remaining_workers_.load(std::memory_order_acquire) != 0) __builtin_arm_yield();
    }
private:
    void work() {
        for (int task; (task = next_task_.fetch_add(1, std::memory_order_relaxed)) < task_count_;) task_(task);
    }
    void worker_loop() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        uint64_t seen_generation = 0;
        while (true) {
            uint64_t generation;
            for (long spins = 0; (generation = generation_.load(std::memory_order_acquire)) == seen_generation; ++spins)
                if (spins > 20000) std::this_thread::yield(); else __builtin_arm_yield();
            seen_generation = generation;
            if (stop_.load()) return;
            work();
            remaining_workers_.fetch_sub(1, std::memory_order_release);
        }
    }
    std::vector<std::thread> workers_;
    std::function<void(int)> task_;
    int task_count_ = 0;
    std::atomic<int> next_task_{0}, remaining_workers_{0};
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> stop_{false};
};

// Min-queue of (distance, base id). Mode pair: std::priority_queue<Scored> (original). Mode packed_key: one
// uint64 key per entry, (float bits << 32) | id. Squared distances are non-negative, so their bit patterns order
// like the values and the key order equals the pair order (distance, then id): pops are identical.
// Mode sorted_runs (--emission-queue runs): pushes between two reads form one run, sorted on the next read; a
// small heap over run heads merges the runs (same pop order: keys are unique).
class ScoredMinQueue {
public:
    explicit ScoredMinQueue(bool use_packed_keys, bool use_sorted_runs = false)
        : use_packed_keys_(use_packed_keys || use_sorted_runs), use_sorted_runs_(use_sorted_runs) {}
    bool empty() {
        if (use_sorted_runs_) { flush_pending_run(); return run_heads_.empty(); }
        return use_packed_keys_ ? packed_keys_.empty() : pairs_.empty();
    }
    void push(Scored entry) {
        if (!use_packed_keys_) { pairs_.push(entry); return; }
        uint32_t bits;
        std::memcpy(&bits, &entry.first, 4);
        const uint64_t key = (static_cast<uint64_t>(bits) << 32) | static_cast<uint32_t>(entry.second);
        if (use_sorted_runs_) { pending_run_.push_back(key); return; }
        packed_keys_.push_back(key);
        std::push_heap(packed_keys_.begin(), packed_keys_.end(), std::greater<uint64_t>());
    }
    Scored top() {
        if (!use_packed_keys_) return pairs_.top();
        if (use_sorted_runs_) flush_pending_run();
        const uint64_t key = use_sorted_runs_ ? run_heads_.front().first : packed_keys_.front();
        const uint32_t bits = static_cast<uint32_t>(key >> 32);
        float distance;
        std::memcpy(&distance, &bits, 4);
        return {distance, static_cast<int>(static_cast<uint32_t>(key))};
    }
    void pop() {
        if (!use_packed_keys_) { pairs_.pop(); return; }
        if (use_sorted_runs_) {
            flush_pending_run();
            std::pop_heap(run_heads_.begin(), run_heads_.end(), std::greater<std::pair<uint64_t, int>>());
            const int run = run_heads_.back().second;
            run_heads_.pop_back();
            if (run_cursors_[run].first < run_cursors_[run].second) {
                run_heads_.push_back({run_storage_[run_cursors_[run].first++], run});
                std::push_heap(run_heads_.begin(), run_heads_.end(), std::greater<std::pair<uint64_t, int>>());
            }
            return;
        }
        std::pop_heap(packed_keys_.begin(), packed_keys_.end(), std::greater<uint64_t>());
        packed_keys_.pop_back();
    }
private:
    void flush_pending_run() {
        if (pending_run_.empty()) return;
        std::sort(pending_run_.begin(), pending_run_.end());
        const size_t start = run_storage_.size();
        run_storage_.insert(run_storage_.end(), pending_run_.begin(), pending_run_.end());
        run_cursors_.push_back({start + 1, run_storage_.size()});
        run_heads_.push_back({run_storage_[start], static_cast<int>(run_cursors_.size()) - 1});
        std::push_heap(run_heads_.begin(), run_heads_.end(), std::greater<std::pair<uint64_t, int>>());
        pending_run_.clear();
    }
    bool use_packed_keys_, use_sorted_runs_;
    std::vector<uint64_t> pending_run_, run_storage_;
    std::vector<std::pair<size_t, size_t>> run_cursors_;  // [next, end) in run_storage_
    std::vector<std::pair<uint64_t, int>> run_heads_;     // min-heap of (head key, run)
    std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> pairs_;
    std::vector<uint64_t> packed_keys_;
};

class PCARankCertificate {
public:
    PCARankCertificate(const Matrix& base, int dimensions, const CertificateOptions& options,
                       hnswlib::DISTFUNC<float> distance, void* distance_parameter)
        : dimensions_(dimensions), options_(options), distance_(distance), distance_parameter_(distance_parameter) {
        const int n = base.rows, d = base.cols;
        rows_ = n;
        cols_ = d;
        Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> data(
            base.values.data(), n, d);
        Eigen::RowVectorXd mean = data.cast<double>().colwise().mean();
        Eigen::MatrixXd centered = data.cast<double>().rowwise() - mean;
        Eigen::MatrixXd covariance = (centered.transpose() * centered) / n;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
        Eigen::MatrixXd top = solver.eigenvectors().rightCols(dimensions).rowwise().reverse();  // d x dims
        mean_.assign(mean.data(), mean.data() + d);
        projection_.resize(static_cast<size_t>(d) * dimensions);  // row-major d x dims
        for (int r = 0; r < d; ++r)
            for (int c = 0; c < dimensions; ++c) projection_[static_cast<size_t>(r) * dimensions + c] = top(r, c);
        Eigen::MatrixXd projected = centered * top;

        layout_to_original_.resize(n);
        for (int i = 0; i < n; ++i) layout_to_original_[i] = i;
        if (options_.lazy_cluster_bounds && !options_.kmeans_layout)
            throw std::runtime_error("--lazy-bounds cluster requires --layout kmeans");
        if (options_.kmeans_layout)
            layout_to_original_ = kmeans_layout_order(projected.cast<float>(), options_.kmeans_clusters, 10,
                                                      &cluster_offsets_);
        if (options_.kmeans_layout) {
            layout_vectors_.resize(static_cast<size_t>(n) * d);
            for (int position = 0; position < n; ++position)
                std::memcpy(layout_vectors_.data() + static_cast<size_t>(position) * d,
                            base.row(layout_to_original_[position]), sizeof(float) * d);
            vectors_ = layout_vectors_.data();
        } else {
            vectors_ = base.values.data();
        }
        projected_.resize(static_cast<size_t>(n) * dimensions);
        residual_norms_.resize(n);
        for (int position = 0; position < n; ++position) {
            int i = layout_to_original_[position];
            double projected_squared = projected.row(i).squaredNorm();
            double total_squared = centered.row(i).squaredNorm();
            residual_norms_[position] = static_cast<float>(std::sqrt(std::max(0.0, total_squared - projected_squared)));
            for (int c = 0; c < dimensions; ++c)
                projected_[static_cast<size_t>(position) * dimensions + c] = projected(i, c);
        }
        if (options_.cascade && !options_.kmeans_layout) throw std::runtime_error("--cascade requires --layout kmeans");
        if (options_.lazy_cluster_bounds || options_.cascade) build_cluster_bounds();
        if (options_.cascade) build_cascade_levels();
        kCascadeChunkSize = options_.cascade_chunk_size;

        if (options_.threads > 1) thread_pool_ = std::make_unique<SpinThreadPool>(options_.threads);
        lower_bounds_.resize(n);
        upper_bounds_.resize(n);
        lower_bound_order_.resize(n);
        sorted_lower_bounds_.resize(n);
        selection_buffer_.resize(n);
        exact_distance_cache_.resize(n);
        radix_keys_.resize(n);
        radix_keys_swap_.resize(n);
        radix_ids_swap_.resize(n);
    }

    struct Breakdown {
        double bound_ms = 0, sort_ms = 0;
        size_t full_distance_count = 0, sorted_count = 0, bounded_count = 0, opened_cluster_count = 0;
    };
    long lazy_bound_order_violations = 0;

    // Diagnostic (--lazy-diagnostic 1): for threshold value (the last emitted distance), count vectors that each
    // cluster-level bound must open: [0] per-vector LB <= value, [1] oracle (cluster's min member LB <= value),
    // [2] ball bound (current LB_c), [3] per-dimension box bound in PCA space + residual range,
    // [4] annulus window |‖Pq-μ_c‖ - ‖Px-μ_c‖| <= sqrt(value) (binary-searchable per cluster),
    // [5] annulus + residual: (‖Pq-μ_c‖ - ‖Px-μ_c‖)^2 + (ρ_q - ρ_x)^2 <= value (two scalars per vector).
    std::array<size_t, 6> lazy_open_counts(const float* query, float value) {
        const int n = rows_, d = cols_, dims = dimensions_;
        std::vector<double> centered_query(d), projected_query(dims, 0.0);
        double query_squared = 0;
        for (int j = 0; j < d; ++j) centered_query[j] = query[j] - mean_[j], query_squared += centered_query[j] * centered_query[j];
        for (int j = 0; j < d; ++j)
            for (int c = 0; c < dims; ++c) projected_query[c] += centered_query[j] * projection_[static_cast<size_t>(j) * dims + c];
        double projected_query_squared = 0;
        for (int c = 0; c < dims; ++c) projected_query_squared += projected_query[c] * projected_query[c];
        float query_residual = static_cast<float>(std::sqrt(std::max(0.0, query_squared - projected_query_squared)));
        std::vector<float> query_projection(projected_query.begin(), projected_query.end());
        const size_t projected_dimension = dims;
        std::array<size_t, 6> counts{};
        const double value_root = std::sqrt(static_cast<double>(value));
        for (int c = 0; c + 1 < static_cast<int>(cluster_offsets_.size()); ++c) {
            const int first = cluster_offsets_[c], last = cluster_offsets_[c + 1], size = last - first;
            float minimum_member = std::numeric_limits<float>::infinity();
            for (int position = first; position < last; ++position) {
                float bound = vector_lower_bound(position, query_projection.data(), query_residual);
                minimum_member = std::min(minimum_member, bound);
                if (bound <= value) ++counts[0];
            }
            if (minimum_member <= value) counts[1] += size;
            float centroid_squared = l2_squared_neon(cluster_centroids_.data() + static_cast<size_t>(c) * dims,
                                                     query_projection.data(), &projected_dimension);
            const double query_to_centroid = std::sqrt(static_cast<double>(centroid_squared));
            for (int position = first; position < last; ++position) {
                double radial_gap = query_to_centroid - distance_to_centroid_[position];
                double residual_difference = static_cast<double>(residual_norms_[position]) - query_residual;
                if (std::abs(radial_gap) <= value_root) ++counts[4];
                if (radial_gap * radial_gap + residual_difference * residual_difference <= value) ++counts[5];
            }
            double residual_gap = std::max({0.0, static_cast<double>(cluster_residual_min_[c]) - query_residual,
                                            static_cast<double>(query_residual) - cluster_residual_max_[c]});
            double ball_gap = std::max(0.0, std::sqrt(static_cast<double>(centroid_squared)) - cluster_radius_[c]);
            if (ball_gap * ball_gap + residual_gap * residual_gap <= value) counts[2] += size;
            double box = residual_gap * residual_gap;
            for (int j = 0; j < dims; ++j) {
                double low = cluster_box_min_[static_cast<size_t>(c) * dims + j], high = cluster_box_max_[static_cast<size_t>(c) * dims + j];
                double gap = std::max({0.0, low - query_projection[j], query_projection[j] - high});
                box += gap * gap;
            }
            if (box <= value) counts[3] += size;
        }
        return counts;
    }  // tooling check: a vector's LB below its cluster's LB_c (must stay 0)

    // Emits `depth` base IDs satisfying the m-rank contract; fills cumulative milliseconds per output.
    // use_cutoff (depth known up front): only vectors with LB <= U are sorted, where U >= the true (depth+m)-th
    // smallest distance. Every emitted result has true rank <= depth + m, so its distance is <= U and every
    // vector the certificate can need has LB <= U. U is either the (depth+m)-th smallest upper bound
    // UB(x)^2 = ||P q - P x||^2 + (rho_q + rho_x)^2, or (exact_cutoff) the largest exact distance among the
    // depth+m smallest-LB vectors (any depth+m vectors bound the (depth+m)-th smallest distance from above).
    std::vector<int> emit(const float* query, int order_budget_m, int depth, std::vector<double>& latency_ms,
                          Breakdown& breakdown, bool use_cutoff = false, bool use_lazy = false,
                          bool use_cascade = false) {
        auto start = Clock::now();
        kPrefetchDistance = use_cascade ? std::max(1, options_.emission_prefetch_distance) : 4;  // cascade-only knob
        CertificatePhaseProfile unused_profile;
        CertificatePhaseProfile& profile = g_certificate_profile ? *g_certificate_profile : unused_profile;
        auto phase_start = profile_now();
        const int n = rows_, d = cols_, dims = dimensions_;
        const bool use_upper_bound_cutoff = use_cutoff && !options_.exact_cutoff;
        std::vector<double> centered_query(d), projected_query(dims, 0.0);
        double query_squared = 0;
        for (int j = 0; j < d; ++j) {
            centered_query[j] = query[j] - mean_[j];
            query_squared += centered_query[j] * centered_query[j];
        }
        for (int j = 0; j < d; ++j) {
            const double* row = projection_.data() + static_cast<size_t>(j) * dims;
            for (int c = 0; c < dims; ++c) projected_query[c] += centered_query[j] * row[c];
        }
        double projected_query_squared = 0;
        for (int c = 0; c < dims; ++c) projected_query_squared += projected_query[c] * projected_query[c];
        float query_residual = static_cast<float>(std::sqrt(std::max(0.0, query_squared - projected_query_squared)));
        std::vector<float> projected_query_float(projected_query.begin(), projected_query.end());
        const size_t projected_dimension = dims;
        profile_add(profile.query_projection, phase_start);
        phase_start = profile_now();

        int sorted_count = n, prescored_count = 0;
        size_t full_distance_count = 0;
        float cutoff = std::numeric_limits<float>::infinity();
        // ---- lazy cluster bounds: per-vector LBs only for opened clusters (see open_clusters_until).
        LazyState lazy;
        if (use_lazy) {
            const int cluster_count = static_cast<int>(cluster_offsets_.size()) - 1;
            lazy.cluster_order.resize(cluster_count);
            for (int c = 0; c < cluster_count; ++c) {
                float centroid_squared = l2_squared_neon(cluster_centroids_.data() + static_cast<size_t>(c) * dims,
                                                         projected_query_float.data(), &projected_dimension);
                double projected_gap = std::max(0.0, std::sqrt(static_cast<double>(centroid_squared)) - cluster_radius_[c]);
                double residual_gap = std::max({0.0, static_cast<double>(cluster_residual_min_[c]) - query_residual,
                                                static_cast<double>(query_residual) - cluster_residual_max_[c]});
                // Extra 1e-3 relative slack on top of the per-vector 1e-4 keeps LB_c <= LB(x) under float rounding.
                double bound = (projected_gap * projected_gap + residual_gap * residual_gap) * (1.0 - 1e-3) - 2e-6;
                lazy.cluster_order[c] = {static_cast<float>(std::max(0.0, bound)), c};
            }
            std::sort(lazy.cluster_order.begin(), lazy.cluster_order.end());
            lazy.threshold = cluster_count ? lazy.cluster_order[0].first : std::numeric_limits<float>::infinity();
            lazy.query_projection = projected_query_float.data();
            lazy.query_residual = query_residual;
            sorted_count = 0;
            cutoff = lazy.threshold;
            profile_add(profile.lazy_cluster_bounds, phase_start);
            breakdown.bound_ms = milliseconds_since(start);
            open_clusters_until(lazy, 0.0f, 1, sorted_count, profile);
            cutoff = lazy.threshold;
            phase_start = profile_now();
        }
        if (use_cascade) {
            cascade_bounds(query, projected_query, query_residual, std::min(depth + order_budget_m, n), sorted_count,
                           cutoff, full_distance_count, breakdown, profile);
            breakdown.bound_ms = milliseconds_since(start);
            phase_start = profile_now();
        }
        for (int i = 0; i < (use_lazy || use_cascade ? 0 : n); ++i) {
            float sum = l2_squared_neon(projected_.data() + static_cast<size_t>(i) * dims, projected_query_float.data(),
                                        &projected_dimension);
            float residual_gap = residual_norms_[i] - query_residual;
            // Relative + absolute slack covers float32 rounding in bounds and in exact distances.
            lower_bounds_[i] = std::max(0.0f, (sum + residual_gap * residual_gap) * (1.0f - 1e-4f) - 1e-6f);
            if (use_upper_bound_cutoff) {  // same projected distance, other residual sign
                float residual_sum = residual_norms_[i] + query_residual;
                upper_bounds_[i] = (sum + residual_sum * residual_sum) * (1.0f + 1e-4f) + 1e-6f;
            }
        }
        if (!use_lazy && !use_cascade) {
            breakdown.bound_ms = milliseconds_since(start);
            profile_add(profile.bound_scan, phase_start);
        }
        phase_start = profile_now();
        if (use_lazy || use_cascade) {
            // sorted list already built by open_clusters_until / cascade_bounds
        } else if (use_cutoff) {
            int cutoff_rank = std::min(depth + order_budget_m, n) - 1;
            if (use_upper_bound_cutoff) {
                std::nth_element(upper_bounds_.begin(), upper_bounds_.begin() + cutoff_rank, upper_bounds_.end());
                cutoff = upper_bounds_[cutoff_rank];
                profile_add(profile.cutoff_select, phase_start);
            } else {
                const int prescore_rank = std::min(
                    n - 1, std::max(cutoff_rank, static_cast<int>(std::ceil(options_.prescore_factor * (cutoff_rank + 1))) - 1));
                std::copy(lower_bounds_.begin(), lower_bounds_.end(), selection_buffer_.begin());
                std::nth_element(selection_buffer_.begin(), selection_buffer_.begin() + prescore_rank, selection_buffer_.end());
                const float kth_lower_bound = selection_buffer_[prescore_rank];
                profile_add(profile.cutoff_select, phase_start);
                phase_start = profile_now();
                // Exact distances of every vector with LB <= kth_lower_bound (>= f*(depth+m) vectors), in memory
                // order. U = (depth+m)-th smallest of these exact distances: any set of vectors containing at least
                // depth+m members bounds the true (depth+m)-th smallest distance from above. The prescored vectors
                // are the first vectors of the LB order, so the emission phase reuses them.
                distance_batch_ids_.clear();
                for (int i = 0; i < n; ++i)
                    if (lower_bounds_[i] <= kth_lower_bound) distance_batch_ids_.push_back(i);
                prescored_distances_.clear();
                score_batch(query, [&](int node, float distance) {
                    exact_distance_cache_[node] = distance;
                    prescored_distances_.push_back(distance);
                });
                std::nth_element(prescored_distances_.begin(), prescored_distances_.begin() + cutoff_rank,
                                 prescored_distances_.end());
                cutoff = prescored_distances_[cutoff_rank];
                prescored_count = static_cast<int>(distance_batch_ids_.size());
                full_distance_count += prescored_count;
                profile_add(profile.cutoff_exact_distance, phase_start);
            }
            phase_start = profile_now();
            sorted_count = 0;
            for (int i = 0; i < n; ++i)
                if (lower_bounds_[i] <= cutoff) lower_bound_order_[sorted_count++] = i;
            profile_add(profile.cutoff_filter, phase_start);
            phase_start = profile_now();
        } else {
            for (int i = 0; i < n; ++i) lower_bound_order_[i] = i;
        }
        if (!use_lazy) {
            sort_lower_bound_range(0, sorted_count);
            breakdown.sort_ms = milliseconds_since(start) - breakdown.bound_ms;
            profile_add(profile.sort, phase_start);
        }
        if (use_cascade && options_.speculative_scoring && thread_pool_ && sorted_count > 0) {
            // Exact distances, in parallel, for the LB-order prefix with LB <= V, where V = depth-th smallest
            // prescored distance >= the true depth-th distance. They land in the prescore cache, which emission
            // reads instead of recomputing; the emission logic and outputs are unchanged.
            auto speculative_start = profile_now();
            const int value_rank = std::min(depth, static_cast<int>(prescored_distances_.size())) - 1;
            const float speculative_value = radix_select_smallest(prescored_distances_, value_rank);
            const int speculative_count = static_cast<int>(
                std::upper_bound(sorted_lower_bounds_.begin(), sorted_lower_bounds_.begin() + sorted_count, speculative_value) -
                sorted_lower_bounds_.begin());
            distance_batch_ids_.clear();
            for (int s = 0; s < speculative_count; ++s)
                if (prescore_stamp_[lower_bound_order_[s]] != prescore_stamp_value_) distance_batch_ids_.push_back(lower_bound_order_[s]);
            std::sort(distance_batch_ids_.begin(), distance_batch_ids_.end());
            parallel_score_batch(query);
            for (size_t b = 0; b < distance_batch_ids_.size(); ++b) {
                exact_distance_cache_[distance_batch_ids_[b]] = batch_distances_[b];
                prescore_stamp_[distance_batch_ids_[b]] = prescore_stamp_value_;
            }
            speculative_distance_count_ += distance_batch_ids_.size();
            profile_add(profile.speculative_scoring, speculative_start);
        }
        auto emission_start = profile_now();

        // Counts unscored-or-scored vectors with LB <= value. Above the cutoff the sorted list is incomplete,
        // so the count is unknown: report "more than everything" to force scoring the whole list.
        auto extend_lazy_until = [&](float value, int minimum_sorted_count) {
            if (!use_lazy) return;
            if (value < lazy.threshold && minimum_sorted_count <= sorted_count) return;
            auto extension_start = profile_now();
            open_clusters_until(lazy, value, minimum_sorted_count, sorted_count, profile);
            cutoff = lazy.threshold;
            profile_add(profile.lazy_extension, extension_start);
        };
        auto lower_bound_count_at_most = [&](float value) {
            extend_lazy_until(value, 0);
            if (value > cutoff) return sorted_count + n;
            return static_cast<int>(std::upper_bound(sorted_lower_bounds_.begin(),
                                                     sorted_lower_bounds_.begin() + sorted_count, value) -
                                    sorted_lower_bounds_.begin());
        };
        // O(1) form of "lower_bound_count_at_most(value) > limit": true iff the (limit+1)-th smallest LB <= value.
        auto lower_bound_count_exceeds = [&](float value, int limit) {
            extend_lazy_until(value, 0);
            if (value > cutoff) return true;
            if (limit >= sorted_count) return false;
            return sorted_lower_bounds_[limit] <= value;
        };
        ScoredMinQueue scored_unemitted(options_.packed_key_queue, options_.sorted_run_queue);
        for (int s = 0; s < prescored_count; ++s) {  // prescored vectors are exactly the LB-order prefix
            int node = lower_bound_order_[s];
            scored_unemitted.push({exact_distance_cache_[node], layout_to_original_[node]});
        }
        int scored_pointer = prescored_count;
        std::vector<Scored> emitted_sorted;
        std::vector<int> output_ids;
        for (int position = 1; position <= depth; ++position) {
            while (true) {
                int target;
                if (!scored_unemitted.empty()) {
                    const Scored candidate = scored_unemitted.top();
                    int closer_emitted;
                    if (options_.constant_time_check && (emitted_sorted.empty() || emitted_sorted.back() < candidate))
                        closer_emitted = static_cast<int>(emitted_sorted.size());
                    else
                        closer_emitted = static_cast<int>(std::lower_bound(emitted_sorted.begin(), emitted_sorted.end(),
                                                                           candidate) - emitted_sorted.begin());
                    int allowed_unknown = position + order_budget_m - closer_emitted - 1;
                    int due_rank = position - order_budget_m;
                    Scored due{};
                    if (due_rank >= 1)  // due_rank-th smallest of emitted ∪ {candidate}
                        due = due_rank - 1 < closer_emitted ? emitted_sorted[due_rank - 1]
                              : due_rank - 1 == closer_emitted ? candidate
                                                                : emitted_sorted[due_rank - 2];
                    if (options_.constant_time_check &&
                        !lower_bound_count_exceeds(candidate.first, scored_pointer + allowed_unknown) &&
                        (due_rank < 1 || !lower_bound_count_exceeds(due.first, scored_pointer)))
                        break;
                    target = lower_bound_count_at_most(candidate.first) - allowed_unknown;
                    if (due_rank >= 1) target = std::max(target, lower_bound_count_at_most(due.first));
                    if (target <= scored_pointer) break;
                } else {
                    target = scored_pointer + 1;
                }
                extend_lazy_until(0.0f, target);
                if (scored_pointer == sorted_count && target > sorted_count)
                    throw std::runtime_error("cutoff too small: threshold above U after scoring every LB <= U");
                // Buffered scoring: score at least distance_batch_size vectors (in LB order) at once, visiting
                // them in ascending memory position. Scoring extra vectors never invalidates the certificate
                // (more vectors are known exactly); with m > 0 it may change which valid output wins.
                const int batch_size = use_cascade && options_.cascade_distance_batch_size > 0
                                           ? options_.cascade_distance_batch_size : options_.distance_batch_size;
                target = std::min(std::max(target, scored_pointer + batch_size), sorted_count);
                auto distance_start = profile_now();
                distance_batch_ids_.assign(lower_bound_order_.begin() + scored_pointer,
                                           lower_bound_order_.begin() + target);
                std::sort(distance_batch_ids_.begin(), distance_batch_ids_.end());
                if (use_cascade) {  // vectors prescored for U reuse their exact distance
                    size_t kept = 0;
                    for (int node : distance_batch_ids_) {
                        if (prescore_stamp_[node] == prescore_stamp_value_)
                            scored_unemitted.push({exact_distance_cache_[node], layout_to_original_[node]});
                        else
                            distance_batch_ids_[kept++] = node;
                    }
                    distance_batch_ids_.resize(kept);
                }
                if (thread_pool_ && options_.parallel_emission_minimum > 0 &&
                    static_cast<int>(distance_batch_ids_.size()) >= options_.parallel_emission_minimum) {
                    parallel_score_batch(query);
                    for (size_t b = 0; b < distance_batch_ids_.size(); ++b)
                        scored_unemitted.push({batch_distances_[b], layout_to_original_[distance_batch_ids_[b]]});
                } else {
                    score_batch(query, [&](int node, float distance) {
                        scored_unemitted.push({distance, layout_to_original_[node]});
                    });
                }
                full_distance_count += target - scored_pointer;
                scored_pointer = target;
                profile_add(profile.emission_distance, distance_start);
            }
            Scored candidate = scored_unemitted.top();
            scored_unemitted.pop();
            if (emitted_sorted.empty() || emitted_sorted.back() < candidate)
                emitted_sorted.push_back(candidate);
            else
                emitted_sorted.insert(std::lower_bound(emitted_sorted.begin(), emitted_sorted.end(), candidate), candidate);
            output_ids.push_back(candidate.second);
            latency_ms.push_back(milliseconds_since(start));
        }
        profile_add(profile.emission_total, emission_start);
        breakdown.full_distance_count = full_distance_count;
        breakdown.sorted_count = sorted_count;
        if (!use_cascade) breakdown.bounded_count = use_lazy ? lazy.opened_vector_count : n;
        breakdown.opened_cluster_count = use_lazy ? lazy.opened_cluster_count : cluster_offsets_.size() - 1;
        if (g_profile_enabled) {
            profile.cutoff_size += sorted_count;
            profile.bounded_count += breakdown.bounded_count;
        }
        return output_ids;
    }

private:
    // Precomputes per-level PCA blocks for the cascade: level l holds coordinates [L_{l-1}, L_l) of every vector
    // (contiguous, layout order) and the norm of everything beyond L_l (remaining PCA coordinates + residual).
    void build_cascade_levels() {
        const int n = rows_, dims = dimensions_;
        int previous = 0;
        for (int level_end : options_.cascade_dimensions) {
            if (level_end <= previous || level_end > dims || (level_end - previous) % 4 != 0)
                throw std::runtime_error("--cascade-dims must increase in multiples of 4 up to --pca-dimensions");
            const int width = level_end - previous;
            std::vector<float> block(static_cast<size_t>(n) * width), beyond(n);
            for (int position = 0; position < n; ++position) {
                const float* row = projected_.data() + static_cast<size_t>(position) * dims;
                std::memcpy(block.data() + static_cast<size_t>(position) * width, row + previous, sizeof(float) * width);
                double tail = static_cast<double>(residual_norms_[position]) * residual_norms_[position];
                for (int j = level_end; j < dims; ++j) tail += static_cast<double>(row[j]) * row[j];
                beyond[position] = static_cast<float>(std::sqrt(tail));
            }
            cascade_level_begin_.push_back(previous);
            cascade_level_width_.push_back(width);
            cascade_blocks_.push_back(std::move(block));
            cascade_beyond_norms_.push_back(std::move(beyond));
            previous = level_end;
        }
        if (previous != dims) throw std::runtime_error("--cascade-dims must end at --pca-dimensions");
        if (options_.cascade_int8) build_int8_first_level();
        if (options_.cascade_packed) build_packed_levels();
        if (options_.cascade_int8 && cascade_blocks_.size() > 1) {  // level-1 block widened to [0, L_1)
            const int width = cascade_level_begin_[1] + cascade_level_width_[1];
            level1_float_block_.resize(static_cast<size_t>(n) * width);
            for (int position = 0; position < n; ++position)
                std::memcpy(level1_float_block_.data() + static_cast<size_t>(position) * width,
                            projected_.data() + static_cast<size_t>(position) * dims, sizeof(float) * width);
        }
        prescore_stamp_.assign(n, 0);
        cascade_partial_sums_.resize(n);
        cascade_survivor_bounds_.resize(n);
    }

    // int8 first level (16 PCA coordinates): code c_j = clamp(round((p_j - low_j) / step), 0, 255) with one step for
    // all 16 coordinates (so the code distance is a plain uint8 dot product). Stored per vector: the exact
    // quantization error e_x = ||p - x_hat|| (rounded up), which makes any clipping or rounding safe.
    void build_int8_first_level() {
        const int n = rows_, dims = dimensions_;
        if (options_.cascade_dimensions[0] != 16) throw std::runtime_error("--cascade-quantize int8 needs first level 16");
        std::vector<double> coordinate_mean(16, 0.0), coordinate_variance(16, 0.0);
        for (int position = 0; position < n; ++position)
            for (int j = 0; j < 16; ++j) coordinate_mean[j] += projected_[static_cast<size_t>(position) * dims + j];
        for (int j = 0; j < 16; ++j) coordinate_mean[j] /= n;
        for (int position = 0; position < n; ++position)
            for (int j = 0; j < 16; ++j) {
                double delta = projected_[static_cast<size_t>(position) * dims + j] - coordinate_mean[j];
                coordinate_variance[j] += delta * delta;
            }
        double largest_deviation = 0;
        for (int j = 0; j < 16; ++j) largest_deviation = std::max(largest_deviation, std::sqrt(coordinate_variance[j] / n));
        int8_step_ = static_cast<float>(2.0 * options_.int8_clip_deviations * largest_deviation / 255.0);
        int8_low_.resize(16);
        for (int j = 0; j < 16; ++j) int8_low_[j] = static_cast<float>(coordinate_mean[j] - 127.5 * int8_step_);
        int8_codes_.resize(static_cast<size_t>(n) * 16);
        int8_error_.resize(n);
        for (int position = 0; position < n; ++position) {
            double error_squared = 0;
            for (int j = 0; j < 16; ++j) {
                double value = projected_[static_cast<size_t>(position) * dims + j];
                double code = std::min(255.0, std::max(0.0, std::round((value - int8_low_[j]) / int8_step_)));
                int8_codes_[static_cast<size_t>(position) * 16 + j] = static_cast<uint8_t>(code);
                double delta = value - (static_cast<double>(int8_low_[j]) + code * int8_step_);
                error_squared += delta * delta;
            }
            int8_error_[position] = static_cast<float>(std::sqrt(error_squared) * (1.0 + 1e-6) + 1e-6);
        }
    }

    // Packed cascade (--cascade-quantize packed). A level is a set of coordinates whose squared distances sum to at
    // most ||q - x||^2: some PCA coordinates plus the "beyond" norm beta_L (norm of every PCA coordinate >= L and the
    // residual). Coordinates are uint8 codes in groups of 16 sharing one step, so a group's squared code distance is
    // one udot. LB = (max(0, sqrt(sum_g step_g^2 S_g) - e_q - e_x))^2, e_x = exact per-vector quantization error
    // (stored as a byte, rounded up; 255 = unknown -> LB 0), e_q = the query's rounding error.
    //   level 0 (16 B, scanned for every vector): p0..p14, beta_15
    //   level 1 (64 B record, survivors):        beta_62, p0..p61, error byte
    //   level 2 (float, survivors):              the pca64 LB itself (p0..p63 + residual)
    struct PackedLevel {
        int coordinate_count = 0;                // codes used (<= 16 * group_count)
        int group_count = 0;
        std::vector<float> step;                 // per group
        std::vector<float> low;                  // per coordinate
        float error_unit = 0;                    // error byte * error_unit >= e_x
        // --packed-rotation 1: coordinates are R (v - center) with a random orthogonal R (distances unchanged),
        // which spreads the variance evenly so one step per group fits every coordinate.
        bool rotated = false;
        std::vector<double> center;              // per coordinate
        Eigen::MatrixXd rotation;                // coordinate_count x coordinate_count
    };
    // level coordinates (rotated if enabled) of a projected row + residual norm
    void packed_level_values(int level, const float* row, double residual, double* values) const {
        const PackedLevel& packed = packed_levels_[level];
        packed_coordinates(level, row, residual, dimensions_, values);
        if (!packed.rotated) return;
        const int coordinates = packed.coordinate_count;
        Eigen::VectorXd centered(coordinates);
        for (int j = 0; j < coordinates; ++j) centered[j] = values[j] - packed.center[j];
        Eigen::VectorXd turned = packed.rotation * centered;
        for (int j = 0; j < coordinates; ++j) values[j] = turned[j];
    }
    // coordinate values of a vector for level 0 / 1 from its projected row and residual norm
    static void packed_coordinates(int level, const float* row, double residual, int dims, double* values) {
        auto beyond = [&](int from) {
            double tail = residual * residual;
            for (int j = from; j < dims; ++j) tail += static_cast<double>(row[j]) * row[j];
            return std::sqrt(tail);
        };
        if (level == 0) {
            for (int j = 0; j < 15; ++j) values[j] = row[j];
            values[15] = beyond(15);
        } else {
            values[0] = beyond(62);
            for (int j = 0; j < 62; ++j) values[1 + j] = row[j];
        }
    }
    void build_packed_levels() {
        const int n = rows_, dims = dimensions_;
        if (dims != 64) throw std::runtime_error("--cascade-quantize packed needs --pca-dimensions 64");
        packed_levels_.resize(2);
        packed_levels_[0].coordinate_count = 16, packed_levels_[0].group_count = 1;
        packed_levels_[1].coordinate_count = 63, packed_levels_[1].group_count = 4;
        packed_codes_[0].assign(static_cast<size_t>(n) * 16, 0);
        packed_codes_[1].assign(static_cast<size_t>(n) * 64, 0);
        packed_level0_error_.assign(n, 0);
        for (int level = 0; level < 2; ++level) {
            PackedLevel& packed = packed_levels_[level];
            const int coordinates = packed.coordinate_count;
            std::vector<double> mean(coordinates, 0.0), variance(coordinates, 0.0), values(64);
            for (int position = 0; position < n; ++position) {
                packed_coordinates(level, projected_.data() + static_cast<size_t>(position) * dims, residual_norms_[position], dims, values.data());
                for (int j = 0; j < coordinates; ++j) mean[j] += values[j];
            }
            for (int j = 0; j < coordinates; ++j) mean[j] /= n;
            if (options_.packed_rotation) {
                std::mt19937 rotation_rng(1234 + level);
                std::normal_distribution<double> gaussian(0.0, 1.0);
                Eigen::MatrixXd random_matrix(coordinates, coordinates);
                for (int r = 0; r < coordinates; ++r)
                    for (int c = 0; c < coordinates; ++c) random_matrix(r, c) = gaussian(rotation_rng);
                Eigen::HouseholderQR<Eigen::MatrixXd> decomposition(random_matrix);
                packed.rotation = decomposition.householderQ() * Eigen::MatrixXd::Identity(coordinates, coordinates);
                packed.center = mean;
                packed.rotated = true;
                std::fill(mean.begin(), mean.end(), 0.0);  // rotated coordinates are centered
            }
            for (int position = 0; position < n; ++position) {
                packed_level_values(level, projected_.data() + static_cast<size_t>(position) * dims, residual_norms_[position], values.data());
                for (int j = 0; j < coordinates; ++j) variance[j] += (values[j] - mean[j]) * (values[j] - mean[j]);
            }
            packed.step.assign(packed.group_count, 0.0f);
            packed.low.assign(coordinates, 0.0f);
            double unclipped_error_squared = 0;
            for (int group = 0; group < packed.group_count; ++group) {
                double largest_deviation = 0;
                for (int j = 16 * group; j < std::min(coordinates, 16 * group + 16); ++j)
                    largest_deviation = std::max(largest_deviation, std::sqrt(variance[j] / n));
                packed.step[group] = static_cast<float>(2.0 * options_.int8_clip_deviations * largest_deviation / 255.0);
                for (int j = 16 * group; j < std::min(coordinates, 16 * group + 16); ++j) {
                    packed.low[j] = static_cast<float>(mean[j] - 127.5 * packed.step[group]);
                    unclipped_error_squared += 0.25 * packed.step[group] * packed.step[group];
                }
            }
            packed.error_unit = static_cast<float>(std::sqrt(unclipped_error_squared) / 64.0);
            uint8_t* codes = packed_codes_[level].data();
            const int record_bytes = level == 0 ? 16 : 64;
            for (int position = 0; position < n; ++position) {
                packed_level_values(level, projected_.data() + static_cast<size_t>(position) * dims, residual_norms_[position], values.data());
                double error_squared = 0;
                for (int j = 0; j < coordinates; ++j) {
                    const double step = packed.step[j / 16];
                    double code = std::min(255.0, std::max(0.0, std::round((values[j] - packed.low[j]) / step)));
                    codes[static_cast<size_t>(position) * record_bytes + j] = static_cast<uint8_t>(code);
                    double delta = values[j] - (static_cast<double>(packed.low[j]) + code * step);
                    error_squared += delta * delta;
                }
                // rounded up with margin; 255 marks "too large to store" (bound treated as 0)
                double units = std::ceil(std::sqrt(error_squared) * (1.0 + 1e-5) / packed.error_unit + 1e-3);
                uint8_t error_byte = units >= 255 ? 255 : static_cast<uint8_t>(units);
                if (level == 0) packed_level0_error_[position] = error_byte;
                else codes[static_cast<size_t>(position) * 64 + 63] = error_byte;
            }
        }
    }

    // Cascade (exact, cutoff known only through U):
    //  1. U = (depth+m)-th smallest exact distance among the vectors of the k-means clusters nearest to P q
    //     (at least max(prescore_min, f*(depth+m)) vectors). Any depth+m vectors bound the true (depth+m)-th
    //     smallest distance from above, so U is a valid cutoff.
    //  2. Level l LB_l(x)^2 = sum_{j<L_l} (Pq-Px)_j^2 + (beyond_l(q) - beyond_l(x))^2 <= true distance; LB_l grows with l
    //     and the last level equals the pca64 LB. Each level keeps only vectors with LB_l <= U.
    //  3. Survivors carry their last-level LB into the usual sorted list. Every dropped vector has a valid LB > U.
    void cascade_bounds(const float* query, const std::vector<double>& projected_query, float query_residual,
                        int cutoff_count, int& sorted_count, float& cutoff, size_t& full_distance_count,
                        Breakdown& breakdown, CertificatePhaseProfile& profile) {
        auto phase_start = profile_now();
        const int n = rows_, dims = dimensions_, level_count = static_cast<int>(cascade_blocks_.size());
        const int cluster_count = static_cast<int>(cluster_offsets_.size()) - 1;
        std::vector<float> query_projection(projected_query.begin(), projected_query.end());
        const size_t projected_dimension = dims;
        // ---- 1. prescore nearest clusters for U
        if (++prescore_stamp_value_ == 0) std::fill(prescore_stamp_.begin(), prescore_stamp_.end(), 0), prescore_stamp_value_ = 1;
        cluster_ranking_.resize(cluster_count);
        for (int c = 0; c < cluster_count; ++c)
            cluster_ranking_[c] = {l2_squared_neon(cluster_centroids_.data() + static_cast<size_t>(c) * dims,
                                                   query_projection.data(), &projected_dimension), c};
        const size_t prescore_target = std::min<size_t>(
            n, std::max<size_t>({static_cast<size_t>(cutoff_count), static_cast<size_t>(options_.cascade_prescore_minimum),
                                 static_cast<size_t>(std::ceil(options_.cascade_prescore_factor * cutoff_count))}));
        prescored_distances_.clear();
        int ranked = 0;
        if (options_.parallel_prescore && thread_pool_) {
            prescore_positions_.clear();
            while (prescore_positions_.size() < prescore_target) {
                std::nth_element(cluster_ranking_.begin() + ranked, cluster_ranking_.begin() + ranked, cluster_ranking_.end());
                const int cluster = cluster_ranking_[ranked++].second;
                for (int position = cluster_offsets_[cluster]; position < cluster_offsets_[cluster + 1]; ++position)
                    prescore_positions_.push_back(position);
            }
            const int prescore_count = static_cast<int>(prescore_positions_.size());
            profile_add(profile.cascade_prescore_selection, phase_start);
            prescored_distances_.resize(prescore_count);
            const int task_size = 256, task_count = (prescore_count + task_size - 1) / task_size;
            thread_pool_->run(task_count, [&](int task) {
                const int first = task * task_size, last = std::min(prescore_count, first + task_size);
                for (int index = first; index < last; ++index) {
                    const int position = prescore_positions_[index];
                    float distance = distance_(query, vector_at(position), distance_parameter_);
                    exact_distance_cache_[position] = distance;
                    prescore_stamp_[position] = prescore_stamp_value_;
                    prescored_distances_[index] = distance;
                }
            });
        }
        while (prescored_distances_.size() < prescore_target) {
            // partial selection: bring the next-nearest cluster to position `ranked`
            std::nth_element(cluster_ranking_.begin() + ranked, cluster_ranking_.begin() + ranked, cluster_ranking_.end());
            const int cluster = cluster_ranking_[ranked++].second;
            for (int position = cluster_offsets_[cluster]; position < cluster_offsets_[cluster + 1]; ++position) {
                float distance = distance_(query, vector_at(position), distance_parameter_);
                exact_distance_cache_[position] = distance;
                prescore_stamp_[position] = prescore_stamp_value_;
                prescored_distances_.push_back(distance);
            }
        }
        full_distance_count += prescored_distances_.size();
        auto nth_start = profile_now();
        if (options_.radix_select_cutoff) {
            cutoff = radix_select_smallest(prescored_distances_, cutoff_count - 1);
        } else {
            std::nth_element(prescored_distances_.begin(), prescored_distances_.begin() + (cutoff_count - 1),
                             prescored_distances_.end());
            cutoff = prescored_distances_[cutoff_count - 1];
        }
        profile_add(profile.cascade_prescore_select_u, nth_start);
        profile_add(profile.cascade_prescore, phase_start);
        phase_start = profile_now();
        // ---- 2. per chunk of the layout: level 0 over every vector, then refine its survivors. Chunks are
        //         independent (each writes only into its own index range), so they run in parallel with --threads.
        CascadeQuery cascade_query;
        cascade_query.threshold = cutoff;
        cascade_query.projection = query_projection.data();
        cascade_query.query_residual = query_residual;
        cascade_query.beyond.resize(level_count);
        for (int level = 0; level < level_count; ++level) {
            double tail = static_cast<double>(query_residual) * query_residual;
            for (int j = cascade_level_begin_[level] + cascade_level_width_[level]; j < dims; ++j)
                tail += projected_query[j] * projected_query[j];
            cascade_query.beyond[level] = static_cast<float>(std::sqrt(tail));
        }
        if (options_.cascade_int8) {
            // ||Pq - Px||_16 >= step * (||u_int - c|| - e_q) - e_x, where u = (Pq - low)/step clamped to the code box
            // (clamping only moves u closer to every code), u_int = round(u), e_q = ||u_clamped - u_int||.
            double query_rounding_squared = 0;
            for (int j = 0; j < 16; ++j) {
                double u = std::min(255.0, std::max(0.0, (projected_query[j] - int8_low_[j]) / int8_step_));
                double rounded = std::round(u);
                cascade_query.codes[j] = static_cast<uint8_t>(rounded);
                query_rounding_squared += (u - rounded) * (u - rounded);
            }
            cascade_query.rounding_scaled =
                static_cast<float>(std::sqrt(query_rounding_squared) * int8_step_ * (1.0 + 1e-6));
        }
        if (options_.cascade_packed) {
            std::vector<double> values(64);
            for (int level = 0; level < 2; ++level) {
                const PackedLevel& packed = packed_levels_[level];
                // query coordinates: projected query row + query residual
                std::vector<float> query_row(query_projection.begin(), query_projection.end());
                packed_level_values(level, query_row.data(), query_residual, values.data());
                double rounding_squared = 0;
                for (int j = 0; j < 64; ++j) {
                    if (j >= packed.coordinate_count) { cascade_query.packed_codes[level][j] = 0; continue; }
                    const double step = packed.step[j / 16];
                    double u = std::min(255.0, std::max(0.0, (values[j] - packed.low[j]) / step));
                    double rounded = std::round(u);
                    cascade_query.packed_codes[level][j] = static_cast<uint8_t>(rounded);
                    rounding_squared += (u - rounded) * (u - rounded) * step * step;
                }
                cascade_query.packed_rounding[level] = static_cast<float>(std::sqrt(rounding_squared) * (1.0 + 1e-5) + 1e-6);
            }
        }
        const int chunk_count = (n + kCascadeChunkSize - 1) / kCascadeChunkSize;
        chunk_survivor_counts_.assign(chunk_count, 0);
        chunk_level_survivors_.assign(static_cast<size_t>(chunk_count) * 8, 0);
        auto run_chunk = [&](int chunk) {
            const int begin = chunk * kCascadeChunkSize, end = std::min(n, begin + kCascadeChunkSize);
            chunk_survivor_counts_[chunk] =
                cascade_chunk(cascade_query, begin, end, chunk_level_survivors_.data() + static_cast<size_t>(chunk) * 8);
        };
        if (thread_pool_) thread_pool_->run(chunk_count, run_chunk);
        else for (int chunk = 0; chunk < chunk_count; ++chunk) run_chunk(chunk);
        profile_add(profile.bound_scan, phase_start);
        phase_start = profile_now();
        // ---- 3. concatenate chunk survivors (ascending position) and publish their last-level LB
        int survivor_count = 0;
        for (int chunk = 0; chunk < chunk_count; ++chunk) {
            const int begin = chunk * kCascadeChunkSize;
            for (int s = 0; s < chunk_survivor_counts_[chunk]; ++s) {
                const int position = lower_bound_order_[begin + s];
                const float bound = std::max(0.0f, cascade_survivor_bounds_[begin + s]);
                lower_bounds_[position] = bound;
                std::memcpy(&radix_keys_[survivor_count], &bound, sizeof(float));  // sort keys without a gather
                lower_bound_order_[survivor_count++] = position;
            }
            if (g_profile_enabled) {
                const double* chunk_statistics = chunk_level_survivors_.data() + static_cast<size_t>(chunk) * 8;
                for (int level = 0; level < level_count && level < 6; ++level)
                    profile.cascade_level_survivors[level] += chunk_statistics[level];
                profile.cascade_level0_task_ms += chunk_statistics[6];
                profile.cascade_refine_task_ms += chunk_statistics[7];
                profile.cascade_level1_task_ms += chunk_statistics[5];
            }
        }
        sorted_count = survivor_count;
        radix_keys_prefilled_ = true;
        breakdown.bounded_count = static_cast<size_t>(n);
        profile_add(profile.cascade_refine, phase_start);
    }

    struct CascadeQuery {
        float threshold = 0, rounding_scaled = 0, query_residual = 0;
        const float* projection = nullptr;
        std::vector<float> beyond;  // per level: norm of the query beyond that level's prefix
        alignas(16) uint8_t codes[16] = {0};
        alignas(16) uint8_t packed_codes[2][64] = {{0}};
        float packed_rounding[2] = {0, 0};
    };

    // shuffle for each 4-bit lane mask: passing int32 lanes first, in lane order
    static const uint8x16_t* level0_compaction_table() {
        static const auto table = [] {
            std::array<uint8x16_t, 16> shuffles;
            for (int mask = 0; mask < 16; ++mask) {
                alignas(16) uint8_t bytes[16] = {0};
                int slot = 0;
                for (int lane = 0; lane < 4; ++lane)
                    if (mask & (1 << lane)) {
                        for (int b = 0; b < 4; ++b) bytes[4 * slot + b] = static_cast<uint8_t>(4 * lane + b);
                        ++slot;
                    }
                shuffles[mask] = vld1q_u8(bytes);
            }
            return shuffles;
        }();
        return table.data();
    }

    int packed_cascade_chunk(const CascadeQuery& cascade_query, int begin, int end, int* survivors,
                             float* survivor_bounds, double* level_survivors) {
        auto level0_start = g_profile_enabled ? Clock::now() : Clock::time_point();
        const float relative_slack = 1.0f - 1e-4f, absolute_slack = 1e-6f, threshold = cascade_query.threshold;
        int survivor_count = 0;
        // ---- level 0: every vector, 16 code bytes + 1 error byte. Square-root-free test:
        //   LB <= T  <=>  max(0, step*sqrt(S) - e_q - e_x) <= sqrt((T + abs)/rel) =: r
        //            <=>  S <= ((r + e_q + e_x) / step)^2      (e_x = error byte * unit; byte 255 always passes)
        {
            const PackedLevel& packed = packed_levels_[0];
            const uint8_t* codes = packed_codes_[0].data();
            const uint8_t* error_bytes = packed_level0_error_.data();
            const uint8x16_t query_vector = vld1q_u8(cascade_query.packed_codes[0]);
            const float radius = std::sqrt(std::max(0.0f, (threshold + absolute_slack) / relative_slack)) * (1.0f + 1e-6f);
            const float32x4_t scaled_offset = vdupq_n_f32((radius + cascade_query.packed_rounding[0]) / packed.step[0]);
            const float32x4_t scaled_unit = vdupq_n_f32(packed.error_unit / packed.step[0]);
            const uint32x4_t unknown_error = vdupq_n_u32(255);
            alignas(16) const uint16_t lane_bits_values[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint16x8_t lane_bits = vld1q_u16(lane_bits_values);
            auto passes_of_four = [&](int position) {
                const uint8_t* block = codes + static_cast<size_t>(position) * 16;
                uint8x16_t difference0 = vabdq_u8(vld1q_u8(block), query_vector);
                uint8x16_t difference1 = vabdq_u8(vld1q_u8(block + 16), query_vector);
                uint8x16_t difference2 = vabdq_u8(vld1q_u8(block + 32), query_vector);
                uint8x16_t difference3 = vabdq_u8(vld1q_u8(block + 48), query_vector);
                uint32x4_t code_squared = vpaddq_u32(vpaddq_u32(vdotq_u32(vdupq_n_u32(0), difference0, difference0),
                                                                vdotq_u32(vdupq_n_u32(0), difference1, difference1)),
                                                     vpaddq_u32(vdotq_u32(vdupq_n_u32(0), difference2, difference2),
                                                                vdotq_u32(vdupq_n_u32(0), difference3, difference3)));
                uint32_t error_word;
                std::memcpy(&error_word, error_bytes + position, 4);
                uint32x4_t errors = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(error_word))));
                float32x4_t limit = vfmaq_f32(scaled_offset, vcvtq_f32_u32(errors), scaled_unit);
                uint32x4_t passes = vcleq_f32(vcvtq_f32_u32(code_squared), vmulq_f32(limit, limit));
                return vorrq_u32(passes, vceqq_u32(errors, unknown_error));
            };
            int position = begin;
            if (options_.table_compaction) {
                // branch-free: compress the passing lanes' positions with a byte shuffle, always store 4 ints,
                // advance by the pass count (writes stay inside this chunk's range: count <= position - begin)
                alignas(16) const uint32_t lane_weight_values[4] = {1, 2, 4, 8};
                alignas(16) const int32_t lane_offset_values[4] = {0, 1, 2, 3};
                const uint32x4_t lane_weights = vld1q_u32(lane_weight_values);
                const int32x4_t lane_offsets = vld1q_s32(lane_offset_values);
                const uint8x16_t* compaction_table = level0_compaction_table();
                for (; position + 4 <= end; position += 4) {
                    const uint32_t mask = vaddvq_u32(vandq_u32(passes_of_four(position), lane_weights));
                    int32x4_t positions = vaddq_s32(vdupq_n_s32(position), lane_offsets);
                    vst1q_u8(reinterpret_cast<uint8_t*>(survivors + survivor_count),
                             vqtbl1q_u8(vreinterpretq_u8_s32(positions), compaction_table[mask]));
                    survivor_count += __builtin_popcount(mask);
                }
            }
            for (; position + 16 <= end; position += 16) {
                uint16x8_t passes_low = vcombine_u16(vmovn_u32(passes_of_four(position)), vmovn_u32(passes_of_four(position + 4)));
                uint16x8_t passes_high = vcombine_u16(vmovn_u32(passes_of_four(position + 8)), vmovn_u32(passes_of_four(position + 12)));
                uint32_t mask = vaddvq_u16(vandq_u16(passes_low, lane_bits)) |
                                (static_cast<uint32_t>(vaddvq_u16(vandq_u16(passes_high, lane_bits))) << 8);
                while (mask) {
                    survivors[survivor_count++] = position + __builtin_ctz(mask);
                    mask &= mask - 1;
                }
            }
            for (; position < end; ++position) survivors[survivor_count++] = position;  // tail: refined below
        }
        level_survivors[0] += survivor_count;
        if (g_profile_enabled) level_survivors[6] += milliseconds_since(level0_start);
        auto level1_start = g_profile_enabled ? Clock::now() : Clock::time_point();
        // ---- level 1: one 64-byte record per survivor
        {
            const PackedLevel& packed = packed_levels_[1];
            const uint8_t* records = packed_codes_[1].data();
            const uint8x16_t query0 = vld1q_u8(cascade_query.packed_codes[1]), query1 = vld1q_u8(cascade_query.packed_codes[1] + 16);
            const uint8x16_t query2 = vld1q_u8(cascade_query.packed_codes[1] + 32), query3 = vld1q_u8(cascade_query.packed_codes[1] + 48);
            alignas(16) const uint8_t last_group_mask_bytes[16] = {255, 255, 255, 255, 255, 255, 255, 255,
                                                                   255, 255, 255, 255, 255, 255, 255, 0};
            const uint8x16_t last_group_mask = vld1q_u8(last_group_mask_bytes);
            alignas(16) const float steps_squared_values[4] = {packed.step[0] * packed.step[0], packed.step[1] * packed.step[1],
                                                               packed.step[2] * packed.step[2], packed.step[3] * packed.step[3]};
            const float32x4_t steps_squared = vld1q_f32(steps_squared_values);
            const float query_rounding = cascade_query.packed_rounding[1], error_unit = packed.error_unit;
            int kept = 0;
            const int prefetch_distance = options_.packed_prefetch_distance;
            for (int s = 0; s < survivor_count; ++s) {
                if (s + prefetch_distance < survivor_count)
                    __builtin_prefetch(records + static_cast<size_t>(survivors[s + prefetch_distance]) * 64);
                const int position = survivors[s];
                const uint8_t* record = records + static_cast<size_t>(position) * 64;
                uint8x16_t difference0 = vabdq_u8(vld1q_u8(record), query0);
                uint8x16_t difference1 = vabdq_u8(vld1q_u8(record + 16), query1);
                uint8x16_t difference2 = vabdq_u8(vld1q_u8(record + 32), query2);
                uint8x16_t difference3 = vandq_u8(vabdq_u8(vld1q_u8(record + 48), query3), last_group_mask);
                uint32x4_t group_sums = vpaddq_u32(vpaddq_u32(vdotq_u32(vdupq_n_u32(0), difference0, difference0),
                                                              vdotq_u32(vdupq_n_u32(0), difference1, difference1)),
                                                   vpaddq_u32(vdotq_u32(vdupq_n_u32(0), difference2, difference2),
                                                              vdotq_u32(vdupq_n_u32(0), difference3, difference3)));
                const uint8_t error_byte = record[63];
                float norm = std::sqrt(vaddvq_f32(vmulq_f32(vcvtq_f32_u32(group_sums), steps_squared))) - query_rounding -
                             error_byte * error_unit;
                norm = error_byte == 255 ? 0.0f : std::max(0.0f, norm);
                float bound = norm * norm * relative_slack - absolute_slack;
                survivors[kept] = position;
                kept += bound <= threshold;
            }
            survivor_count = kept;
        }
        level_survivors[1] += survivor_count;
        if (g_profile_enabled) level_survivors[5] += milliseconds_since(level1_start);
        // ---- level 2: the float pca64 LB (sorted later)
        {
            const size_t projected_dimension = dimensions_;
            const float* query_projection = cascade_query.projection;
            const float query_residual = cascade_query.query_residual;
            int kept = 0;
            for (int s = 0; s < survivor_count; ++s) {
                if (s + kCascadePrefetchDistance < survivor_count) {
                    const char* ahead = reinterpret_cast<const char*>(projected_.data() + static_cast<size_t>(survivors[s + kCascadePrefetchDistance]) * 64);
                    for (int offset = 0; offset < 256; offset += 64) __builtin_prefetch(ahead + offset);
                }
                const int position = survivors[s];
                float sum = l2_squared_neon(projected_.data() + static_cast<size_t>(position) * 64, query_projection, &projected_dimension);
                float gap = residual_norms_[position] - query_residual;
                float bound = (sum + gap * gap) * relative_slack - absolute_slack;
                survivors[kept] = position;
                survivor_bounds[kept] = bound;
                kept += bound <= threshold;
            }
            survivor_count = kept;
        }
        level_survivors[2] += survivor_count;
        return survivor_count;
    }

    // Level 0 over positions [begin, end), then every further level over the survivors. Writes survivors (ascending)
    // into lower_bound_order_[begin, begin + count) with bounds in cascade_survivor_bounds_; returns count.
    int cascade_chunk(const CascadeQuery& cascade_query, int begin, int end, double* level_survivors) {
        const float relative_slack = 1.0f - 1e-4f, absolute_slack = 1e-6f, threshold = cascade_query.threshold;
        const int level_count = static_cast<int>(cascade_blocks_.size());
        auto chunk_start = g_profile_enabled ? Clock::now() : Clock::time_point();
        int* survivors = lower_bound_order_.data() + begin;
        float* partial_sums = cascade_partial_sums_.data() + begin;
        float* survivor_bounds = cascade_survivor_bounds_.data() + begin;
        int survivor_count = 0;
        if (options_.cascade_packed) {
            survivor_count = packed_cascade_chunk(cascade_query, begin, end, survivors, survivor_bounds, level_survivors);
            if (g_profile_enabled) level_survivors[7] += milliseconds_since(chunk_start);
            return survivor_count;
        }
        if (options_.cascade_int8) {
            const uint8_t* codes = int8_codes_.data();
            const float* errors = int8_error_.data();
            const float* beyond = cascade_beyond_norms_[0].data();
            const uint8x16_t query_vector = vld1q_u8(cascade_query.codes);
            const float32x4_t step_vector = vdupq_n_f32(int8_step_), query_rounding_vector = vdupq_n_f32(cascade_query.rounding_scaled);
            const float32x4_t query_beyond_vector = vdupq_n_f32(cascade_query.beyond[0]), zero = vdupq_n_f32(0);
            const float32x4_t relative_vector = vdupq_n_f32(relative_slack), absolute_vector = vdupq_n_f32(absolute_slack);
            const float32x4_t threshold_vector = vdupq_n_f32(threshold);
            int position = begin;
            for (; position + 4 <= end; position += 4) {
                const uint8_t* block = codes + static_cast<size_t>(position) * 16;
                uint8x16_t difference0 = vabdq_u8(vld1q_u8(block), query_vector);
                uint8x16_t difference1 = vabdq_u8(vld1q_u8(block + 16), query_vector);
                uint8x16_t difference2 = vabdq_u8(vld1q_u8(block + 32), query_vector);
                uint8x16_t difference3 = vabdq_u8(vld1q_u8(block + 48), query_vector);
                uint32x4_t sum0 = vdotq_u32(vdupq_n_u32(0), difference0, difference0);
                uint32x4_t sum1 = vdotq_u32(vdupq_n_u32(0), difference1, difference1);
                uint32x4_t sum2 = vdotq_u32(vdupq_n_u32(0), difference2, difference2);
                uint32x4_t sum3 = vdotq_u32(vdupq_n_u32(0), difference3, difference3);
                uint32x4_t code_squared = vpaddq_u32(vpaddq_u32(sum0, sum1), vpaddq_u32(sum2, sum3));
                float32x4_t code_norm = vsqrtq_f32(vcvtq_f32_u32(code_squared));
                float32x4_t projected_norm = vsubq_f32(vsubq_f32(vmulq_f32(step_vector, code_norm), query_rounding_vector),
                                                       vld1q_f32(errors + position));
                projected_norm = vmaxq_f32(projected_norm, zero);
                float32x4_t gap = vsubq_f32(vld1q_f32(beyond + position), query_beyond_vector);
                float32x4_t bound = vfmaq_f32(vmulq_f32(gap, gap), projected_norm, projected_norm);
                bound = vsubq_f32(vmulq_f32(bound, relative_vector), absolute_vector);
                uint32x4_t passes = vcleq_f32(bound, threshold_vector);
                if (vmaxvq_u32(passes) == 0) continue;
                alignas(16) float lane_bounds[4];
                alignas(16) uint32_t lane_passes[4];
                vst1q_f32(lane_bounds, bound);
                vst1q_u32(lane_passes, passes);
                for (int lane = 0; lane < 4; ++lane) {
                    survivors[survivor_count] = position + lane;
                    partial_sums[survivor_count] = 0.0f;
                    survivor_bounds[survivor_count] = lane_bounds[lane];
                    survivor_count += lane_passes[lane] != 0;
                }
            }
            for (; position < end; ++position) {  // tail: keep (bound 0), refined by the next level
                survivors[survivor_count] = position;
                partial_sums[survivor_count] = 0.0f;
                survivor_bounds[survivor_count++] = 0.0f;
            }
        } else {
            const int width = cascade_level_width_[0];
            const float* block = cascade_blocks_[0].data();
            const float* beyond = cascade_beyond_norms_[0].data();
            const float query_beyond = cascade_query.beyond[0];
            const float* query_block = cascade_query.projection;
            auto scan = [&](auto width_constant) {
                constexpr int fixed_width = decltype(width_constant)::value;
                for (int position = begin; position < end; ++position) {
                    float sum = partial_l2_squared_fixed<fixed_width>(block + static_cast<size_t>(position) * fixed_width, query_block);
                    float gap = beyond[position] - query_beyond;
                    float bound = (sum + gap * gap) * relative_slack - absolute_slack;
                    survivors[survivor_count] = position;
                    partial_sums[survivor_count] = sum;
                    survivor_bounds[survivor_count] = bound;
                    survivor_count += bound <= threshold;
                }
            };
            if (width == 8) scan(std::integral_constant<int, 8>{});
            else if (width == 16) scan(std::integral_constant<int, 16>{});
            else if (width == 32) scan(std::integral_constant<int, 32>{});
            else if (width == 64) scan(std::integral_constant<int, 64>{});
            else throw std::runtime_error("cascade first level width must be 8, 16, 32 or 64");
        }
        level_survivors[0] += survivor_count;
        if (g_profile_enabled) level_survivors[6] += milliseconds_since(chunk_start), chunk_start = Clock::now();
        for (int level = 1; level < level_count; ++level) {
            int width = cascade_level_width_[level], level_begin = cascade_level_begin_[level];
            const float* block = cascade_blocks_[level].data();
            if (options_.cascade_int8 && level == 1) {  // float partial sum restarts at coordinate 0
                width += level_begin;
                level_begin = 0;
                block = level1_float_block_.data();
            }
            const float* beyond = cascade_beyond_norms_[level].data();
            const float query_beyond = cascade_query.beyond[level];
            const float* query_block = cascade_query.projection + level_begin;
            int kept = 0;
            for (int s = 0; s < survivor_count; ++s) {
                if (s + kCascadePrefetchDistance < survivor_count) {
                    const char* ahead = reinterpret_cast<const char*>(block + static_cast<size_t>(survivors[s + kCascadePrefetchDistance]) * width);
                    for (int offset = 0; offset < width * 4; offset += 64) __builtin_prefetch(ahead + offset);
                }
                const int position = survivors[s];
                float sum = partial_sums[s] + partial_l2_squared(block + static_cast<size_t>(position) * width, query_block, width);
                float gap = beyond[position] - query_beyond;
                float bound = (sum + gap * gap) * relative_slack - absolute_slack;
                survivors[kept] = position;
                partial_sums[kept] = sum;
                survivor_bounds[kept] = bound;
                kept += bound <= threshold;
            }
            survivor_count = kept;
            if (level < 6) level_survivors[level] += survivor_count;
        }
        if (g_profile_enabled) level_survivors[7] += milliseconds_since(chunk_start);
        return survivor_count;
    }

    struct LazyState {
        std::vector<std::pair<float, int>> cluster_order;  // (LB_c, cluster), ascending
        int opened_cluster_count = 0;
        size_t opened_vector_count = 0;
        float threshold = 0;  // LB_c of the first unopened cluster (+inf when all are open)
        std::vector<int> pending;  // opened positions with LB > threshold, not yet in the sorted list
        const float* query_projection = nullptr;
        float query_residual = 0;
    };

    float vector_lower_bound(int position, const float* query_projection, float query_residual) const {
        const size_t projected_dimension = dimensions_;
        float sum = l2_squared_neon(projected_.data() + static_cast<size_t>(position) * dimensions_, query_projection,
                                    &projected_dimension);
        float residual_gap = residual_norms_[position] - query_residual;
        return std::max(0.0f, (sum + residual_gap * residual_gap) * (1.0f - 1e-4f) - 1e-6f);
    }

    // Opens clusters in LB_c order until value < threshold and sorted_count >= minimum_sorted_count (or all are
    // open), doubling the opened-vector count per call. Invariant afterwards: lower_bound_order_[0, sorted_count)
    // holds exactly the vectors with LB <= threshold, sorted. Every unopened vector has LB >= its LB_c >= threshold,
    // and everything newly appended has LB > the old threshold, so the old sorted prefix stays a prefix.
    void open_clusters_until(LazyState& lazy, float value, int minimum_sorted_count, int& sorted_count,
                             CertificatePhaseProfile& profile) {
        const int cluster_count = static_cast<int>(lazy.cluster_order.size());
        while ((value >= lazy.threshold || minimum_sorted_count > sorted_count) &&
               lazy.opened_cluster_count < cluster_count) {
            auto phase_start = profile_now();
            const size_t opened_target = std::max<size_t>(2 * lazy.opened_vector_count, 1);
            const int segment_begin = sorted_count;
            while (lazy.opened_cluster_count < cluster_count &&
                   (lazy.opened_vector_count < opened_target || lazy.cluster_order[lazy.opened_cluster_count].first <= value)) {
                const auto [cluster_bound, cluster] = lazy.cluster_order[lazy.opened_cluster_count++];
                for (int position = cluster_offsets_[cluster]; position < cluster_offsets_[cluster + 1]; ++position) {
                    float bound = vector_lower_bound(position, lazy.query_projection, lazy.query_residual);
                    lower_bounds_[position] = bound;
                    if (bound < cluster_bound) ++lazy_bound_order_violations;
                    lazy.pending.push_back(position);
                }
                lazy.opened_vector_count += cluster_offsets_[cluster + 1] - cluster_offsets_[cluster];
            }
            const float new_threshold = lazy.opened_cluster_count < cluster_count ? lazy.cluster_order[lazy.opened_cluster_count].first
                                                                      : std::numeric_limits<float>::infinity();
            profile_add(profile.bound_scan, phase_start);
            phase_start = profile_now();
            size_t kept = 0;
            for (int position : lazy.pending) {
                if (lower_bounds_[position] <= new_threshold) lower_bound_order_[sorted_count++] = position;
                else lazy.pending[kept++] = position;
            }
            lazy.pending.resize(kept);
            lazy.threshold = new_threshold;
            profile_add(profile.cutoff_filter, phase_start);
            phase_start = profile_now();
            sort_lower_bound_range(segment_begin, sorted_count - segment_begin);
            profile_add(profile.sort, phase_start);
        }
    }

    // Sorts lower_bound_order_[begin, begin + count) by (LB, then input order) and fills sorted_lower_bounds_.
    void sort_lower_bound_range(int begin, int count) {
        const bool keys_prefilled = radix_keys_prefilled_ && begin == 0;
        radix_keys_prefilled_ = false;  // valid for this call only
        if (count <= 0) return;
        if (options_.radix_sort && count >= 512) {
            radix_sort_lower_bound_order(begin, count, keys_prefilled);
            return;
        }
        int* ids = lower_bound_order_.data() + begin;
        std::stable_sort(ids, ids + count, [&](int a, int b) { return lower_bounds_[a] < lower_bounds_[b]; });
        for (int i = 0; i < count; ++i) sorted_lower_bounds_[begin + i] = lower_bounds_[ids[i]];
    }

    void build_cluster_bounds() {
        const int cluster_count = static_cast<int>(cluster_offsets_.size()) - 1, dims = dimensions_;
        cluster_centroids_.assign(static_cast<size_t>(cluster_count) * dims, 0.0f);
        cluster_radius_.assign(cluster_count, 0.0);
        distance_to_centroid_.assign(rows_, 0.0f);
        cluster_residual_min_.assign(cluster_count, std::numeric_limits<float>::infinity());
        cluster_residual_max_.assign(cluster_count, 0.0f);
        cluster_box_min_.assign(static_cast<size_t>(cluster_count) * dims, std::numeric_limits<float>::infinity());
        cluster_box_max_.assign(static_cast<size_t>(cluster_count) * dims, -std::numeric_limits<float>::infinity());
        for (int c = 0; c < cluster_count; ++c) {
            const int first = cluster_offsets_[c], last = cluster_offsets_[c + 1];
            std::vector<double> centroid(dims, 0.0);
            for (int position = first; position < last; ++position)
                for (int j = 0; j < dims; ++j) centroid[j] += projected_[static_cast<size_t>(position) * dims + j];
            for (int j = 0; j < dims; ++j)
                cluster_centroids_[static_cast<size_t>(c) * dims + j] = static_cast<float>(centroid[j] / (last - first));
            double radius = 0;
            for (int position = first; position < last; ++position) {
                double squared = 0;
                for (int j = 0; j < dims; ++j) {
                    double delta = static_cast<double>(projected_[static_cast<size_t>(position) * dims + j]) -
                                   cluster_centroids_[static_cast<size_t>(c) * dims + j];
                    squared += delta * delta;
                    float coordinate = projected_[static_cast<size_t>(position) * dims + j];
                    float& low = cluster_box_min_[static_cast<size_t>(c) * dims + j];
                    float& high = cluster_box_max_[static_cast<size_t>(c) * dims + j];
                    low = std::min(low, coordinate);
                    high = std::max(high, coordinate);
                }
                radius = std::max(radius, std::sqrt(squared));
                distance_to_centroid_[position] = static_cast<float>(std::sqrt(squared));
                cluster_residual_min_[c] = std::min(cluster_residual_min_[c], residual_norms_[position]);
                cluster_residual_max_[c] = std::max(cluster_residual_max_[c], residual_norms_[position]);
            }
            cluster_radius_[c] = radius * (1.0 + 1e-5) + 1e-6;
        }
    }

    const float* vector_at(int layout_position) const { return vectors_ + static_cast<size_t>(layout_position) * cols_; }

    // (rank+1)-th smallest of non-negative floats by MSD radix selection on their bit patterns (11/11/10 bits);
    // returns exactly the value std::nth_element would place at `rank`.
    float radix_select_smallest(const std::vector<float>& values, int rank) {
        radix_select_candidates_.resize(values.size());
        std::memcpy(radix_select_candidates_.data(), values.data(), values.size() * sizeof(float));
        size_t candidate_count = values.size();
        uint32_t* candidates = reinterpret_cast<uint32_t*>(radix_select_candidates_.data());
        uint32_t prefix = 0;
        const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
        for (int pass = 0; pass < 3; ++pass) {
            const uint32_t bucket_mask = (1u << widths[pass]) - 1;
            uint32_t histogram[2048] = {0};
            for (size_t i = 0; i < candidate_count; ++i) ++histogram[(candidates[i] >> shifts[pass]) & bucket_mask];
            uint32_t bucket = 0, below = 0;
            while (below + histogram[bucket] <= static_cast<uint32_t>(rank)) below += histogram[bucket++];
            rank -= static_cast<int>(below);
            prefix |= bucket << shifts[pass];
            size_t kept = 0;
            for (size_t i = 0; i < candidate_count; ++i)
                if (((candidates[i] >> shifts[pass]) & bucket_mask) == bucket) candidates[kept++] = candidates[i];
            candidate_count = kept;
        }
        float result;
        std::memcpy(&result, &prefix, sizeof(float));
        return result;
    }

    // Exact distances of distance_batch_ids_ into batch_distances_, split across the thread pool.
    void parallel_score_batch(const float* query) {
        const int batch_length = static_cast<int>(distance_batch_ids_.size());
        batch_distances_.resize(batch_length);
        const int task_size = 64, task_count = (batch_length + task_size - 1) / task_size;
        thread_pool_->run(task_count, [&](int task) {
            const int first = task * task_size, last = std::min(batch_length, first + task_size);
            for (int b = first; b < last; ++b) {
                if (b + kPrefetchDistance < last) {
                    const char* bytes = reinterpret_cast<const char*>(vector_at(distance_batch_ids_[b + kPrefetchDistance]));
                    for (int offset = 0; offset < cols_ * 4; offset += 128) __builtin_prefetch(bytes + offset);
                }
                batch_distances_[b] = distance_(query, vector_at(distance_batch_ids_[b]), distance_parameter_);
            }
        });
    }

    // Exact distances for distance_batch_ids_ (layout positions), prefetching kPrefetchDistance vectors ahead.
    template <typename Consumer>
    void score_batch(const float* query, Consumer consume) {
        const int batch_length = static_cast<int>(distance_batch_ids_.size());
        const size_t vector_bytes = static_cast<size_t>(cols_) * sizeof(float);
        auto prefetch_vector = [&](int batch_index) {
            const char* bytes = reinterpret_cast<const char*>(vector_at(distance_batch_ids_[batch_index]));
            for (size_t offset = 0; offset < vector_bytes; offset += 128) __builtin_prefetch(bytes + offset);
        };
        for (int j = 0; j < std::min(kPrefetchDistance, batch_length); ++j) prefetch_vector(j);
        for (int j = 0; j < batch_length; ++j) {
            if (j + kPrefetchDistance < batch_length) prefetch_vector(j + kPrefetchDistance);
            int node = distance_batch_ids_[j];
            consume(node, distance_(query, vector_at(node), distance_parameter_));
        }
    }

    // Stable LSD radix sort (11+11+10 bits) of lower_bound_order_[0, count) by LB. LBs are non-negative floats,
    // so their bit patterns order like the values; the input is in ascending index, so ties stay index-ordered
    // exactly as with the std::sort comparator.
    void radix_sort_lower_bound_order(int begin, int count, bool keys_prefilled = false) {
        int* const output_ids = lower_bound_order_.data() + begin;
        uint32_t* keys = radix_keys_.data();
        uint32_t* keys_swap = radix_keys_swap_.data();
        int* ids = output_ids;
        int* ids_swap = radix_ids_swap_.data();
        if (!keys_prefilled)
            for (int i = 0; i < count; ++i) std::memcpy(&keys[i], &lower_bounds_[ids[i]], sizeof(uint32_t));
        for (int shift : {0, 11, 22}) {
            uint32_t histogram[2048] = {0};
            for (int i = 0; i < count; ++i) ++histogram[(keys[i] >> shift) & 2047u];
            bool single_bucket = false;
            for (int b = 0; b < 2048; ++b)
                if (histogram[b] == static_cast<uint32_t>(count)) single_bucket = true;
            if (single_bucket) continue;
            uint32_t offset = 0;
            for (int b = 0; b < 2048; ++b) {
                uint32_t bucket_size = histogram[b];
                histogram[b] = offset;
                offset += bucket_size;
            }
            for (int i = 0; i < count; ++i) {
                uint32_t destination = histogram[(keys[i] >> shift) & 2047u]++;
                keys_swap[destination] = keys[i];
                ids_swap[destination] = ids[i];
            }
            std::swap(keys, keys_swap);
            std::swap(ids, ids_swap);
        }
        if (ids != output_ids) std::memcpy(output_ids, ids, sizeof(int) * count);
        for (int i = 0; i < count; ++i) std::memcpy(&sorted_lower_bounds_[begin + i], &keys[i], sizeof(float));
    }

    bool radix_keys_prefilled_ = false;
public:
    size_t speculative_distance_count_ = 0;  // exact distances computed speculatively (all queries)
private:  // cascade wrote radix_keys_[0, sorted_count) in output order
    int kPrefetchDistance = 4;  // --emission-prefetch: vectors prefetched ahead within a distance batch
    static constexpr int kCascadePrefetchDistance = 8;  // survivors prefetched ahead in cascade refinement
    int kCascadeChunkSize = 16384;                      // --cascade-chunk: layout positions per cascade task
    std::unique_ptr<SpinThreadPool> thread_pool_;
    std::vector<int> chunk_survivor_counts_, prescore_positions_;
    std::vector<float> batch_distances_, radix_select_candidates_;
    std::vector<double> chunk_level_survivors_;  // vectors prefetched ahead within a distance batch
    int rows_ = 0, cols_ = 0;
    int dimensions_;
    CertificateOptions options_;
    hnswlib::DISTFUNC<float> distance_;
    void* distance_parameter_;
    const float* vectors_ = nullptr;      // base vectors in layout order
    std::vector<float> layout_vectors_;   // owned copy when the layout is not the original order
    std::vector<int> layout_to_original_;
    std::vector<int> cluster_offsets_ = {0};  // layout positions of each k-means cluster: [offsets[c], offsets[c+1])
    std::vector<float> cluster_centroids_, cluster_residual_min_, cluster_residual_max_, cluster_box_min_, cluster_box_max_;
    std::vector<double> cluster_radius_;
    std::vector<float> distance_to_centroid_;  // ‖Px - μ_c‖ per layout position (annulus bound)
    std::vector<double> mean_, projection_;
    std::vector<int> cascade_level_begin_, cascade_level_width_;
    std::vector<std::vector<float>> cascade_blocks_, cascade_beyond_norms_;
    std::vector<float> cascade_partial_sums_, cascade_survivor_bounds_, level1_float_block_;
    float int8_step_ = 0;
    std::vector<float> int8_low_, int8_error_;
    std::vector<uint8_t> int8_codes_;
    std::vector<PackedLevel> packed_levels_;
    std::vector<uint8_t> packed_codes_[2], packed_level0_error_;
    std::vector<unsigned> prescore_stamp_;
    unsigned prescore_stamp_value_ = 0;
    std::vector<std::pair<float, int>> cluster_ranking_;
    std::vector<float> projected_, residual_norms_, lower_bounds_, upper_bounds_, sorted_lower_bounds_,
        selection_buffer_, exact_distance_cache_, prescored_distances_;
    std::vector<int> lower_bound_order_, distance_batch_ids_, radix_ids_swap_;
    std::vector<uint32_t> radix_keys_, radix_keys_swap_;
};

// ---------------------------------------------------------------- ground truth / flat scan
static std::vector<int> flat_scan_top(const Matrix& base, const float* query, int size,
                                      hnswlib::DISTFUNC<float> distance, void* parameter, std::vector<Scored>& buffer) {
    buffer.resize(base.rows);
    auto distance_start = profile_now();
    for (int i = 0; i < base.rows; ++i) buffer[i] = {distance(query, base.row(i), parameter), i};
    profile_add(g_flat_scan_distance_ms, distance_start);
    auto sort_start = profile_now();
    std::partial_sort(buffer.begin(), buffer.begin() + size, buffer.end());
    profile_add(g_flat_scan_sort_ms, sort_start);
    std::vector<int> top(size);
    for (int i = 0; i < size; ++i) top[i] = buffer[i].second;
    return top;
}

// Per position: exact-rank hit, and whether the prefix through this position satisfies the m contract.
static void score_outputs(const std::vector<int>& output_ids, const std::unordered_map<int, int>& true_rank,
                          int unknown_rank, int order_budget_m, std::vector<char>& exact_hit,
                          std::vector<char>& prefix_ok) {
    int depth = static_cast<int>(output_ids.size());
    exact_hit.assign(depth, 0);
    prefix_ok.assign(depth, 0);
    std::vector<char> arrived(unknown_rank + 1, 0);
    bool still_ok = true;
    int next_due = 1;  // smallest rank not yet arrived
    for (int position = 1; position <= depth; ++position) {
        auto found = true_rank.find(output_ids[position - 1]);
        int rank = found == true_rank.end() ? unknown_rank : found->second;
        arrived[rank] = 1;
        while (next_due <= unknown_rank && arrived[next_due]) ++next_due;
        exact_hit[position - 1] = rank == position;
        bool displacement_ok = std::abs(rank - position) <= order_budget_m;
        bool due_ok = next_due > position - order_budget_m;
        still_ok = still_ok && displacement_ok && due_ok;
        prefix_ok[position - 1] = still_ok;
    }
}

static double quantile(std::vector<double> values, double q) {
    size_t index = static_cast<size_t>(std::round(q * (values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

int main(int argc, char** argv) {
    std::string base_path = "/Users/minghaoli/work/SemNext/mnist_data/train-images-idx3-ubyte.gz";
    std::string query_path = "/Users/minghaoli/work/SemNext/mnist_data/t10k-images-idx3-ubyte.gz";
    std::string index_path = "/Users/minghaoli/work/SemNext/mnist_hnsw.bin";
    std::string output_path = "/Users/minghaoli/work/SemNext/figures/cpp_pca64_certificate_vs_hnsw_emission.tsv";
    int query_count = 2000, depth = 100, pca_dimensions = 64, hnsw_m = 16, ef_construction = 200;
    std::vector<int> order_budgets = {0, 20};
    bool profile_phases = false, lazy_diagnostic = false, skip_full_sort = false;
    CertificateOptions certificate_options;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--base") base_path = value;
        else if (flag == "--queries-file") query_path = value;
        else if (flag == "--index") index_path = value;
        else if (flag == "--output") output_path = value;
        else if (flag == "--queries") query_count = std::stoi(value);
        else if (flag == "--depth") depth = std::stoi(value);
        else if (flag == "--pca-dimensions") pca_dimensions = std::stoi(value);
        else if (flag == "--distance-batch") certificate_options.distance_batch_size = std::max(1, std::stoi(value));
        else if (flag == "--layout") certificate_options.kmeans_layout = value == "kmeans";
        else if (flag == "--kmeans-clusters") certificate_options.kmeans_clusters = std::stoi(value);
        else if (flag == "--lb-sort") certificate_options.radix_sort = value == "radix";
        else if (flag == "--certify-check") certificate_options.constant_time_check = value == "constant";
        else if (flag == "--cutoff-bound") certificate_options.exact_cutoff = value == "exact";
        else if (flag == "--prescore-factor") certificate_options.prescore_factor = std::stod(value);
        else if (flag == "--lazy-bounds") certificate_options.lazy_cluster_bounds = value == "cluster";
        else if (flag == "--lazy-diagnostic") lazy_diagnostic = std::stoi(value) != 0;
        else if (flag == "--cascade") certificate_options.cascade = std::stoi(value) != 0;
        else if (flag == "--cascade-dims") {
            certificate_options.cascade_dimensions.clear();
            size_t start = 0;
            while (start <= value.size()) {
                size_t comma = value.find(',', start);
                if (comma == std::string::npos) comma = value.size();
                certificate_options.cascade_dimensions.push_back(std::stoi(value.substr(start, comma - start)));
                start = comma + 1;
            }
        }
        else if (flag == "--cascade-prescore-min") certificate_options.cascade_prescore_minimum = std::stoi(value);
        else if (flag == "--cascade-prescore-factor") certificate_options.cascade_prescore_factor = std::stod(value);
        else if (flag == "--cascade-quantize") certificate_options.cascade_int8 = value == "int8",
                                               certificate_options.cascade_packed = value == "packed";
        else if (flag == "--cascade-chunk") certificate_options.cascade_chunk_size = (std::stoi(value) + 3) / 4 * 4;
        else if (flag == "--packed-prefetch") certificate_options.packed_prefetch_distance = std::stoi(value);
        else if (flag == "--emission-queue") certificate_options.packed_key_queue = value == "packed",
                                             certificate_options.sorted_run_queue = value == "runs";
        else if (flag == "--parallel-emission") certificate_options.parallel_emission_minimum = std::stoi(value);
        else if (flag == "--cascade-distance-batch") certificate_options.cascade_distance_batch_size = std::stoi(value);
        else if (flag == "--packed-rotation") certificate_options.packed_rotation = std::stoi(value) != 0;
        else if (flag == "--level0-compact") certificate_options.table_compaction = value == "table";
        else if (flag == "--emission-prefetch") certificate_options.emission_prefetch_distance = std::stoi(value);
        else if (flag == "--speculative-scoring") certificate_options.speculative_scoring = std::stoi(value) != 0;
        else if (flag == "--cutoff-select") certificate_options.radix_select_cutoff = value == "radix";
        else if (flag == "--parallel-prescore") certificate_options.parallel_prescore = std::stoi(value) != 0;
        else if (flag == "--threads") certificate_options.threads = std::max(1, std::stoi(value));
        else if (flag == "--int8-clip") certificate_options.int8_clip_deviations = std::stod(value);
        else if (flag == "--skip-full-sort") skip_full_sort = std::stoi(value) != 0;
        else if (flag == "--profile") profile_phases = std::stoi(value) != 0;
        else throw std::runtime_error("unknown flag " + flag);
    }
    const int ground_truth_depth = 2 * depth;

    Matrix base = load_vectors(base_path);
    Matrix all_queries = load_vectors(query_path);
    std::printf("Base %d x %d, query pool %d\n", base.rows, base.cols, all_queries.rows);

    hnswlib::L2Space space(base.cols);
    hnswlib::HierarchicalNSW<float>* graph;
    std::ifstream index_file(index_path);
    if (index_file.good()) {
        graph = new hnswlib::HierarchicalNSW<float>(&space, index_path, false, base.rows);
    } else {
        std::printf("Building hnswlib index M=%d efConstruction=%d\n", hnsw_m, ef_construction);
        graph = new hnswlib::HierarchicalNSW<float>(&space, base.rows, hnsw_m, ef_construction);
        for (int i = 0; i < base.rows; ++i) graph->addPoint(base.row(i), i);
        graph->saveIndex(index_path);
    }
    if (static_cast<int>(graph->cur_element_count) != base.rows) throw std::runtime_error("index size mismatch");
    for (int probe : {0, base.rows / 2, base.rows - 1}) {  // labels must equal base row IDs
        hnswlib::tableint internal = graph->label_lookup_.at(probe);
        if (std::memcmp(graph->getDataByInternalId(internal), base.row(probe), 4 * base.cols) != 0)
            throw std::runtime_error("index vectors do not match base order");
    }
    hnswlib::DISTFUNC<float> distance = l2_squared_neon;
    void* distance_parameter = space.get_dist_func_param();

    auto pca_start = Clock::now();
    PCARankCertificate certificate(base, pca_dimensions, certificate_options, distance, distance_parameter);
    std::printf("PCA%d fit in %.1f s\n", pca_dimensions, milliseconds_since(pca_start) / 1e3);
    std::printf("certificate options: distance-batch %d, layout %s (clusters %d), lb-sort %s, certify-check %s, "
                "cutoff-bound %s (prescore-factor %.2f)\n", certificate_options.distance_batch_size,
                certificate_options.kmeans_layout ? "kmeans" : "original", certificate_options.kmeans_clusters,
                certificate_options.radix_sort ? "radix" : "comparison",
                certificate_options.constant_time_check ? "constant" : "binary",
                certificate_options.exact_cutoff ? "exact" : "ub", certificate_options.prescore_factor);

    std::mt19937_64 rng(7);
    std::vector<int> pool(all_queries.rows);
    for (int i = 0; i < all_queries.rows; ++i) pool[i] = i;
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(query_count);

    std::vector<std::string> method_names = {"hnsw_incremental"};
    struct CertificateVariant { int order_budget_m; bool use_cutoff; bool use_lazy; bool use_cascade; };
    std::vector<CertificateVariant> variants;
    for (int mode = 0; mode < 4; ++mode) {
        if (mode == 0 && skip_full_sort) continue;  // full-sort variant is the reference for output mismatches
        if (mode == 2 && !certificate_options.lazy_cluster_bounds) continue;
        if (mode == 3 && !certificate_options.cascade) continue;
        for (int m : order_budgets) {
            variants.push_back({m, mode == 1, mode == 2, mode == 3});
            const char* infix = mode == 0   ? "_certificate_m"
                                : mode == 1 ? "_certificate_cutoff_m"
                                : mode == 2 ? "_certificate_lazy_m"
                                            : "_certificate_cascade_m";
            method_names.push_back("pca" + std::to_string(pca_dimensions) + infix + std::to_string(m));
        }
    }
    const int variant_count = static_cast<int>(variants.size());
    const int method_count = static_cast<int>(method_names.size());
    const int budget_count = static_cast<int>(order_budgets.size());

    // latency[method][k][query], distance counts, hits, contract flags
    std::vector<std::vector<std::vector<double>>> latency(method_count, std::vector<std::vector<double>>(depth));
    std::vector<std::vector<double>> hnsw_distance_counts(depth);
    std::vector<std::vector<long>> exact_hits(method_count, std::vector<long>(depth, 0));
    std::vector<std::vector<std::vector<long>>> contract_holds(
        method_count, std::vector<std::vector<long>>(budget_count, std::vector<long>(depth, 0)));
    std::vector<double> flat_scan_ms, certificate_bound_ms, certificate_sort_ms;
    std::vector<std::vector<double>> certificate_full_distances(variant_count), certificate_sorted_counts(variant_count),
        certificate_bounded_counts(variant_count), certificate_opened_clusters(variant_count);
    long certificate_violations = 0;
    std::vector<long> cutoff_output_mismatches(order_budgets.size(), 0), lazy_output_mismatches(order_budgets.size(), 0),
        cascade_output_mismatches(order_budgets.size(), 0);

    std::vector<float> distance_cache(base.rows);
    std::vector<unsigned> scored_tag(base.rows, 0), seen_tag(base.rows, 0);
    unsigned tag = 0;
    std::vector<Scored> flat_buffer;

    auto run_hnsw = [&](const float* query, std::vector<double>& times, std::vector<double>* counts) {
        auto start = Clock::now();
        HNSWIncrementalEmission search(*graph, query, distance_cache, scored_tag, seen_tag, ++tag);
        std::vector<int> outputs;
        for (int k = 1; k <= depth; ++k) {
            search.grow(k, depth + 1 - k);
            outputs.push_back(static_cast<int>(graph->getExternalLabel(search.take_one())));
            times.push_back(milliseconds_since(start));
            if (counts) counts->push_back(static_cast<double>(search.distance_count()));
        }
        return outputs;
    };

    for (int warmup = 0; warmup < 10; ++warmup) {  // warm caches and code paths before timing
        std::vector<double> scratch;
        PCARankCertificate::Breakdown unused;
        run_hnsw(all_queries.row(pool[warmup]), scratch, nullptr);
        certificate.emit(all_queries.row(pool[warmup]), 0, depth, scratch, unused);
        flat_scan_top(base, all_queries.row(pool[warmup]), depth, distance, distance_parameter, flat_buffer);
    }

    for (int row = 0; row < query_count; ++row) {
        const float* query = all_queries.row(pool[row]);
        auto flat_start = Clock::now();
        flat_scan_top(base, query, depth, distance, distance_parameter, flat_buffer);
        flat_scan_ms.push_back(milliseconds_since(flat_start));
        std::vector<int> ground_truth =
            flat_scan_top(base, query, ground_truth_depth, distance, distance_parameter, flat_buffer);
        std::unordered_map<int, int> true_rank;
        for (int r = 0; r < ground_truth_depth; ++r) true_rank[ground_truth[r]] = r + 1;

        std::vector<std::vector<int>> outputs(method_count);
        std::vector<double> times, counts;
        outputs[0] = run_hnsw(query, times, &counts);
        for (int k = 0; k < depth; ++k) {
            latency[0][k].push_back(times[k]);
            hnsw_distance_counts[k].push_back(counts[k]);
        }
        for (int v = 0; v < variant_count; ++v) {
            std::vector<double> certificate_times;
            PCARankCertificate::Breakdown breakdown;
            outputs[1 + v] = certificate.emit(query, variants[v].order_budget_m, depth, certificate_times, breakdown,
                                              variants[v].use_cutoff, variants[v].use_lazy, variants[v].use_cascade);
            certificate_bounded_counts[v].push_back(static_cast<double>(breakdown.bounded_count));
            certificate_opened_clusters[v].push_back(static_cast<double>(breakdown.opened_cluster_count));
            for (int k = 0; k < depth; ++k) latency[1 + v][k].push_back(certificate_times[k]);
            certificate_full_distances[v].push_back(static_cast<double>(breakdown.full_distance_count));
            certificate_sorted_counts[v].push_back(static_cast<double>(breakdown.sorted_count));
            if (v == 0) {
                certificate_bound_ms.push_back(breakdown.bound_ms);
                certificate_sort_ms.push_back(breakdown.sort_ms);
            }
        }
        for (int method = 0; method < method_count; ++method) {
            for (int b = 0; b < budget_count; ++b) {
                std::vector<char> hit, ok;
                score_outputs(outputs[method], true_rank, ground_truth_depth + 1, order_budgets[b], hit, ok);
                for (int k = 0; k < depth; ++k) {
                    if (b == 0) exact_hits[method][k] += hit[k];
                    contract_holds[method][b][k] += ok[k];
                }
                if (method >= 1 && variants[method - 1].order_budget_m == order_budgets[b] && !ok[depth - 1])
                    ++certificate_violations;
            }
        }
        for (int v = 0; v < variant_count; ++v)  // tooling test: cutoff must not change any output
            for (int w = 0; w < variant_count; ++w)
                if ((variants[v].use_cutoff || variants[v].use_lazy || variants[v].use_cascade) && !variants[w].use_cutoff &&
                    !variants[w].use_lazy && !variants[w].use_cascade &&
                    variants[v].order_budget_m == variants[w].order_budget_m && outputs[1 + v] != outputs[1 + w])
                    for (int b = 0; b < budget_count; ++b)
                        if (order_budgets[b] == variants[v].order_budget_m)
                            ++(variants[v].use_lazy      ? lazy_output_mismatches
                               : variants[v].use_cascade ? cascade_output_mismatches
                                                         : cutoff_output_mismatches)[b];
        if ((row + 1) % 500 == 0) std::printf("Profiled %d/%d queries\n", row + 1, query_count);
    }

    std::FILE* table = std::fopen(output_path.c_str(), "w");
    if (!table) throw std::runtime_error("cannot write " + output_path);
    std::fprintf(table, "k");
    for (auto& name : method_names) {
        std::fprintf(table, "\t%s_median_ms\t%s_p10_ms\t%s_p90_ms\t%s_exact_rank_recall", name.c_str(), name.c_str(),
                     name.c_str(), name.c_str());
        for (int m : order_budgets) std::fprintf(table, "\t%s_contract_m%d", name.c_str(), m);
    }
    std::fprintf(table, "\thnsw_incremental_median_ndc\tflat_scan_median_ms\n");
    double flat_median = quantile(flat_scan_ms, 0.5);
    for (int k = 0; k < depth; ++k) {
        std::fprintf(table, "%d", k + 1);
        for (int method = 0; method < method_count; ++method) {
            std::fprintf(table, "\t%.4f\t%.4f\t%.4f\t%.4f", quantile(latency[method][k], 0.5),
                         quantile(latency[method][k], 0.1), quantile(latency[method][k], 0.9),
                         static_cast<double>(exact_hits[method][k]) / query_count);
            for (int b = 0; b < budget_count; ++b)
                std::fprintf(table, "\t%.4f", static_cast<double>(contract_holds[method][b][k]) / query_count);
        }
        std::fprintf(table, "\t%.1f\t%.4f\n", quantile(hnsw_distance_counts[k], 0.5), flat_median);
    }
    std::fclose(table);

    std::printf("\n%d queries, depth %d, single thread\n", query_count, depth);
    std::printf("flat_scan median %.3f ms (exact top-%d, all at once)\n", flat_median, depth);
    std::printf("pca64_certificate pre-emission: bound scan median %.3f ms, sort median %.3f ms\n",
                quantile(certificate_bound_ms, 0.5), quantile(certificate_sort_ms, 0.5));
    for (int method = 0; method < method_count; ++method) {
        double recall_sum = 0;
        for (int k = 0; k < depth; ++k) recall_sum += exact_hits[method][k];
        std::printf("%s: median ms k=1 %.3f, k=50 %.3f, k=%d %.3f; exact-rank recall mean %.4f", method_names[method].c_str(),
                    quantile(latency[method][0], 0.5), quantile(latency[method][49], 0.5), depth,
                    quantile(latency[method][depth - 1], 0.5), recall_sum / (query_count * depth));
        for (int b = 0; b < budget_count; ++b)
            std::printf("; contract m=%d through %d %.4f", order_budgets[b], depth,
                        static_cast<double>(contract_holds[method][b][depth - 1]) / query_count);
        std::printf("\n");
    }
    std::printf("hnsw_incremental median NDC through %d: %.0f\n", depth, quantile(hnsw_distance_counts[depth - 1], 0.5));
    for (int v = 0; v < variant_count; ++v)
        std::printf("%s median full-distance computations through %d: %.0f; sorted vectors median %.0f, p90 %.0f, max %.0f\n",
                    method_names[1 + v].c_str(), depth, quantile(certificate_full_distances[v], 0.5),
                    quantile(certificate_sorted_counts[v], 0.5), quantile(certificate_sorted_counts[v], 0.9),
                    quantile(certificate_sorted_counts[v], 1.0));
    for (int v = 0; v < variant_count; ++v)
        if (variants[v].use_lazy)
            std::printf("%s vectors with per-vector LB computed: median %.0f, p90 %.0f, max %.0f; "
                        "clusters opened median %.0f, p90 %.0f\n", method_names[1 + v].c_str(),
                        quantile(certificate_bounded_counts[v], 0.5), quantile(certificate_bounded_counts[v], 0.9),
                        quantile(certificate_bounded_counts[v], 1.0), quantile(certificate_opened_clusters[v], 0.5),
                        quantile(certificate_opened_clusters[v], 0.9));
    std::printf("certificate self-contract violations: %ld\n", certificate_violations);
    for (int b = 0; b < budget_count; ++b)
        std::printf("cutoff vs full-sort output mismatches m=%d: %ld queries\n", order_budgets[b],
                    cutoff_output_mismatches[b]);
    if (certificate_options.lazy_cluster_bounds) {
        for (int b = 0; b < budget_count; ++b)
            std::printf("lazy vs full-sort output mismatches m=%d: %ld queries\n", order_budgets[b],
                        lazy_output_mismatches[b]);
        std::printf("lazy cluster-bound order violations (vector LB < its LB_c): %ld\n",
                    certificate.lazy_bound_order_violations);
    }
    if (certificate_options.cascade)
        for (int b = 0; b < budget_count; ++b)
            std::printf("cascade vs full-sort output mismatches m=%d: %ld queries\n", order_budgets[b],
                        cascade_output_mismatches[b]);
    std::printf("wrote %s\n", output_path.c_str());

    if (lazy_diagnostic && certificate_options.lazy_cluster_bounds) {
        // value = exact distance of the depth-th true neighbour (what the lazy m=0 variant must certify last)
        const char* names[6] = {"per_vector_LB", "oracle_cluster_bound", "ball_cluster_bound", "box_cluster_bound",
                                "annulus_window", "annulus_plus_residual"};
        std::vector<std::vector<double>> opened(6);
        for (int row = 0; row < query_count; ++row) {
            const float* query = all_queries.row(pool[row]);
            std::vector<int> top = flat_scan_top(base, query, depth, distance, distance_parameter, flat_buffer);
            float value = distance(query, base.row(top.back()), distance_parameter);
            auto counts = certificate.lazy_open_counts(query, value);
            for (int t = 0; t < 6; ++t) opened[t].push_back(static_cast<double>(counts[t]));
        }
        std::printf("lazy diagnostic: vectors with LB (of each kind) <= depth-th true distance, %d clusters\n",
                    certificate_options.kmeans_clusters);
        for (int t = 0; t < 6; ++t)
            std::printf("  %s\tmedian %.0f\tp90 %.0f\n", names[t], quantile(opened[t], 0.5), quantile(opened[t], 0.9));
    }

    if (profile_phases) {
        auto mean_of = [](const std::vector<double>& values) {
            double sum = 0;
            for (double value : values) sum += value;
            return sum / values.size();
        };
        std::vector<CertificatePhaseProfile> certificate_profiles(variant_count);
        double hnsw_instrumented_total = 0, flat_instrumented_total = 0;
        std::vector<double> certificate_instrumented_total(variant_count, 0);
        g_profile_enabled = true;
        for (int row = 0; row < query_count; ++row) {
            const float* query = all_queries.row(pool[row]);
            std::vector<double> times;
            run_hnsw(query, times, nullptr);
            hnsw_instrumented_total += times.back();
            for (int v = 0; v < variant_count; ++v) {
                std::vector<double> certificate_times;
                PCARankCertificate::Breakdown unused;
                g_certificate_profile = &certificate_profiles[v];
                certificate.emit(query, variants[v].order_budget_m, depth, certificate_times, unused,
                                 variants[v].use_cutoff, variants[v].use_lazy, variants[v].use_cascade);
                certificate_instrumented_total[v] += certificate_times.back();
            }
            g_certificate_profile = nullptr;
            auto flat_start = Clock::now();
            flat_scan_top(base, query, depth, distance, distance_parameter, flat_buffer);
            flat_instrumented_total += milliseconds_since(flat_start);
        }
        g_profile_enabled = false;
        const double q = query_count;
        std::printf("\nPhase breakdown through output %d: mean ms per query over %d queries "
                    "(uninstrumented mean total in brackets)\n", depth, query_count);
        const HNSWPhaseProfile& h = g_hnsw_profile;
        std::printf("hnsw_incremental [%.4f] instrumented %.4f\n", mean_of(latency[0][depth - 1]), hnsw_instrumented_total / q);
        std::printf("  upper_layer_descent (incl. distances)\t%.4f\n", h.upper_layer_descent / q);
        std::printf("  layer0_distance\t%.4f\n", h.layer0_distance / q);
        std::printf("  layer0_queue_heap_visited\t%.4f\n", (h.layer0_total - h.layer0_distance) / q);
        std::printf("  take_one\t%.4f\n", h.take_one / q);
        for (int v = 0; v < variant_count; ++v) {
            const CertificatePhaseProfile& c = certificate_profiles[v];
            std::printf("%s [%.4f] instrumented %.4f (mean sorted vectors %.0f, mean per-vector LBs %.0f)\n",
                        method_names[1 + v].c_str(), mean_of(latency[1 + v][depth - 1]),
                        certificate_instrumented_total[v] / q, c.cutoff_size / q, c.bounded_count / q);
            std::printf("  query_projection\t%.4f\n", c.query_projection / q);
            std::printf("  lazy_cluster_bounds (LB_c for every cluster + sort)\t%.4f\n", c.lazy_cluster_bounds / q);
            std::printf("  bound_scan (LB, +UB if cutoff)\t%.4f\n", c.bound_scan / q);
            std::printf("  cutoff_select (nth_element on UB or LB)\t%.4f\n", c.cutoff_select / q);
            std::printf("  cutoff_exact_distance (depth+m smallest LB)\t%.4f\n", c.cutoff_exact_distance / q);
            std::printf("  cutoff_filter (LB <= U)\t%.4f\n", c.cutoff_filter / q);
            std::printf("  cascade_prescore (nearest-cluster exact distances for U)\t%.4f\n", c.cascade_prescore / q);
            std::printf("  cascade_refine (levels after the first)\t%.4f\n", c.cascade_refine / q);
            std::printf("  speculative_scoring (parallel exact distances before emission)\t%.4f\n", c.speculative_scoring / q);
            std::printf("  cascade_prescore parts: ranking+cluster selection %.4f, nth_element for U %.4f\n",
                        c.cascade_prescore_selection / q, c.cascade_prescore_select_u / q);
            if (variants[v].use_cascade) {
                std::printf("  cascade survivors per level (mean):");
                for (size_t level = 0; level < certificate_options.cascade_dimensions.size() && level < 6; ++level)
                    std::printf(" L%d=%.0f", certificate_options.cascade_dimensions[level], c.cascade_level_survivors[level] / q);
                std::printf("; summed task ms: level0 %.4f, all levels %.4f (packed level1 %.4f)\n",
                            c.cascade_level0_task_ms / q, c.cascade_refine_task_ms / q, c.cascade_level1_task_ms / q);
            }
            std::printf("  sort\t%.4f\n", c.sort / q);
            std::printf("  emission_distance\t%.4f\n", c.emission_distance / q);
            std::printf("  emission_certify_heap\t%.4f\n", (c.emission_total - c.emission_distance - c.lazy_extension) / q);
        }
        std::printf("flat_scan [%.4f] instrumented %.4f\n", mean_of(flat_scan_ms), flat_instrumented_total / q);
        std::printf("  distance\t%.4f\n", g_flat_scan_distance_ms / q);
        std::printf("  partial_sort\t%.4f\n", g_flat_scan_sort_ms / q);
    }
    return certificate_violations == 0 ? 0 : 1;
}
