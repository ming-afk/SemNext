// Exact Chamfer-L2 candidate reranker for LEMUR-L2.
// Score = mean_j min_{v in doc} ||q_j - v|| (unsquared L2), smaller is better.
#include <immintrin.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

class L2Reranker {
  const float* x_ = nullptr;
  const int32_t* counts_ = nullptr;
  int n_ = 0, dim_ = 0;
  std::vector<int64_t> offsets_;
  std::vector<float> norms_;

#if defined(__AVX512F__)
  static inline float hsum512(__m512 v) {
    __m256 a = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    __m128 d = _mm_add_ss(c, _mm_shuffle_ps(c, c, 0x55));
    return _mm_cvtss_f32(d);
  }
  static inline void transpose32(const float* q, float* qT, int D) {
    for (int d = 0; d < D; ++d) {
      for (int j = 0; j < 32; ++j) qT[d * 32 + j] = q[(int64_t)j * D + d];
    }
  }
  inline double score_doc_avx512(const float* qT, const float* qn, const float* doc,
                                 int cnt, int64_t off) const {
    const __m512 inf = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 min0 = inf, min1 = inf;
    for (int t = 0; t < cnt; ++t) {
      const float* v = doc + (int64_t)t * 128;
      __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
      for (int d = 0; d < 128; ++d) {
        const __m512 qv0 = _mm512_load_ps(qT + d * 32);
        const __m512 qv1 = _mm512_load_ps(qT + d * 32 + 16);
        const __m512 bv = _mm512_set1_ps(v[d]);
        acc0 = _mm512_fmadd_ps(qv0, bv, acc0);
        acc1 = _mm512_fmadd_ps(qv1, bv, acc1);
      }
      const __m512 vnorm = _mm512_set1_ps(norms_[(size_t)off + t]);
      const __m512 term0 = _mm512_sub_ps(vnorm, _mm512_add_ps(acc0, acc0));
      const __m512 term1 = _mm512_sub_ps(vnorm, _mm512_add_ps(acc1, acc1));
      min0 = _mm512_min_ps(min0, term0);
      min1 = _mm512_min_ps(min1, term1);
    }
    const __m512 q0 = _mm512_loadu_ps(qn);
    const __m512 q1 = _mm512_loadu_ps(qn + 16);
    __m512 d0 = _mm512_add_ps(q0, min0);
    __m512 d1 = _mm512_add_ps(q1, min1);
    d0 = _mm512_max_ps(d0, _mm512_setzero_ps());
    d1 = _mm512_max_ps(d1, _mm512_setzero_ps());
    d0 = _mm512_sqrt_ps(d0);
    d1 = _mm512_sqrt_ps(d1);
    return 0.03125 * (double)(hsum512(d0) + hsum512(d1));
  }
#else
  inline double score_doc_avx512(const float*, const float*, const float*, int, int64_t) const {
    return 0.0;
  }
#endif

  inline double score_doc_generic(const float* q, const float* qn, int qv, const float* doc,
                                  int cnt, int64_t off) const {
    double total = 0.0;
    for (int j = 0; j < qv; ++j) {
      float best = std::numeric_limits<float>::infinity();
      for (int t = 0; t < cnt; ++t) {
        const float* v = doc + (int64_t)t * dim_;
        float dot = 0.0f;
        for (int d = 0; d < dim_; ++d) dot += q[(int64_t)j * dim_ + d] * v[d];
        float d2 = qn[j] + norms_[(size_t)off + t] - 2.0f * dot;
        if (d2 < best) best = d2;
      }
      total += std::sqrt(std::max(0.0f, best));
    }
    return total / qv;
  }

 public:
  L2Reranker(py::array_t<float, py::array::c_style> corpus,
             py::array_t<int32_t, py::array::c_style> counts) {
    py::buffer_info xb = corpus.request();
    py::buffer_info cb = counts.request();
    if (xb.ndim != 2 || cb.ndim != 1) throw std::runtime_error("bad shapes");
    n_ = (int)cb.shape[0];
    dim_ = (int)xb.shape[1];
    x_ = static_cast<const float*>(xb.ptr);
    counts_ = static_cast<const int32_t*>(cb.ptr);
    offsets_.resize((size_t)n_ + 1);
    int64_t off = 0;
    offsets_[0] = 0;
    for (int i = 0; i < n_; ++i) { off += counts_[i]; offsets_[i + 1] = off; }
    if (off != (int64_t)xb.shape[0]) throw std::runtime_error("counts mismatch");
    norms_.resize((size_t)off);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < off; ++i) {
      float s = 0.0f;
      const float* v = x_ + i * dim_;
      for (int d = 0; d < dim_; ++d) s += v[d] * v[d];
      norms_[i] = s;
    }
  }

  py::array_t<int32_t> rerank(py::array_t<float, py::array::c_style> queries,
                              py::array_t<int32_t, py::array::c_style> indices,
                              int k, int num_threads) const {
    py::buffer_info qb = queries.request();
    py::buffer_info ib = indices.request();
    if (qb.ndim != 3 || ib.ndim != 2) throw std::runtime_error("bad query/index shape");
    const int nq = (int)qb.shape[0], qv = (int)qb.shape[1];
    if ((int)qb.shape[2] != dim_) throw std::runtime_error("query dim mismatch");
    const int num_indices = (int)ib.shape[1];
    if (ib.shape[0] != nq) throw std::runtime_error("index rows mismatch");
    const int kk = std::min(k, num_indices);
    py::array_t<int32_t> out({nq, kk});
    int32_t* out_ptr = static_cast<int32_t*>(out.request().ptr);
    const float* Q = static_cast<const float*>(qb.ptr);
    const int32_t* I = static_cast<const int32_t*>(ib.ptr);
    const int threads = num_threads == -1 ? 1 : std::max(1, num_threads);

#pragma omp parallel num_threads(threads)
    {
#if defined(__AVX512F__)
      alignas(64) float qT[128 * 32];
#endif
      std::vector<float> qn((size_t)qv);
      std::vector<std::pair<float, int32_t>> cand((size_t)num_indices);
#pragma omp for schedule(static)
      for (int qi = 0; qi < nq; ++qi) {
        const float* q = Q + (int64_t)qi * qv * dim_;
        for (int j = 0; j < qv; ++j) {
          float s = 0.0f;
          const float* qj = q + (int64_t)j * dim_;
          for (int d = 0; d < dim_; ++d) s += qj[d] * qj[d];
          qn[(size_t)j] = s;
        }
#if defined(__AVX512F__)
        if (qv == 32 && dim_ == 128) transpose32(q, qT, 128);
#endif
        const int32_t* row = I + (int64_t)qi * num_indices;
        for (int c = 0; c < num_indices; ++c) {
          const int32_t idx = row[c];
          if (idx < 0 || idx >= n_) { cand[(size_t)c] = {std::numeric_limits<float>::quiet_NaN(), idx}; continue; }
          double score;
#if defined(__AVX512F__)
          if (qv == 32 && dim_ == 128)
            score = score_doc_avx512(qT, qn.data(), x_ + offsets_[(size_t)idx] * dim_,
                                     counts_[idx], offsets_[(size_t)idx]);
          else
#endif
            score = score_doc_generic(q, qn.data(), qv, x_ + offsets_[(size_t)idx] * dim_,
                                      counts_[idx], offsets_[(size_t)idx]);
          cand[(size_t)c] = {(float)score, idx};
        }
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
          if (a.first != b.first) return a.first < b.first;  // smaller distance better
          return a.second < b.second;
        };
        if (kk < num_indices) std::nth_element(cand.begin(), cand.begin() + kk, cand.end(), cmp);
        std::sort(cand.begin(), cand.begin() + kk, cmp);
        for (int t = 0; t < kk; ++t) out_ptr[(int64_t)qi * kk + t] = cand[(size_t)t].second;
      }
    }
    return out;
  }
};

PYBIND11_MODULE(l2rerank, m) {
  py::class_<L2Reranker>(m, "L2Reranker")
      .def(py::init<py::array_t<float, py::array::c_style>,
                    py::array_t<int32_t, py::array::c_style>>())
      .def("rerank", &L2Reranker::rerank, py::arg("queries"), py::arg("indices"),
           py::arg("k"), py::arg("num_threads") = 1);
}
