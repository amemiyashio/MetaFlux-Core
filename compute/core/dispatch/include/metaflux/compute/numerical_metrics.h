/* Pure C17 numerical verification metrics inspired by DeepInfer test_kl.py and
 * FlashMLA kernelkit/compare.py:
 *   - Schulman unbiased k3 KL divergence over full vocab logits in float64
 *   - Magnitude-sensitive symmetric cosine diff: 1 - 2<a,b> / (||a||^2 + ||b||^2)
 *   - Exact positional anomaly (+inf / -inf / NaN) mask comparison */
#ifndef METAFLUX_COMPUTE_NUMERICAL_METRICS_H
#define METAFLUX_COMPUTE_NUMERICAL_METRICS_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_distribution_diff_t {
  double kl_k3;              /* Schulman unbiased k3 KL: E_p[exp(logq - logp) - 1 - (logq - logp)] */
  double kl_exact;           /* Exact forward KL: sum p * (logp - logq) */
  double sym_cos_diff;       /* Magnitude-sensitive symmetric cosine diff on raw logits */
  double max_abs_logit_diff; /* L_inf diff on raw logits */
  double rmse_logit;         /* Root mean squared diff on raw logits */
  uint32_t top1_a;
  uint32_t top1_b;
  bool anomaly_mismatch;     /* True if NaN/+inf/-inf positions disagree */
} mf_distribution_diff_t;

static inline bool mf_anomaly_mask_equal_f32(const float *a, const float *b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const int na = isnan(a[i]) ? 1 : 0;
    const int nb = isnan(b[i]) ? 1 : 0;
    if (na != nb) {
      return false;
    }
    const int ia = isinf(a[i]) ? (signbit(a[i]) ? -1 : 1) : 0;
    const int ib = isinf(b[i]) ? (signbit(b[i]) ? -1 : 1) : 0;
    if (ia != ib) {
      return false;
    }
  }
  return true;
}

/* Magnitude-sensitive symmetric cosine diff (FlashMLA kernelkit/compare.py):
 *   cos_diff = 1 - 2<a, b> / (||a||^2 + ||b||^2)
 * Unlike ordinary cosine distance, this catches uniform scale drift (a = 1.05*b). */
static inline double mf_symmetric_cosine_diff_f32(const float *a, const float *b, size_t n,
                                                  bool *out_anomaly_mismatch) {
  double dot = 0.0;
  double na2 = 0.0;
  double nb2 = 0.0;
  bool mismatch = false;
  for (size_t i = 0; i < n; ++i) {
    const float fa = a[i];
    const float fb = b[i];
    const int na = isnan(fa) ? 1 : 0;
    const int nb = isnan(fb) ? 1 : 0;
    const int ia = isinf(fa) ? (signbit(fa) ? -1 : 1) : 0;
    const int ib = isinf(fb) ? (signbit(fb) ? -1 : 1) : 0;
    if (na != nb || ia != ib) {
      mismatch = true;
      continue;
    }
    if (na || ia != 0) {
      continue;
    }
    const double da = (double)fa;
    const double db = (double)fb;
    dot += da * db;
    na2 += da * da;
    nb2 += db * db;
  }
  if (out_anomaly_mismatch != NULL) {
    *out_anomaly_mismatch = mismatch;
  }
  const double denom = na2 + nb2;
  if (denom == 0.0) {
    return mismatch ? 1.0 : 0.0;
  }
  const double diff = 1.0 - (2.0 * dot) / denom;
  return diff < 0.0 ? 0.0 : diff;
}

/* Compare two full-vocab logit vectors (e.g. decode step vs single-pass prefill)
 * in float64 without any external oracle file. */
static inline mf_distribution_diff_t mf_compare_logits_f32(const float *logits_a,
                                                           const float *logits_b, size_t vocab) {
  mf_distribution_diff_t out;
  out.kl_k3 = 0.0;
  out.kl_exact = 0.0;
  out.sym_cos_diff = 0.0;
  out.max_abs_logit_diff = 0.0;
  out.rmse_logit = 0.0;
  out.top1_a = 0U;
  out.top1_b = 0U;
  out.anomaly_mismatch = false;

  if (vocab == 0U || logits_a == NULL || logits_b == NULL) {
    return out;
  }

  out.sym_cos_diff = mf_symmetric_cosine_diff_f32(logits_a, logits_b, vocab, &out.anomaly_mismatch);

  double max_a = -INFINITY;
  double max_b = -INFINITY;
  double sq_err = 0.0;
  size_t finite_cnt = 0U;

  for (size_t i = 0; i < vocab; ++i) {
    const double da = (double)logits_a[i];
    const double db = (double)logits_b[i];
    if (isfinite(da) && da > max_a) {
      max_a = da;
      out.top1_a = (uint32_t)i;
    }
    if (isfinite(db) && db > max_b) {
      max_b = db;
      out.top1_b = (uint32_t)i;
    }
    if (isfinite(da) && isfinite(db)) {
      const double d = fabs(da - db);
      if (d > out.max_abs_logit_diff) {
        out.max_abs_logit_diff = d;
      }
      sq_err += d * d;
      ++finite_cnt;
    }
  }
  if (finite_cnt > 0U) {
    out.rmse_logit = sqrt(sq_err / (double)finite_cnt);
  }
  if (!isfinite(max_a) || !isfinite(max_b)) {
    return out;
  }

  double sum_ea = 0.0;
  double sum_eb = 0.0;
  for (size_t i = 0; i < vocab; ++i) {
    const double da = (double)logits_a[i];
    const double db = (double)logits_b[i];
    if (isfinite(da)) {
      sum_ea += exp(da - max_a);
    }
    if (isfinite(db)) {
      sum_eb += exp(db - max_b);
    }
  }
  if (sum_ea <= 0.0 || sum_eb <= 0.0) {
    return out;
  }
  const double lse_a = max_a + log(sum_ea);
  const double lse_b = max_b + log(sum_eb);

  double kl_k3 = 0.0;
  double kl_ex = 0.0;
  for (size_t i = 0; i < vocab; ++i) {
    const double da = (double)logits_a[i];
    const double db = (double)logits_b[i];
    if (!isfinite(da) || !isfinite(db)) {
      continue;
    }
    const double logp = da - lse_a;
    const double logq = db - lse_b;
    const double p = exp(logp);
    const double delta = logq - logp;
    /* Schulman k3 unbiased estimator: exp(logq - logp) - 1 - (logq - logp) >= 0 */
    const double term_k3 = expm1(delta) - delta;
    kl_k3 += p * (term_k3 > 0.0 ? term_k3 : 0.0);
    kl_ex += p * (logp - logq);
  }
  out.kl_k3 = kl_k3;
  out.kl_exact = kl_ex < 0.0 ? 0.0 : kl_ex;
  return out;
}

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_COMPUTE_NUMERICAL_METRICS_H */
