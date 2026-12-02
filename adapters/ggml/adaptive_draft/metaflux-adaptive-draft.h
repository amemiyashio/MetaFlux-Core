#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// DeepInfer MTPVarlen-inspired sliding-median runtime estimator for sampler overhead.
struct metaflux_sampler_runtime_estimator {
    static constexpr int window_cap = 16;
    std::array<double, window_cap> samples{};
    int count = 0;
    int cursor = 0;

    void record(double us) {
        if (!std::isfinite(us) || us < 0.0) {
            return;
        }
        samples[cursor] = us;
        cursor = (cursor + 1) % window_cap;
        if (count < window_cap) {
            ++count;
        }
    }

    double median_us(double fallback = 0.0) const {
        if (count == 0) {
            return fallback;
        }
        std::array<double, window_cap> sorted{};
        for (int i = 0; i < count; ++i) {
            sorted[i] = samples[i];
        }
        std::sort(sorted.begin(), sorted.begin() + count);
        const int mid = count / 2;
        if ((count & 1) != 0) {
            return sorted[mid];
        }
        return 0.5 * (sorted[mid - 1] + sorted[mid]);
    }
};

// DeepInfer MTPVarlen-inspired linear forward latency model:
//   t_fwd(n_tokens) = base_overhead_us + slope_us_per_tok * n_tokens
struct metaflux_forward_runtime_estimator {
    static constexpr int window_cap = 32;
    std::array<double, window_cap> xs{};
    std::array<double, window_cap> ys{};
    int count = 0;
    int cursor = 0;
    double base_us = 0.0;
    double slope_us = 0.0;

    void record(int verify_tokens, double us) {
        if (verify_tokens <= 0 || !std::isfinite(us) || us <= 0.0) {
            return;
        }
        xs[cursor] = double(verify_tokens);
        ys[cursor] = us;
        cursor = (cursor + 1) % window_cap;
        if (count < window_cap) {
            ++count;
        }
        refit();
    }

    double predict_us(int verify_tokens) const {
        if (count == 0) {
            return 0.0;
        }
        const double est = base_us + slope_us * double(verify_tokens);
        return est > 1.0 ? est : 1.0;
    }

private:
    void refit() {
        double sx = 0.0, sy = 0.0;
        for (int i = 0; i < count; ++i) {
            sx += xs[i];
            sy += ys[i];
        }
        const double mx = sx / double(count);
        const double my = sy / double(count);
        double num = 0.0, den = 0.0;
        for (int i = 0; i < count; ++i) {
            const double dx = xs[i] - mx;
            num += dx * (ys[i] - my);
            den += dx * dx;
        }
        if (den > 1e-6) {
            const double s = num / den;
            slope_us = s > 0.0 ? s : 0.0;
            const double b = my - slope_us * mx;
            base_us = b > 0.0 ? b : my;
        } else {
            // Single-point fallback: split 85% fixed decode overhead + 15% per-token slope.
            base_us = my * 0.85;
            slope_us = (mx > 0.0) ? ((my * 0.15) / mx) : 0.0;
        }
    }
};

struct metaflux_adaptive_draft {
    enum class phase { fixed, baseline, catchup, draft, retired };

    static constexpr int calibration_steps = 8;
    static constexpr int window_steps = 4;

    phase state = phase::fixed;
    std::int64_t started_us = 0;
    int baseline_steps = 0;
    std::int64_t baseline_us = 0;
    int draft_steps = 0;
    int draft_tokens = 0;
    std::int64_t draft_us = 0;
    std::int64_t catchup_us = 0;
    int retired_steps = 0;

    // P1.3 DeepInfer MTPVarlen dynamic draft length state & runtime estimators.
    metaflux_sampler_runtime_estimator sampler_est{};
    metaflux_forward_runtime_estimator forward_est{};
    bool varlen_enabled = false;
    double acceptance_ema = 0.7;
    int max_draft_tokens = 8;
    int current_draft_tokens = 4;
    std::int64_t last_draft_us = 0;
    int last_draft_proposed = 0;

    void start(int slot_max_draft = 8, bool enable_varlen = false) {
        state = phase::baseline;
        varlen_enabled = enable_varlen;
        if (slot_max_draft > 0) {
            max_draft_tokens = slot_max_draft;
            current_draft_tokens = std::min(current_draft_tokens, slot_max_draft);
            if (current_draft_tokens <= 0) {
                current_draft_tokens = std::min(4, slot_max_draft);
            }
        }
    }
    bool active() const { return state != phase::fixed; }
    bool needs_catchup() const { return state == phase::catchup; }
    bool propose() const { return state == phase::fixed || state == phase::draft; }
    bool mirror() const { return propose(); }
    bool measuring() const { return state == phase::baseline || state == phase::draft; }

    int draft_budget(int slot_max) const {
        if (!propose() || slot_max <= 0) {
            return 0;
        }
        if (state == phase::draft && varlen_enabled) {
            return std::clamp(current_draft_tokens, 0, slot_max);
        }
        return slot_max;
    }

    const char * state_name() const {
        switch (state) {
            case phase::baseline: return "baseline";
            case phase::catchup: return "catchup";
            case phase::draft: return "draft";
            case phase::retired: return "retired";
            case phase::fixed: return "fixed";
        }
        return "fixed";
    }

    void finish_catchup(bool success, std::int64_t us) {
        catchup_us = us;
        state = success ? phase::draft : phase::retired;
    }

    void observe(int committed, std::int64_t ended_us) {
        if (state == phase::retired) {
            ++retired_steps;
            return;
        }
        const auto elapsed = ended_us - started_us;
        if (state == phase::baseline) {
            if (++baseline_steps > 1) {
                baseline_us += elapsed;
                forward_est.record(1, double(elapsed));
            }
            if (baseline_steps == calibration_steps) {
                state = phase::catchup;
            }
            return;
        }
        if (state != phase::draft) {
            return;
        }

        ++draft_steps;
        draft_tokens += committed;
        draft_us += elapsed;
        window_us += elapsed;
        window_tokens += committed;
        if (draft_steps % window_steps != 0) {
            return;
        }

        const double target_cost = double(baseline_us) / (calibration_steps - 1);
        const double draft_cost = double(window_us) / window_tokens;
        slow_windows = draft_cost >= 0.97 * target_cost ? slow_windows + 1 : 0;
        if (draft_cost > 1.15 * target_cost || slow_windows >= 2) {
            state = phase::retired;
        }
        window_us = 0;
        window_tokens = 0;
    }

    // Computes optimal variable draft count k in [0, max_k] maximizing expected tokens/us:
    //   E[committed(k, alpha)] = (1 - alpha^(k+1)) / (1 - alpha)
    //   step_time(k) = forward_est.predict_us(1 + k) + draft_step_us * k + sampler_est.median_us()
    int recommended_draft_tokens(double alpha, double draft_step_us = 0.0, int max_k = -1) const {
        const int cap = (max_k > 0) ? max_k : max_draft_tokens;
        if (cap <= 0 || forward_est.count == 0) {
            return current_draft_tokens;
        }
        const double a = std::clamp(alpha, 0.0, 0.999);
        const double samp = sampler_est.median_us(0.0);
        const double base_t = forward_est.predict_us(1) + samp;
        double best_rate = (base_t > 0.0) ? (1.0 / base_t) : 0.0;
        int best_k = 0;

        double a_pow = a;
        double expected_tok = 1.0;
        for (int k = 1; k <= cap; ++k) {
            expected_tok += a_pow;
            a_pow *= a;
            const double step_t = forward_est.predict_us(1 + k) + draft_step_us * double(k) + samp;
            if (step_t <= 0.0) {
                continue;
            }
            const double rate = expected_tok / step_t;
            if (rate > best_rate * 1.01) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    void observe_varlen(int proposed_draft, int committed, double forward_us, double sampler_us,
                        double draft_step_us = 0.0) {
        forward_est.record(1 + std::max(0, proposed_draft), forward_us);
        sampler_est.record(sampler_us);
        if (proposed_draft > 0) {
            const int accepted = std::clamp(committed - 1, 0, proposed_draft);
            const double step_alpha = double(accepted) / double(proposed_draft);
            acceptance_ema = 0.75 * acceptance_ema + 0.25 * step_alpha;
        }
        current_draft_tokens = recommended_draft_tokens(acceptance_ema, draft_step_us);
    }

    // Unified server-context observation hook: updates phase accounting and, when varlen
    // is enabled, feeds forward/draft timing into MTPVarlen to adapt current_draft_tokens.
    void observe_step(int proposed_draft, int committed, std::int64_t ended_us,
                      double sampler_us = 0.0) {
        const auto total_us = ended_us - started_us;
        const bool was_draft = (state == phase::draft);
        observe(committed, ended_us);
        if (was_draft && varlen_enabled && total_us > 0) {
            const double dft_us = (last_draft_us > 0) ? double(last_draft_us) : 0.0;
            const double fwd_us = std::max(1.0, double(total_us) - dft_us - sampler_us);
            const double per_dft = (proposed_draft > 0 && dft_us > 0.0)
                                       ? (dft_us / double(proposed_draft))
                                       : 0.0;
            observe_varlen(proposed_draft, committed, fwd_us, sampler_us, per_dft);
        }
        last_draft_us = 0;
        last_draft_proposed = 0;
    }

private:
    std::int64_t window_us = 0;
    int window_tokens = 0;
    int slow_windows = 0;
};
