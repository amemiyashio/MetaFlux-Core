#pragma once

#include <cstdint>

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

    void start() { state = phase::baseline; }
    bool active() const { return state != phase::fixed; }
    bool needs_catchup() const { return state == phase::catchup; }
    bool propose() const { return state == phase::fixed || state == phase::draft; }
    bool mirror() const { return propose(); }
    bool measuring() const { return state == phase::baseline || state == phase::draft; }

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

private:
    std::int64_t window_us = 0;
    int window_tokens = 0;
    int slow_windows = 0;
};
