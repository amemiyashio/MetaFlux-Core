#include "metaflux-adaptive-draft.h"

#include <cassert>

static void observe(metaflux_adaptive_draft & policy, int tokens, std::int64_t cost) {
    policy.started_us = 1'000;
    policy.observe(tokens, policy.started_us + cost);
}

static metaflux_adaptive_draft calibrated() {
    metaflux_adaptive_draft policy;
    assert(!policy.active() && policy.propose() && policy.mirror());
    policy.start();
    assert(policy.active() && !policy.propose() && !policy.mirror());
    observe(policy, 1, 9'000);
    for (int i = 1; i < policy.calibration_steps; ++i) {
        observe(policy, 1, 100);
    }
    assert(policy.needs_catchup() && !policy.mirror());
    assert(policy.baseline_steps == 8 && policy.baseline_us == 700);
    return policy;
}

int main() {
    auto policy = calibrated();
    policy.finish_catchup(true, 375);
    assert(policy.catchup_us == 375 && policy.propose() && policy.mirror());

    for (int i = 0; i < policy.window_steps; ++i) {
        observe(policy, 4, 300);
    }
    assert(policy.propose() && policy.draft_tokens == 16);

    for (int i = 0; i < policy.window_steps; ++i) {
        observe(policy, 2, 250);
    }
    assert(!policy.propose() && !policy.mirror());
    observe(policy, 1, 100);
    assert(policy.retired_steps == 1);

    policy = calibrated();
    policy.finish_catchup(true, 50);
    for (int i = 0; i < policy.window_steps; ++i) {
        observe(policy, 1, 100);
    }
    assert(policy.propose());
    for (int i = 0; i < policy.window_steps; ++i) {
        observe(policy, 1, 100);
    }
    assert(!policy.propose() && !policy.mirror());

    policy = calibrated();
    policy.finish_catchup(false, 10);
    assert(!policy.propose() && !policy.mirror());
    policy = {};
    assert(!policy.active() && policy.propose() && policy.mirror());

    // P1.3 varlen runtime estimator & dynamic draft count tests.
    {
        metaflux_adaptive_draft vp;
        vp.max_draft_tokens = 8;
        // Record 1-token baseline (~1000us) and 5-token verify (~1200us -> slope ~50us/tok)
        // plus sampler median (~30us with an outlier spike of 900us ignored by median!).
        vp.forward_est.record(1, 1000.0);
        vp.forward_est.record(5, 1200.0);
        vp.forward_est.record(9, 1400.0);
        vp.sampler_est.record(30.0);
        vp.sampler_est.record(32.0);
        vp.sampler_est.record(900.0);
        assert(vp.sampler_est.median_us() < 40.0);

        // High acceptance (0.9) with cheap draft (40us/tok) should pick large draft (k >= 5).
        const int hi_k = vp.recommended_draft_tokens(0.90, 40.0, 8);
        assert(hi_k >= 5 && hi_k <= 8);

        // Low acceptance (0.05) with expensive draft (200us/tok) should disable drafting (k == 0).
        const int lo_k = vp.recommended_draft_tokens(0.05, 200.0, 8);
        assert(lo_k == 0);

        // Medium acceptance (0.65) should choose an intermediate variable draft length.
        const int mid_k = vp.recommended_draft_tokens(0.65, 60.0, 8);
        assert(mid_k >= 1 && mid_k <= hi_k);

        // Online observe_varlen updates EMA & dynamic draft length cleanly.
        vp.observe_varlen(4, 5, 1200.0, 31.0, 40.0);
        assert(vp.current_draft_tokens >= 3);

        // End-to-end server-context observe_step + draft_budget integration check.
        metaflux_adaptive_draft sp;
        sp.start(8, true);
        assert(sp.draft_budget(8) == 0); // baseline phase does not propose
        for (int i = 0; i < sp.calibration_steps; ++i) {
            sp.started_us = 1000;
            sp.observe(1, 2000);
        }
        assert(sp.needs_catchup());
        sp.finish_catchup(true, 150);
        assert(sp.draft_budget(8) == 4);
        sp.started_us = 1000;
        sp.last_draft_us = 160; // 40us/draft token
        sp.observe_step(4, 5, 2360, 25.0);
        assert(sp.draft_budget(8) >= 4 && sp.draft_budget(8) <= 8);
    }
}
