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
}
