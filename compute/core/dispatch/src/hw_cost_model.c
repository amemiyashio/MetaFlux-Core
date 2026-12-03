#include "metaflux/compute/hw_cost_model.h"

#include <stdlib.h>
#include <string.h>

static uint64_t ceil_div_u64(uint64_t a, uint64_t b) {
  return b == 0ULL ? 0ULL : (a + b - 1ULL) / b;
}

static uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
  return b == 0U ? 0U : (a + b - 1U) / b;
}

uint32_t mf_hw_batch_invariant_env(void) {
  const char *v = getenv("METAFLUX_BATCH_INVARIANT");
  return (v != NULL && v[0] == '1') ? 1U : 0U;
}

mf_hw_desc_t mf_hw_desc_default_rdna3(uint32_t cu_count) {
  mf_hw_desc_t hw;
  memset(&hw, 0, sizeof(hw));
  hw.cu_count = cu_count > 0U ? cu_count : 12U;
  hw.subgroup_size = 32U;
  hw.clock_mhz = 2700U;
  hw.wmma_flops_per_cu_cycle = 512U; /* 2 SIMD32 WMMA units * 256 FMA/cycle */
  hw.dram_bw_gbps = hw.cu_count <= 16U ? 75U : 450U;
  hw.l2_bw_gbps = hw.cu_count <= 16U ? 420U : 2000U;
  hw.l2_size_bytes = hw.cu_count <= 16U ? (2U * 1024U * 1024U) : (16U * 1024U * 1024U);
  hw.lds_bytes_per_cu = 65536U;
  hw.max_wgs_per_cu = 16U;
  hw.max_waves_per_cu = 32U;
  hw.wmma_m = 16U;
  hw.wmma_n = 16U;
  hw.wmma_k = 16U;
  hw.has_coopmat_fp16 = 1U;
  hw.batch_invariant = mf_hw_batch_invariant_env();
  return hw;
}

mf_hw_desc_t mf_hw_desc_from_vulkan_caps(const mf_backend_vulkan_uni_device_caps_v1 *caps,
                                         uint32_t cu_override) {
  mf_hw_desc_t hw = mf_hw_desc_default_rdna3(cu_override > 0U ? cu_override : 12U);
  if (caps == NULL) {
    return hw;
  }

  const uint32_t vendor = caps->vendor_id;
  const bool is_integrated = (caps->device_type == 1U); /* VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU */
  if (caps->preferred_subgroup_size >= 16U && caps->preferred_subgroup_size <= 64U) {
    hw.subgroup_size = caps->preferred_subgroup_size;
  }
  if (caps->max_shared_memory_bytes >= 16384U) {
    hw.lds_bytes_per_cu = caps->max_shared_memory_bytes;
  }
  hw.has_coopmat_fp16 =
      ((caps->capability_flags & MF_VULKAN_UNI_CAP_COOPMAT_FP16) != 0ULL) ? 1U : 0U;
  if (hw.has_coopmat_fp16) {
    hw.wmma_m = caps->coopmat_m > 0U ? caps->coopmat_m : 16U;
    hw.wmma_n = caps->coopmat_n > 0U ? caps->coopmat_n : 16U;
    hw.wmma_k = caps->coopmat_k > 0U ? caps->coopmat_k : 16U;
  } else {
    hw.wmma_m = hw.wmma_n = hw.wmma_k = 0U;
  }

  if (cu_override == 0U) {
    if (vendor == 0x1002U) {
      /* AMD: APU (780M/890M) vs discrete RDNA3/RDNA4 */
      hw.cu_count = is_integrated ? 12U : 48U;
    } else if (vendor == 0x10DEU) {
      /* NVIDIA: typical desktop/server SM count estimate when Vulkan lacks SM query */
      hw.cu_count = is_integrated ? 16U : 64U;
    } else if (vendor == 0x8086U) {
      hw.cu_count = is_integrated ? 8U : 32U;
    } else {
      hw.cu_count = is_integrated ? 8U : 24U;
    }
  } else {
    hw.cu_count = cu_override;
  }

  if (is_integrated) {
    if (vendor == 0x1002U && caps->device_id == 0x1900U) {
      /* Measured Hawk Point Radeon 780M (0x1002:0x1900) peak SCLK is 2600 MHz. */
      hw.clock_mhz = 2600U;
    }
    hw.dram_bw_gbps = 75U;
    hw.l2_bw_gbps = 420U;
    hw.l2_size_bytes = 2U * 1024U * 1024U;
  } else if (vendor == 0x10DEU) {
    hw.clock_mhz = 2400U;
    hw.wmma_flops_per_cu_cycle = 1024U;
    hw.dram_bw_gbps = 700U;
    hw.l2_bw_gbps = 3200U;
    hw.l2_size_bytes = 32U * 1024U * 1024U;
    hw.max_waves_per_cu = 48U;
  } else {
    hw.dram_bw_gbps = 450U;
    hw.l2_bw_gbps = 2000U;
    hw.l2_size_bytes = 16U * 1024U * 1024U;
  }

  hw.batch_invariant = mf_hw_batch_invariant_env();
  return hw;
}

void mf_hw_desc_apply_power_policy(mf_hw_desc_t *hw, const mf_power_policy_v1 *policy) {
  if (hw == NULL || policy == NULL) {
    return;
  }
  hw->power_mode = policy->mode;
  if (policy->mode == MF_POWER_MODE_AUTO || policy->mode == MF_POWER_MODE_PERFORMANCE) {
    hw->energy_weight_q8 = 0U;
  } else {
    hw->energy_weight_q8 =
        policy->cost_model_energy_weight_q8 > 255U ? 255U : policy->cost_model_energy_weight_q8;
  }
  if (policy->effective_clock_mhz > 0U) {
    hw->clock_mhz = policy->effective_clock_mhz;
  } else if (policy->sclk_max_mhz > 0U && (hw->clock_mhz == 0U || policy->sclk_max_mhz < hw->clock_mhz)) {
    hw->clock_mhz = policy->sclk_max_mhz;
  }
}

/* Weight bytes per 32 elements (scaled by 32 for exact integer math). */
static uint64_t weight_bytes_per_32_elems(mf_gemm_kind_t kind) {
  switch (kind) {
    case MF_GEMM_KIND_W4A16:
      return 18ULL; /* 16B nibbles + 2B fp16 scale */
    case MF_GEMM_KIND_W8A16:
      return 34ULL; /* 32B int8 + 2B fp16 scale */
    case MF_GEMM_KIND_FFN_SWIGLU_W4:
      return 36ULL; /* Gate + Up W4A16 weights */
    case MF_GEMM_KIND_AFFINE_U4:
      return 20ULL; /* 16B nibbles + 2B scale + 2B offset */
    case MF_GEMM_KIND_AFFINE_I6B:
      return 26ULL; /* 24B 6-bit packed + ~2B sub/super scales */
    default:
      return 18ULL;
  }
}

/* Equivalent M-rows of VALU dequantization + B-LDS unpack/barrier overhead per K-tile.
 * Because weight unpack and B-tile LDS staging scale with tile_n*tile_k independent of
 * tile_m, smaller BM tiles (e.g. BM=16/32) pay 2x-4x higher dequant/LDS work per row. */
static uint64_t dequant_equiv_rows(mf_gemm_kind_t kind) {
  switch (kind) {
    case MF_GEMM_KIND_W4A16:
      return 20ULL;
    case MF_GEMM_KIND_W8A16:
      return 16ULL;
    case MF_GEMM_KIND_FFN_SWIGLU_W4:
      return 28ULL;
    case MF_GEMM_KIND_AFFINE_U4:
      return 28ULL;
    case MF_GEMM_KIND_AFFINE_I6B:
      return 40ULL;
    default:
      return 20ULL;
  }
}

bool mf_evaluate_gemm_candidate(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m,
                                uint32_t n, uint32_t k, uint32_t group_size,
                                const mf_gemm_tile_candidate_t *cand, uint32_t split_k,
                                mf_gemm_cost_plan_t *out_plan) {
  if (hw == NULL || cand == NULL || out_plan == NULL || m == 0U || n == 0U || k == 0U ||
      cand->tile_m == 0U || cand->tile_n == 0U || cand->tile_k == 0U || cand->wg_threads == 0U ||
      split_k == 0U) {
    return false;
  }
  if (hw->batch_invariant != 0U && split_k != 1U) {
    return false;
  }
  if ((n % cand->tile_n) != 0U) {
    return false;
  }
  const uint32_t gsz = group_size > 0U ? group_size : 32U;
  const uint32_t total_groups = k / gsz;
  if (total_groups < split_k || k < split_k * cand->tile_k) {
    return false;
  }
  if (cand->max_split_k > 0U && split_k > cand->max_split_k) {
    return false;
  }
  const uint32_t lds_cap = hw->lds_bytes_per_cu > 0U ? hw->lds_bytes_per_cu : 65536U;
  if (cand->wg_lds_bytes > lds_cap) {
    return false;
  }

  const uint32_t cu_count = hw->cu_count > 0U ? hw->cu_count : 12U;
  const uint32_t sg = hw->subgroup_size > 0U ? hw->subgroup_size : 32U;
  const uint32_t wg_waves = ceil_div_u32(cand->wg_threads, sg);
  uint32_t wgs_per_cu = hw->max_wgs_per_cu > 0U ? hw->max_wgs_per_cu : 16U;
  if (cand->wg_lds_bytes > 0U) {
    const uint32_t lds_limit = lds_cap / cand->wg_lds_bytes;
    if (lds_limit < wgs_per_cu) {
      wgs_per_cu = lds_limit;
    }
  }
  if (wg_waves > 0U && hw->max_waves_per_cu > 0U) {
    const uint32_t wave_limit = hw->max_waves_per_cu / wg_waves;
    if (wave_limit < wgs_per_cu) {
      wgs_per_cu = wave_limit;
    }
  }
  if (wgs_per_cu == 0U) {
    wgs_per_cu = 1U;
  }
  /* Cap practical residency on RDNA3/Vulkan where VGPRs bound occupancy to ~4 WGs/CU. */
  if (wgs_per_cu > 4U) {
    wgs_per_cu = 4U;
  }

  const uint32_t num_m = ceil_div_u32(m, cand->tile_m);
  const uint32_t num_n = n / cand->tile_n;
  const uint32_t total_wgs = num_m * num_n * split_k;
  const uint32_t concurrent_wgs = cu_count * wgs_per_cu;
  const uint32_t num_waves = ceil_div_u32(total_wgs, concurrent_wgs);

  const uint32_t k_per_split = ceil_div_u32(k, split_k);
  const uint64_t ffn_mult = (kind == MF_GEMM_KIND_FFN_SWIGLU_W4) ? 2ULL : 1ULL;

  /* 1. Compute + dequant time (integer ns) including wave-quantization & padded M rows. */
  const uint64_t active_cus = total_wgs < cu_count ? (uint64_t)total_wgs : (uint64_t)cu_count;
  const uint64_t flops_per_cu_us =
      (uint64_t)(hw->wmma_flops_per_cu_cycle > 0U ? hw->wmma_flops_per_cu_cycle : 512U) *
      (uint64_t)(hw->clock_mhz > 0U ? hw->clock_mhz : 2700U); /* FLOPs per microsecond per CU */
  /* Effective WMMA utilization rises with WG occupancy up to ~4 WGs/CU (capped 85%). */
  const uint64_t occ_pct =
      wgs_per_cu >= 4U ? 85ULL : (wgs_per_cu == 3U ? 76ULL : (wgs_per_cu == 2U ? 64ULL : 48ULL));
  const uint64_t eff_flops_per_us = (flops_per_cu_us * active_cus * occ_pct) / 100ULL;
  /* Quantized wave work: num_waves * concurrent_wgs tiles, amortized vs actual total_wgs.
   * On RDNA3, workgroups retire asynchronously across CUs: partial-wave quantization is
   * sharpest when total_wgs < concurrent_wgs (single wave) and decays rapidly for >= 2 waves. */
  const uint64_t wave_tiles = (uint64_t)num_waves * (uint64_t)concurrent_wgs;
  const uint64_t wave_w = (num_waves <= 1U) ? 6ULL : ((num_waves == 2U) ? 2ULL : 1ULL);
  const uint64_t eff_tiles =
      (wave_tiles * wave_w + (uint64_t)total_wgs * (10ULL - wave_w)) / 10ULL;
  /* Tile work = WMMA MACs (proportional to tile_m) + B-tile dequant/LDS unpack/barrier
   * (independent of tile_m), capturing true arithmetic-intensity advantage of larger BM. */
  const uint64_t flops_per_tile =
      2ULL * ((uint64_t)cand->tile_m + dequant_equiv_rows(kind)) * (uint64_t)cand->tile_n *
      (uint64_t)k_per_split * ffn_mult;
  /* Narrower BN=64 tiles issue 64-bit uvec2 B loads (256B/wave) vs 128-bit uvec4 (512B/wave)
   * on BN=128, halving B reuse per A-load and reducing deep-K DRAM load efficiency. */
  const uint64_t bn_penalty_pct = (cand->tile_n < 128U) ? 110ULL : 100ULL;
  /* Split-K repeats per-WG prologue/epilogue & reduces K-loop amortization per workgroup. */
  const uint64_t sk_penalty_pct = (split_k > 1U) ? (100ULL + (uint64_t)(split_k - 1U) * 3ULL) : 100ULL;
  const uint64_t total_eff_flops =
      (eff_tiles * flops_per_tile * bn_penalty_pct * sk_penalty_pct) / 10000ULL;
  const uint64_t compute_ns =
      eff_flops_per_us > 0ULL ? ceil_div_u64(total_eff_flops * 1000ULL, eff_flops_per_us) : 1ULL;

  /* 2. Memory roofline time (integer ns): DRAM cold footprint + L2 hit traffic. */
  const uint64_t wb32 = weight_bytes_per_32_elems(kind);
  const uint64_t logical_b_bytes = ((uint64_t)n * (uint64_t)k * wb32) / 32ULL;
  const uint64_t logical_a_bytes = (uint64_t)m * (uint64_t)k * 2ULL; /* FP16 activations */
  const uint64_t logical_c_bytes = (uint64_t)m * (uint64_t)n * 4ULL * (uint64_t)split_k;

  /* Aggregate tile-level reads across all workgroups. */
  const uint64_t raw_b_reads = (uint64_t)num_m * logical_b_bytes;
  const uint64_t raw_a_reads = (uint64_t)num_n * logical_a_bytes;

  /* Estimate L2 cache reuse from the true concurrent B working set across active CUs. */
  const uint64_t l2_cap = hw->l2_size_bytes > 0U ? (uint64_t)hw->l2_size_bytes : (2ULL << 20);
  uint64_t dram_b_bytes = logical_b_bytes;
  if (num_m > 1U) {
    const uint64_t stripe_n =
        (cand->swizzle_tx > 0U && cand->swizzle_tx < num_n) ? (uint64_t)cand->swizzle_tx : (uint64_t)num_n;
    uint64_t conc_n = (uint64_t)num_n;
    if (cand->swizzle_tx > 0U) {
      const uint64_t stripe_wgs = stripe_n * (uint64_t)num_m;
      const uint64_t active_stripes =
          ceil_div_u64((uint64_t)concurrent_wgs, stripe_wgs > 0ULL ? stripe_wgs : 1ULL);
      const uint64_t sw_n = active_stripes * stripe_n;
      if (sw_n < conc_n) {
        conc_n = sw_n;
      }
    } else if ((uint64_t)concurrent_wgs < conc_n) {
      conc_n = (uint64_t)concurrent_wgs;
    }
    const uint64_t b_working_set =
        (conc_n * (uint64_t)cand->tile_n * (uint64_t)k_per_split * wb32) / 32ULL;
    uint64_t b_hit_pct = 0ULL;
    if (b_working_set <= l2_cap / 2ULL) {
      b_hit_pct = cand->swizzle_tx > 0U ? 75ULL : 45ULL;
    } else if (b_working_set <= l2_cap) {
      b_hit_pct = cand->swizzle_tx > 0U ? 35ULL : 18ULL;
    } else {
      const uint64_t scaled =
          (l2_cap * (cand->swizzle_tx > 0U ? 20ULL : 10ULL)) / (b_working_set > 0ULL ? b_working_set : 1ULL);
      b_hit_pct = scaled > 20ULL ? 20ULL : scaled;
    }
    const uint64_t extra_b = raw_b_reads - logical_b_bytes;
    dram_b_bytes = logical_b_bytes + (extra_b * (100ULL - b_hit_pct)) / 100ULL;
  }

  /* Concurrent A slice in L2: WGs on the same M-tile stream K in lockstep (~4 K-tiles active
   * per K-split). Higher split_k spreads CUs across disjoint K offsets and reduces A reuse. */
  uint64_t dram_a_bytes = logical_a_bytes;
  if (num_n > 1U) {
    const uint64_t conc_m_tiles = (uint64_t)num_m < (uint64_t)concurrent_wgs
                                      ? (uint64_t)num_m
                                      : (uint64_t)concurrent_wgs;
    const uint64_t active_m_rows =
        (conc_m_tiles * (uint64_t)cand->tile_m < (uint64_t)m) ? (conc_m_tiles * (uint64_t)cand->tile_m)
                                                              : (uint64_t)m;
    const uint64_t k_window = (uint64_t)cand->tile_k * 4ULL;
    const uint64_t eff_k_win = (k_window < (uint64_t)k_per_split) ? k_window : (uint64_t)k_per_split;
    const uint64_t a_working_set = active_m_rows * eff_k_win * 2ULL * (uint64_t)split_k;
    uint64_t a_hit_pct = 92ULL;
    if (a_working_set <= l2_cap / 2ULL) {
      a_hit_pct = (split_k == 1U) ? 94ULL : 88ULL;
    } else if (a_working_set <= l2_cap) {
      a_hit_pct = 78ULL;
    } else {
      const uint64_t scaled = (l2_cap * 65ULL) / (a_working_set > 0ULL ? a_working_set : 1ULL);
      a_hit_pct = scaled > 65ULL ? 65ULL : scaled;
    }
    const uint64_t extra_a = raw_a_reads - logical_a_bytes;
    dram_a_bytes = logical_a_bytes + (extra_a * (100ULL - a_hit_pct)) / 100ULL;
  }

  /* BN=64 uses 64-bit uvec2 B loads (2x load instructions vs 128-bit uvec4 on BN=128),
   * reducing effective memory efficiency on deep-K weight-dominated GEMMs (e.g., Down-proj). */
  const uint64_t eff_dram_b =
      (cand->tile_n < 128U) ? ((dram_b_bytes * 118ULL) / 100ULL) : dram_b_bytes;
  const uint64_t dram_bytes = eff_dram_b + dram_a_bytes + logical_c_bytes;
  const uint64_t l2_bytes = (raw_b_reads + raw_a_reads + logical_c_bytes) > (dram_b_bytes + dram_a_bytes + logical_c_bytes)
                                ? ((raw_b_reads + raw_a_reads + logical_c_bytes) - (dram_b_bytes + dram_a_bytes + logical_c_bytes))
                                : 0ULL;

  /* Effective DRAM BW scales down when total_wgs fails to occupy enough CUs/waves. */
  const uint64_t base_dram_bw = hw->dram_bw_gbps > 0U ? (uint64_t)hw->dram_bw_gbps : 75ULL;
  const uint64_t base_l2_bw = hw->l2_bw_gbps > 0U ? (uint64_t)hw->l2_bw_gbps : 420ULL;
  /* Saturation target matches CU occupancy (4 WGs/CU for 4-wave W4 tiles, 3 for 8-wave FFN/Affine). */
  const uint64_t sat_wgs = (uint64_t)cu_count * (wgs_per_cu >= 4U ? 4ULL : 3ULL);
  const uint64_t bw_eff_pct =
      total_wgs >= sat_wgs ? 100ULL
                           : (25ULL + (75ULL * (uint64_t)total_wgs) / (sat_wgs > 0ULL ? sat_wgs : 1ULL));
  const uint64_t eff_dram_bw = (base_dram_bw * bw_eff_pct) / 100ULL;
  const uint64_t eff_l2_bw = (base_l2_bw * bw_eff_pct) / 100ULL;

  /* bytes / (GB/s) == nanoseconds directly! */
  const uint64_t dram_ns = eff_dram_bw > 0ULL ? ceil_div_u64(dram_bytes, eff_dram_bw) : dram_bytes;
  const uint64_t l2_ns = eff_l2_bw > 0ULL ? ceil_div_u64(l2_bytes, eff_l2_bw) : 0ULL;
  uint64_t memory_ns = dram_ns + l2_ns / 2ULL;

  /* 2-stage pipeline reduces exposed load latency slightly when occupancy allows >=2 WGs/CU. */
  if (cand->num_stages >= 2U && wgs_per_cu >= 2U) {
    memory_ns = (memory_ns * 95ULL) / 100ULL;
  }

  /* 3. Split-K reduction pass cost (intra-batch barrier drain + launch + partials traffic). */
  uint64_t reduce_ns = 0ULL;
  if (split_k > 1U) {
    const uint64_t reduce_bytes = (uint64_t)m * (uint64_t)n * 4ULL * (uint64_t)(split_k + 1U);
    const uint64_t reduce_bw = (reduce_bytes <= l2_cap / 2ULL) ? base_l2_bw : base_dram_bw;
    reduce_ns = 4500ULL + ceil_div_u64(reduce_bytes, reduce_bw > 0ULL ? reduce_bw : 75ULL);
  }

  /* 4. Combined roofline cost with mild tail-padding penalty for oversized tile_m. */
  uint64_t main_ns = compute_ns > memory_ns ? compute_ns : memory_ns;
  /* Account for first K-tile prefetch latency + non-overlapping tail. */
  const uint64_t min_ns = compute_ns < memory_ns ? compute_ns : memory_ns;
  main_ns += min_ns / 8ULL;

  /* Penalize wasted padded rows when m is far smaller than tile_m (e.g., m=16 on BM=64). */
  const uint64_t padded_m = (uint64_t)num_m * (uint64_t)cand->tile_m;
  if (padded_m > (uint64_t)m) {
    const uint64_t waste_pct = ((padded_m - (uint64_t)m) * 100ULL) / padded_m;
    main_ns += (main_ns * waste_pct) / 400ULL;
  }

  uint64_t total_ns = main_ns + reduce_ns + 600ULL; /* base launch overhead */
  if (hw->energy_weight_q8 > 0U) {
    const uint64_t min_dram = logical_b_bytes + logical_a_bytes;
    const uint64_t excess_dram = dram_bytes > min_dram ? (dram_bytes - min_dram) : 0ULL;
    const uint64_t excess_dram_ns =
        base_dram_bw > 0ULL ? ceil_div_u64(excess_dram, base_dram_bw) : 0ULL;
    const uint64_t energy_extra_ns =
        ((excess_dram_ns * (uint64_t)hw->energy_weight_q8) >> 8) +
        ((reduce_ns * (uint64_t)hw->energy_weight_q8) >> 7);
    total_ns += energy_extra_ns;
  }

  memset(out_plan, 0, sizeof(*out_plan));
  out_plan->valid = 1U;
  out_plan->tile_m = cand->tile_m;
  out_plan->tile_n = cand->tile_n;
  out_plan->tile_k = cand->tile_k;
  out_plan->num_stages = cand->num_stages;
  out_plan->swizzle_tx = cand->swizzle_tx;
  out_plan->wg_threads = cand->wg_threads;
  out_plan->split_k = split_k;
  out_plan->template_index = cand->template_index;
  out_plan->wgs_per_cu = wgs_per_cu;
  out_plan->num_waves = num_waves;
  out_plan->compute_ns = compute_ns;
  out_plan->memory_ns = memory_ns;
  out_plan->reduce_ns = reduce_ns;
  out_plan->total_cost_ns = total_ns;
  return true;
}

static bool plan_is_better(const mf_gemm_cost_plan_t *a, const mf_gemm_cost_plan_t *b) {
  if (a->total_cost_ns != b->total_cost_ns) {
    return a->total_cost_ns < b->total_cost_ns;
  }
  if (a->split_k != b->split_k) {
    return a->split_k < b->split_k;
  }
  if (a->tile_n != b->tile_n) {
    return a->tile_n > b->tile_n;
  }
  if (a->tile_m != b->tile_m) {
    return a->tile_m < b->tile_m;
  }
  return a->template_index < b->template_index;
}

bool mf_select_gemm_plan(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t group_size,
                         const mf_gemm_tile_candidate_t *candidates, uint32_t candidate_count,
                         mf_gemm_cost_plan_t *out_plan) {
  if (hw == NULL || candidates == NULL || candidate_count == 0U || out_plan == NULL) {
    return false;
  }

  static const uint32_t kSplitChoices[] = {1U, 2U, 3U, 4U, 6U, 8U};
  const uint32_t num_splits =
      hw->batch_invariant != 0U ? 1U : (uint32_t)(sizeof(kSplitChoices) / sizeof(kSplitChoices[0]));

  bool found = false;
  mf_gemm_cost_plan_t best;
  memset(&best, 0, sizeof(best));

  for (uint32_t ci = 0U; ci < candidate_count; ++ci) {
    const mf_gemm_tile_candidate_t *cand = &candidates[ci];
    for (uint32_t si = 0U; si < num_splits; ++si) {
      const uint32_t sk = kSplitChoices[si];
      mf_gemm_cost_plan_t trial;
      if (!mf_evaluate_gemm_candidate(hw, kind, m, n, k, group_size, cand, sk, &trial)) {
        continue;
      }
      if (!found || plan_is_better(&trial, &best)) {
        best = trial;
        found = true;
      }
    }
  }

  if (found) {
    *out_plan = best;
  }
  return found;
}

typedef struct mf_plan_cache_entry_t {
  uint64_t hw_sig;
  uint32_t kind;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t group_size;
  uint32_t candidate_tag;
  mf_gemm_cost_plan_t plan;
} mf_plan_cache_entry_t;

static uint64_t hash_hw_desc(const mf_hw_desc_t *hw) {
  uint64_t h = UINT64_C(0xcbf29ce484222325);
  const uint32_t *words = (const uint32_t *)hw;
  const size_t nwords = sizeof(*hw) / sizeof(uint32_t);
  for (size_t i = 0U; i < nwords; ++i) {
    h ^= (uint64_t)words[i];
    h *= UINT64_C(0x100000001b3);
  }
  return h == 0ULL ? 1ULL : h;
}

bool mf_select_gemm_plan_cached(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m,
                                uint32_t n, uint32_t k, uint32_t group_size,
                                const mf_gemm_tile_candidate_t *candidates,
                                uint32_t candidate_count, uint32_t candidate_tag,
                                mf_gemm_cost_plan_t *out_plan) {
  if (hw == NULL || candidates == NULL || candidate_count == 0U || out_plan == NULL) {
    return false;
  }

  enum { kCacheSlots = 64, kProbeLimit = 8 };
  static _Thread_local mf_plan_cache_entry_t g_cache[kCacheSlots];

  const uint64_t hw_sig = hash_hw_desc(hw);
  const uint32_t key_mix =
      (uint32_t)(hw_sig ^ (hw_sig >> 32)) ^ (m * 2654435761U) ^ (n * 2246822519U) ^
      (k * 3266489917U) ^ ((uint32_t)kind * 668265263U) ^ (candidate_tag * 374761393U);
  const uint32_t first = (key_mix ^ (key_mix >> 6)) % kCacheSlots;

  mf_plan_cache_entry_t *replace = &g_cache[first];
  for (uint32_t p = 0U; p < kProbeLimit; ++p) {
    mf_plan_cache_entry_t *e = &g_cache[(first + p) % kCacheSlots];
    if (e->hw_sig == 0ULL) {
      replace = e;
      break;
    }
    if (e->hw_sig == hw_sig && e->kind == (uint32_t)kind && e->m == m && e->n == n && e->k == k &&
        e->group_size == group_size && e->candidate_tag == candidate_tag) {
      *out_plan = e->plan;
      return e->plan.valid != 0U;
    }
  }

  mf_gemm_cost_plan_t computed;
  if (!mf_select_gemm_plan(hw, kind, m, n, k, group_size, candidates, candidate_count, &computed)) {
    return false;
  }

  replace->hw_sig = hw_sig;
  replace->kind = (uint32_t)kind;
  replace->m = m;
  replace->n = n;
  replace->k = k;
  replace->group_size = group_size;
  replace->candidate_tag = candidate_tag;
  replace->plan = computed;
  *out_plan = computed;
  return true;
}

uint32_t mf_select_gemv_split_k(const mf_hw_desc_t *hw, uint32_t m, uint32_t n, uint32_t k,
                                uint32_t group_size, uint32_t cols_per_wg) {
  if (hw != NULL && hw->batch_invariant != 0U) {
    return 1U;
  }
  if (n == 0U || k == 0U) {
    return 1U;
  }
  const uint32_t cu = (hw != NULL && hw->cu_count > 0U) ? hw->cu_count : 12U;
  const uint32_t gsz = group_size > 0U ? group_size : 32U;
  const uint32_t cwg = cols_per_wg > 0U ? cols_per_wg : 256U;
  const uint32_t m_eff = m > 0U ? m : 1U;
  const uint32_t groups = k / gsz;
  if (groups <= 1U) {
    return 1U;
  }

  const uint32_t base_wgs = ceil_div_u32(n, cwg);
  /* Each 256-thread GEMV WG runs 8 waves; ~2.5 WGs/CU (20+ waves/CU) saturates DRAM bandwidth. */
  const uint32_t target_wgs = (cu * 5U + 1U) / 2U;
  const uint64_t base_dram_bw = (hw != NULL && hw->dram_bw_gbps > 0U) ? (uint64_t)hw->dram_bw_gbps : 75ULL;
  const uint64_t base_l2_bw = (hw != NULL && hw->l2_bw_gbps > 0U) ? (uint64_t)hw->l2_bw_gbps : 420ULL;
  const uint64_t l2_cap =
      (hw != NULL && hw->l2_size_bytes > 0U) ? (uint64_t)hw->l2_size_bytes : (2ULL << 20);

  static const uint32_t kGemvSplits[] = {1U, 2U, 4U, 8U, 16U};
  uint32_t best_split = 1U;
  uint64_t best_ns = UINT64_MAX;

  for (uint32_t i = 0U; i < (uint32_t)(sizeof(kGemvSplits) / sizeof(kGemvSplits[0])); ++i) {
    const uint32_t sk = kGemvSplits[i];
    if (sk > groups) {
      break;
    }
    if (sk == 16U && (k < 2048U || (k % (16U * gsz)) != 0U)) {
      continue;
    }
    if (k < 1024U && sk > 4U) {
      continue;
    }

    const uint32_t total_wgs = base_wgs * sk;
    const uint64_t sat_pct =
        total_wgs >= target_wgs ? 100ULL
                                : (22ULL + (78ULL * (uint64_t)total_wgs) /
                                               (target_wgs > 0U ? (uint64_t)target_wgs : 1ULL));
    const uint64_t eff_bw = (base_dram_bw * sat_pct) / 100ULL;
    const uint64_t weight_bytes = ((uint64_t)n * (uint64_t)k * 18ULL) / 32ULL;
    const uint64_t main_ns = ceil_div_u64(weight_bytes, eff_bw > 0ULL ? eff_bw : 1ULL);
    /* Per-WG prologue/epilogue + activation broadcast overhead discourages tiny K-slices. */
    const uint64_t wg_overhead_ns = (uint64_t)total_wgs * 140ULL;

    uint64_t red_ns = 0ULL;
    if (sk > 1U) {
      const uint64_t red_bytes = (uint64_t)m_eff * (uint64_t)n * 4ULL * (uint64_t)(sk + 1U);
      const uint64_t rbw = (red_bytes <= l2_cap / 2ULL) ? base_l2_bw : base_dram_bw;
      red_ns = 3200ULL + ceil_div_u64(red_bytes, rbw > 0ULL ? rbw : 75ULL);
    }
    uint64_t cost_ns = main_ns + wg_overhead_ns + red_ns;
    if (hw != NULL && hw->energy_weight_q8 > 0U && sk > 1U) {
      cost_ns += ((wg_overhead_ns + red_ns) * (uint64_t)hw->energy_weight_q8) >> 7;
    }
    if (cost_ns < best_ns) {
      best_ns = cost_ns;
      best_split = sk;
    }
  }
  return best_split;
}

mf_attn_split_kv_plan_t mf_select_attn_split_kv(const mf_hw_desc_t *hw, uint32_t n_q,
                                                uint32_t n_head_kv, uint32_t group,
                                                uint32_t n_kv, uint32_t kv_block_size,
                                                uint32_t max_splits_cap) {
  mf_attn_split_kv_plan_t plan;
  memset(&plan, 0, sizeof(plan));
  const uint32_t blk_sz = (kv_block_size >= 16U) ? kv_block_size : 64U;
  const uint32_t num_blocks = (n_kv > 0U) ? ceil_div_u32(n_kv, blk_sz) : 0U;
  const uint32_t fixed_overhead_blocks = (blk_sz <= 32U) ? 6U : 4U;

  plan.num_splits = 1U;
  plan.kv_block_size = blk_sz;
  plan.blocks_per_split = num_blocks;
  plan.fixed_overhead_blocks = fixed_overhead_blocks;

  if ((hw != NULL && hw->batch_invariant != 0U) || n_q == 0U || n_head_kv == 0U ||
      group == 0U || n_kv < 256U || num_blocks <= fixed_overhead_blocks) {
    return plan;
  }

  const uint32_t cu = (hw != NULL && hw->cu_count > 0U) ? hw->cu_count : 12U;
  const uint32_t q_chunks = ceil_div_u32(group, 8U);
  const uint32_t base_wgs = n_q * n_head_kv * q_chunks;
  /* Already saturating >= 3 WGs/CU with no split: avoid combine overhead. */
  if (base_wgs >= cu * 3U) {
    return plan;
  }

  uint32_t cap = (max_splits_cap > 0U) ? max_splits_cap : 32U;
  if (cap > 32U) {
    cap = 32U;
  }
  /* Require at least 2 KV blocks (128 tokens at blk=64) per split so no split
   * is drowned by setup/epilogue overhead (FlashMLA remain_payload rule). */
  const uint32_t max_legal = num_blocks / 2U;
  if (cap > max_legal) {
    cap = max_legal;
  }
  if (cap <= 1U) {
    return plan;
  }

  const uint64_t dram_bw = (hw != NULL && hw->dram_bw_gbps > 0U) ? (uint64_t)hw->dram_bw_gbps : 75ULL;
  const uint64_t l2_bw = (hw != NULL && hw->l2_bw_gbps > 0U) ? (uint64_t)hw->l2_bw_gbps : 420ULL;
  /* GQA-128 KV bytes per block per KV-head (K+V FP16 = 512 B/tok). */
  const uint64_t kv_bytes_per_block = (uint64_t)blk_sz * 512ULL;
  const uint32_t target_wgs = cu * 3U;

  uint32_t best_s = 1U;
  uint64_t best_cost = UINT64_MAX;
  uint32_t best_bps = num_blocks;

  for (uint32_t s = 1U; s <= cap; ++s) {
    const uint32_t bps = ceil_div_u32(num_blocks, s);
    /* Prevent over-splitting when base_wgs already exceeds 1 wave across CUs. */
    if (s > 1U && bps < fixed_overhead_blocks && base_wgs >= cu) {
      break;
    }
    const uint32_t total_wgs = base_wgs * s;
    const uint32_t waves = ceil_div_u32(total_wgs, cu);
    const uint64_t sat_pct =
        total_wgs >= target_wgs ? 100ULL
                                : (28ULL + (72ULL * (uint64_t)total_wgs) /
                                               (target_wgs > 0U ? (uint64_t)target_wgs : 1ULL));
    const uint64_t eff_bw = (dram_bw * sat_pct) / 100ULL;
    /* Effective work accounts for both bandwidth saturation and per-split fixed overhead. */
    const uint64_t total_bytes = (uint64_t)n_q * (uint64_t)n_head_kv *
                                 ((uint64_t)num_blocks + (uint64_t)s * (uint64_t)fixed_overhead_blocks / 2ULL) *
                                 kv_bytes_per_block;
    const uint64_t bw_ns = ceil_div_u64(total_bytes, eff_bw > 0ULL ? eff_bw : 1ULL);
    const uint64_t wave_ns = (uint64_t)waves * (uint64_t)(bps + fixed_overhead_blocks) * 180ULL;
    const uint64_t main_ns = (bw_ns > wave_ns) ? bw_ns : wave_ns;

    uint64_t combine_ns = 0ULL;
    if (s > 1U) {
      /* Partial write + combine read: n_q * n_head * s * 132 * 4 bytes, typically L2-resident. */
      const uint64_t scratch_bytes =
          (uint64_t)n_q * (uint64_t)n_head_kv * (uint64_t)group * (uint64_t)s * 132ULL * 4ULL * 2ULL;
      combine_ns = 2200ULL + ceil_div_u64(scratch_bytes, l2_bw > 0ULL ? l2_bw : 300ULL);
    }
    uint64_t cost = main_ns + combine_ns;
    if (hw != NULL && hw->energy_weight_q8 > 0U && s > 1U) {
      cost += (combine_ns * (uint64_t)hw->energy_weight_q8) >> 7;
    }
    if (cost < best_cost) {
      best_cost = cost;
      best_s = s;
      best_bps = bps;
    }
  }

  plan.num_splits = best_s;
  plan.blocks_per_split = best_bps;
  plan.est_cost_ns = best_cost;
  return plan;
}
