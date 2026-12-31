#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
  fprintf(stderr,
          "Usage: metaflux-nvme-ctl <probe|self-check|show-config> [options]\n"
          "  --dir PATH        Storage directory to inspect/calibrate\n"
          "  --cache-dir PATH  Directory for fingerprinted nvme-profile JSON cache\n"
          "  --quick           Fast calibration sweep (~0.8s, 32 MiB write)\n"
          "  --save            Persist calibrated optimal configuration to cache\n"
          "  --recalibrate     Ignore existing cache and run fresh calibration\n"
          "  --json            Emit machine-readable JSON report\n");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  const char* cmd = argv[1];
  const char* dir = NULL;
  const char* cache_dir = NULL;
  uint32_t quick = 0U;
  uint32_t save = 0U;
  uint32_t recal = 0U;
  int json_mode = 0;

  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
      dir = argv[++i];
    } else if (strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
      cache_dir = argv[++i];
    } else if (strcmp(argv[i], "--quick") == 0) {
      quick = 1U;
    } else if (strcmp(argv[i], "--save") == 0) {
      save = 1U;
    } else if (strcmp(argv[i], "--recalibrate") == 0) {
      recal = 1U;
    } else if (strcmp(argv[i], "--json") == 0) {
      json_mode = 1;
    } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      usage();
      return 0;
    } else {
      fprintf(stderr, "Unknown option: %s\n", argv[i]);
      usage();
      return 2;
    }
  }

  mf_nvme_resolve_opts_t opts;
  memset(&opts, 0, sizeof(opts));
  mf_nvme_policy_bounds_init_default(&opts.bounds);
  opts.probe.target_dir = dir;
  opts.probe.quick_mode = quick;
  opts.cache_dir = cache_dir;
  opts.apply_env_overrides = 1U;

  if (strcmp(cmd, "probe") == 0) {
    opts.allow_auto_calibrate = 0U;
    opts.force_recalibrate = 0U;
    opts.save_cache = 0U;
  } else if (strcmp(cmd, "self-check") == 0) {
    opts.allow_auto_calibrate = 1U;
    opts.force_recalibrate = 1U;
    opts.save_cache = save;
  } else if (strcmp(cmd, "show-config") == 0) {
    opts.allow_auto_calibrate = 1U;
    opts.force_recalibrate = recal;
    opts.save_cache = save ? 1U : 1U;
  } else {
    fprintf(stderr, "Unknown command: %s\n", cmd);
    usage();
    return 2;
  }

  mf_nvme_optimal_config_v1 cfg;
  mf_nvme_selfcheck_report_v1 report;
  int rc = mf_nvme_resolve_runtime_config(&opts, &cfg, &report);
  if (rc != 0) {
    fprintf(stderr, "metaflux-nvme-ctl %s failed: %d (%s)\n", cmd, rc, strerror(-rc));
    return 1;
  }

  if (json_mode) {
    char jbuf[8192];
    (void)mf_nvme_format_report_json(&report, jbuf, sizeof(jbuf));
    fputs(jbuf, stdout);
  } else {
    char summary[512];
    mf_nvme_format_summary(&report, summary, sizeof(summary));
    printf("%s\n", summary);
    if (report.metrics.valid && report.metrics.point_count > 0U) {
      printf("  calibration: %u points, written=%.1f MiB, duration=%u ms, seqR=%u MB/s, seqW=%u MB/s\n",
             report.metrics.point_count,
             (double)report.metrics.calib_bytes_written / (1024.0 * 1024.0),
             report.metrics.calib_duration_ms,
             report.metrics.seq_read_mbps,
             report.metrics.seq_write_mbps);
      for (uint32_t i = 0U; i < report.metrics.point_count; ++i) {
        const mf_nvme_calib_point_v1* p = &report.metrics.points[i];
        printf("    %-4s %-4s bs=%6u qd=%2u -> %5u MB/s (%6u IOPS, p50=%4u us, p99=%4u us)\n",
               p->is_write ? "W" : "R",
               (p->flags & MF_NVME_CALIB_FLAG_SEQ) ? "seq" : "rand",
               p->block_bytes, p->queue_depth, p->bw_mbps, p->iops, p->p50_us, p->p99_us);
      }
    }
    if (report.cache_path[0] != '\0') {
      printf("  cache: %s (%s)\n", report.cache_path,
             report.from_cache ? "loaded" : (opts.save_cache && report.calibration_ran ? "saved" : "not saved"));
    }
  }
  return 0;
}
