#define _POSIX_C_SOURCE 200809L

#include "metaflux/platform/amd_power.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int str_eq_ci(const char* a, const char* b) {
  if (a == NULL || b == NULL) {
    return 0;
  }
  while (*a != '\0' && *b != '\0') {
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
      return 0;
    }
    ++a;
    ++b;
  }
  return (*a == '\0' && *b == '\0') ? 1 : 0;
}

static int parse_bool_str(const char* s, bool* out_val) {
  if (s == NULL || out_val == NULL) {
    return 0;
  }
  if (str_eq_ci(s, "1") || str_eq_ci(s, "true") || str_eq_ci(s, "yes") || str_eq_ci(s, "on")) {
    *out_val = true;
    return 1;
  }
  if (str_eq_ci(s, "0") || str_eq_ci(s, "false") || str_eq_ci(s, "no") || str_eq_ci(s, "off")) {
    *out_val = false;
    return 1;
  }
  return 0;
}

static int parse_u32_str(const char* s, uint32_t* out_val) {
  if (s == NULL || s[0] == '\0' || out_val == NULL) {
    return 0;
  }
  char* end = NULL;
  const unsigned long v = strtoul(s, &end, 0);
  if (end == s || *end != '\0' || v > 0xFFFFFFFFUL) {
    return 0;
  }
  *out_val = (uint32_t)v;
  return 1;
}

static int parse_mode_str(const char* s, uint32_t* out_mode) {
  if (str_eq_ci(s, "auto") || str_eq_ci(s, "balanced") || str_eq_ci(s, "default")) {
    *out_mode = MF_POWER_MODE_AUTO;
    return 1;
  }
  if (str_eq_ci(s, "efficiency") || str_eq_ci(s, "eco") || str_eq_ci(s, "sweetspot")) {
    *out_mode = MF_POWER_MODE_EFFICIENCY;
    return 1;
  }
  if (str_eq_ci(s, "performance") || str_eq_ci(s, "perf") || str_eq_ci(s, "peak")) {
    *out_mode = MF_POWER_MODE_PERFORMANCE;
    return 1;
  }
  if (str_eq_ci(s, "custom")) {
    *out_mode = MF_POWER_MODE_CUSTOM;
    return 1;
  }
  return 0;
}

static int parse_tier_str(const char* s, uint32_t* out_tier) {
  if (str_eq_ci(s, "auto")) {
    *out_tier = MF_POWER_EFF_TIER_AUTO;
    return 1;
  }
  if (str_eq_ci(s, "sweetspot") || str_eq_ci(s, "sweetspot_standard") ||
      str_eq_ci(s, "standard")) {
    *out_tier = MF_POWER_EFF_TIER_SWEETSPOT;
    return 1;
  }
  if (str_eq_ci(s, "eco_1100") || str_eq_ci(s, "eco") || str_eq_ci(s, "low_sclk")) {
    *out_tier = MF_POWER_EFF_TIER_ECO_LOW_SCLK;
    return 1;
  }
  return 0;
}

static int parse_wait_str(const char* s, uint32_t* out_wait) {
  if (str_eq_ci(s, "auto")) {
    *out_wait = MF_POWER_WAIT_AUTO;
    return 1;
  }
  if (str_eq_ci(s, "c6") || str_eq_ci(s, "interrupt") || str_eq_ci(s, "blocked") ||
      str_eq_ci(s, "sleep")) {
    *out_wait = MF_POWER_WAIT_INTERRUPT_C6;
    return 1;
  }
  if (str_eq_ci(s, "hybrid") || str_eq_ci(s, "spin")) {
    *out_wait = MF_POWER_WAIT_HYBRID_SPIN;
    return 1;
  }
  if (str_eq_ci(s, "active") || str_eq_ci(s, "poll") || str_eq_ci(s, "active_poll")) {
    *out_wait = MF_POWER_WAIT_ACTIVE_POLL;
    return 1;
  }
  return 0;
}

static int parse_dpm_str(const char* s, uint32_t* out_dpm) {
  if (str_eq_ci(s, "unchanged") || str_eq_ci(s, "none")) {
    *out_dpm = MF_POWER_DPM_UNCHANGED;
    return 1;
  }
  if (str_eq_ci(s, "auto")) {
    *out_dpm = MF_POWER_DPM_AUTO;
    return 1;
  }
  if (str_eq_ci(s, "low")) {
    *out_dpm = MF_POWER_DPM_LOW;
    return 1;
  }
  if (str_eq_ci(s, "high")) {
    *out_dpm = MF_POWER_DPM_HIGH;
    return 1;
  }
  if (str_eq_ci(s, "manual")) {
    *out_dpm = MF_POWER_DPM_MANUAL;
    return 1;
  }
  if (str_eq_ci(s, "profile_standard") || str_eq_ci(s, "standard")) {
    *out_dpm = MF_POWER_DPM_PROFILE_STANDARD;
    return 1;
  }
  if (str_eq_ci(s, "profile_peak") || str_eq_ci(s, "peak")) {
    *out_dpm = MF_POWER_DPM_PROFILE_PEAK;
    return 1;
  }
  return 0;
}

static int parse_profile_mode_str(const char* s, uint32_t* out_prof) {
  if (str_eq_ci(s, "unchanged") || str_eq_ci(s, "none")) {
    *out_prof = MF_POWER_PROFILE_UNCHANGED;
    return 1;
  }
  if (str_eq_ci(s, "bootup") || str_eq_ci(s, "bootup_default") || str_eq_ci(s, "default")) {
    *out_prof = MF_POWER_PROFILE_BOOTUP_DEFAULT;
    return 1;
  }
  if (str_eq_ci(s, "3d") || str_eq_ci(s, "3d_full_screen")) {
    *out_prof = MF_POWER_PROFILE_3D_FULL_SCREEN;
    return 1;
  }
  if (str_eq_ci(s, "power_saving") || str_eq_ci(s, "powersaving")) {
    *out_prof = MF_POWER_PROFILE_POWER_SAVING;
    return 1;
  }
  if (str_eq_ci(s, "video")) {
    *out_prof = MF_POWER_PROFILE_VIDEO;
    return 1;
  }
  if (str_eq_ci(s, "vr")) {
    *out_prof = MF_POWER_PROFILE_VR;
    return 1;
  }
  if (str_eq_ci(s, "compute")) {
    *out_prof = MF_POWER_PROFILE_COMPUTE;
    return 1;
  }
  return 0;
}

static int parse_acpi_profile_str(const char* s, uint32_t* out_acpi) {
  if (str_eq_ci(s, "unchanged") || str_eq_ci(s, "none")) {
    *out_acpi = MF_POWER_ACPI_PROFILE_UNCHANGED;
    return 1;
  }
  if (str_eq_ci(s, "low-power") || str_eq_ci(s, "low_power") || str_eq_ci(s, "quiet")) {
    *out_acpi = MF_POWER_ACPI_PROFILE_LOW_POWER;
    return 1;
  }
  if (str_eq_ci(s, "balanced")) {
    *out_acpi = MF_POWER_ACPI_PROFILE_BALANCED;
    return 1;
  }
  if (str_eq_ci(s, "performance") || str_eq_ci(s, "perf")) {
    *out_acpi = MF_POWER_ACPI_PROFILE_PERFORMANCE;
    return 1;
  }
  return 0;
}

static void apply_kv_field(const char* key, const char* val, mf_power_policy_v1* pol) {
  if (key == NULL || val == NULL || pol == NULL) {
    return;
  }
  uint32_t u = 0U;
  bool b = false;

  if (str_eq_ci(key, "mode") || str_eq_ci(key, "power_mode")) {
    if (parse_mode_str(val, &u)) {
      pol->mode = u;
      if (u != MF_POWER_MODE_CUSTOM) {
        pol->base_preset = u;
      }
    }
  } else if (str_eq_ci(key, "base_preset")) {
    if (parse_mode_str(val, &u) && u != MF_POWER_MODE_CUSTOM) {
      pol->base_preset = u;
    }
  } else if (str_eq_ci(key, "tier") || str_eq_ci(key, "efficiency_tier")) {
    if (parse_tier_str(val, &u)) {
      pol->efficiency_tier = u;
    }
  } else if (str_eq_ci(key, "wait_policy") || str_eq_ci(key, "wait")) {
    if (parse_wait_str(val, &u)) {
      pol->wait_policy = u;
    }
  } else if (str_eq_ci(key, "spin_us") || str_eq_ci(key, "spin_threshold_us")) {
    if (parse_u32_str(val, &u)) {
      pol->spin_threshold_us = u;
      pol->flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US;
    }
  } else if (str_eq_ci(key, "dpm_level") || str_eq_ci(key, "dpm")) {
    if (parse_dpm_str(val, &u)) {
      pol->dpm_level = u;
    }
  } else if (str_eq_ci(key, "power_profile_mode") || str_eq_ci(key, "profile_mode")) {
    if (parse_profile_mode_str(val, &u)) {
      pol->power_profile_mode = u;
    }
  } else if (str_eq_ci(key, "acpi_platform_profile") || str_eq_ci(key, "platform_profile")) {
    if (parse_acpi_profile_str(val, &u)) {
      pol->acpi_platform_profile = u;
    }
  } else if (str_eq_ci(key, "ppt_watts") || str_eq_ci(key, "ppt_w")) {
    if (parse_u32_str(val, &u) && u <= 1000U) {
      pol->target_ppt_mw = u * 1000U;
    }
  } else if (str_eq_ci(key, "ppt_mw") || str_eq_ci(key, "target_ppt_mw")) {
    if (parse_u32_str(val, &u)) {
      pol->target_ppt_mw = u;
    }
  } else if (str_eq_ci(key, "sclk_min_mhz")) {
    if (parse_u32_str(val, &u)) {
      pol->sclk_min_mhz = u;
    }
  } else if (str_eq_ci(key, "sclk_max_mhz") || str_eq_ci(key, "max_sclk_mhz")) {
    if (parse_u32_str(val, &u)) {
      pol->sclk_max_mhz = u;
    }
  } else if (str_eq_ci(key, "mclk_min_mhz")) {
    if (parse_u32_str(val, &u)) {
      pol->mclk_min_mhz = u;
    }
  } else if (str_eq_ci(key, "lock_mclk_high")) {
    if (parse_bool_str(val, &b)) {
      if (b) {
        pol->flags |= MF_POWER_FLAG_LOCK_MCLK_HIGH;
      } else {
        pol->flags &= ~MF_POWER_FLAG_LOCK_MCLK_HIGH;
      }
    }
  } else if (str_eq_ci(key, "batch_limit") || str_eq_ci(key, "batch_coalesce_limit")) {
    if (parse_u32_str(val, &u)) {
      pol->batch_coalesce_limit = u;
    }
  } else if (str_eq_ci(key, "energy_weight_q8") || str_eq_ci(key, "energy_weight")) {
    if (parse_u32_str(val, &u)) {
      pol->cost_model_energy_weight_q8 = u > 255U ? 255U : u;
      pol->flags |= MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT;
    }
  } else if (str_eq_ci(key, "effective_clock_mhz")) {
    if (parse_u32_str(val, &u)) {
      pol->effective_clock_mhz = u;
    }
  } else if (str_eq_ci(key, "inter_batch_pace_us") || str_eq_ci(key, "pace_us")) {
    if (parse_u32_str(val, &u)) {
      pol->inter_batch_pace_us = u;
    }
  } else if (str_eq_ci(key, "profile_id") || str_eq_ci(key, "profile_override")) {
    memset(pol->profile_override, 0, sizeof(pol->profile_override));
    snprintf(pol->profile_override, sizeof(pol->profile_override), "%s", val);
  } else if (str_eq_ci(key, "sysfs")) {
    if (str_eq_ci(val, "off") || str_eq_ci(val, "0") || str_eq_ci(val, "false")) {
      pol->flags &= ~(MF_POWER_FLAG_APPLY_SYSFS | MF_POWER_FLAG_STRICT_SYSFS);
    } else if (str_eq_ci(val, "strict")) {
      pol->flags |= MF_POWER_FLAG_APPLY_SYSFS | MF_POWER_FLAG_STRICT_SYSFS;
    } else if (str_eq_ci(val, "auto") || str_eq_ci(val, "1") || str_eq_ci(val, "true")) {
      pol->flags |= MF_POWER_FLAG_APPLY_SYSFS;
      pol->flags &= ~MF_POWER_FLAG_STRICT_SYSFS;
    }
  } else if (str_eq_ci(key, "preserve_on_exit")) {
    if (parse_bool_str(val, &b)) {
      if (b) {
        pol->flags |= MF_POWER_FLAG_PRESERVE_ON_EXIT;
      } else {
        pol->flags &= ~MF_POWER_FLAG_PRESERVE_ON_EXIT;
      }
    }
  } else if (str_eq_ci(key, "allow_platform_profile")) {
    if (parse_bool_str(val, &b)) {
      if (b) {
        pol->flags |= MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE;
      } else {
        pol->flags &= ~MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE;
      }
    }
  } else if (str_eq_ci(key, "dry_run")) {
    if (parse_bool_str(val, &b)) {
      if (b) {
        pol->flags |= MF_POWER_FLAG_DRY_RUN;
      } else {
        pol->flags &= ~MF_POWER_FLAG_DRY_RUN;
      }
    }
  } else if (str_eq_ci(key, "elevation")) {
    if (str_eq_ci(val, "off") || str_eq_ci(val, "none") || str_eq_ci(val, "0")) {
      pol->flags &= ~(MF_POWER_FLAG_ALLOW_HELPER | MF_POWER_FLAG_ALLOW_PKEXEC |
                      MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV);
    } else if (str_eq_ci(val, "auto") || str_eq_ci(val, "helper")) {
      pol->flags |= MF_POWER_FLAG_ALLOW_HELPER;
      pol->flags &= ~MF_POWER_FLAG_ALLOW_PKEXEC;
    } else if (str_eq_ci(val, "pkexec")) {
      pol->flags |= MF_POWER_FLAG_ALLOW_HELPER | MF_POWER_FLAG_ALLOW_PKEXEC;
    } else if (str_eq_ci(val, "bootstrap") || str_eq_ci(val, "udev")) {
      pol->flags |= MF_POWER_FLAG_ALLOW_HELPER | MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV;
    }
  } else if (str_eq_ci(key, "auto_bootstrap_udev") || str_eq_ci(key, "bootstrap_udev")) {
    if (parse_bool_str(val, &b)) {
      if (b) {
        pol->flags |= MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV | MF_POWER_FLAG_ALLOW_HELPER;
      } else {
        pol->flags &= ~MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV;
      }
    }
  }
}

/* =========================================================================
 * Minimal strict pure-C17 JSON scanner (bounded depth, zero external deps)
 * ========================================================================= */

typedef struct json_cursor_t {
  const char* src;
  size_t len;
  size_t pos;
  int error;
} json_cursor_t;

static void json_skip_ws(json_cursor_t* c) {
  while (c->pos < c->len) {
    const unsigned char ch = (unsigned char)c->src[c->pos];
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      ++c->pos;
    } else {
      break;
    }
  }
}

static int json_parse_string(json_cursor_t* c, char* out, size_t cap) {
  json_skip_ws(c);
  if (c->pos >= c->len || c->src[c->pos] != '"') {
    c->error = 1;
    return 0;
  }
  ++c->pos;
  size_t w = 0U;
  while (c->pos < c->len) {
    char ch = c->src[c->pos++];
    if (ch == '"') {
      if (out != NULL && cap > 0U) {
        out[w < cap ? w : cap - 1U] = '\0';
      }
      return 1;
    }
    if (ch == '\\') {
      if (c->pos >= c->len) {
        c->error = 1;
        return 0;
      }
      char esc = c->src[c->pos++];
      switch (esc) {
        case '"':
        case '\\':
        case '/':
          ch = esc;
          break;
        case 'n':
          ch = '\n';
          break;
        case 'r':
          ch = '\r';
          break;
        case 't':
          ch = '\t';
          break;
        default:
          ch = esc;
          break;
      }
    }
    if (out != NULL && w + 1U < cap) {
      out[w++] = ch;
    }
  }
  c->error = 1;
  return 0;
}

static int json_parse_scalar(json_cursor_t* c, char* out, size_t cap) {
  json_skip_ws(c);
  if (c->pos >= c->len) {
    c->error = 1;
    return 0;
  }
  if (c->src[c->pos] == '"') {
    return json_parse_string(c, out, cap);
  }
  const size_t start = c->pos;
  while (c->pos < c->len) {
    const char ch = c->src[c->pos];
    if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' ||
        ch == '\n') {
      break;
    }
    ++c->pos;
  }
  const size_t n = c->pos - start;
  if (n == 0U) {
    c->error = 1;
    return 0;
  }
  if (out != NULL && cap > 0U) {
    const size_t copy = n < cap - 1U ? n : cap - 1U;
    memcpy(out, c->src + start, copy);
    out[copy] = '\0';
  }
  return 1;
}

static int json_skip_value(json_cursor_t* c, int depth);

static int json_skip_object_or_array(json_cursor_t* c, char open_ch, char close_ch, int depth) {
  if (depth > 8) {
    c->error = 1;
    return 0;
  }
  json_skip_ws(c);
  if (c->pos >= c->len || c->src[c->pos] != open_ch) {
    c->error = 1;
    return 0;
  }
  ++c->pos;
  json_skip_ws(c);
  if (c->pos < c->len && c->src[c->pos] == close_ch) {
    ++c->pos;
    return 1;
  }
  for (;;) {
    json_skip_ws(c);
    if (open_ch == '{') {
      if (!json_parse_string(c, NULL, 0U)) {
        return 0;
      }
      json_skip_ws(c);
      if (c->pos >= c->len || c->src[c->pos] != ':') {
        c->error = 1;
        return 0;
      }
      ++c->pos;
    }
    if (!json_skip_value(c, depth + 1)) {
      return 0;
    }
    json_skip_ws(c);
    if (c->pos >= c->len) {
      c->error = 1;
      return 0;
    }
    if (c->src[c->pos] == ',') {
      ++c->pos;
      continue;
    }
    if (c->src[c->pos] == close_ch) {
      ++c->pos;
      return 1;
    }
    c->error = 1;
    return 0;
  }
}

static int json_skip_value(json_cursor_t* c, int depth) {
  json_skip_ws(c);
  if (c->pos >= c->len) {
    c->error = 1;
    return 0;
  }
  const char ch = c->src[c->pos];
  if (ch == '{') {
    return json_skip_object_or_array(c, '{', '}', depth);
  }
  if (ch == '[') {
    return json_skip_object_or_array(c, '[', ']', depth);
  }
  return json_parse_scalar(c, NULL, 0U);
}

static int json_apply_flat_object(json_cursor_t* c, mf_power_policy_v1* pol, int depth) {
  if (depth > 8) {
    c->error = 1;
    return 0;
  }
  json_skip_ws(c);
  if (c->pos >= c->len || c->src[c->pos] != '{') {
    c->error = 1;
    return 0;
  }
  ++c->pos;
  json_skip_ws(c);
  if (c->pos < c->len && c->src[c->pos] == '}') {
    ++c->pos;
    return 1;
  }
  for (;;) {
    char key[64];
    if (!json_parse_string(c, key, sizeof(key))) {
      return 0;
    }
    json_skip_ws(c);
    if (c->pos >= c->len || c->src[c->pos] != ':') {
      c->error = 1;
      return 0;
    }
    ++c->pos;
    json_skip_ws(c);
    if (c->pos < c->len && (c->src[c->pos] == '{' || c->src[c->pos] == '[')) {
      if (!json_skip_value(c, depth + 1)) {
        return 0;
      }
    } else {
      char val[128];
      if (!json_parse_scalar(c, val, sizeof(val))) {
        return 0;
      }
      apply_kv_field(key, val, pol);
    }
    json_skip_ws(c);
    if (c->pos >= c->len) {
      c->error = 1;
      return 0;
    }
    if (c->src[c->pos] == ',') {
      ++c->pos;
      continue;
    }
    if (c->src[c->pos] == '}') {
      ++c->pos;
      return 1;
    }
    c->error = 1;
    return 0;
  }
}

typedef struct json_span_t {
  size_t offset;
  size_t length;
  int found;
} json_span_t;

static int json_find_child_object(const char* src, size_t len, const char* target_key,
                                  json_span_t* out_span) {
  memset(out_span, 0, sizeof(*out_span));
  json_cursor_t c = {src, len, 0U, 0};
  json_skip_ws(&c);
  if (c.pos >= c.len || c.src[c.pos] != '{') {
    return 0;
  }
  ++c.pos;
  json_skip_ws(&c);
  if (c.pos < c.len && c.src[c.pos] == '}') {
    return 1;
  }
  for (;;) {
    char key[64];
    if (!json_parse_string(&c, key, sizeof(key))) {
      return 0;
    }
    json_skip_ws(&c);
    if (c.pos >= c.len || c.src[c.pos] != ':') {
      return 0;
    }
    ++c.pos;
    json_skip_ws(&c);
    const size_t val_start = c.pos;
    const int is_obj = (c.pos < c.len && c.src[c.pos] == '{');
    if (!json_skip_value(&c, 1)) {
      return 0;
    }
    const size_t val_end = c.pos;
    if (is_obj && str_eq_ci(key, target_key)) {
      out_span->offset = val_start;
      out_span->length = val_end - val_start;
      out_span->found = 1;
    }
    json_skip_ws(&c);
    if (c.pos >= c.len) {
      return 0;
    }
    if (c.src[c.pos] == ',') {
      ++c.pos;
      continue;
    }
    if (c.src[c.pos] == '}') {
      return 1;
    }
    return 0;
  }
}

static const char* mode_section_name(uint32_t mode, uint32_t tier, int allow_tier_specific) {
  if (mode == MF_POWER_MODE_EFFICIENCY) {
    if (allow_tier_specific && tier == MF_POWER_EFF_TIER_ECO_LOW_SCLK) {
      return "efficiency_eco_1100";
    }
    return "efficiency";
  }
  if (mode == MF_POWER_MODE_PERFORMANCE) {
    return "performance";
  }
  if (mode == MF_POWER_MODE_CUSTOM) {
    return "custom";
  }
  return "auto";
}

static void apply_mode_subobject(const char* obj_src, size_t obj_len, uint32_t target_mode,
                                 uint32_t target_tier, mf_power_policy_v1* pol) {
  json_span_t sec;
  const char* base_name = mode_section_name(target_mode, target_tier, 0);
  if (json_find_child_object(obj_src, obj_len, base_name, &sec) && sec.found) {
    json_cursor_t sub = {obj_src + sec.offset, sec.length, 0U, 0};
    (void)json_apply_flat_object(&sub, pol, 0);
  }
  const char* tier_name = mode_section_name(target_mode, target_tier, 1);
  if (strcmp(tier_name, base_name) != 0 &&
      json_find_child_object(obj_src, obj_len, tier_name, &sec) && sec.found) {
    json_cursor_t sub = {obj_src + sec.offset, sec.length, 0U, 0};
    (void)json_apply_flat_object(&sub, pol, 0);
  }
}

mf_backend_status_v1 mf_amd_power_load_config_file(const char* path, const mf_power_caps_v1* caps,
                                                   uint32_t is_kfd_backend,
                                                   mf_power_policy_v1* inout_policy) {
  (void)is_kfd_backend;
  if (path == NULL || path[0] == '\0' || inout_policy == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  FILE* f = fopen(path, "rb");
  if (f == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return MF_BACKEND_INTERNAL_ERROR;
  }
  const long sz = ftell(f);
  if (sz <= 0 || sz > 262144L) {
    fclose(f);
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  rewind(f);
  char* buf = (char*)malloc((size_t)sz + 1U);
  if (buf == NULL) {
    fclose(f);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  const size_t nread = fread(buf, 1U, (size_t)sz, f);
  fclose(f);
  buf[nread] = '\0';

  /* Pass 1: apply top-level scalar fields (mode, sysfs, preserve_on_exit, allow_platform_profile).
   * Preserve caller's pre-selected mode/tier (e.g. from METAFLUX_POWER_MODE env or CLI) so ENV/CLI
   * mode overrides select the matching mode block inside the JSON config file! */
  const uint32_t caller_mode = inout_policy->mode;
  const uint32_t caller_base = inout_policy->base_preset;
  const uint32_t caller_tier = inout_policy->efficiency_tier;

  json_cursor_t root = {buf, nread, 0U, 0};
  if (!json_apply_flat_object(&root, inout_policy, 0) || root.error) {
    free(buf);
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (caller_mode != MF_POWER_MODE_AUTO) {
    inout_policy->mode = caller_mode;
    inout_policy->base_preset = caller_base;
  }
  if (caller_tier != MF_POWER_EFF_TIER_AUTO) {
    inout_policy->efficiency_tier = caller_tier;
  }

  const uint32_t active_mode = inout_policy->mode;
  const uint32_t active_tier = inout_policy->efficiency_tier;

  /* Pass 2: generic "profiles" section. */
  json_span_t profiles;
  if (json_find_child_object(buf, nread, "profiles", &profiles) && profiles.found) {
    apply_mode_subobject(buf + profiles.offset, profiles.length, active_mode, active_tier,
                         inout_policy);
  }

  /* Pass 3: model-scoped "devices" section in increasing specificity:
   * "default" -> "gfx<ip>" -> "0x<vendor>:0x<device>" -> "<matched_profile_id>". */
  json_span_t devices;
  if (json_find_child_object(buf, nread, "devices", &devices) && devices.found) {
    const char* dsrc = buf + devices.offset;
    const size_t dlen = devices.length;
    json_span_t entry;

    if (json_find_child_object(dsrc, dlen, "default", &entry) && entry.found) {
      apply_mode_subobject(dsrc + entry.offset, entry.length, active_mode, active_tier,
                           inout_policy);
    }
    if (caps != NULL && caps->gfx_ip > 0U) {
      char gfx_key[32];
      snprintf(gfx_key, sizeof(gfx_key), "gfx%u", caps->gfx_ip);
      if (json_find_child_object(dsrc, dlen, gfx_key, &entry) && entry.found) {
        apply_mode_subobject(dsrc + entry.offset, entry.length, active_mode, active_tier,
                             inout_policy);
      }
    }
    if (caps != NULL && caps->vendor_id > 0U && caps->device_id > 0U) {
      char pci_key[32];
      snprintf(pci_key, sizeof(pci_key), "0x%04x:0x%04x", caps->vendor_id, caps->device_id);
      if (json_find_child_object(dsrc, dlen, pci_key, &entry) && entry.found) {
        apply_mode_subobject(dsrc + entry.offset, entry.length, active_mode, active_tier,
                             inout_policy);
      }
    }
    if (caps != NULL && caps->matched_profile_id[0] != '\0') {
      if (json_find_child_object(dsrc, dlen, caps->matched_profile_id, &entry) && entry.found) {
        apply_mode_subobject(dsrc + entry.offset, entry.length, active_mode, active_tier,
                             inout_policy);
      }
    }
  }

  free(buf);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_apply_env_overrides(const mf_power_caps_v1* caps,
                                                      uint32_t is_kfd_backend,
                                                      mf_power_policy_v1* inout_policy) {
  (void)caps;
  if (inout_policy == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const char* v = NULL;
  if ((v = getenv("METAFLUX_POWER_PROFILE_ID")) != NULL && v[0] != '\0') {
    apply_kv_field("profile_id", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_MODE")) != NULL && v[0] != '\0') {
    apply_kv_field("mode", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_EFFICIENCY_TIER")) != NULL && v[0] != '\0') {
    apply_kv_field("efficiency_tier", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_WAIT_POLICY")) != NULL && v[0] != '\0') {
    apply_kv_field("wait_policy", v, inout_policy);
  } else if (inout_policy->mode == MF_POWER_MODE_AUTO && is_kfd_backend) {
    if ((v = getenv("MF_KFD_SYNC_WAIT")) != NULL && str_eq_ci(v, "active")) {
      inout_policy->wait_policy = MF_POWER_WAIT_ACTIVE_POLL;
    }
  }
  if ((v = getenv("METAFLUX_POWER_SPIN_US")) != NULL && v[0] != '\0') {
    apply_kv_field("spin_us", v, inout_policy);
  } else if (inout_policy->mode == MF_POWER_MODE_AUTO && !is_kfd_backend) {
    if ((v = getenv("METAFLUX_VULKAN_UNI_SPIN_US")) != NULL && v[0] != '\0') {
      apply_kv_field("spin_us", v, inout_policy);
    }
  }
  if ((v = getenv("METAFLUX_POWER_DPM_LEVEL")) != NULL && v[0] != '\0') {
    apply_kv_field("dpm_level", v, inout_policy);
  } else if ((v = getenv("METAFLUX_POWER_DPM")) != NULL && v[0] != '\0') {
    apply_kv_field("dpm_level", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PROFILE_MODE")) != NULL && v[0] != '\0') {
    apply_kv_field("power_profile_mode", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PLATFORM_PROFILE")) != NULL && v[0] != '\0') {
    apply_kv_field("acpi_platform_profile", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PPT_WATTS")) != NULL && v[0] != '\0') {
    apply_kv_field("ppt_watts", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PPT_MW")) != NULL && v[0] != '\0') {
    apply_kv_field("ppt_mw", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_SCLK_MIN_MHZ")) != NULL && v[0] != '\0') {
    apply_kv_field("sclk_min_mhz", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_SCLK_MAX_MHZ")) != NULL && v[0] != '\0') {
    apply_kv_field("sclk_max_mhz", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_MCLK_MIN_MHZ")) != NULL && v[0] != '\0') {
    apply_kv_field("mclk_min_mhz", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_LOCK_MCLK_HIGH")) != NULL && v[0] != '\0') {
    apply_kv_field("lock_mclk_high", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_BATCH_LIMIT")) != NULL && v[0] != '\0') {
    apply_kv_field("batch_limit", v, inout_policy);
  } else if (inout_policy->mode == MF_POWER_MODE_AUTO && !is_kfd_backend) {
    if ((v = getenv("METAFLUX_VULKAN_UNI_BATCH_SIZE")) != NULL && v[0] != '\0') {
      apply_kv_field("batch_limit", v, inout_policy);
    }
  }
  if ((v = getenv("METAFLUX_POWER_ENERGY_WEIGHT")) != NULL && v[0] != '\0') {
    apply_kv_field("energy_weight_q8", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PACE_US")) != NULL && v[0] != '\0') {
    apply_kv_field("inter_batch_pace_us", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_SYSFS")) != NULL && v[0] != '\0') {
    apply_kv_field("sysfs", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_ALLOW_PLATFORM_PROFILE")) != NULL && v[0] != '\0') {
    apply_kv_field("allow_platform_profile", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_PRESERVE_ON_EXIT")) != NULL && v[0] != '\0') {
    apply_kv_field("preserve_on_exit", v, inout_policy);
  } else if (getenv("MF_DPM_PRESERVE") != NULL || getenv("MF_DPM_NO_TOGGLE") != NULL) {
    inout_policy->flags |= MF_POWER_FLAG_PRESERVE_ON_EXIT;
  }
  if ((v = getenv("METAFLUX_POWER_DRY_RUN")) != NULL && v[0] != '\0') {
    apply_kv_field("dry_run", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_ELEVATION")) != NULL && v[0] != '\0') {
    apply_kv_field("elevation", v, inout_policy);
  }
  if ((v = getenv("METAFLUX_POWER_AUTO_BOOTSTRAP_UDEV")) != NULL && v[0] != '\0') {
    apply_kv_field("auto_bootstrap_udev", v, inout_policy);
  }

  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_apply_param_string(const char* params,
                                                     const mf_power_caps_v1* caps,
                                                     uint32_t is_kfd_backend,
                                                     mf_power_policy_v1* inout_policy) {
  (void)caps;
  (void)is_kfd_backend;
  if (inout_policy == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (params == NULL || params[0] == '\0') {
    return MF_BACKEND_SUCCESS;
  }
  const char* p = params;
  while (*p != '\0') {
    while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') {
      ++p;
    }
    if (*p == '\0') {
      break;
    }
    const char* key_start = p;
    while (*p != '\0' && *p != '=' && *p != ',' && *p != ';') {
      ++p;
    }
    const char* key_end = p;
    while (key_end > key_start && (key_end[-1] == ' ' || key_end[-1] == '\t')) {
      --key_end;
    }
    if (*p != '=') {
      while (*p != '\0' && *p != ',' && *p != ';') {
        ++p;
      }
      continue;
    }
    ++p; /* skip '=' */
    while (*p == ' ' || *p == '\t') {
      ++p;
    }
    const char* val_start = p;
    while (*p != '\0' && *p != ',' && *p != ';') {
      ++p;
    }
    const char* val_end = p;
    while (val_end > val_start && (val_end[-1] == ' ' || val_end[-1] == '\t')) {
      --val_end;
    }
    const size_t klen = (size_t)(key_end - key_start);
    const size_t vlen = (size_t)(val_end - val_start);
    if (klen > 0U && klen < 64U && vlen > 0U && vlen < 128U) {
      char kbuf[64];
      char vbuf[128];
      memcpy(kbuf, key_start, klen);
      kbuf[klen] = '\0';
      memcpy(vbuf, val_start, vlen);
      vbuf[vlen] = '\0';
      apply_kv_field(kbuf, vbuf, inout_policy);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_resolve_from_environment(const mf_power_caps_v1* caps,
                                                           uint32_t is_kfd_backend,
                                                           const char* config_path_override,
                                                           const char* param_overrides,
                                                           mf_power_policy_v1* out_policy) {
  if (out_policy == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_power_policy_v1 raw;
  mf_power_policy_init_default(&raw);

  /* Determine config path (explicit argument > METAFLUX_POWER_CONFIG env). */
  const char* cfg_path = config_path_override;
  if (cfg_path == NULL || cfg_path[0] == '\0') {
    cfg_path = getenv("METAFLUX_POWER_CONFIG");
  }

  /* Peek mode/tier from ENV and param_overrides BEFORE loading JSON so that
   * e.g. METAFLUX_POWER_MODE=performance picks the "performance" block inside JSON! */
  const char* env_mode = getenv("METAFLUX_POWER_MODE");
  if (env_mode != NULL && env_mode[0] != '\0') {
    apply_kv_field("mode", env_mode, &raw);
  }
  const char* env_tier = getenv("METAFLUX_POWER_EFFICIENCY_TIER");
  if (env_tier != NULL && env_tier[0] != '\0') {
    apply_kv_field("efficiency_tier", env_tier, &raw);
  }
  if (param_overrides != NULL && param_overrides[0] != '\0') {
    mf_power_policy_v1 peek = raw;
    (void)mf_amd_power_apply_param_string(param_overrides, caps, is_kfd_backend, &peek);
    raw.mode = peek.mode;
    raw.base_preset = peek.base_preset;
    raw.efficiency_tier = peek.efficiency_tier;
  }

  if (cfg_path != NULL && cfg_path[0] != '\0') {
    const mf_backend_status_v1 cst =
        mf_amd_power_load_config_file(cfg_path, caps, is_kfd_backend, &raw);
    if (cst != MF_BACKEND_SUCCESS) {
      return cst;
    }
  }

  (void)mf_amd_power_apply_env_overrides(caps, is_kfd_backend, &raw);
  if (param_overrides != NULL && param_overrides[0] != '\0') {
    (void)mf_amd_power_apply_param_string(param_overrides, caps, is_kfd_backend, &raw);
  }

  return mf_amd_power_finalize_policy(caps, is_kfd_backend, &raw, out_policy);
}

static const char* mode_label(uint32_t m) {
  switch (m) {
    case MF_POWER_MODE_EFFICIENCY:
      return "efficiency";
    case MF_POWER_MODE_PERFORMANCE:
      return "performance";
    case MF_POWER_MODE_CUSTOM:
      return "custom";
    default:
      return "auto";
  }
}

static const char* tier_label(uint32_t t) {
  switch (t) {
    case MF_POWER_EFF_TIER_SWEETSPOT:
      return "sweetspot";
    case MF_POWER_EFF_TIER_ECO_LOW_SCLK:
      return "eco_1100";
    default:
      return "default";
  }
}

static const char* wait_label(uint32_t w) {
  switch (w) {
    case MF_POWER_WAIT_INTERRUPT_C6:
      return "c6";
    case MF_POWER_WAIT_HYBRID_SPIN:
      return "hybrid";
    case MF_POWER_WAIT_ACTIVE_POLL:
      return "active";
    default:
      return "auto";
  }
}

static const char* dpm_label(uint32_t d) {
  switch (d) {
    case MF_POWER_DPM_AUTO:
      return "auto";
    case MF_POWER_DPM_LOW:
      return "low";
    case MF_POWER_DPM_HIGH:
      return "high";
    case MF_POWER_DPM_MANUAL:
      return "manual";
    case MF_POWER_DPM_PROFILE_STANDARD:
      return "profile_standard";
    case MF_POWER_DPM_PROFILE_PEAK:
      return "profile_peak";
    default:
      return "unchanged";
  }
}

void mf_amd_power_format_summary(const mf_power_caps_v1* caps, const mf_power_telemetry_v1* tel,
                                 char* out_buf, size_t buf_size) {
  if (out_buf == NULL || buf_size == 0U) {
    return;
  }
  const uint32_t vid = caps != NULL ? caps->vendor_id : 0U;
  const uint32_t did = caps != NULL ? caps->device_id : 0U;
  const uint32_t gfx = caps != NULL ? caps->gfx_ip : 0U;
  const char* prof = (tel != NULL && tel->matched_profile_id[0] != '\0')
                         ? tel->matched_profile_id
                         : ((caps != NULL && caps->matched_profile_id[0] != '\0')
                                ? caps->matched_profile_id
                                : "unknown");
  const char* match_tag =
      ((tel != NULL ? tel->is_exact_model_match : (caps != NULL ? caps->is_exact_model_match : 0U)) !=
       0U)
          ? "exact"
          : "generic";
  if (tel == NULL) {
    snprintf(out_buf, buf_size, "device=0x%04x:0x%04x(gfx%u) profile=%s[%s]", vid, did, gfx, prof,
             match_tag);
    return;
  }
  const uint64_t sysfs_applied =
      tel->applied_mask &
      (MF_POWER_APPLIED_DPM_LEVEL | MF_POWER_APPLIED_SCLK_MASK | MF_POWER_APPLIED_MCLK_MASK |
       MF_POWER_APPLIED_OD_SCLK | MF_POWER_APPLIED_PPT_CAP | MF_POWER_APPLIED_PROFILE_MODE |
       MF_POWER_APPLIED_PLATFORM_PROFILE);
  const char* sysfs_state = "idle";
  if ((tel->applied_mask & MF_POWER_APPLIED_DRY_RUN) != 0ULL) {
    sysfs_state = "dry-run";
  } else if ((tel->degraded_mask & MF_POWER_DEGRADED_SYSFS_DISABLED) != 0ULL) {
    sysfs_state = "off";
  } else if (sysfs_applied != 0ULL &&
             (tel->degraded_mask &
              (MF_POWER_DEGRADED_DPM_PERM | MF_POWER_DEGRADED_PLATFORM_PROFILE_PERM)) == 0ULL) {
    if ((tel->applied_mask & MF_POWER_APPLIED_UDEV_BOOTSTRAPPED) != 0ULL) {
      sysfs_state = "applied[udev-bootstrapped]";
    } else if ((tel->applied_mask & MF_POWER_APPLIED_VIA_HELPER) != 0ULL) {
      sysfs_state = "applied[helper]";
    } else {
      sysfs_state = "applied[direct]";
    }
  } else if (tel->degraded_mask != 0ULL) {
    sysfs_state = "degraded";
  }

  snprintf(out_buf, buf_size,
           "device=0x%04x:0x%04x(gfx%u) profile=%s[%s] mode=%s(%s) wait=%s(spin=%uus) "
           "batch=%u cost_ew=%u clk=%uMHz dpm=%s sysfs=%s(applied=0x%llx,degraded=0x%llx)",
           vid, did, gfx, prof, match_tag, mode_label(tel->effective_mode),
           tier_label(tel->effective_efficiency_tier), wait_label(tel->effective_wait_policy),
           tel->effective_spin_us, tel->effective_batch_limit, tel->effective_energy_weight_q8,
           tel->effective_clock_mhz, dpm_label(tel->effective_dpm_level), sysfs_state,
           (unsigned long long)tel->applied_mask, (unsigned long long)tel->degraded_mask);
}
