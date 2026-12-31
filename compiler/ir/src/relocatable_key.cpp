#include "metaflux/compiler/ir/relocatable_key.hpp"

#include "metaflux/compiler/ir/cache.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <optional>
#include <sstream>
#include <unordered_set>

namespace metaflux::compiler {
namespace {

bool is_path_taking_separate_flag(std::string_view flag) noexcept {
  return flag == "-I" || flag == "-isystem" || flag == "-iquote" || flag == "-idirafter" ||
         flag == "-L" || flag == "-o" || flag == "-MF" || flag == "-MT" || flag == "-MQ" ||
         flag == "--include-directory" || flag == "-Xlinker" || flag == "-B";
}

bool is_path_prefixed_flag(std::string_view flag) noexcept {
  return (flag.size() > 2U &&
          (flag.starts_with("-I") || flag.starts_with("-L") || flag.starts_with("-B"))) ||
         flag.starts_with("-isystem=") || flag.starts_with("-iquote=") ||
         flag.starts_with("--include-directory=") || flag.starts_with("-ffile-prefix-map=") ||
         flag.starts_with("-fdebug-prefix-map=") || flag.starts_with("-fmacro-prefix-map=");
}

std::optional<std::string> read_file_text(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return std::nullopt;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  if (!input.good() && !input.eof()) {
    return std::nullopt;
  }
  return buffer.str();
}

std::filesystem::path normalize_path_best_effort(const std::filesystem::path& path) {
  std::error_code ec;
  auto canonical = std::filesystem::weakly_canonical(path, ec);
  return ec ? path.lexically_normal() : canonical;
}

bool is_under_root(const std::filesystem::path& file_path,
                   const std::filesystem::path& root_path) {
  const auto norm_file = normalize_path_best_effort(file_path);
  const auto norm_root = normalize_path_best_effort(root_path);
  auto fit = norm_file.begin();
  auto rit = norm_root.begin();
  for (; rit != norm_root.end(); ++rit, ++fit) {
    if (fit == norm_file.end() || *fit != *rit) {
      return false;
    }
  }
  return true;
}

bool is_whitelisted(const std::filesystem::path& candidate,
                    const std::vector<std::filesystem::path>& whitelisted_roots) {
  if (whitelisted_roots.empty()) {
    return true;
  }
  for (const auto& root : whitelisted_roots) {
    if (is_under_root(candidate, root)) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> extract_includes(std::string_view source) {
  std::vector<std::string> includes;
  std::size_t pos = 0U;
  while (pos < source.size()) {
    const std::size_t line_end = source.find('\n', pos);
    const std::size_t end = (line_end == std::string_view::npos) ? source.size() : line_end;
    std::string_view line = source.substr(pos, end - pos);
    pos = (line_end == std::string_view::npos) ? source.size() : line_end + 1U;

    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      line.remove_prefix(1U);
    }
    if (!line.starts_with('#')) {
      continue;
    }
    line.remove_prefix(1U);
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      line.remove_prefix(1U);
    }
    if (!line.starts_with("include")) {
      continue;
    }
    line.remove_prefix(7U);
    if (!line.empty() && line.front() != ' ' && line.front() != '\t' && line.front() != '"' &&
        line.front() != '<') {
      continue;
    }
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      line.remove_prefix(1U);
    }
    if (line.size() < 3U) {
      continue;
    }
    const char open_ch = line.front();
    const char close_ch = (open_ch == '"') ? '"' : ((open_ch == '<') ? '>' : '\0');
    if (close_ch == '\0') {
      continue;
    }
    const std::size_t close_pos = line.find(close_ch, 1U);
    if (close_pos == std::string_view::npos || close_pos <= 1U) {
      continue;
    }
    includes.emplace_back(line.substr(1U, close_pos - 1U));
  }
  return includes;
}

std::optional<std::filesystem::path>
resolve_include_path(const std::string& spelling, const std::filesystem::path& current_dir,
                     const std::vector<std::filesystem::path>& search_dirs) {
  std::error_code ec;
  if (!current_dir.empty()) {
    const auto local = current_dir / spelling;
    if (std::filesystem::is_regular_file(local, ec) && !ec) {
      return normalize_path_best_effort(local);
    }
    ec.clear();
  }
  for (const auto& dir : search_dirs) {
    const auto candidate = dir / spelling;
    if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
      return normalize_path_best_effort(candidate);
    }
    ec.clear();
  }
  return std::nullopt;
}

void hash_source_tree(std::string_view logical_name, std::string_view content,
                      const std::filesystem::path& current_dir,
                      const RelocatableKeyRequest& request, std::uint32_t depth,
                      std::unordered_set<std::string>& active_stack,
                      std::unordered_set<std::string>& visited_files, std::string& digest_stream,
                      std::size_t& hashed_includes, bool& cycle_detected) {
  digest_stream.append("UNIT:");
  digest_stream.append(logical_name);
  digest_stream.push_back(':');
  digest_stream.append(sha256_hex(content));
  digest_stream.push_back('\n');

  if (depth >= request.max_include_depth) {
    return;
  }

  for (const auto& inc : extract_includes(content)) {
    const auto resolved = resolve_include_path(inc, current_dir, request.include_search_dirs);
    if (!resolved.has_value() || !is_whitelisted(*resolved, request.whitelisted_include_roots)) {
      continue;
    }
    const std::string canonical_key = resolved->string();
    if (active_stack.contains(canonical_key)) {
      cycle_detected = true;
      digest_stream.append("CYCLE:");
      digest_stream.append(inc);
      digest_stream.push_back('\n');
      continue;
    }
    if (visited_files.contains(canonical_key)) {
      digest_stream.append("SEEN:");
      digest_stream.append(inc);
      digest_stream.push_back('\n');
      continue;
    }
    const auto text = read_file_text(*resolved);
    if (!text.has_value()) {
      continue;
    }
    visited_files.insert(canonical_key);
    active_stack.insert(canonical_key);
    ++hashed_includes;
    hash_source_tree(inc, *text, resolved->parent_path(), request, depth + 1U, active_stack,
                     visited_files, digest_stream, hashed_includes, cycle_detected);
    active_stack.erase(canonical_key);
  }
}

std::string to_lower_ascii(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const char ch : text) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

std::optional<std::uint64_t> parse_u64_before(std::string_view text, std::size_t anchor) {
  std::size_t end = anchor;
  while (end > 0U && std::isspace(static_cast<unsigned char>(text[end - 1U]))) {
    --end;
  }
  std::size_t begin = end;
  while (begin > 0U && std::isdigit(static_cast<unsigned char>(text[begin - 1U]))) {
    --begin;
  }
  if (begin == end) {
    return std::nullopt;
  }
  std::uint64_t val = 0U;
  const auto res = std::from_chars(text.data() + begin, text.data() + end, val);
  if (res.ec != std::errc{}) {
    return std::nullopt;
  }
  return val;
}

std::optional<std::uint64_t> parse_u64_after(std::string_view text, std::size_t start) {
  std::size_t i = start;
  while (i < text.size() && (std::isspace(static_cast<unsigned char>(text[i])) ||
                             text[i] == ':' || text[i] == '=')) {
    ++i;
  }
  const std::size_t begin = i;
  while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
    ++i;
  }
  if (begin == i) {
    return std::nullopt;
  }
  std::uint64_t val = 0U;
  const auto res = std::from_chars(text.data() + begin, text.data() + i, val);
  if (res.ec != std::errc{}) {
    return std::nullopt;
  }
  return val;
}

} // namespace

std::vector<std::string> normalize_relocatable_flags(const std::vector<std::string>& flags) {
  std::vector<std::string> out;
  out.reserve(flags.size());
  for (std::size_t i = 0U; i < flags.size(); ++i) {
    const std::string_view flag = flags[i];
    if (flag.empty()) {
      continue;
    }
    if (is_path_taking_separate_flag(flag)) {
      if (i + 1U < flags.size()) {
        ++i; // skip accompanying host path
      }
      continue;
    }
    if (is_path_prefixed_flag(flag)) {
      continue;
    }
    out.emplace_back(flag);
  }
  return out;
}

RelocatableKeyResult compute_relocatable_cache_key(const RelocatableKeyRequest& request) {
  RelocatableKeyResult result{};

  // Segment 0: extra_signature
  result.segment_hashes[0] = sha256_hex("seg0:" + request.extra_signature);

  // Segment 1: compiler_version
  result.segment_hashes[1] = sha256_hex("seg1:" + request.compiler_version);

  // Segment 2: normalized path-free flags
  const auto norm_flags = normalize_relocatable_flags(request.flags);
  std::string flag_stream("seg2:");
  for (const auto& f : norm_flags) {
    flag_stream.append(std::to_string(f.size()));
    flag_stream.push_back(':');
    flag_stream.append(f);
    flag_stream.push_back('\n');
  }
  result.segment_hashes[2] = sha256_hex(flag_stream);

  // Segment 3: post_hook_signature
  result.segment_hashes[3] = sha256_hex("seg3:" + request.post_hook_signature);

  // Segment 4: source code + cycle-safe recursive whitelisted #include content hash
  std::string root_source = request.source_code;
  std::filesystem::path root_dir;
  if (root_source.empty() && !request.entry_file.empty()) {
    if (auto loaded = read_file_text(request.entry_file); loaded.has_value()) {
      root_source = std::move(*loaded);
    }
  }
  if (!request.entry_file.empty()) {
    root_dir = normalize_path_best_effort(request.entry_file).parent_path();
  }

  std::unordered_set<std::string> active_stack;
  std::unordered_set<std::string> visited_files;
  if (!request.entry_file.empty()) {
    const std::string entry_canon = normalize_path_best_effort(request.entry_file).string();
    active_stack.insert(entry_canon);
    visited_files.insert(entry_canon);
  }

  std::string source_stream("seg4:\n");
  hash_source_tree("<entry>", root_source, root_dir, request, 0U, active_stack, visited_files,
                   source_stream, result.hashed_include_count, result.cycle_detected);
  result.segment_hashes[4] = sha256_hex(source_stream);

  std::string combined("metaflux-relocatable-key-v1\n");
  for (std::size_t i = 0U; i < result.segment_hashes.size(); ++i) {
    combined.append("s");
    combined.append(std::to_string(i));
    combined.push_back('=');
    combined.append(result.segment_hashes[i]);
    combined.push_back('\n');
  }
  result.cache_key = "mf-cache-v1-" + sha256_hex(combined);
  return result;
}

SpillCheckResult verify_zero_spills(std::string_view compiler_output,
                                    std::uint64_t max_allowed_spill_bytes,
                                    std::uint64_t max_allowed_scratch_bytes) {
  SpillCheckResult res{};
  const std::string lower = to_lower_ascii(compiler_output);

  const auto check_before_token = [&](std::string_view token, bool is_spill) {
    std::size_t pos = 0U;
    while ((pos = lower.find(token, pos)) != std::string::npos) {
      if (const auto val = parse_u64_before(lower, pos); val.has_value()) {
        if (is_spill) {
          res.spill_bytes = std::max(res.spill_bytes, *val);
        } else {
          res.scratch_or_local_bytes = std::max(res.scratch_or_local_bytes, *val);
        }
      }
      pos += token.size();
    }
  };

  const auto check_after_token = [&](std::string_view token, bool is_spill) {
    std::size_t pos = 0U;
    while ((pos = lower.find(token, pos)) != std::string::npos) {
      if (const auto val = parse_u64_after(lower, pos + token.size()); val.has_value()) {
        if (is_spill) {
          res.spill_bytes = std::max(res.spill_bytes, *val);
        } else {
          res.scratch_or_local_bytes = std::max(res.scratch_or_local_bytes, *val);
        }
      }
      pos += token.size();
    }
  };

  // NVIDIA PTXAS patterns: "16 bytes spill stores", "16 bytes spill loads", "64 bytes lmem",
  // "32 bytes stack frame"
  check_before_token("bytes spill stores", true);
  check_before_token("bytes spill loads", true);
  check_before_token("bytes lmem", false);
  check_before_token("bytes stack frame", false);

  // AMD AMDGPU & RADV ACO patterns:
  check_after_token("scratch_size", false);
  check_after_token("privatesegmentfixedsize", false);
  check_after_token("sgpr_spill_count", true);
  check_after_token("vgpr_spill_count", true);
  check_after_token("spilled sgprs", true);
  check_after_token("spilled vgprs", true);
  check_after_token("total_spills_or_priv", true);

  if (res.spill_bytes > max_allowed_spill_bytes ||
      res.scratch_or_local_bytes > max_allowed_scratch_bytes) {
    res.passed = false;
    res.diagnostic = "zero-spill gate failed: spill_bytes=" + std::to_string(res.spill_bytes) +
                     " (max=" + std::to_string(max_allowed_spill_bytes) +
                     "), scratch_or_local_bytes=" + std::to_string(res.scratch_or_local_bytes) +
                     " (max=" + std::to_string(max_allowed_scratch_bytes) + ")";
  }
  return res;
}

} // namespace metaflux::compiler
