// Zero-oracle Prefill-vs-Decode self-consistency KL-divergence gate (DeepInfer test_kl.py).
// Pass 1: Prefill [0..P) + teacher-forced 1-token Decode [P..P+D) -> collect vocab logits [D, V].
// Pass 2: Single-pass full Prefill [0..P+D) -> collect vocab logits at the exact same positions.
// Measures Schulman unbiased k3 KL, exact KL, magnitude-sensitive symmetric cosine diff,
// top-1 agreement, and exact anomaly mask parity — zero external golden files required!
#include "metaflux/compute/numerical_metrics.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <model.gguf> <client_lib_dir> [prompt_tokens=64] [decode_steps=16] "
                 "[max_kl_k3=1e-3]\n",
                 argv[0]);
    return 2;
  }
  const char* model_path = argv[1];
  const char* client_dir = argv[2];
  const int n_prompt = (argc >= 4) ? std::max(8, std::atoi(argv[3])) : 64;
  const int n_decode = (argc >= 5) ? std::max(4, std::atoi(argv[4])) : 16;
  const double max_kl_k3 = (argc >= 6) ? std::atof(argv[5]) : 1e-3;

  ggml_backend_load_all_from_path(client_dir);
  if (const char* be_path = std::getenv("GGML_BACKEND_PATH"); be_path && be_path[0] != '\0') {
    (void)ggml_backend_load(be_path);
  }
  ggml_backend_load_all();
  llama_backend_init();

  ggml_backend_dev_t dev = ggml_backend_dev_by_name("MetaFlux0");
  if (!dev) {
    std::fprintf(stderr, "kl_self_consistency: MetaFlux0 backend device not found\n");
    return 1;
  }
  std::printf("kl_self_consistency: device=%s (%s) prompt=%d decode=%d\n",
              ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), n_prompt, n_decode);

  ggml_backend_dev_t devices[] = {dev, nullptr};
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 99;
  mp.devices = devices;
  mp.use_extra_bufts = false;
  llama_model* model = llama_model_load_from_file(model_path, mp);
  if (!model) {
    std::fprintf(stderr, "kl_self_consistency: failed to load model %s\n", model_path);
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);

  // Build deterministic prompt tokens by tokenizing a fixed technical paragraph.
  const std::string seed_text =
      "MetaFlux-Core verifies numerical self-consistency between chunked prefill and "
      "step-by-step autoregressive decode using Schulman unbiased k3 KL divergence and "
      "magnitude-sensitive symmetric cosine distance across the full vocabulary distribution. "
      "When batch invariance is active, KV cache writes, RoPE angles, online softmax rescaling, "
      "and linear projections must reproduce identical logits regardless of prefill vs decode "
      "execution order across all layers and attention heads. ";
  std::vector<llama_token> tokens(static_cast<std::size_t>(n_prompt + n_decode + 64));
  std::string repeated = seed_text;
  int n_tok = 0;
  while (true) {
    n_tok = llama_tokenize(vocab, repeated.c_str(), static_cast<int>(repeated.size()),
                           tokens.data(), static_cast<int>(tokens.size()), true, false);
    if (n_tok >= n_prompt + n_decode) {
      break;
    }
    repeated += seed_text;
    tokens.resize(tokens.size() * 2U);
  }
  tokens.resize(static_cast<std::size_t>(n_prompt + n_decode));

  auto cp = llama_context_default_params();
  cp.n_ctx = std::max(512, n_prompt + n_decode + 64);
  cp.n_batch = cp.n_ctx;
  cp.n_ubatch = cp.n_ctx;
  cp.n_threads = cp.n_threads_batch = 8;
  cp.offload_kqv = cp.op_offload = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) {
    llama_model_free(model);
    return 1;
  }

  // Pass 1: Prefill [0..n_prompt) + teacher-forced 1-token Decode [n_prompt..n_prompt+n_decode-1)
  std::vector<std::vector<float>> decode_logits(static_cast<std::size_t>(n_decode),
                                                std::vector<float>(static_cast<std::size_t>(n_vocab)));
  {
    auto batch = llama_batch_init(n_prompt, 0, 1);
    batch.n_tokens = n_prompt;
    for (int i = 0; i < n_prompt; ++i) {
      batch.token[i] = tokens[static_cast<std::size_t>(i)];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (i == n_prompt - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
      std::fprintf(stderr, "kl_self_consistency: Pass 1 prefill failed (%d)\n", rc);
      llama_free(ctx);
      llama_model_free(model);
      return 1;
    }
    llama_synchronize(ctx);
    const float* l0 = llama_get_logits_ith(ctx, n_prompt - 1);
    std::memcpy(decode_logits[0].data(), l0, static_cast<std::size_t>(n_vocab) * sizeof(float));

    for (int step = 1; step < n_decode; ++step) {
      auto d_batch = llama_batch_init(1, 0, 1);
      d_batch.n_tokens = 1;
      d_batch.token[0] = tokens[static_cast<std::size_t>(n_prompt + step - 1)];
      d_batch.pos[0] = n_prompt + step - 1;
      d_batch.n_seq_id[0] = 1;
      d_batch.seq_id[0][0] = 0;
      d_batch.logits[0] = 1;
      const int drc = llama_decode(ctx, d_batch);
      llama_batch_free(d_batch);
      if (drc != 0) {
        std::fprintf(stderr, "kl_self_consistency: Pass 1 decode step %d failed (%d)\n", step, drc);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
      }
      llama_synchronize(ctx);
      const float* ls = llama_get_logits_ith(ctx, 0);
      std::memcpy(decode_logits[static_cast<std::size_t>(step)].data(), ls,
                  static_cast<std::size_t>(n_vocab) * sizeof(float));
    }
  }

  // Pass 2: Clear KV cache and run ONE full prefill over [0..n_prompt+n_decode-1)
  llama_memory_clear(llama_get_memory(ctx), true);
  const int full_len = n_prompt + n_decode - 1;
  std::vector<std::vector<float>> prefill_logits(static_cast<std::size_t>(n_decode),
                                                 std::vector<float>(static_cast<std::size_t>(n_vocab)));
  {
    auto batch = llama_batch_init(full_len, 0, 1);
    batch.n_tokens = full_len;
    for (int i = 0; i < full_len; ++i) {
      batch.token[i] = tokens[static_cast<std::size_t>(i)];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (i >= n_prompt - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
      std::fprintf(stderr, "kl_self_consistency: Pass 2 full prefill failed (%d)\n", rc);
      llama_free(ctx);
      llama_model_free(model);
      return 1;
    }
    llama_synchronize(ctx);
    for (int step = 0; step < n_decode; ++step) {
      const float* lp = llama_get_logits_ith(ctx, n_prompt - 1 + step);
      std::memcpy(prefill_logits[static_cast<std::size_t>(step)].data(), lp,
                  static_cast<std::size_t>(n_vocab) * sizeof(float));
    }
  }

  double max_kl_k3_seen = 0.0;
  double mean_kl_k3 = 0.0;
  double max_sym_cos = 0.0;
  double max_abs_logit = 0.0;
  int top1_matches = 0;
  bool any_anomaly = false;

  for (int step = 0; step < n_decode; ++step) {
    const auto d = mf_compare_logits_f32(decode_logits[static_cast<std::size_t>(step)].data(),
                                         prefill_logits[static_cast<std::size_t>(step)].data(),
                                         static_cast<std::size_t>(n_vocab));
    max_kl_k3_seen = std::max(max_kl_k3_seen, d.kl_k3);
    mean_kl_k3 += d.kl_k3;
    max_sym_cos = std::max(max_sym_cos, d.sym_cos_diff);
    max_abs_logit = std::max(max_abs_logit, d.max_abs_logit_diff);
    if (d.top1_a == d.top1_b) {
      ++top1_matches;
    }
    if (d.anomaly_mismatch) {
      any_anomaly = true;
    }
  }
  mean_kl_k3 /= static_cast<double>(n_decode);

  std::printf("kl_self_consistency: steps=%d mean_kl_k3=%.3e max_kl_k3=%.3e max_sym_cos=%.3e "
              "max_abs_logit=%.3e top1=%d/%d anomaly=%d\n",
              n_decode, mean_kl_k3, max_kl_k3_seen, max_sym_cos, max_abs_logit, top1_matches,
              n_decode, any_anomaly ? 1 : 0);

  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();

  if (any_anomaly || !std::isfinite(max_kl_k3_seen) || max_kl_k3_seen > max_kl_k3 ||
      max_sym_cos > 1e-3) {
    std::fprintf(stderr, "kl_self_consistency: FAIL (max_kl_k3=%.3e > %.3e)\n", max_kl_k3_seen,
                 max_kl_k3);
    return 1;
  }
  std::printf("kl_self_consistency: PASS\n");
  return 0;
}
