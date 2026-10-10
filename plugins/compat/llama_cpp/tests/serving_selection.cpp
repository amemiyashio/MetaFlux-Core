// Real fixed-token client graph replay; no synthetic timing or model service.
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc != 7) { std::cerr << "usage: serving_selection MODEL TOKENS WORKLOAD UBATCH DECODE_TOKENS CONFIGURATION\n"; return 2; }
    const std::string workload = argv[3], configuration = argv[6];
    const int ubatch = std::atoi(argv[4]), decode_tokens = std::atoi(argv[5]);
    const char * backend = std::getenv("GGML_BACKEND_PATH"), * client = std::getenv("METAFLUX_CLIENT_DIR");
    if (!backend || !client || !std::getenv("MF_REPO_MEMORY_TIMING") ||
        !std::getenv("MF_METAFLUX_WEIGHTS") || std::string(std::getenv("MF_METAFLUX_WEIGHTS")) != "w4" ||
        !std::getenv("MF_METAFLUX_ASYNC") || std::string(std::getenv("MF_METAFLUX_ASYNC")) != "0" ||
        (ubatch != 64 && ubatch != 128) || decode_tokens != 256 ||
        configuration != "ubatch-" + std::to_string(ubatch) ||
        (workload != "client-prefill" && workload != "client-decode")) return 2;
    std::ifstream input(argv[2]);
    std::vector<llama_token> tokens;
    llama_token token;
    while (input >> token) tokens.push_back(token);
    if (tokens.size() < 512) return 2;
    ggml_backend_load_all_from_path(client);
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("MetaFlux0"), nullptr};
    if (!devices[0]) return 1;
    void * module = dlopen(backend, RTLD_NOW | RTLD_NOLOAD);
    using Snapshot = void (*)(uint64_t *);
    auto snapshot = module ? reinterpret_cast<Snapshot>(dlsym(module, "mf_repo_measurement_snapshot")) : nullptr;
    if (!snapshot) { std::cerr << "backend timing probe missing\n"; return 1; }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 28; mp.devices = devices; mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = ubatch;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.offload_kqv = cp.op_offload = true;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 1; }
    const auto decode = [&](int first, int count) {
        auto batch = llama_batch_init(count, 0, 1);
        batch.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            batch.token[i] = tokens[first + i]; batch.pos[i] = first + i;
            batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = i == count - 1;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        llama_synchronize(ctx);
        return rc;
    };
    // Warm the actual loaded graph before sampling. Decode measures 256 fixed
    // tokens after a 128-token prompt; prefill measures the same 512 input tokens.
    int rc = decode(0, 128);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!rc && workload == "client-decode") rc = decode(0, 128);
    uint64_t before[2], after[2];
    snapshot(before);
    const uint64_t started = now_ns();
    if (!rc && workload == "client-prefill") rc = decode(0, 512);
    if (!rc && workload == "client-decode") {
        for (int i = 128; i < 128 + decode_tokens && !rc; ++i) rc = decode(i, 1);
    }
    const uint64_t elapsed = now_ns() - started;
    snapshot(after);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) rc = 1;
    if (!rc) for (int i = 0; i < llama_vocab_n_tokens(llama_model_get_vocab(model)); ++i) if (!std::isfinite(logits[i])) { rc = 1; break; }
    llama_free(ctx); llama_model_free(model); llama_backend_free(); dlclose(module);
    if (rc || after[0] < before[0] || after[1] <= before[1] || elapsed < after[0] - before[0] + after[1] - before[1]) return 1;
    std::cout << "MF_REPO_SELECTION {\"repo_elapsed_ns\":" << elapsed
              << ",\"repo_transfer_ns\":" << after[0] - before[0]
              << ",\"repo_submit_to_fence_ns\":" << after[1] - before[1]
              << ",\"repo_configuration_id\":\"" << configuration
              << "\",\"repo_workload_id\":\"" << workload
              << "\",\"repo_microbatch\":" << ubatch
              << ",\"repo_workload_tokens\":" << (workload == "client-prefill" ? 512 : decode_tokens)
              << ",\"repo_timing_scope\":\"metaflux-buffer-copy-and-synchronous-queue\"}\n";
    return 0;
}
