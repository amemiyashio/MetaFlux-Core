// Tokenwise cross-entropy against the unmodified, manifest-pinned llama API.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

struct Route { long target = 0, dispatched = 0, fallback = 0, cpu_retained = 0; };
static bool audit(struct ggml_tensor * node, bool ask, void * userdata) {
    if (node->op != GGML_OP_MUL_MAT || !node->src[0]) return false;
    const auto * w = node->src[0];
    // Under -ngl 28, layers blk.1..blk.27 are offloaded to GPU; blk.0 is retained
    // on CPU to preserve numerical stability, and output projection is also on CPU.
    const char * name = ggml_get_name(w);
    bool is_blk = name && std::string(name).rfind("blk.", 0) == 0 &&
                  ggml_is_quantized(w->type) && w->ne[2] == 1 && w->ne[3] == 1 &&
                  w->ne[0] % 256 == 0 && w->ne[1] % 128 == 0;
    if (ask) return is_blk;
    if (is_blk) {
        auto & route = *static_cast<Route *>(userdata);
        if (std::string(name).rfind("blk.0.", 0) == 0) {
            ++route.cpu_retained;
            return true;
        }
        ++route.target;
        const char * buffer = node->buffer ? ggml_backend_buffer_name(node->buffer) : "missing";
        if (std::string(buffer).find("MetaFlux") != std::string::npos) ++route.dispatched;
        else ++route.fallback;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 6) { std::cerr << "usage: serving_quality MODEL CORPUS TOKENS OUTPUT cpu|metaflux\n"; return 2; }
    bool gpu = std::string(argv[5]) == "metaflux";
    const char * client_dir = std::getenv("METAFLUX_CLIENT_DIR");
    if (client_dir) {
        ggml_backend_load_all_from_path(client_dir);
    }
    ggml_backend_load_all();
    if (!ggml_backend_reg_by_name("cpu")) {
        ggml_backend_load_all_from_path("tmp/build/llama.cpp-client/bin");
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {gpu ? ggml_backend_dev_by_name("MetaFlux0") : nullptr, nullptr};
    if (gpu && !devices[0]) { std::cerr << "MetaFlux0 unavailable\n"; return 1; }
    mp.n_gpu_layers = gpu ? 28 : 0;
    if (gpu) mp.devices = devices;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    std::ifstream corpus_file(argv[2]);
    std::string corpus((std::istreambuf_iterator<char>(corpus_file)), {});
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int size = -llama_tokenize(vocab, corpus.data(), (int) corpus.size(), nullptr, 0, true, false);
    if (size <= 0) return 1;
    std::vector<llama_token> tokens(size);
    size = llama_tokenize(vocab, corpus.data(), (int) corpus.size(), tokens.data(), size, true, false);
    if (size < 8704) { std::cerr << "quality corpus requires at least 8704 tokens\n"; return 1; }
    tokens.resize(8704);
    std::ifstream pinned(argv[3]);
    if (pinned.good()) {
        std::vector<llama_token> fixed;
        llama_token token;
        while (pinned >> token) fixed.push_back(token);
        if (fixed != tokens) { std::cerr << "pinned token sequence differs\n"; return 1; }
    } else {
        if (gpu) { std::cerr << "candidate requires pinned reference tokens\n"; return 1; }
        std::ofstream output(argv[3]);
        for (auto token : tokens) output << token << '\n';
        if (!output) return 1;
    }
    Route route;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.offload_kqv = gpu; cp.op_offload = gpu;
    if (gpu) { cp.cb_eval = audit; cp.cb_eval_user_data = &route; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<double> nll;
    std::vector<llama_token> predicted;
    int vocabulary_size = llama_vocab_n_tokens(vocab);
    for (size_t start = 0; start + 512 <= tokens.size(); start += 512) {
        std::cerr << "quality block " << start / 512 + 1 << "/" << tokens.size() / 512 << " started" << std::endl;
        llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = llama_batch_init(512, 0, 1);
        batch.n_tokens = 512;
        for (int i = 0; i < 512; ++i) {
            batch.token[i] = tokens[start + i]; batch.pos[i] = i;
            batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::cerr << "quality error: llama_decode failed at start=" << start << std::endl;
            return 1;
        }
        for (int i = 0; i < 511; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                std::cerr << "quality error: logits null at i=" << i << std::endl;
                return 1;
            }
            double maximum = -INFINITY;
            for (int j = 0; j < vocabulary_size; ++j) {
                if (!std::isfinite(logits[j])) {
                    std::cerr << "quality error: non-finite logit at i=" << i << " j=" << j << " val=" << logits[j] << std::endl;
                    return 1;
                }
                maximum = std::max(maximum, (double) logits[j]);
            }
            double sum = 0;
            for (int j = 0; j < vocabulary_size; ++j) sum += std::exp(logits[j] - maximum);
            auto token = tokens[start + i + 1];
            double value = maximum + std::log(sum) - logits[token];
            if (!std::isfinite(value) || value < 0) {
                std::cerr << "quality error: bad nll value=" << value << " at token=" << token << std::endl;
                return 1;
            }
            nll.push_back(value); predicted.push_back(token);
        }
        llama_batch_free(batch);
        std::cerr << "quality block " << start / 512 + 1 << " completed, predicted tokens=" << nll.size() << std::endl;
    }
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    std::ofstream output(argv[4]);
    output.precision(17);
    output << "{\"repo_nll\":[";
    for (size_t i = 0; i < nll.size(); ++i) output << (i ? "," : "") << nll[i];
    output << "],\"repo_predicted_tokens\":[";
    for (size_t i = 0; i < predicted.size(); ++i) output << (i ? "," : "") << predicted[i];
    output << "],\"repo_route\":{\"repo_target_ops\":" << route.target
           << ",\"repo_w4_dispatches\":" << route.dispatched
           << ",\"repo_fallbacks\":" << route.fallback
           << ",\"repo_cpu_retained_ops\":" << route.cpu_retained << "}}\n";
    return output ? 0 : 1;
}
