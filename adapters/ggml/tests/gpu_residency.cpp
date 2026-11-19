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
#include <map>
#include <dlfcn.h>

struct Counts { long gpu=0,cpu=0; };
struct Route {
    std::map<std::string,Counts> ops,weights,cpu_gathers;
    const ggml_tensor *(*last_gpu_node)()=nullptr;
};
static bool audit(struct ggml_tensor *node,bool ask,void *userdata) {
    if (ask) return true;
    auto &route=*static_cast<Route *>(userdata);
    const bool gpu=route.last_gpu_node && route.last_gpu_node()==node;
    auto &op=route.ops[ggml_op_name(node->op)];
    if (gpu) ++op.gpu;else ++op.cpu;
    if (node->op==GGML_OP_MUL_MAT && node->src[0]) {
        auto &w=route.weights[node->src[0]->name];
        if (gpu) ++w.gpu;else ++w.cpu;
    }
    if (!gpu && node->op==GGML_OP_GET_ROWS && node->src[0])
        ++route.cpu_gathers[std::string(node->name)+" <- "+node->src[0]->name].cpu;
    return true;
}
static void write_counts(std::ofstream &out,const std::map<std::string,Counts> &counts) {
    out << "{";
    bool first=true;
    for (const auto &item:counts) {
        out << (first?"":",") << "\"" << item.first << "\":{\"gpu\":"
            << item.second.gpu << ",\"cpu\":" << item.second.cpu << "}";
        first=false;
    }
    out << "}";
}

int main(int argc, char ** argv) {
    if (argc != 6) { std::cerr << "usage: serving_quality MODEL CORPUS TOKENS OUTPUT cpu|metaflux\n"; return 2; }
    bool gpu = std::string(argv[5]) == "metaflux";
    const char *seq_setting=std::getenv("MF_REPO_AUDIT_SEQUENCES");
    const int sequences=seq_setting?std::stoi(seq_setting):1;
    const bool serial_audit=std::getenv("MF_REPO_AUDIT_SERIAL")!=nullptr;
    if (sequences!=1 && ((sequences!=4 && sequences!=8 && sequences!=16) || !gpu)) return 2;
    const char *final_setting=std::getenv("MF_REPO_FINAL_ROWS");
    const int final_rows=final_setting?std::stoi(final_setting):sequences;
    if (final_rows<1 || final_rows>sequences) return 2;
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
    mp.use_extra_bufts = false;
    ggml_backend_dev_t devices[] = {gpu ? ggml_backend_dev_by_name("MetaFlux0") : nullptr, nullptr};
    if (gpu && !devices[0]) { std::cerr << "MetaFlux0 unavailable\n"; return 1; }
    mp.n_gpu_layers = gpu ? 99 : 0;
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
    if (gpu) {
        const char *module_path=std::getenv("GGML_BACKEND_PATH");
        void *module=module_path?dlopen(module_path,RTLD_NOW|RTLD_LOCAL):nullptr;
        route.last_gpu_node=module?(const ggml_tensor *(*)())dlsym(module,"mf_repo_last_gpu_node"):nullptr;
        if (!route.last_gpu_node) { std::cerr << "GPU route audit symbol missing\n";return 1; }
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 128;
    if (std::getenv("MF_REPO_AUDIT_PREFILL64")) cp.n_ubatch = 64;
    cp.n_seq_max=sequences;cp.kv_unified=true;
    if (sequences>1) cp.n_ctx=4096;
    cp.n_threads = cp.n_threads_batch = gpu ? 1 : 8;
    cp.offload_kqv = gpu; cp.op_offload = gpu;
    if (gpu) { cp.cb_eval = audit; cp.cb_eval_user_data = &route; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<double> nll;
    std::vector<llama_token> predicted;
    int vocabulary_size = llama_vocab_n_tokens(vocab);
    const char *block_limit=std::getenv("MF_REPO_QUALITY_BLOCKS");
    const size_t blocks=block_limit?std::stoul(block_limit):17;
    if (!blocks || blocks>17 || (sequences>1 && blocks!=1)) return 2;
    for (size_t start = 0; start < blocks*512; start += 512) {
        std::cerr << "quality block " << start / 512 + 1 << "/" << tokens.size() / 512 << " started" << std::endl;
        llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = llama_batch_init(512, 0, 1);
        batch.n_tokens = 512;
        for (int i = 0; i < 512; ++i) {
            batch.token[i] = tokens[start + i]; batch.pos[i] = i%(512/sequences);
            batch.n_seq_id[i] = 1; batch.seq_id[i][0] = i/(512/sequences); batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::cerr << "quality error: llama_decode failed at start=" << start << std::endl;
            return 1;
        }
        for (int i = 0; i < 511; ++i) {
            if ((i+1)%(512/sequences)==0) continue;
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
    if (sequences>1) {
        std::ofstream final_logits;
        if (const char *path=std::getenv("MF_REPO_FINAL_LOGITS"))
            final_logits.open(path,std::ios::binary);
        const int prefix=512/sequences;
        const int batch_rows=serial_audit?1:final_rows;
        auto batch=llama_batch_init(batch_rows,0,1);batch.n_tokens=batch_rows;
        for (int first=0;first<final_rows;first+=batch_rows) {
            for (int row=0;row<batch_rows;++row) {
                const int sequence=first+row;
                batch.token[row]=tokens[(sequence+1)*prefix];batch.pos[row]=prefix;
                batch.n_seq_id[row]=1;batch.seq_id[row][0]=sequence;batch.logits[row]=1;
            }
            if (llama_decode(ctx,batch)!=0) return 1;
            for (int row=0;row<batch_rows;++row) {
                const float *logits=llama_get_logits_ith(ctx,row);
                if (!logits) return 1;
                for (int col=0;col<vocabulary_size;++col) if (!std::isfinite(logits[col])) return 1;
                if (final_logits.is_open())
                    final_logits.write(reinterpret_cast<const char *>(logits),vocabulary_size*sizeof(float));
            }
        }
        llama_batch_free(batch);
        if (std::getenv("MF_REPO_FINAL_LOGITS") && !final_logits) return 1;
    }
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    std::ofstream output(argv[4]);
    output.precision(17);
    output << "{\"repo_nll\":[";
    for (size_t i = 0; i < nll.size(); ++i) output << (i ? "," : "") << nll[i];
    output << "],\"repo_predicted_tokens\":[";
    for (size_t i = 0; i < predicted.size(); ++i) output << (i ? "," : "") << predicted[i];
    output << "],\"repo_ops\":";
    write_counts(output,route.ops);
    output << ",\"repo_weights\":";
    write_counts(output,route.weights);
    output << ",\"repo_cpu_gathers\":";
    write_counts(output,route.cpu_gathers);
    output << ",\"repo_audit_sequences\":" << sequences;
    output << ",\"repo_audit_serial\":" << (serial_audit?"true":"false");
    output << "}\n";
    return output ? 0 : 1;
}
