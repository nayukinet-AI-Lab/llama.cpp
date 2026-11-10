#include "llama-hailo.h"

#ifdef LLAMA_HAILO

#include "hailo/hailo_llm.hpp"

#include <cstring>

struct llama_hailo {
    std::unique_ptr<hl::HailoLLM> llm;
};

std::shared_ptr<llama_hailo> llama_hailo_init(const std::string & hef_path, std::string & err) {
    try {
        auto h = std::make_shared<llama_hailo>();
        h->llm = std::make_unique<hl::HailoLLM>(hef_path);
        return h;
    } catch (const std::exception & e) {
        err = e.what();
        return nullptr;
    }
}

uint32_t llama_hailo_n_ctx  (const llama_hailo * h) { return (uint32_t) h->llm->n_ctx(); }
uint32_t llama_hailo_n_vocab(const llama_hailo * h) { return (uint32_t) h->llm->n_vocab(); }
uint32_t llama_hailo_n_embd (const llama_hailo * h) { return (uint32_t) h->llm->n_embd(); }
uint32_t llama_hailo_n_past (const llama_hailo * h) { return (uint32_t) h->llm->n_past(); }

bool llama_hailo_eval(llama_hailo * h, const int32_t * tokens, const int32_t * pos, int n, float * logits_out, std::string & err) {
    try {
        auto & m = *h->llm;
        if (n <= 0) {
            return true;
        }
        for (int i = 1; i < n; i++) {
            if (pos[i] != pos[0] + i) {
                err = "non-consecutive positions in a ubatch";
                return false;
            }
        }
        const size_t p0 = (size_t) pos[0];
        if (p0 > m.n_past()) {
            err = "position gap: the device holds " + std::to_string(m.n_past()) + " tokens, got pos " + std::to_string(p0);
            return false;
        }
        if (p0 < m.n_past()) {
            m.rollback(p0);
        }
        const std::vector<float> & lg = m.eval(tokens, (size_t) n);
        std::memcpy(logits_out, lg.data(), lg.size() * sizeof(float));
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

#else // !LLAMA_HAILO

struct llama_hailo {};

std::shared_ptr<llama_hailo> llama_hailo_init(const std::string &, std::string & err) {
    err = "llama.cpp was built without -DLLAMA_HAILO=ON";
    return nullptr;
}

uint32_t llama_hailo_n_ctx  (const llama_hailo *) { return 0; }
uint32_t llama_hailo_n_vocab(const llama_hailo *) { return 0; }
uint32_t llama_hailo_n_embd (const llama_hailo *) { return 0; }
uint32_t llama_hailo_n_past (const llama_hailo *) { return 0; }

bool llama_hailo_eval(llama_hailo *, const int32_t *, const int32_t *, int, float *, std::string & err) {
    err = "llama.cpp was built without -DLLAMA_HAILO=ON";
    return false;
}

#endif
