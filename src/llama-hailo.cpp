#include "llama-hailo.h"

#ifdef LLAMA_HAILO

#include "hailo/hailo_llm.hpp"

#include <cstring>
#include <vector>

struct llama_hailo {
    std::unique_ptr<hl::HailoLLM> llm;
    // the sequence as llama.cpp sees it after seq_rm edits; only meaningful while `edited`
    std::vector<int> virt;
    bool edited = false;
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

bool llama_hailo_seq_rm(llama_hailo * h, int32_t p0, int32_t p1) {
    auto & m = *h->llm;
    if (!h->edited) {
        h->virt = m.history();
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0 || (size_t) p1 > h->virt.size()) {
        p1 = (int32_t) h->virt.size();
    }
    if (p0 > p1) {
        return false;
    }
    h->virt.erase(h->virt.begin() + p0, h->virt.begin() + p1);
    h->edited = true;
    return true;
}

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
        // the sequence llama.cpp wants to continue: the device history, or the edited copy of it
        std::vector<int> want = h->edited ? h->virt : m.history();
        const size_t p0 = (size_t) pos[0];
        if (p0 > want.size()) {
            err = "position gap: the sequence holds " + std::to_string(want.size()) + " tokens, got pos " + std::to_string(p0);
            return false;
        }
        want.resize(p0);
        // roll the device back to the prefix it shares with the wanted sequence, then re-evaluate the rest
        const std::vector<int> & dev = m.history();
        size_t c = 0;
        while (c < dev.size() && c < want.size() && dev[c] == want[c]) {
            c++;
        }
        if (c < dev.size()) {
            m.rollback(c);
        }
        std::vector<int> toks(want.begin() + c, want.end());
        toks.insert(toks.end(), tokens, tokens + n);
        h->edited = false;
        h->virt.clear();
        const std::vector<float> & lg = m.eval(toks.data(), toks.size());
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

bool llama_hailo_seq_rm(llama_hailo *, int32_t, int32_t) {
    return false;
}

bool llama_hailo_eval(llama_hailo *, const int32_t *, const int32_t *, int, float *, std::string & err) {
    err = "llama.cpp was built without -DLLAMA_HAILO=ON";
    return false;
}

#endif
