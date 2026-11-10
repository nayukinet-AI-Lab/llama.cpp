// hailo_llm.hpp — drive a Hailo-10H LLM HEF (…__prefill / …__tbt) directly from the host.
//
// Header-only PoC library. Pre-processing (embeddings / attention mask / RoPE) is a port of
// hailort v5.3.0 hailort/hailort_server/genai/llm/pre_process.cpp (LLM path only: no mRoPE / deepstack).
// The KV cache lives on the device; this class tracks the token history and the position.
#pragma once

#include "hailo/hailort.hpp"
#include "hailo/infer_model.hpp"
#include "hailo/vdevice.hpp"
#include "hailo/hef.hpp"
#include "nlohmann/json.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace hl {

struct Error : std::runtime_error {
    int status;
    Error(const std::string & msg, int st) : std::runtime_error(msg + " (status=" + std::to_string(st) + ")"), status(st) {}
};

inline void check(hailo_status st, const char * msg) {
    if (st != HAILO_SUCCESS) throw Error(msg, (int)st);
}

template <typename T>
inline T unwrap(hailort::Expected<T> && e, const char * msg) {
    if (!e) throw Error(msg, (int)e.status());
    return e.release();
}

inline bool has_suffix(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// ---------------------------------------------------------------------------
// One network group (prefill or tbt)
// ---------------------------------------------------------------------------
struct Net {
    std::shared_ptr<hailort::InferModel> model;
    hailort::ConfiguredInferModel        configured;
    std::map<std::string, std::vector<uint8_t>> in_bufs;
    std::vector<float>                   logits;   // all outputs concatenated (dequantized to float32)
    std::string name_emb, name_mask, name_qcos, name_qsin, name_kcos, name_ksin;
    uint32_t    n_tokens = 0;                      // tokens per frame (96 for prefill, 1 for tbt)

    void init(std::shared_ptr<hailort::VDevice> & vdev, const std::string & hef_path, const std::string & ng_name) {
        model = unwrap(vdev->create_infer_model(hef_path, ng_name), "create_infer_model");
        model->set_enable_kv_cache(true);
        for (auto in : model->inputs()) {
            const auto & n = in.name();
            if      (has_suffix(n, "input_layer1")) name_emb  = n;
            else if (has_suffix(n, "input_layer2")) name_mask = n;
            else if (has_suffix(n, "input_layer3")) name_qcos = n;
            else if (has_suffix(n, "input_layer4")) name_qsin = n;
            else if (has_suffix(n, "input_layer5")) name_kcos = n;
            else if (has_suffix(n, "input_layer6")) name_ksin = n;
            if (n == name_qcos || n == name_qsin || n == name_kcos || n == name_ksin) {
                in.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);   // same as hailort_server
            }
        }
        size_t out_total = 0;
        for (auto out : model->outputs()) {
            out.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);       // dequantize in HailoRT
            out_total += out.get_frame_size();
        }
        for (auto & in : model->inputs()) in_bufs[in.name()].assign(in.get_frame_size(), 0);
        logits.assign(out_total / sizeof(float), 0.0f);
        n_tokens = model->input(name_emb)->shape().width;
    }

    void configure() { configured = unwrap(model->configure(), "configure"); }

    void run() {
        std::map<std::string, hailort::MemoryView> views;
        for (auto & kv : in_bufs) views.emplace(kv.first, hailort::MemoryView(kv.second.data(), kv.second.size()));
        uint8_t * out_ptr = reinterpret_cast<uint8_t *>(logits.data());
        for (auto & out : model->outputs()) {
            views.emplace(out.name(), hailort::MemoryView(out_ptr, out.get_frame_size()));
            out_ptr += out.get_frame_size();
        }
        auto bindings = unwrap(configured.create_bindings(views), "create_bindings");
        check(configured.run(bindings, std::chrono::milliseconds(30000)), "run");
    }
};

// ---------------------------------------------------------------------------
// Pre-processing state (port of LLMPreProcess)
// ---------------------------------------------------------------------------
struct PreProcess {
    uint32_t kv_cache_size  = 2048;
    uint32_t n_q_heads      = 12;
    uint32_t n_kv_heads     = 2;
    uint32_t prefill_tokens = 96;
    uint32_t n_embd         = 0;
    uint8_t  mask_one       = 0;           // quantized value of 1.0 for the attention-mask input

    std::vector<float>    theta;
    std::vector<uint16_t> emb_cache;       // [prefill_tokens][n_embd]: the newest rows at the bottom
    std::vector<uint32_t> pos_ids;         // [prefill_tokens]: the newest at the end
    size_t   cache_usage = 0;
    uint32_t timestamp   = 0;

    void init(uint32_t n_embd_, std::vector<float> theta_, uint8_t mask_one_, uint32_t qh, uint32_t kvh) {
        n_embd = n_embd_; theta = std::move(theta_); mask_one = mask_one_; n_q_heads = qh; n_kv_heads = kvh;
        emb_cache.assign((size_t)prefill_tokens * n_embd, 0);
        pos_ids.assign(prefill_tokens, 0);
    }

    void reset() { cache_usage = 0; timestamp = 0; }

    void push_tokens(const std::vector<const uint16_t *> & rows) {
        const size_t n = rows.size(), head = prefill_tokens - n;
        std::memmove(emb_cache.data(), emb_cache.data() + n * n_embd, head * n_embd * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++) std::memcpy(emb_cache.data() + (head + i) * n_embd, rows[i], n_embd * sizeof(uint16_t));
        cache_usage += n;
        std::memmove(pos_ids.data(), pos_ids.data() + n, head * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) pos_ids[head + i] = timestamp++;
    }

    void fill_embeddings(Net & net, uint32_t rows) {
        std::memcpy(net.in_bufs[net.name_emb].data(), emb_cache.data() + (size_t)(prefill_tokens - rows) * n_embd,
                    (size_t)rows * n_embd * sizeof(uint16_t));
    }

    void fill_mask(Net & net, int rows_in) {
        auto & buf = net.in_bufs[net.name_mask];
        const int usage = (int)std::min<size_t>(cache_usage, kv_cache_size);
        const int b1 = std::max(rows_in - usage, 0), b2 = std::min(usage, rows_in);
        const int rows = b1 + b2, cols = (int)kv_cache_size, stride = cols * (int)n_q_heads;
        if ((size_t)rows * stride != buf.size()) throw Error("mask size mismatch", -1);
        for (int r = 0; r < rows; r++) {
            uint8_t * row = buf.data() + (size_t)r * stride;
            if (r < b1) {
                std::memset(row, mask_one, cols);
            } else {
                const int i = r - b1, unused = cols - usage, used_prev = usage - b2;
                std::memset(row, 0, unused);
                std::memset(row + unused, mask_one, used_prev);
                uint8_t * self = row + unused + used_prev;
                for (int c = 0; c < b2; c++) self[c] = (c <= i) ? mask_one : 0;
            }
            for (uint32_t g = 1; g < n_q_heads; g++) std::memcpy(row + (size_t)g * cols, row, cols);
        }
    }

    void fill_rope(Net & net, int rows_in) {
        const int hd = (int)theta.size();
        std::vector<float> cosv((size_t)rows_in * hd), sinv((size_t)rows_in * hd);
        for (int k = 0; k < rows_in; k++) {
            const int src = (rows_in == 1) ? (int)prefill_tokens - 1 : k;
            const float pos = (float)pos_ids[src];
            for (int c = 0; c < hd; c++) {
                const float a = theta[c] * pos;
                cosv[(size_t)k * hd + c] = std::cos(a);
                sinv[(size_t)k * hd + c] = std::sin(a);
            }
        }
        auto tile = [&](const std::string & name, const std::vector<float> & src, uint32_t groups) {
            auto & buf = net.in_bufs[name];
            if ((size_t)rows_in * groups * hd * sizeof(float) != buf.size()) throw Error("rope size mismatch", -1);
            float * dst = reinterpret_cast<float *>(buf.data());
            for (int k = 0; k < rows_in; k++)
                for (uint32_t g = 0; g < groups; g++)
                    std::memcpy(dst + ((size_t)k * groups + g) * hd, src.data() + (size_t)k * hd, hd * sizeof(float));
        };
        tile(net.name_qcos, cosv, n_q_heads);  tile(net.name_qsin, sinv, n_q_heads);
        tile(net.name_kcos, cosv, n_kv_heads); tile(net.name_ksin, sinv, n_kv_heads);
    }

    void prepare(Net & net, const std::vector<const uint16_t *> & rows) {
        push_tokens(rows);
        fill_embeddings(net, net.n_tokens);
        fill_mask(net, (int)net.n_tokens);
        fill_rope(net, (int)net.n_tokens);
    }
};

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------
class HailoLLM {
public:
    bool allow_overflow = false;   // experiments only: evaluate past the on-device KV size

    // group_id: VDevice group id; "" -> HailoRT default (or $HAILO_LLM_GROUP_ID if set)
    explicit HailoLLM(const std::string & hef_path, const std::string & group_id = "") {
        using namespace hailort;
        std::vector<std::string> ng_names;
        load_resources(hef_path, ng_names);

        std::string gid = group_id;
        if (gid.empty()) { const char * e = getenv("HAILO_LLM_GROUP_ID"); if (e) gid = e; }
        hailo_vdevice_params_t vparams;
        check(hailo_init_vdevice_params(&vparams), "hailo_init_vdevice_params");
        if (!gid.empty()) vparams.group_id = gid.c_str();
        vdev_ = unwrap(VDevice::create_shared(vparams), "VDevice::create_shared");

        std::string prefill_name, tbt_name;
        for (auto & n : ng_names) {
            if (has_suffix(n, "__prefill")) prefill_name = n;
            if (has_suffix(n, "__tbt"))     tbt_name = n;
        }
        // one network group at a time: HailoRT reads the whole HEF per create_infer_model(path)
        prefill_.init(vdev_, hef_path, prefill_name);
        prefill_.configure();
        tbt_.init(vdev_, hef_path, tbt_name);
        tbt_.configure();

        n_embd_ = prefill_.model->input(prefill_.name_emb)->shape().features;
        const int hd = (int)theta_.size();
        auto mq = prefill_.model->input(prefill_.name_mask)->get_quant_infos().at(0);
        const float mq_val = std::round(1.0f / mq.qp_scale + mq.qp_zp);
        const uint8_t mask_one = (uint8_t)std::min(255.0f, std::max(0.0f, mq_val));
        const uint32_t qh  = prefill_.model->input(prefill_.name_qcos)->shape().features / hd;
        const uint32_t kvh = prefill_.model->input(prefill_.name_kcos)->shape().features / hd;
        pp_.kv_cache_size  = prefill_.model->input(prefill_.name_mask)->shape().features / qh;
        pp_.prefill_tokens = prefill_.n_tokens;
        pp_.init(n_embd_, theta_, mask_one, qh, kvh);
        n_vocab_ = prefill_.logits.size();
        check(prefill_.configured.init_cache(0), "init_cache");
    }

    // External resources live inside the 2.36 GB HEF and can only be read from an in-memory HEF, which
    // peaks at ~5 GB RSS. Extract them once into ~/.cache/hailo-llm-poc/<size>-<mtime>/ and reuse.
    void load_resources(const std::string & hef_path, std::vector<std::string> & ng_names) {
        using namespace hailort;
        struct stat st;
        if (stat(hef_path.c_str(), &st) != 0) throw Error("cannot stat " + hef_path, -1);
        const char * home = getenv("HOME");
        std::string dir = std::string(home ? home : ".") + "/.cache/hailo-llm-poc/" +
                          std::to_string((long long)st.st_size) + "-" + std::to_string((long long)st.st_mtime);
        auto slurp = [](const std::string & p, std::vector<uint8_t> & out) {
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) return false;
            fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
            out.resize(sz);
            bool ok = fread(out.data(), 1, sz, f) == sz;
            fclose(f);
            return ok;
        };
        auto dump = [](const std::string & p, const void * d, size_t n) {
            FILE * f = fopen(p.c_str(), "wb");
            if (!f) throw Error("cannot write " + p, -1);
            fwrite(d, 1, n, f); fclose(f);
        };
        std::vector<uint8_t> th, cfg, names;
        std::vector<uint8_t> emb;   // only filled on the first (extracting) run
        if (!(access((dir + "/embeddings.bin").c_str(), R_OK) == 0 && slurp(dir + "/rope_theta_data.bin", th) &&
              slurp(dir + "/hailo-config.json", cfg) && slurp(dir + "/names.txt", names))) {
            std::vector<uint8_t> raw;
            {
                FILE * f = fopen(hef_path.c_str(), "rb");
                if (!f) throw Error("cannot open " + hef_path, -1);
                fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
                raw.resize(sz);
                if (fread(raw.data(), 1, sz, f) != sz) { fclose(f); throw Error("short read", -1); }
                fclose(f);
            }
            auto hef = unwrap(Hef::create(MemoryView(raw.data(), raw.size())), "Hef::create");
            std::string nm;
            for (auto & n : hef.get_network_groups_names()) nm += n + "\n";
            auto g = [&](const char * k, std::vector<uint8_t> & o) {
                auto v = unwrap(hef.get_external_resources(k), k);
                o.assign(v.data(), v.data() + v.size());
            };
            g("embeddings.bin", emb); g("rope_theta_data.bin", th); g("hailo-config.json", cfg);
            names.assign(nm.begin(), nm.end());
            raw.clear(); raw.shrink_to_fit();
            std::string cmd = "mkdir -p '" + dir + "'";
            if (system(cmd.c_str()) != 0) throw Error("mkdir " + dir, -1);
            dump(dir + "/embeddings.bin", emb.data(), emb.size());
            dump(dir + "/rope_theta_data.bin", th.data(), th.size());
            dump(dir + "/hailo-config.json", cfg.data(), cfg.size());
            dump(dir + "/names.txt", names.data(), names.size());
        }
        { size_t p = 0, q; std::string t(names.begin(), names.end());
          while ((q = t.find('\n', p)) != std::string::npos) { if (q > p) ng_names.push_back(t.substr(p, q - p)); p = q + 1; } }
        emb.clear(); emb.shrink_to_fit();
        {   // the embedding table is mmapped read-only: its pages are shared page cache, evictable
            int fd = open((dir + "/embeddings.bin").c_str(), O_RDONLY);
            if (fd < 0) throw Error("open embeddings.bin", -1);
            struct stat es; fstat(fd, &es);
            void * p = mmap(nullptr, es.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (p == MAP_FAILED) throw Error("mmap embeddings.bin", -1);
            emb_ptr_ = (const uint16_t *)p; emb_bytes_ = es.st_size;
        }
        theta_.resize(th.size() / sizeof(float));
        std::memcpy(theta_.data(), th.data(), th.size());
        auto j = nlohmann::json::parse(std::string((const char *)cfg.data(), cfg.size()));
        for (auto & id : j["stop_token_id"]) stop_ids_.push_back(id.get<int>());
        model_name_ = j.value("model_name", "?");
    }

    const std::string & model_name() const { return model_name_; }
    const std::vector<int> & stop_ids() const { return stop_ids_; }
    size_t n_ctx()   const { return pp_.kv_cache_size; }
    size_t n_past()  const { return history_.size(); }
    size_t n_vocab() const { return n_vocab_; }
    size_t n_embd()  const { return n_embd_; }
    const std::vector<int> & history() const { return history_; }
    const std::vector<float> & logits() const { return *last_logits_; }

    void clear() {
        check(prefill_.configured.init_cache(0), "init_cache");
        pp_.reset();
        history_.clear();
    }

    // Truncate the sequence to its first p tokens (device KV offset + host pre-process state).
    // Only valid while n_past() <= n_ctx().
    void rollback(size_t p) {
        if (p > history_.size()) throw Error("rollback past the end", -1);
        if (p == history_.size()) return;
        if (history_.size() > n_ctx()) throw Error("rollback after overflow is not supported", -1);
        if (p == 0) { clear(); return; }
        const int32_t delta = (int32_t)(history_.size() - p);
        check(prefill_.configured.update_cache_offset(-delta), "update_cache_offset(rollback)");
        history_.resize(p);
        pp_.cache_usage = p;
        pp_.timestamp   = (uint32_t)p;
        // The prefill graph re-feeds the previous (stale) rows of the rolling buffer, so they must
        // hold the real tokens/positions preceding p.
        const size_t R = pp_.prefill_tokens;
        for (size_t r = 0; r < R; r++) {
            const long idx = (long)p - (long)R + (long)r;
            uint16_t * dst = pp_.emb_cache.data() + r * n_embd_;
            if (idx >= 0) {
                std::memcpy(dst, emb_row(history_[idx]), n_embd_ * sizeof(uint16_t));
                pp_.pos_ids[r] = (uint32_t)idx;
            } else {
                std::memset(dst, 0, n_embd_ * sizeof(uint16_t));
                pp_.pos_ids[r] = 0;
            }
        }
    }

    // Append tokens; returns the logits of the last one. n == 1 uses the tbt graph, otherwise prefill
    // chunks (remainder first, then full chunks — same order as the official server).
    const std::vector<float> & eval(const int * toks, size_t n) {
        if (n == 0) throw Error("empty eval", -1);
        if (!allow_overflow && history_.size() + n > n_ctx()) throw Error("context overflow", -1);
        if (n == 1) {
            step(tbt_, toks, 1);
            last_logits_ = &tbt_.logits;
        } else {
            const size_t chunk = pp_.prefill_tokens, rem = n % chunk;
            size_t off = 0;
            while (off < n) {
                const size_t m = (off == 0 && rem > 0) ? rem : chunk;
                step(prefill_, toks + off, m);
                off += m;
            }
            last_logits_ = &prefill_.logits;
        }
        return *last_logits_;
    }
    const std::vector<float> & eval(const std::vector<int> & t) { return eval(t.data(), t.size()); }

private:
    const uint16_t * emb_row(int tok) const { return emb_ptr_ + (size_t)tok * n_embd_; }

    void step(Net & net, const int * toks, size_t m) {
        std::vector<const uint16_t *> rows;
        rows.reserve(m);
        for (size_t i = 0; i < m; i++) rows.push_back(emb_row(toks[i]));
        pp_.prepare(net, rows);
        check(net.configured.update_cache_offset((int32_t)m), "update_cache_offset");
        net.run();
        history_.insert(history_.end(), toks, toks + m);
    }

    std::shared_ptr<hailort::VDevice> vdev_;
    Net prefill_, tbt_;
    PreProcess pp_;
    const uint16_t * emb_ptr_ = nullptr;
    size_t emb_bytes_ = 0;
    std::vector<float> theta_;
    std::vector<int> stop_ids_;
    std::vector<int> history_;
    const std::vector<float> * last_logits_ = nullptr;
    std::string model_name_;
    size_t n_embd_ = 0, n_vocab_ = 0;
};

inline int argmax(const std::vector<float> & v) {
    return (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace hl
