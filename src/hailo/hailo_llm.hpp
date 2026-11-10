// hailo_llm.hpp — drive a Hailo-10H LLM HEF (…__prefill / …__tbt) directly from the host.
//
// Header-only PoC library. Pre-processing (embeddings / attention mask / RoPE) is a port of
// hailort v5.5.0 hailort/hailort_server/genai/llm/pre_process.cpp (text only: no mRoPE sections / deepstack /
// image tokens). It handles both the flat single-group description of 5.3.0-era HEFs (Qwen2.5) and the 5.5.0
// description: several attention groups (global + sliding window), per-layer inputs, packed (codebook) embeddings.
// The pure parts live in hl_pre.hpp and are unit-tested offline (preproc_test.cpp).
// The KV cache lives on the device; this class tracks the token history and the position.
#pragma once

#include "hailo/hailort.hpp"
#include "hailo/infer_model.hpp"
#include "hailo/vdevice.hpp"
#include "hailo/hef.hpp"
#include "nlohmann/json.hpp"
#include "hl_pre.hpp"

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
struct GroupLayers {                         // the layers of one attention group in one network
    std::string mask, qcos, qsin, kcos, ksin;
    hailo_format_type_t mask_type = HAILO_FORMAT_TYPE_UINT8;
    uint16_t attended = 0, masked = 0;       // quantized values of 1.0 / 0.0 for this mask layer
};

struct Net {
    std::shared_ptr<hailort::InferModel> model;
    hailort::ConfiguredInferModel        configured;
    std::map<std::string, std::vector<uint8_t>> in_bufs;
    std::vector<float>                   logits;   // all outputs concatenated (dequantized to float32)
    std::string name_emb, name_ple;                // token embeddings / per-layer inputs layers
    std::vector<GroupLayers> gl;                   // per attention group
    uint32_t    n_tokens = 0;                      // tokens per frame (96 for prefill, 1 for tbt)

    static std::string find_layer(hailort::InferModel & m, const std::string & suffix) {
        if (suffix.empty()) throw Error("empty layer suffix", -1);
        for (auto & in : m.inputs()) if (has_suffix(in.name(), suffix)) return in.name();
        throw Error("no input layer with suffix " + suffix, -1);
    }

    void init(std::shared_ptr<hailort::VDevice> & vdev, const std::string & hef_path, const std::string & ng_name,
              const hl::Config & cfg, const std::vector<hl::AttentionGroup> & groups) {
        model = unwrap(vdev->create_infer_model(hef_path, ng_name), "create_infer_model");
        model->set_enable_kv_cache(true);
        name_emb = find_layer(*model, cfg.tokens.input_suffix);
        if (cfg.per_layer) name_ple = find_layer(*model, cfg.per_layer->input_suffix);
        gl.clear();
        for (auto & g : groups) {
            GroupLayers l;
            l.mask = find_layer(*model, g.sfx_mask);
            l.qcos = find_layer(*model, g.sfx_qcos); l.qsin = find_layer(*model, g.sfx_qsin);
            l.kcos = find_layer(*model, g.sfx_kcos); l.ksin = find_layer(*model, g.sfx_ksin);
            for (auto * n : {&l.qcos, &l.qsin, &l.kcos, &l.ksin})
                unwrap(model->input(*n), "input").set_format_type(HAILO_FORMAT_TYPE_FLOAT32);   // same as hailort_server
            auto mi = unwrap(model->input(l.mask), "mask input");
            l.mask_type = mi.format().type;
            if (l.mask_type != HAILO_FORMAT_TYPE_UINT8 && l.mask_type != HAILO_FORMAT_TYPE_UINT16)
                throw Error("unsupported attention mask element type", -1);
            const auto qi = mi.get_quant_infos();
            if (qi.size() != 1) throw Error("mask layer needs exactly one quant info", -1);
            auto quant = [&](float v) {      // saturate to the element range
                const float q = std::round(v / qi[0].qp_scale + qi[0].qp_zp);
                const float mx = l.mask_type == HAILO_FORMAT_TYPE_UINT16 ? 65535.0f : 255.0f;
                return (uint16_t)std::min(mx, std::max(0.0f, q));
            };
            l.attended = quant(1.0f); l.masked = quant(0.0f);
            if (l.attended == l.masked) throw Error("mask layer quantizes attended and masked to the same code", -1);
            gl.push_back(l);
        }
        for (auto in : model->inputs()) {
            if (in.name() == name_emb || (!name_ple.empty() && in.name() == name_ple)) {
                if (in.format().type != HAILO_FORMAT_TYPE_UINT16) throw Error("embedding layers must be uint16", -1);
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
// A (read-only, mmapped) embedding table: plain uint16 rows or packed codes + codebook
// ---------------------------------------------------------------------------
struct TableData {
    hl::EmbeddingTable t;
    const uint8_t * data = nullptr, * book = nullptr;
    size_t data_bytes = 0, book_bytes = 0, rows = 0, cols = 0;

    static const uint8_t * map_file(const std::string & path, size_t & bytes) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw Error("open " + path, -1);
        struct stat st; fstat(fd, &st);
        void * p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);   // shared page cache: evictable
        close(fd);
        if (p == MAP_FAILED) throw Error("mmap " + path, -1);
        bytes = st.st_size;
        return (const uint8_t *)p;
    }
    void open_table(const hl::EmbeddingTable & table, const std::string & dir, size_t cols_) {
        t = table; cols = cols_;
        data = map_file(dir + "/" + hl_file(t.resource), data_bytes);
        if (t.packed()) {
            book = map_file(dir + "/" + hl_file(t.codebook_resource), book_bytes);
            rows = hl::packed_rows(t, data_bytes, book_bytes, cols);
        } else {
            if (!data_bytes || data_bytes % (cols * 2)) throw Error("embedding table " + t.resource + ": size is not a multiple of a row", -1);
            rows = data_bytes / (cols * 2);
        }
    }
    static std::string hl_file(std::string n) { for (auto & c : n) if (c == '/') c = '_'; return n; }

    // copies row `r` (cols uint16 values) to out
    void read_row(size_t r, uint16_t * out) const {
        if (r >= rows) throw Error("embedding row out of range", -1);
        if (t.packed()) hl::decode_packed_row(data, book, r, cols, t, out);
        else std::memcpy(out, data + r * cols * 2, cols * 2);
    }
};

// ---------------------------------------------------------------------------
// Pre-processing state (port of LLMPreProcess)
// ---------------------------------------------------------------------------
struct PreProcess {
    uint32_t prefill_tokens = 96;
    uint32_t n_embd = 0, n_ple = 0;        // n_ple == 0: the model has no per-layer inputs
    std::vector<uint16_t> emb_cache;       // [prefill_tokens][n_embd]: the newest rows at the bottom
    std::vector<uint16_t> ple_cache;       // [prefill_tokens][n_ple]
    std::vector<uint32_t> pos_ids;         // [prefill_tokens]: the newest at the end
    size_t   cache_usage = 0;
    uint32_t timestamp   = 0;

    void init(uint32_t n_embd_, uint32_t n_ple_) {
        n_embd = n_embd_; n_ple = n_ple_;
        emb_cache.assign((size_t)prefill_tokens * n_embd, 0);
        ple_cache.assign((size_t)prefill_tokens * n_ple, 0);
        pos_ids.assign(prefill_tokens, 0);
    }

    void reset() { cache_usage = 0; timestamp = 0; }

    // rows: n x n_embd (and n x n_ple) contiguous
    void push_tokens(const uint16_t * emb_rows, const uint16_t * ple_rows, size_t n) {
        const size_t head = prefill_tokens - n;
        std::memmove(emb_cache.data(), emb_cache.data() + n * n_embd, head * n_embd * sizeof(uint16_t));
        std::memcpy(emb_cache.data() + head * n_embd, emb_rows, n * n_embd * sizeof(uint16_t));
        if (n_ple) {
            std::memmove(ple_cache.data(), ple_cache.data() + n * n_ple, head * n_ple * sizeof(uint16_t));
            std::memcpy(ple_cache.data() + head * n_ple, ple_rows, n * n_ple * sizeof(uint16_t));
        }
        cache_usage += n;
        std::memmove(pos_ids.data(), pos_ids.data() + n, head * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) pos_ids[head + i] = timestamp++;
    }

    static void expect_size(const std::vector<uint8_t> & b, size_t want, const char * what) {
        if (b.size() != want) throw Error(std::string(what) + " size mismatch (" + std::to_string(b.size()) + " != " + std::to_string(want) + ")", -1);
    }

    void prepare(Net & net, const std::vector<hl::AttentionGroup> & groups, const std::vector<std::vector<float>> & thetas,
                 const uint16_t * emb_rows, const uint16_t * ple_rows, size_t n) {
        push_tokens(emb_rows, ple_rows, n);
        const int rows_in = (int)net.n_tokens;
        {   // the newest `rows_in` cached rows
            auto & b = net.in_bufs[net.name_emb];
            expect_size(b, (size_t)rows_in * n_embd * 2, "embeddings");
            std::memcpy(b.data(), emb_cache.data() + (size_t)(prefill_tokens - rows_in) * n_embd, b.size());
        }
        if (n_ple) {
            auto & b = net.in_bufs[net.name_ple];
            expect_size(b, (size_t)rows_in * n_ple * 2, "per-layer inputs");
            std::memcpy(b.data(), ple_cache.data() + (size_t)(prefill_tokens - rows_in) * n_ple, b.size());
        }
        std::vector<uint32_t> pos(rows_in);
        for (int k = 0; k < rows_in; k++) pos[k] = pos_ids[rows_in == 1 ? prefill_tokens - 1 : k];
        for (size_t gi = 0; gi < groups.size(); gi++) {
            const auto & g = groups[gi];
            const auto & l = net.gl[gi];
            const auto & theta = thetas[gi];
            auto & mb = net.in_bufs[l.mask];
            const size_t eb = l.mask_type == HAILO_FORMAT_TYPE_UINT16 ? 2 : 1;
            const int usage = (int)std::min<size_t>(cache_usage, g.kv_cache_size);
            const size_t mrows = (size_t)std::max(rows_in - usage, 0) + (size_t)std::min(usage, rows_in);
            expect_size(mb, mrows * g.kv_cache_size * g.mask_repeat * eb, "mask");
            if (l.mask_type == HAILO_FORMAT_TYPE_UINT16)
                hl::fill_attention_mask<uint16_t>((uint16_t *)mb.data(), g, cache_usage, rows_in, l.attended, l.masked);
            else
                hl::fill_attention_mask<uint8_t>((uint8_t *)mb.data(), g, cache_usage, rows_in, (uint8_t)l.attended, (uint8_t)l.masked);
            auto & qc = net.in_bufs[l.qcos]; auto & qs = net.in_bufs[l.qsin];
            auto & kc = net.in_bufs[l.kcos]; auto & ks = net.in_bufs[l.ksin];
            expect_size(qc, (size_t)rows_in * g.rope_q_repeat * theta.size() * 4, "pe_q_cos");
            expect_size(qs, qc.size(), "pe_q_sin");
            expect_size(kc, (size_t)rows_in * g.rope_k_repeat * theta.size() * 4, "pe_k_cos");
            expect_size(ks, kc.size(), "pe_k_sin");
            hl::fill_rope_pair((float *)qc.data(), (float *)qs.data(), theta, pos.data(), rows_in, g.rope_q_repeat);
            hl::fill_rope_pair((float *)kc.data(), (float *)ks.data(), theta, pos.data(), rows_in, g.rope_k_repeat);
        }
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
        std::string dir = load_resources(hef_path, ng_names);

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
        // the flat description is a single group named by the model-wide suffixes
        groups_ = cfg_.groups;
        const bool flat = groups_.empty();
        if (flat) groups_.push_back(cfg_.flat_names);
        // one network group at a time: HailoRT reads the whole HEF per create_infer_model(path)
        prefill_.init(vdev_, hef_path, prefill_name, cfg_, groups_);
        prefill_.configure();
        tbt_.init(vdev_, hef_path, tbt_name, cfg_, groups_);
        tbt_.configure();

        n_embd_ = prefill_.model->input(prefill_.name_emb)->shape().features;
        uint32_t n_ple = 0;
        if (cfg_.per_layer) n_ple = prefill_.model->input(prefill_.name_ple)->shape().features;
        // thetas and (for the flat description) the group sizes
        for (auto & g : groups_) {
            size_t bytes; const uint8_t * p = TableData::map_file(dir + "/" + TableData::hl_file(g.rope_theta), bytes);
            std::vector<float> th(bytes / sizeof(float));
            std::memcpy(th.data(), p, th.size() * sizeof(float));
            munmap((void *)p, bytes);
            thetas_.push_back(std::move(th));
        }
        if (flat) {
            auto & g = groups_[0];
            const size_t hd = thetas_[0].size();
            const uint32_t qh  = prefill_.model->input(prefill_.gl[0].qcos)->shape().features / hd;
            const uint32_t kvh = prefill_.model->input(prefill_.gl[0].kcos)->shape().features / hd;
            g.mask_repeat = g.rope_q_repeat = cfg_.flat_q_heads ? cfg_.flat_q_heads : qh;
            g.rope_k_repeat = cfg_.flat_kv_heads ? cfg_.flat_kv_heads : kvh;
            g.kv_cache_size = prefill_.model->input(prefill_.gl[0].mask)->shape().features / qh;
            if (cfg_.flat_kv && cfg_.flat_kv != g.kv_cache_size) throw Error("kv_cache_size in the config != the HEF's mask layer", -1);
        }
        pp_.prefill_tokens = prefill_.n_tokens;
        pp_.init(n_embd_, n_ple);
        n_vocab_ = prefill_.logits.size();

        tok_.open_table(cfg_.tokens, dir, n_embd_);
        if (cfg_.per_layer) ple_.open_table(*cfg_.per_layer, dir, n_ple);
        check(prefill_.configured.init_cache(0), "init_cache");
    }

    // External resources live inside the HEF and can only be read from an in-memory HEF (a multi-GB copy).
    // Extract them once into ~/.cache/hailo-llm-poc/<size>-<mtime>/ (one file per resource) and reuse.
    // Returns the cache directory.
    std::string load_resources(const std::string & hef_path, std::vector<std::string> & ng_names) {
        using namespace hailort;
        struct stat st;
        if (stat(hef_path.c_str(), &st) != 0) throw Error("cannot stat " + hef_path, -1);
        const char * home = getenv("HOME");
        std::string dir = std::string(home ? home : ".") + "/.cache/hailo-llm-poc/" +
                          std::to_string((long long)st.st_size) + "-" + std::to_string((long long)st.st_mtime);
        auto slurp = [](const std::string & p, std::string & out) {
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) return false;
            fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
            out.resize(sz);
            bool ok = fread(&out[0], 1, sz, f) == sz;
            fclose(f);
            return ok;
        };
        auto dump = [](const std::string & p, const void * d, size_t n) {
            FILE * f = fopen(p.c_str(), "wb");
            if (!f) throw Error("cannot write " + p, -1);
            if (fwrite(d, 1, n, f) != n) { fclose(f); throw Error("short write " + p, -1); }
            fclose(f);
        };
        auto needed = [&](const hl::Config & c) {      // resource names the host needs
            std::vector<std::string> r = {c.tokens.resource};
            if (c.tokens.packed()) r.push_back(c.tokens.codebook_resource);
            if (c.per_layer) { r.push_back(c.per_layer->resource); if (c.per_layer->packed()) r.push_back(c.per_layer->codebook_resource); }
            if (c.groups.empty()) r.push_back(c.flat_names.rope_theta);
            for (auto & g : c.groups) r.push_back(g.rope_theta);
            return r;
        };
        auto parse = [&](const std::string & text) {
            try { return hl::parse_config(nlohmann::json::parse(text)); }
            catch (const nlohmann::json::exception & e) { throw Error(std::string("hailo-config.json: ") + e.what(), -1); }
            catch (const hl::ConfigError & e) { throw Error(e.what(), -1); }
        };

        std::string cfg_text, names;
        bool cached = slurp(dir + "/hailo-config.json", cfg_text) && slurp(dir + "/names.txt", names);
        if (cached) {
            cfg_ = parse(cfg_text);
            for (auto & r : needed(cfg_)) if (access((dir + "/" + TableData::hl_file(r)).c_str(), R_OK) != 0) cached = false;
        }
        if (!cached) {
            size_t hef_bytes;
            const uint8_t * hef_map = TableData::map_file(hef_path, hef_bytes);   // file-backed: evictable
            {
                auto hef = unwrap(Hef::create(MemoryView::create_const(hef_map, hef_bytes)), "Hef::create");
                std::string nm;
                for (auto & n : hef.get_network_groups_names()) nm += n + "\n";
                auto cv = unwrap(hef.get_external_resources("hailo-config.json"), "hailo-config.json");
                cfg_text.assign((const char *)cv.data(), cv.size());
                cfg_ = parse(cfg_text);
                std::string cmd = "mkdir -p '" + dir + "'";
                if (system(cmd.c_str()) != 0) throw Error("mkdir " + dir, -1);
                for (auto & r : needed(cfg_)) {
                    auto v = unwrap(hef.get_external_resources(r), r.c_str());
                    dump(dir + "/" + TableData::hl_file(r), v.data(), v.size());
                }
                dump(dir + "/hailo-config.json", cfg_text.data(), cfg_text.size());
                dump(dir + "/names.txt", nm.data(), nm.size());    // written last: marks the cache complete
                names = nm;
            }
            munmap((void *)hef_map, hef_bytes);
        }
        { size_t p = 0, q; const std::string & t = names;
          while ((q = t.find('\n', p)) != std::string::npos) { if (q > p) ng_names.push_back(t.substr(p, q - p)); p = q + 1; } }
        try {
            auto j = nlohmann::json::parse(cfg_text);
            if (j.contains("stop_token_id")) for (auto & id : j["stop_token_id"]) stop_ids_.push_back(id.get<int>());
            model_name_ = j.value("model_name", "?");
        } catch (const nlohmann::json::exception & e) { throw Error(std::string("hailo-config.json: ") + e.what(), -1); }
        return dir;
    }

    const std::string & model_name() const { return model_name_; }
    const std::vector<int> & stop_ids() const { return stop_ids_; }
    size_t n_ctx()   const { return hl::context_capacity(groups_); }
    size_t n_past()  const { return history_.size(); }
    size_t n_vocab() const { return n_vocab_; }
    size_t n_embd()  const { return n_embd_; }
    const std::vector<hl::AttentionGroup> & groups() const { return groups_; }
    bool has_per_layer_inputs() const { return cfg_.per_layer.has_value(); }
    const std::vector<int> & history() const { return history_; }
    const std::vector<float> & logits() const { return *last_logits_; }

    void clear() {
        check(prefill_.configured.init_cache(0), "init_cache");
        pp_.reset();
        history_.clear();
    }

    // Truncate the sequence to its first p tokens (device KV offset + host pre-process state).
    // Only valid while n_past() <= n_ctx(), and while every ring (sliding groups too) can absorb the rollback.
    void rollback(size_t p) {
        if (p > history_.size()) throw Error("rollback past the end", -1);
        if (p == history_.size()) return;
        if (history_.size() > n_ctx()) throw Error("rollback after overflow is not supported", -1);
        if (p == 0) { clear(); return; }
        const std::string bad = hl::exceeded_rollback_group(groups_, pp_.prefill_tokens, p, history_.size() - p);
        if (!bad.empty()) throw Error("rollback exceeds what the cache ring of attention group '" + bad + "' can absorb", -1);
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
            uint16_t * pdst = pp_.n_ple ? pp_.ple_cache.data() + r * pp_.n_ple : nullptr;
            if (idx >= 0) {
                tok_.read_row((size_t)history_[idx], dst);
                if (pdst) ple_.read_row((size_t)hl::per_layer_row(history_[idx], ple_.rows), pdst);
                pp_.pos_ids[r] = (uint32_t)idx;
            } else {
                std::memset(dst, 0, n_embd_ * sizeof(uint16_t));
                if (pdst) std::memset(pdst, 0, pp_.n_ple * sizeof(uint16_t));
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
    void step(Net & net, const int * toks, size_t m) {
        std::vector<uint16_t> emb(m * n_embd_), ple(m * pp_.n_ple);
        for (size_t i = 0; i < m; i++) {
            if (toks[i] < 0) throw Error("negative token id", -1);
            tok_.read_row((size_t)toks[i], emb.data() + i * n_embd_);
            if (pp_.n_ple) ple_.read_row((size_t)hl::per_layer_row(toks[i], ple_.rows), ple.data() + i * pp_.n_ple);
        }
        pp_.prepare(net, groups_, thetas_, emb.data(), ple.data(), m);
        check(net.configured.update_cache_offset((int32_t)m), "update_cache_offset");
        net.run();
        history_.insert(history_.end(), toks, toks + m);
    }

    std::shared_ptr<hailort::VDevice> vdev_;
    Net prefill_, tbt_;
    PreProcess pp_;
    hl::Config cfg_;
    std::vector<hl::AttentionGroup> groups_;
    std::vector<std::vector<float>> thetas_;
    TableData tok_, ple_;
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
