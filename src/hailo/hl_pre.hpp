// hl_pre.hpp — pure (HailoRT-free) parts of the host-side LLM pre-processing, so that they can be unit-tested
// without the device (see preproc_test.cpp).
//
// Port of hailort v5.5.0 hailort_server/genai/llm/{pre_process,pre_process_config}.cpp and
// common/genai/config/embedding_tables.cpp + token_embedder.hpp (CodebookTable), text-only paths
// (no mRoPE sections, no deepstack, no image/video tokens).
//
// What 5.5.0 adds on top of the 5.3.0 single-group LLM path:
//   * several attention groups (e.g. global + sliding-window layers), each with its own KV size, mask, RoPE theta;
//   * a sliding window in the attention mask;
//   * a second embedding table ("per_layer_inputs", Gemma PLE) gathered per token and written to its own input;
//   * embedding tables that are stored as packed codes + codebook (compressed embeddings);
//   * mask element type uint8 or uint16, mask values quantized through the layer's quant info.
#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hl {

struct ConfigError : std::runtime_error {
    explicit ConfigError(const std::string & m) : std::runtime_error("hailo-config.json: " + m) {}
};

// ---------------------------------------------------------------------------
// Configuration (hailo-config.json)
// ---------------------------------------------------------------------------
struct AttentionGroup {
    std::string name;
    // layer-name suffixes
    std::string sfx_mask = "input_layer2", sfx_qcos = "input_layer3", sfx_qsin = "input_layer4",
                sfx_kcos = "input_layer5", sfx_ksin = "input_layer6";
    uint32_t kv_cache_size = 0;
    uint32_t sliding_window = 0;        // 0: the group attends over its whole cache
    uint32_t mask_repeat = 0, rope_q_repeat = 0, rope_k_repeat = 0;   // copies of a mask row / theta vector per layer
    std::string rope_theta = "rope_theta_data.bin";                    // external resource
    bool is_global() const { return sliding_window == 0; }
};

struct EmbeddingTable {
    std::string resource;
    std::string input_suffix;
    // packed table: rows of `code_bits`-bit codes (lsb first) indexing per-run uint16 codebooks
    std::string codebook_resource;     // empty: plain uint16 rows
    uint32_t code_bits = 0, codebooks_per_row = 1, codebook_rows = 0;
    bool packed() const { return !codebook_resource.empty(); }
};

struct Config {
    std::vector<AttentionGroup> groups;           // empty: the flat (single group) description
    EmbeddingTable tokens{"embeddings.bin", "input_layer1", "", 0, 1, 0};
    std::optional<EmbeddingTable> per_layer;      // Gemma-style per-layer inputs
    // flat description (Qwen-style HEFs); 0 means "derive from the HEF's layer shapes"
    uint32_t flat_kv = 0, flat_q_heads = 0, flat_kv_heads = 0, prefill_tokens = 0;
    AttentionGroup flat_names;                    // suffixes of the flat group (+ default theta resource)
};

namespace detail {
inline uint32_t get_u32(const nlohmann::json & j, const char * key, const std::string & where, bool required, uint32_t dflt = 0) {
    if (!j.contains(key)) {
        if (required) throw ConfigError(where + " is missing '" + key + "'");
        return dflt;
    }
    const auto & v = j[key];
    if (!v.is_number_unsigned() && !(v.is_number_integer() && v.get<int64_t>() >= 0))
        throw ConfigError("'" + std::string(key) + "' in " + where + " must be a non-negative integer");
    return v.get<uint32_t>();
}
inline std::string get_str(const nlohmann::json & j, const char * key, const std::string & where, bool required, const std::string & dflt = "") {
    if (!j.contains(key)) {
        if (required) throw ConfigError(where + " is missing '" + key + "'");
        return dflt;
    }
    if (!j[key].is_string()) throw ConfigError("'" + std::string(key) + "' in " + where + " must be a string");
    return j[key].get<std::string>();
}
inline void check_keys(const nlohmann::json & j, const std::vector<std::string> & allowed, const std::string & where) {
    for (auto it = j.begin(); it != j.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            throw ConfigError(where + " has the unknown key '" + it.key() + "'");
}
inline EmbeddingTable parse_table(const nlohmann::json & t, const std::string & where) {
    check_keys(t, {"role", "resource", "input_layer", "dtype", "shape", "packing", "codebook", "codebook_dtype", "codebook_shape"}, where);
    EmbeddingTable e;
    e.resource     = get_str(t, "resource", where, true);
    e.input_suffix = get_str(t, "input_layer", where, true);
    if (e.resource.empty() || e.input_suffix.empty()) throw ConfigError(where + " has an empty resource / input_layer");
    if (t.contains("codebook")) {
        e.codebook_resource = get_str(t, "codebook", where, true);
        const std::string dt = get_str(t, "dtype", where, true);
        if      (dt == "uint1") e.code_bits = 1;
        else if (dt == "uint2") e.code_bits = 2;
        else if (dt == "uint4") e.code_bits = 4;
        else if (dt == "uint8") e.code_bits = 8;
        else throw ConfigError(where + ": unsupported packed dtype '" + dt + "'");
        if (get_str(t, "packing", where, true) != "lsb_first") throw ConfigError(where + ": only 'lsb_first' packing is supported");
        if (t.contains("codebook_dtype") && get_str(t, "codebook_dtype", where, true) != "uint16")
            throw ConfigError(where + ": codebook_dtype must be uint16");
        if (!t.contains("codebook_shape") || !t["codebook_shape"].is_array()) throw ConfigError(where + " is missing 'codebook_shape'");
        const auto & s = t["codebook_shape"];
        if (s.size() < 2 || s.size() > 3) throw ConfigError(where + ": codebook_shape must have 2 or 3 axes");
        if (s.back().get<uint64_t>() != (uint64_t(1) << e.code_bits)) throw ConfigError(where + ": codebook_shape entries != 1 << code bits");
        e.codebook_rows = s[0].get<uint32_t>();
        e.codebooks_per_row = s.size() == 3 ? s[1].get<uint32_t>() : 1;
    } else {
        for (const char * k : {"packing", "codebook_dtype", "codebook_shape"})
            if (t.contains(k)) throw ConfigError(where + " gives '" + k + "' without a 'codebook'");
        if (t.contains("dtype") && get_str(t, "dtype", where, true) != "uint16") throw ConfigError(where + ": plain tables hold uint16");
    }
    return e;
}
}  // namespace detail

inline Config parse_config(const nlohmann::json & j) {
    using namespace detail;
    Config c;
    // model-wide suffixes
    if (j.contains("input_layers_names_suffixes")) {
        const auto & s = j["input_layers_names_suffixes"];
        c.flat_names.sfx_mask = get_str(s, "attention_mask", "input_layers_names_suffixes", false, c.flat_names.sfx_mask);
        c.flat_names.sfx_qcos = get_str(s, "pe_q_cos", "input_layers_names_suffixes", false, c.flat_names.sfx_qcos);
        c.flat_names.sfx_qsin = get_str(s, "pe_q_sin", "input_layers_names_suffixes", false, c.flat_names.sfx_qsin);
        c.flat_names.sfx_kcos = get_str(s, "pe_k_cos", "input_layers_names_suffixes", false, c.flat_names.sfx_kcos);
        c.flat_names.sfx_ksin = get_str(s, "pe_k_sin", "input_layers_names_suffixes", false, c.flat_names.sfx_ksin);
        c.tokens.input_suffix = get_str(s, "embeddings", "input_layers_names_suffixes", false, c.tokens.input_suffix);
    }
    if (j.contains("pre_process_params")) {
        const auto & p = j["pre_process_params"];
        if (p.contains("attention_groups")) throw ConfigError("'attention_groups' belongs at the top level");
        c.flat_kv        = get_u32(p, "kv_cache_size", "pre_process_params", false);
        c.flat_q_heads   = get_u32(p, "num_attention_heads", "pre_process_params", false);
        c.flat_kv_heads  = get_u32(p, "num_key_value_heads", "pre_process_params", false);
        c.prefill_tokens = get_u32(p, "prefill_input_tokens_count", "pre_process_params", false);
    }
    if (j.contains("embeddings")) {
        const auto & a = j["embeddings"];
        if (!a.is_array() || a.empty()) throw ConfigError("'embeddings' must be a non-empty array");
        std::optional<EmbeddingTable> tok;
        for (size_t i = 0; i < a.size(); i++) {
            const std::string where = "embedding table " + std::to_string(i);
            if (!a[i].is_object()) throw ConfigError(where + " must be an object");
            const std::string role = get_str(a[i], "role", where, true);
            auto t = parse_table(a[i], where);
            if (role == "token_embeddings") { if (tok) throw ConfigError("duplicate role " + role); tok = t; }
            else if (role == "per_layer_inputs") { if (c.per_layer) throw ConfigError("duplicate role " + role); c.per_layer = t; }
            else throw ConfigError(where + ": unknown role '" + role + "'");
        }
        if (!tok) throw ConfigError("'embeddings' declares no token_embeddings table");
        c.tokens = *tok;
    }
    if (j.contains("attention_groups")) {
        const auto & a = j["attention_groups"];
        if (!a.is_array() || a.empty()) throw ConfigError("'attention_groups' must be a non-empty array");
        for (size_t i = 0; i < a.size(); i++) {
            const std::string where = "attention group " + std::to_string(i);
            const auto & g = a[i];
            if (!g.is_object()) throw ConfigError(where + " must be an object");
            check_keys(g, {"name", "kv_cache_size", "sliding_window", "mask_frame_repeat", "rope_q_frame_repeat",
                           "rope_k_frame_repeat", "rope_theta", "rope_theta_dtype", "rope_theta_shape", "mrope_section",
                           "input_layers"}, where);
            AttentionGroup ag;
            ag.name           = get_str(g, "name", where, false, std::to_string(i));
            ag.kv_cache_size  = get_u32(g, "kv_cache_size", where, true);
            ag.sliding_window = get_u32(g, "sliding_window", where, false);
            ag.mask_repeat    = get_u32(g, "mask_frame_repeat", where, true);
            ag.rope_q_repeat  = get_u32(g, "rope_q_frame_repeat", where, true);
            ag.rope_k_repeat  = get_u32(g, "rope_k_frame_repeat", where, true);
            ag.rope_theta     = get_str(g, "rope_theta", where, true);
            if (!g.contains("input_layers") || !g["input_layers"].is_object()) throw ConfigError(where + " is missing 'input_layers'");
            const auto & il = g["input_layers"];
            check_keys(il, {"attention_mask", "pe_q_cos", "pe_q_sin", "pe_k_cos", "pe_k_sin"}, where + " input_layers");
            ag.sfx_mask = get_str(il, "attention_mask", where, true);
            ag.sfx_qcos = get_str(il, "pe_q_cos", where, true);
            ag.sfx_qsin = get_str(il, "pe_q_sin", where, true);
            ag.sfx_kcos = get_str(il, "pe_k_cos", where, true);
            ag.sfx_ksin = get_str(il, "pe_k_sin", where, true);
            if (!ag.kv_cache_size || !ag.mask_repeat || !ag.rope_q_repeat || !ag.rope_k_repeat || ag.rope_theta.empty())
                throw ConfigError(where + " has a zero / empty size");
            if (ag.sliding_window > ag.kv_cache_size) throw ConfigError(where + ": sliding_window exceeds kv_cache_size");
            c.groups.push_back(std::move(ag));
        }
        // the model's context is bounded by the shallowest global group
        bool any_global = false;
        for (auto & g : c.groups) any_global |= g.is_global();
        if (!any_global) throw ConfigError("every attention group slides a window; one must be global");
    }
    return c;
}

// The number of tokens the model can hold in context: the shallowest cache among the global groups.
inline size_t context_capacity(const std::vector<AttentionGroup> & groups) {
    size_t cap = std::numeric_limits<size_t>::max();
    for (auto & g : groups) if (g.is_global()) cap = std::min<size_t>(cap, g.kv_cache_size);
    return cap;
}

// Rewinding restores positions, not entries: a ring may have wrapped over tokens the next prefill reads.
// Returns the name of the first group whose ring cannot absorb the rollback ("" if none).
inline std::string exceeded_rollback_group(const std::vector<AttentionGroup> & groups, uint32_t prefill_tokens,
                                           size_t usage_after_rollback, size_t rollback_tokens) {
    for (auto & g : groups) {
        uint64_t read_limit = g.kv_cache_size;
        if (!g.is_global()) read_limit = (uint64_t)g.sliding_window + prefill_tokens - 2;
        const uint64_t retained = std::min<uint64_t>(usage_after_rollback, read_limit);
        if ((uint64_t)rollback_tokens + retained > g.kv_cache_size) return g.name;
    }
    return "";
}

// ---------------------------------------------------------------------------
// Attention mask
// ---------------------------------------------------------------------------
// Fills one mask layer: `rows_in` query rows (96 for prefill, 1 for tbt) x kv columns x mask_repeat copies.
// `usage` = number of tokens in the cache including the rows being fed now. The cache ring is presented
// linearized oldest-to-newest, so its unused columns are always at the front of a row. Rows beyond the
// available history (padding) attend everything. `attended` / `masked` are the quantized element values.
template <typename T>
inline void fill_attention_mask(T * buf, const AttentionGroup & g, size_t usage_total, int rows_in, T attended, T masked) {
    const int cols = (int)g.kv_cache_size;
    const int usage = (int)std::min<size_t>(usage_total, g.kv_cache_size);
    const int pad = std::max(rows_in - usage, 0), att = std::min(usage, rows_in), rows = pad + att;
    const size_t stride = (size_t)cols * g.mask_repeat;
    const int first_occupied = cols - usage;
    const int window = g.is_global() ? cols : (int)g.sliding_window;
    for (int r = 0; r < rows; r++) {
        T * row = buf + (size_t)r * stride;
        if (r < pad) {
            std::fill(row, row + cols, attended);
        } else {
            const int i = r - pad;
            const int self = (cols - att) + i;
            const int lo = std::max(first_occupied, self - window + 1);
            std::fill(row, row + lo, masked);
            std::fill(row + lo, row + self + 1, attended);
            std::fill(row + self + 1, row + cols, masked);
        }
        for (uint32_t k = 1; k < g.mask_repeat; k++) std::memcpy(row + (size_t)k * cols, row, (size_t)cols * sizeof(T));
    }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
// cos/sin(theta[c] * position) for every row; text-only (the three mRoPE position rows are identical, so every
// column simply uses its own theta). `pos` has `rows_in` entries. Tiled `repeat` times along the feature axis
// of `dst` ([rows_in][repeat][theta.size()]).
inline void fill_rope_pair(float * dst_cos, float * dst_sin, const std::vector<float> & theta, const uint32_t * pos,
                           int rows_in, uint32_t repeat) {
    const size_t hd = theta.size();
    for (int k = 0; k < rows_in; k++) {
        const float p = (float)pos[k];
        float * c0 = dst_cos + (size_t)k * repeat * hd;
        float * s0 = dst_sin + (size_t)k * repeat * hd;
        for (size_t c = 0; c < hd; c++) {
            const float a = theta[c] * p;
            c0[c] = std::cos(a);
            s0[c] = std::sin(a);
        }
        for (uint32_t g = 1; g < repeat; g++) {
            std::memcpy(c0 + (size_t)g * hd, c0, hd * sizeof(float));
            std::memcpy(s0 + (size_t)g * hd, s0, hd * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// Embedding rows
// ---------------------------------------------------------------------------
// Decodes one row of a packed table: the row is `codebooks_per_row` runs of contiguous columns; a run's codes
// (`code_bits` each, lowest bits first) index that run's 1<<code_bits-entry uint16 codebook.
inline void decode_packed_row(const uint8_t * codes, const uint8_t * codebook, size_t row, size_t cols,
                              const EmbeddingTable & t, uint16_t * out) {
    const size_t runs = t.codebooks_per_row, cols_per_run = cols / runs;
    const size_t run_bytes = cols_per_run * t.code_bits / 8, entries = size_t(1) << t.code_bits;
    const uint32_t mask = (uint32_t)entries - 1;
    const uint8_t * c = codes + row * runs * run_bytes;
    const uint8_t * cb = codebook + row * runs * entries * sizeof(uint16_t);
    for (size_t r = 0; r < runs; r++) {
        uint16_t e[256];
        std::memcpy(e, cb, entries * sizeof(uint16_t));
        for (size_t b = 0; b < run_bytes; b++) {
            uint32_t v = *c++;
            for (uint32_t k = 0; k < 8 / t.code_bits; k++) { *out++ = e[v & mask]; v >>= t.code_bits; }
        }
        cb += entries * sizeof(uint16_t);
    }
}

// Validates a packed table against its resource sizes and returns its row count.
inline size_t packed_rows(const EmbeddingTable & t, size_t codes_bytes, size_t codebook_bytes, size_t cols) {
    if (t.code_bits == 0 || 8 % t.code_bits) throw ConfigError("table " + t.resource + ": code width must divide a byte");
    if (t.codebooks_per_row == 0 || cols % t.codebooks_per_row) throw ConfigError("table " + t.resource + ": codebooks do not divide the columns");
    const size_t run_bits = (cols / t.codebooks_per_row) * t.code_bits;
    if (run_bits % 8) throw ConfigError("table " + t.resource + ": a run does not fill whole bytes");
    const size_t row_bytes = (run_bits / 8) * t.codebooks_per_row;
    if (!codes_bytes || codes_bytes % row_bytes) throw ConfigError("table " + t.resource + ": size is not a multiple of a row");
    const size_t rows = codes_bytes / row_bytes;
    if (rows != t.codebook_rows) throw ConfigError("table " + t.resource + ": codebook rows != table rows");
    if (codebook_bytes != rows * t.codebooks_per_row * (size_t(1) << t.code_bits) * sizeof(uint16_t))
        throw ConfigError("codebook " + t.codebook_resource + ": unexpected size");
    return rows;
}

// The per-layer inputs table may be shorter than the vocabulary; ids outside it read row 0.
inline int per_layer_row(int token, size_t rows) {
    return (token >= 0 && (size_t)token < rows) ? token : 0;
}

}  // namespace hl
