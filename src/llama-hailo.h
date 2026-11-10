#pragma once

// Thin wrapper around the Hailo-10H LLM driver (src/hailo/hailo_llm.hpp).
// HailoRT headers are only included by llama-hailo.cpp, so the rest of llama.cpp does not see them.

#include <cstdint>
#include <memory>
#include <string>

struct llama_hailo;

// loads the HEF (takes ~25 s and ~4.5 GB of host memory); returns nullptr and sets err on failure
std::shared_ptr<llama_hailo> llama_hailo_init(const std::string & hef_path, std::string & err);

uint32_t llama_hailo_n_ctx  (const llama_hailo * h);
uint32_t llama_hailo_n_vocab(const llama_hailo * h);
uint32_t llama_hailo_n_embd (const llama_hailo * h);

// evaluate n tokens at positions pos[0..n-1] (consecutive). If pos[0] is before the device position,
// the on-device KV cache is rolled back first (prefix reuse). Writes the logits of the last token
// (n_vocab floats) to logits_out. Returns false and sets err on failure.
bool llama_hailo_eval(llama_hailo * h, const int32_t * tokens, const int32_t * pos, int n, float * logits_out, std::string & err);

// number of tokens currently held by the device KV cache
uint32_t llama_hailo_n_past(const llama_hailo * h);

// Remove the tokens [p0, p1) from the sequence as llama.cpp sees it (context shift, cache reuse). The device KV
// cache has the old positions baked into its keys, so it is not edited: the next llama_hailo_eval rolls the device
// back to the prefix it still shares with the edited sequence and re-evaluates the rest (prefill speed).
// p1 < 0 means "to the end". Returns false when the range is invalid.
bool llama_hailo_seq_rm(llama_hailo * h, int32_t p0, int32_t p1);
