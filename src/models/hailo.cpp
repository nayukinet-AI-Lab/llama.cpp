#include "models.h"

#include "llama-hailo.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// The whole transformer runs on the Hailo-10H accelerator; llama.cpp only provides the tokenizer, the
// samplers and the sequence bookkeeping (llama_memory_hailo). The model file ("hailo" architecture) carries
// the vocab, the HEF path and no tensors.

void llama_model_hailo::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_HAILO_HEF_PATH, hef_path, false);

    if (const char * e = getenv("LLAMA_HAILO_HEF")) {
        hef_path = e;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_hailo::load_arch_tensors(llama_model_loader &) {
    if (hef_path.empty()) {
        throw std::runtime_error("hailo: no HEF path (set hailo.hef_path in the GGUF or $LLAMA_HAILO_HEF)");
    }

    LLAMA_LOG_INFO("%s: loading the HEF %s (this takes ~25 s and ~4.5 GB of host memory)\n", __func__, hef_path.c_str());

    std::string err;
    hailo = llama_hailo_init(hef_path, err);
    if (!hailo) {
        throw std::runtime_error("hailo: " + err);
    }

    const uint32_t n_vocab_hef = llama_hailo_n_vocab(hailo.get());
    if ((int64_t) n_vocab_hef != vocab.n_tokens()) {
        throw std::runtime_error(format("hailo: the HEF has %u logits but the vocab has %d tokens", n_vocab_hef, (int) vocab.n_tokens()));
    }
    if (llama_hailo_n_embd(hailo.get()) != hparams.n_embd) {
        LLAMA_LOG_WARN("%s: n_embd mismatch: HEF %u, GGUF %u\n", __func__, llama_hailo_n_embd(hailo.get()), hparams.n_embd);
    }
    if (llama_hailo_n_ctx(hailo.get()) < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: the on-device KV cache holds %u tokens, less than n_ctx_train = %u\n",
                __func__, llama_hailo_n_ctx(hailo.get()), hparams.n_ctx_train);
        hparams.n_ctx_train = llama_hailo_n_ctx(hailo.get());
    }
}

std::unique_ptr<llm_graph_context> llama_model_hailo::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

namespace {

// token ids (the accelerator has its own embedding table)
class llm_graph_input_hailo_tokens : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        if (!ubatch->token) {
            GGML_ABORT("hailo: embeddings input is not supported (token ids only)");
        }
        ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens * sizeof(int32_t));
    }

    ggml_tensor * tokens = nullptr; // I32 [n_tokens]
};

// dst: F32 [n_vocab, n_out]; src[0] = tokens, src[1] = positions. Evaluates the ubatch on the accelerator and
// stores the logits of its last token (the only ones the accelerator returns) in the last column.
void hailo_eval_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * hailo = (llama_hailo *) userdata;
    const ggml_tensor * tokens = dst->src[0];
    const ggml_tensor * pos    = dst->src[1];

    const int n_tokens = (int) tokens->ne[0];
    const int64_t n_vocab = dst->ne[0];
    const int64_t n_out   = dst->ne[1];

    float * out = (float *) dst->data;
    if (n_out > 1) {
        LLAMA_LOG_WARN("hailo: %d outputs requested in one ubatch, only the last token has logits\n", (int) n_out);
        memset(out, 0, n_vocab*n_out*sizeof(float));
    }

    std::string err;
    if (!llama_hailo_eval(hailo, (const int32_t *) tokens->data, (const int32_t *) pos->data, n_tokens,
                          out + (n_out - 1)*n_vocab, err)) {
        GGML_ABORT("hailo: %s", err.c_str());
    }
}

} // namespace

llama_model_hailo::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    auto inp = std::make_unique<llm_graph_input_hailo_tokens>();
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    cb(inp->tokens, "inp_tokens", -1);
    res->t_inp_tokens = inp->tokens;
    ggml_tensor * tokens = inp->tokens;
    res->add_input(std::move(inp));

    ggml_tensor * pos = build_inp_pos();

    // owned by the model, which outlives every graph
    llama_hailo * hailo = static_cast<const llama_model_hailo &>(model).hailo.get();

    ggml_tensor * args[2] = { tokens, pos };

    ggml_tensor * cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, model.vocab.n_tokens(), std::max<int64_t>(n_outputs, 1), 1, 1,
            args, 2, hailo_eval_op, 1, hailo);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
