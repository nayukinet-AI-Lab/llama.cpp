#pragma once

#include "llama-memory.h"
#include "llama-batch.h"

#include "llama-hailo.h"

#include <memory>
#include <vector>

// Memory of the Hailo-10H backend.
//
// The real KV cache lives on the accelerator and is addressed only by position, so this class only tracks
// the sequence length (single sequence, seq_id 0). Edits (removing a tail or a middle range, for prefix reuse and
// context shift) are applied to the device lazily by the next evaluation (see llama_hailo_eval): it is rolled back to
// the prefix it still shares with the edited sequence and the rest is re-evaluated.
class llama_memory_hailo : public llama_memory_i {
public:
    llama_memory_hailo(uint32_t n_ctx, std::shared_ptr<llama_hailo> hailo);

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override;
    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override { return true; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t n_ctx() const { return n_ctx_; }

    // number of tokens in the sequence (pos_max + 1)
    llama_pos pos_max = -1;

private:
    uint32_t n_ctx_;
    std::shared_ptr<llama_hailo> hailo_;
    // tokens removed by the last middle seq_rm; the matching seq_add(-removed) only renumbers positions
    llama_pos pending_shift_ = 0;
};

class llama_memory_hailo_context : public llama_memory_context_i {
public:
    // error / full / update contexts
    explicit llama_memory_hailo_context(llama_memory_status status) : status(status) {}

    llama_memory_hailo_context(llama_memory_hailo * mem, std::vector<llama_ubatch> ubatches)
        : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

    bool next() override;
    bool apply() override;

    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override;

private:
    const llama_memory_status status;

    llama_memory_hailo * mem = nullptr;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;
};
