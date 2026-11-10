#include "llama-memory-hailo.h"

#include <stdexcept>

#include "llama-impl.h"
#include "llama-io.h"

#include <limits>

llama_memory_hailo::llama_memory_hailo(uint32_t n_ctx, std::shared_ptr<llama_hailo> hailo) : n_ctx_(n_ctx), hailo_(std::move(hailo)) {}

llama_memory_context_ptr llama_memory_hailo::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    GGML_UNUSED(embd_all);

    balloc.split_reset();

    std::vector<llama_ubatch> ubatches;
    while (true) {
        llama_ubatch ubatch = balloc.split_simple(n_ubatch);
        if (ubatch.n_tokens == 0) {
            break;
        }
        ubatches.push_back(std::move(ubatch)); // NOLINT
    }

    if (balloc.get_n_used() < balloc.get_n_tokens() || ubatches.empty()) {
        return std::make_unique<llama_memory_hailo_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    // the device has a fixed-size KV cache: refuse to go past it (the output would be garbage)
    for (const auto & ub : ubatches) {
        if (ub.n_seqs_unq != 1 || ub.seq_id_unq[0] != 0) {
            LLAMA_LOG_ERROR("%s: the Hailo backend supports a single sequence (seq_id 0) only\n", __func__);
            return std::make_unique<llama_memory_hailo_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        if ((uint32_t) ub.pos[ub.n_tokens - 1] >= n_ctx_) {
            LLAMA_LOG_ERROR("%s: context overflow: position %d >= the on-device KV size %u\n",
                    __func__, (int) ub.pos[ub.n_tokens - 1], n_ctx_);
            return std::make_unique<llama_memory_hailo_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
    }

    return std::make_unique<llama_memory_hailo_context>(this, std::move(ubatches));
}

llama_memory_context_ptr llama_memory_hailo::init_full() {
    return std::make_unique<llama_memory_hailo_context>(LLAMA_MEMORY_STATUS_SUCCESS);
}

llama_memory_context_ptr llama_memory_hailo::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_hailo_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

void llama_memory_hailo::clear(bool data) {
    GGML_UNUSED(data);

    // the device is rewound by the next evaluation (position 0 < device position)
    pos_max = -1;
}

bool llama_memory_hailo::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id >= 1) {
        return false;
    }

    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (p0 >= p1 || p0 > pos_max) {
        return true; // nothing to remove
    }

    if (p1 <= pos_max) {
        // a middle range (context shift, cache reuse): the device KV cache is a stack with the old positions baked
        // in, so the edit is recorded and the next evaluation re-evaluates what follows the removed range
        if (!hailo_ || !llama_hailo_seq_rm(hailo_.get(), p0, p1)) {
            return false;
        }
        pending_shift_ = p1 - p0;
        pos_max -= p1 - p0;
        return true;
    }

    // a tail: the device is rolled back by the next evaluation
    pos_max = p0 - 1;
    return true;
}

void llama_memory_hailo::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);

    if (seq_id_src != seq_id_dst) {
        LLAMA_LOG_WARN("%s: not supported by the Hailo backend (single sequence)\n", __func__);
    }
}

void llama_memory_hailo::seq_keep(llama_seq_id seq_id) {
    if (seq_id != 0) {
        pos_max = -1;
    }
}

void llama_memory_hailo::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);
    if (shift != 0 && shift != -pending_shift_) {
        LLAMA_LOG_WARN("%s: only the renumbering that follows a removed range is supported by the Hailo backend\n", __func__);
    }
    pending_shift_ = 0; // positions were already renumbered by the removal
}

void llama_memory_hailo::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);
    if (d != 1) {
        LLAMA_LOG_WARN("%s: not supported by the Hailo backend\n", __func__);
    }
}

llama_pos llama_memory_hailo::seq_pos_min(llama_seq_id seq_id) const {
    return seq_id == 0 && pos_max >= 0 ? 0 : -1;
}

llama_pos llama_memory_hailo::seq_pos_max(llama_seq_id seq_id) const {
    return seq_id == 0 ? pos_max : -1;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hailo::memory_breakdown() const {
    return {}; // the KV cache is on the accelerator
}

// The KV cache lives on the accelerator and cannot be saved or restored, so a saved prompt state is only a marker.
// It must NOT be empty: the server compares the restored size with the saved size, and 0 == 0 would count as a
// successful restore of a state that is not on the device (wrong output). Restoring therefore always fails, and
// the server falls back to re-processing the prompt.
void llama_memory_hailo::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(flags);
    const uint32_t marker = 0x4c494148; // "HAIL"
    io.write(&marker, sizeof(marker));
}

void llama_memory_hailo::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(io);
    GGML_UNUSED(seq_id);
    GGML_UNUSED(flags);
    throw std::runtime_error("restoring the state is not supported by the Hailo backend (the KV cache is on the device)");
}

//
// llama_memory_hailo_context
//

bool llama_memory_hailo_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ++i_next < ubatches.size();
}

bool llama_memory_hailo_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // full / update contexts have nothing to apply
    if (!mem || ubatches.empty()) {
        return true;
    }

    const auto & ub = ubatches[i_next];
    mem->pos_max = ub.pos[ub.n_tokens - 1];

    return true;
}

const llama_ubatch & llama_memory_hailo_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}
