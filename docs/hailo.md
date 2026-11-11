# Hailo-10H backend (private experiment)

[日本語](hailo.ja.md)

Runs a Hailo-10H LLM HEF (e.g. the Qwen2.5-1.5B-Instruct HEF shipped with hailo-ollama) through the normal
llama.cpp API. The transformer runs entirely on the accelerator; llama.cpp provides the tokenizer, the samplers
and the sequence bookkeeping. Not intended for upstream.

Design, measurements and the PoC: `docs/hailo-10h-backend-research.md` and https://github.com/nayukinet-AI-Lab/hailo-llm-poc (private).

## How it works
| Part | File |
|---|---|
| `LLM_ARCH_HAILO` ("hailo"), GGUF key `hailo.hef_path` | `src/llama-arch.*` |
| model: loads the HEF at load time, graph = one `ggml_custom_4d` op (tokens, positions -> logits of the last token) | `src/models/hailo.cpp` |
| memory: tracks the sequence length only; the KV cache is on the device. Prefix reuse = `llama_memory_seq_rm(0, p, -1)`, the device is rolled back lazily by the next eval | `src/llama-memory-hailo.*` |
| HailoRT driver (pre-processing port, prefill/tbt switching, rollback) behind an opaque handle | `src/llama-hailo.*`, `src/hailo/hailo_llm.hpp` |
| tensor-less GGUF generator (tokenizer + HEF path) | `scripts/hailo-make-stub-gguf.py` |

## Build and run
```sh
cmake -S . -B build-hailo -DLLAMA_HAILO=ON -DCMAKE_BUILD_TYPE=Release   # needs libhailort + headers
cmake --build build-hailo --target llama-completion -j3

python3 scripts/hailo-make-stub-gguf.py models/ggml-vocab-qwen2.gguf \
    /usr/share/hailo-ollama/models/blob/sha256_5310176848638505fbc28add04ba60c97abe345cdb0ec7e3b8ffaa4b0a8c65dd qwen2.5-1.5b-hailo.gguf
build-hailo/bin/llama-completion -m qwen2.5-1.5b-hailo.gguf -cnv -sys "You are a helpful assistant." -c 2048 --temp 0
```
`$LLAMA_HAILO_HEF` overrides the HEF path stored in the GGUF.

## llama-server
`llama-server -m qwen2.5-1.5b-hailo.gguf -c 2048 -np 1 --no-warmup` works (use `-np 1`: the device holds one sequence).
Checked with `scripts/hailo-server-smoke.sh` (load ~50 s, decode ~6.7 tok/s):
- multi-turn requests reuse the device KV cache (`cache_n` = common prefix; identical output with `cache_prompt` on/off);
- concurrent requests are queued behind the single slot and all complete; streaming works;
- a prompt longer than 2048 tokens is rejected with HTTP 400 `exceed_context_size_error`; a generation that reaches the
  limit stops with `finish_reason: "length"` by default, and the server stays healthy.
- **Context shift**: with `--context-shift` (and `n_keep` in the request to keep the head) the server can drop a middle range at the limit
  and go on. The device KV cache has the old positions baked into its keys and cannot be compacted, so every shift re-prefills the
  part that is kept on the device (~77 tok/s: ~13 s for 1000 kept tokens, once per ~1000 generated tokens). The result is bit-exact
  with evaluating the edited sequence from scratch (PoC `shifttest`, Qwen2.5 and Gemma4; a `-c 600` server generated 1100 tokens
  across two shifts).

## Limits (measured: Raspberry Pi 5 8GB, HailoRT 5.3.0 / 5.5.0)
- **Host memory**: the stock libhailort allocates the HEF twice per network group: loading takes ~25 s, peaks at ~6.9 GB and stays at ~4.5 GB resident.
  **The patched libhailort in the PoC repo (`patches/`) cuts this to a ~2.4 GB peak, ~2.3 GB steady (one HEF) and ~12 s load**
  (select it with `LD_LIBRARY_PATH`; the system hailort is untouched). In both cases use a memory watchdog / cgroup cap
  (`safe-run.sh`, `run-capped.sh`). hailo-ollama cannot run at the same time (memory).
- One sequence (seq_id 0), n_ctx <= 2048 (the device KV size). Going past it corrupts the output, so it is refused.
- Only the last token of a batch has logits; embeddings input, state save/load and seq_cp are unsupported.
- Greedy/sampled with llama.cpp samplers (logits come back as float32): ~6.7 tok/s decode, TTFT ~0.4 s for a short prompt.
- State save/restore is unsupported: the server's prompt cache may try to save, but a restore always fails and the prompt is re-processed
  (a `failed to restore state` log line is expected).

## Qwen3 family (verified with HailoRT 5.5.0)
- `https://dev-public.hailo.ai/v5.5.0/blob/Qwen3-1.7B-Instruct.hef` (2.96 GB) reports `model_name` **`Qwen3-VL-2B-Instruct`** (the language part). It has the Qwen2.5 layout, so the PoC pre-processing runs unchanged.
  Stub GGUF: `scripts/hailo-make-stub-gguf.py models/ggml-vocab-qwen2.gguf <HEF> out.gguf --n-embd 2048 --n-head 16 --n-head-kv 8`.
- Measured (Pi 5, patched libhailort 5.5.0): load ~21 s, TTFT ~0.6 s (42 tokens), decode ~4.7 tok/s. `tests rollback` and `shifttest` are bit-exact (`max|dlogit|=0.0000`); the server smoke test passes.
- **Qwen3-4B-Instruct-2507 (5.66 GB) does not run with this backend.** Through `InferModel` the HEF is sent to the device once per network group, so `hailort_server` on the device holds two copies and is OOM-killed
  (visible in `hailortcli logs runtime`; it recovers by itself). The official GenAI API (hailo-ollama) sends the HEF once and runs the same file. Rule of thumb: HEFs up to ~3.5 GB.
- No official Qwen3.5 HEF exists.
- **LoRA adapters cannot be attached.** A Hailo LoRA is an extra network group (`<lora_name>__prefill` / `__tbt`) compiled into the HEF by the DFC; there is no runtime path for an adapter file.

## Gemma4-E2B (needs HailoRT 5.5.0)
The Gemma4-E2B HEF (`https://dev-public.hailo.ai/v5.5.0/blob/Gemma4-E2B-Instruct.hef`, 3.34 GB) works too.
- **Host library, driver and firmware must all be 5.5.0** (apt only has 5.3.0). Build libhailort 5.5.0 with the PoC repo's patch and pass
  `-DHAILORT_LIBRARY=... -DHAILORT_INCLUDE_DIR=...` to CMake. After the update, the system's 5.3.0 hailort tools fail with a version mismatch.
- Stub GGUF: `scripts/hailo-make-stub-gguf.py models/ggml-vocab-gemma-4.gguf <HEF> gemma4-e2b-hailo.gguf --n-embd 1536 --n-head 8 --n-head-kv 1`.
  Use `llama-server --jinja` for the chat template (Gemma4 puts its thinking into `reasoning_content`, so give `max_tokens` some room).
- Measured (Pi 5, patched libhailort 5.5.0): ~21 s load, lowest MemAvailable while loading ~3.7 GB, ~5.5 tok/s decode, TTFT ~0.5 s (17-20 tokens).
  Context 2048 (sliding window 512 + full attention). Rollback is bit-exact as with Qwen (`tests rollback` 10/10).
- Supported: Qwen2.5, Qwen3-VL-2B (language part) and Gemma4-E2B HEFs. Other families are untested.
- **Gemma4-E4B is not supported**: no official HEF is published, and building one with DFC 5.3.0 failed even for a single layer (also at E2B's dimensions); see section 10 of `docs/hailo-10h-backend-research.md` (Japanese) and Issue #12. If an official HEF appears, the E2B procedure should apply.
