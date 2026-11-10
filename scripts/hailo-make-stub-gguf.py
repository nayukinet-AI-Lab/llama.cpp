#!/usr/bin/env python3
"""Make a tensor-less "hailo" GGUF: the tokenizer of an existing GGUF + the path of a Hailo-10H LLM HEF.

The transformer itself runs on the accelerator (see src/models/hailo.cpp), so the GGUF only carries the
vocab, a few hyper-parameters and the HEF path.

usage: hailo-make-stub-gguf.py <vocab-source.gguf> <model.hef> <out.gguf> [--ctx 2048]
  e.g. hailo-make-stub-gguf.py models/ggml-vocab-qwen2.gguf /usr/share/hailo-ollama/models/blob/sha256_... qwen2.5-1.5b-hailo.gguf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("vocab_gguf")
ap.add_argument("hef")
ap.add_argument("out")
ap.add_argument("--ctx", type=int, default=2048, help="on-device KV size (2048 for the hailo-ollama Qwen2.5 HEF)")
ap.add_argument("--n-embd", type=int, default=1536)
ap.add_argument("--n-head", type=int, default=12)
ap.add_argument("--n-head-kv", type=int, default=2)
args = ap.parse_args()

src = gguf.GGUFReader(args.vocab_gguf)
w = gguf.GGUFWriter(args.out, "hailo")

w.add_name("hailo-" + Path(args.hef).name[:16])
w.add_context_length(args.ctx)
w.add_embedding_length(args.n_embd)
w.add_block_count(1)  # the layers are on the accelerator
w.add_head_count(args.n_head)
w.add_head_count_kv(args.n_head_kv)
w.add_string("hailo.hef_path", str(Path(args.hef).resolve()))

# copy the tokenizer.* keys as they are
for key, field in src.fields.items():
    if key.startswith("tokenizer."):
        t = field.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_key_value(key, field.contents(), t, sub_type=field.types[-1])
        else:
            w.add_key_value(key, field.contents(), t)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {args.out}")
