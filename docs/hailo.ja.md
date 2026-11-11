# Hailo-10H バックエンド（私的な実験）

[English](hailo.md)

Hailo-10H 用の LLM の HEF（例: hailo-ollama に同梱の Qwen2.5-1.5B-Instruct）を、通常の llama.cpp の API から動かします。
Transformer の計算はすべてアクセラレータ側で行い、llama.cpp はトークナイザ、サンプラー、シーケンスの管理を担当します。
上流（公式）への提出は想定していません。

設計・計測結果・PoC は `docs/hailo-10h-backend-research.md` と、
https://github.com/nayukinet-AI-Lab/hailo-llm-poc（private）にあります。

## 仕組み
| 部品 | ファイル |
|---|---|
| `LLM_ARCH_HAILO`（"hailo"）、GGUF キー `hailo.hef_path` | `src/llama-arch.*` |
| モデル: ロード時に HEF を開く。グラフは `ggml_custom_4d` 1 つだけ（トークンと位置を受け取り、最後のトークンの logits を返す） | `src/models/hailo.cpp` |
| メモリ: シーケンス長だけを管理する（KV キャッシュ本体はデバイス側）。プレフィックスの再利用は `llama_memory_seq_rm(0, p, -1)`。デバイスは次の評価時に遅延して巻き戻す | `src/llama-memory-hailo.*` |
| HailoRT のドライバ（前処理の移植、prefill/tbt の切り替え、巻き戻し）。不透明ハンドルの裏に隠している | `src/llama-hailo.*`, `src/hailo/hailo_llm.hpp` |
| テンソルなし GGUF の生成スクリプト（トークナイザ＋ HEF のパス） | `scripts/hailo-make-stub-gguf.py` |

## ビルドと実行
```sh
cmake -S . -B build-hailo -DLLAMA_HAILO=ON -DCMAKE_BUILD_TYPE=Release   # libhailort とヘッダが必要
cmake --build build-hailo --target llama-completion -j3

python3 scripts/hailo-make-stub-gguf.py models/ggml-vocab-qwen2.gguf \
    /usr/share/hailo-ollama/models/blob/sha256_5310176848638505fbc28add04ba60c97abe345cdb0ec7e3b8ffaa4b0a8c65dd qwen2.5-1.5b-hailo.gguf
build-hailo/bin/llama-completion -m qwen2.5-1.5b-hailo.gguf -cnv -sys "You are a helpful assistant." -c 2048 --temp 0
```
環境変数 `$LLAMA_HAILO_HEF` で、GGUF に書かれた HEF のパスを上書きできます。

**実機で動かすときの注意**: ロード時のメモリが大きいので、PoC リポジトリの `safe-run.sh`（メモリ監視）と
`run-capped.sh`（cgroup の上限）経由で実行してください。詳しくは `CLAUDE.md` を参照。

## llama-server
`llama-server -m qwen2.5-1.5b-hailo.gguf -c 2048 -np 1 --no-warmup` で動きます
（デバイスが持てるシーケンスは 1 つなので `-np 1` にします）。
`scripts/hailo-server-smoke.sh` で確認済みです（ロード約 50 秒、デコード約 6.7 tok/s）。
- 複数ターンのリクエストで、デバイスの KV キャッシュを再利用します（`cache_n` が共通プレフィックスの長さ。`cache_prompt` の有無で出力は同一）。
- 同時リクエストは、1 つしかないスロットの後ろで順番待ちになり、すべて完了します。ストリーミングも動きます。
- 2048 トークンを超えるプロンプトは HTTP 400（`exceed_context_size_error`）で拒否されます。
  生成中に上限へ達した場合は、既定では `finish_reason: "length"` で止まります（サーバーは健全なまま）。
- **コンテキストシフト**: `--context-shift`（リクエストの `n_keep` で先頭を保持）を付けると、上限に達したとき中間を捨てて生成を続けられます。
  デバイスの KV には古い位置が焼き込まれていて後から詰められないため、シフトごとに「残る部分」をデバイスで再 prefill します
  （約 77 tok/s なので、残りが 1000 トークンなら約 13 秒。約 1000 トークン生成するごとに 1 回）。結果は、編集後の列を最初から評価した場合とビット一致します
  （PoC の `shifttest`: Qwen2.5 と Gemma4 で確認。`-c 600` のサーバーで 1100 トークンを 2 回のシフトを挟んで生成）。

## 制約（実測: Raspberry Pi 5 8GB、HailoRT 5.3.0 / 5.5.0）
- **ホストメモリ**: 標準の libhailort は HEF を network group ごとに二重に確保するため、ロードに約 25 秒かかり、ピークは約 6.9GB、ロード後も約 4.5GB が常駐します。
  **PoC リポジトリの `patches/` にあるパッチ版 libhailort を使うと、ピーク約 2.4GB、定常 約 2.3GB（HEF 1 つ分）、ロード約 12 秒に下がります**（`LD_LIBRARY_PATH` で指定。システムの hailort は変更しません）。
  どちらの場合も、メモリ監視と cgroup の上限（`safe-run.sh`、`run-capped.sh`）を使ってください。hailo-ollama とは、メモリの面で同時に動かせません。
- シーケンスは 1 つ（seq_id 0）、n_ctx は 2048 以下（デバイスの KV サイズ）。超えると出力が壊れるため、拒否します（コンテキストシフトは上記）。
- logits が得られるのはバッチの最後のトークンだけです。embeddings 入力、状態の保存と復元、`seq_cp` は未対応です。
- サンプリングは llama.cpp のサンプラーで行います（logits は float32 で返る）。デコード約 6.7 tok/s、短いプロンプトの TTFT は約 0.4 秒です。
- 状態の保存と復元は未対応です。サーバーのプロンプトキャッシュが保存を試みても、復元は必ず失敗として扱い、プロンプトを再処理します（`failed to restore state` のログは正常な動作です）。

## Qwen3 系（HailoRT 5.5.0 で確認）
- `https://dev-public.hailo.ai/v5.5.0/blob/Qwen3-1.7B-Instruct.hef`（2.96GB）は、`hailo-config.json` の `model_name` が **`Qwen3-VL-2B-Instruct`**（言語部分）です。
  Qwen2.5 と同じ構造で、PoC の前処理を変えずに動きます。スタブ GGUF は
  `scripts/hailo-make-stub-gguf.py models/ggml-vocab-qwen2.gguf <HEF> out.gguf --n-embd 2048 --n-head 16 --n-head-kv 8` で作ります。
- 実測（Pi 5、パッチ版 libhailort 5.5.0）: ロード約 21 秒、TTFT 約 0.6 秒（42 トークン）、デコード約 4.7 tok/s。
  `tests rollback` と `shifttest` は完全一致（`max|dlogit|=0.0000`）、サーバーのスモークテストは全項目合格です。
- **Qwen3-4B-Instruct-2507（5.66GB）は、このバックエンドでは動きません。** `InferModel` 経由だと、HEF が network group ごとにデバイスへ送られ、
  デバイス上の `hailort_server` に HEF が 2 つ分確保されて、デバイスの RAM（8GB）で OOM になります（`hailortcli logs runtime` に出ます。復帰は自動）。
  公式の GenAI API（hailo-ollama）は HEF を 1 回だけ送るので、同じ HEF でも動きます。目安として、HEF が約 3.5GB 以下のモデルがこのバックエンドの対象です。
- Qwen3.5 の公式 HEF は公開されていません。
- **LoRA アダプタは付けられません。** Hailo の LoRA は、DFC で HEF にコンパイル済みの別の network group（`<lora_name>__prefill` / `__tbt`）を選ぶ仕組みで、実行時にファイルを渡す口はありません。

## Gemma4-E2B（HailoRT 5.5.0 が必要）
Gemma4-E2B の HEF（`https://dev-public.hailo.ai/v5.5.0/blob/Gemma4-E2B-Instruct.hef`、3.34GB）も動きます。
- **ホスト・ドライバ・ファームウェアを 5.5.0 に揃える必要があります**（apt には 5.3.0 までしかありません）。5.5.0 の libhailort は
  PoC リポジトリのパッチを当ててビルドし、`-DHAILORT_LIBRARY=... -DHAILORT_INCLUDE_DIR=...` で llama.cpp に指定します。
  更新すると、システムの hailort 5.3.0 のツールはバージョン不一致で動かなくなります。
- スタブ GGUF: `scripts/hailo-make-stub-gguf.py models/ggml-vocab-gemma-4.gguf <HEF> gemma4-e2b-hailo.gguf --n-embd 1536 --n-head 8 --n-head-kv 1`
  を実行します。`llama-server --jinja` でチャットテンプレート（Gemma4 は `reasoning_content` に思考を出すので、`max_tokens` は多めに）が使えます。
- 実測（Pi 5、パッチ版 libhailort 5.5.0）: ロード約 21 秒、ロード中の空きメモリ最低 約 3.7GB、デコード約 5.5 tok/s、TTFT 約 0.5 秒（17〜20 トークン）。
  コンテキストは 2048（sliding window 512 + 全体）。ロールバックは Qwen と同様にビット一致（`tests rollback` 10/10）。
- 対応は Qwen2.5、Qwen3-VL-2B（言語部分）、Gemma4-E2B の HEF です。ほかのモデル系列は未確認です。
- **Gemma4-E4B は未対応です**: 公式の HEF が未公開で、DFC 5.3.0 による自作は 1 層（E2B と同じ寸法でも）がコンパイルできませんでした（詳細は `docs/hailo-10h-backend-research.md` の第 10 章、Issue #12）。公式 HEF が出れば、E2B と同じ手順で試せる見込みです。
