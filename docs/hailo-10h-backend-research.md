# Hailo-10H を llama.cpp のバックエンドとして動かすための調査レポート（第1段階）

- 調査日: 2026-11-10
- 対象環境: Raspberry Pi 5 (8GB) + Raspberry Pi AI HAT+ 2 (Hailo-10H, オンボード DRAM 8GB)
- 調査方法: 実機での読み取り調査（ファイル変更・インストールなし）＋ Web 調査（Hailo 公式 GitHub / ドキュメント / コミュニティフォーラム）
- 記法: **[実機確認]** = この Pi 上で確認、**[ソース確認]** = HailoRT のソースコードで確認、**[公開情報]** = URL 記載の Web 情報、**[推測]** = 未検証の推論

---

## 0. 結論サマリ

1. **公式 HEF（Qwen2.5 / Qwen3 / Llama3.2 / Gemma4-E2B などの dense モデル）を llama.cpp から動かすだけなら、Hailo の対応を待つ必要はない見込み。**
   - LLM の実行ループ（prefill / token-by-token、KV キャッシュ、サンプリング）は HailoRT の **オープンソース（MIT）** のサーバーコードに実装されています。
   - このサーバーは、ホストからも使える**公開 C++ API**（`InferModel` + KV キャッシュ API）だけで HEF を動かしています。[ソース確認]
   - したがって、同じ処理を llama.cpp 側の C++ で再実装すれば、ロジットをホストで受け取れます。llama.cpp の sampler や grammar、server がそのまま使える構成が理論上可能です。
2. **新しいアーキテクチャ（MoE、Qwen3.5 の Gated DeltaNet、任意の fine-tune モデル）を HEF で動かすのは、現状 Hailo 次第。**
   - Hailo は「LLM の自前コンパイルは非サポート」と明言しています（LoRA のみ可）。[公開情報]
   - MoE と Qwen3.5 の公式 HEF は存在しません。HailoRT の GenAI ランタイムにも、MoE ルーティングや線形アテンション（再帰状態）の処理はありません。[ソース確認/公開情報]
   - llama.cpp 側で「CPU と Hailo のハイブリッド分割」を実装する道は技術的にはあります。ただし DFC（コンパイラ）の制約、呼び出しのレイテンシ、精度の問題から、**CPU 単体より速くなる見込みは低い**です。[推測]
3. **性能の期待値には注意が必要。**
   - 公式値は 1.5B クラスで約 7〜10 tok/s、4B クラスで約 2 tok/s、コンテキストは全モデル 2048 です。
   - Pi 5 の CPU（llama.cpp）と同等か、モデルによっては CPU のほうが速いという第三者レビューがあります。[公開情報]
   - Hailo を使う価値は、**速度よりも「CPU を空けられる」「消費電力が約 2〜3W」**という点にあります。

---

## 1. 実機環境の状態 [実機確認]

| 項目 | 内容 |
|---|---|
| デバイス | `HAILO10H`, PCI `0001:01:00.0` (vendor 0x1e60, device 0x45c4) |
| ファームウェア | 5.3.0 (`/lib/firmware/hailo/hailo10h/` に `fitImage`, `image-fs` ＝ デバイス内 Linux イメージ) |
| カーネルモジュール | `hailo1x_pci` |
| PCIe リンク | **Gen3 x1（8 GT/s、実効 約 1 GB/s）**。AI HAT+ 2 では自動で Gen3 に設定される |
| パッケージ | `hailort 5.3.0`, `hailort-pcie-driver 5.3.0`, `hailo-gen-ai-model-zoo 5.1.1` |
| ホスト RAM | 7.9 GiB |

### 1.1 HailoRT のヘッダとライブラリ
- ヘッダ: `/usr/include/hailo/`（`hailort.hpp`, `vdevice.hpp`, `infer_model.hpp`, `hef.hpp` …）
- GenAI ヘッダ: `/usr/include/hailo/genai/{common.hpp, llm/llm.hpp, vlm/vlm.hpp, speech2text/speech2text.hpp}`
- ライブラリ: `/usr/lib/libhailort.so` → `libhailort.so.5.3.0`（GenAI の実装もこの中に含まれる）
- CMake: `/usr/lib/cmake/HailoRT/HailoRTConfig.cmake`（`find_package(HailoRT)` で使える）
- ⚠️ `/usr/lib/libhailort.so.5.1.1 → 5.3.0` という**どのパッケージにも属さない手作業のシンボリックリンク**があります。hailo-ollama（5.1.1 でビルド）は、このリンク経由で 5.3.0 上で動いています。

### 1.2 hailo-ollama
- `/usr/bin/hailo-ollama`（デバッグ情報付き）。依存は libhailort, libssl, libcrypto, libusb, libz, libzstd, libudev, libcap
- 設定: `/etc/xdg/hailo-ollama/hailo-ollama.json`（`0.0.0.0:8000` で待ち受け、モデルは `dev-public.hailo.ai` から取得）
- マニフェスト: `/usr/share/hailo-ollama/models/manifests/`（qwen2 / qwen2.5-instruct / qwen2.5-coder / llama3.2-3b / deepseek_r1_distill_qwen の 5 種）
- ダウンロード済み HEF: qwen2.5-instruct 1.5b のみ（`models/blob/sha256_5310…`, 2.36GB）
- ソースは公開されています: https://github.com/hailo-ai/hailo_model_zoo_genai （MIT、Ollama/OpenAI 互換の REST サーバー）。[公開情報]
- 注意: `hailo-ollama --help` は help を出さずにサーバーとして起動します。

### 1.3 HEF の構造（`hailortcli parse-hef`）

1 つの HEF に、`<model>__prefill`（96 トークン単位）と `<model>__tbt`（1 トークン単位）の 2 つのネットワークグループが入っています。

| | Qwen2.5-1.5B-Instruct（DFC 5.1.1） | `portable-alice/models/hef/Qwen3-1.7B-Instruct.hef`（DFC 5.3.0） |
|---|---|---|
| 内部名 | `qwen2__prefill` / `qwen2__tbt` | `Qwen3-VL-2B-Instruct-LLM__prefill` / `__tbt` ※中身は Qwen3-VL-2B の LLM 部 |
| コンテキスト数 | prefill 157 / tbt 101 | prefill 137 / tbt 134 |
| 出力 | UINT8 `1x1x37984` × 4（= 151936 語彙のロジット） | 同じ |

入力 6 本の意味は、HailoRT サーバーの `pre_process.hpp` で確認しました。[ソース確認]

| 名前の接尾辞 | 意味 | Qwen2.5-1.5B の形状 |
|---|---|---|
| `input_layer1` | トークン埋め込み（hidden size） | UINT16 ×1536 |
| `input_layer2` | アテンションマスク | UINT8 ×24576（= 12 × 2048 と推測） |
| `input_layer3` / `4` | Q 用 RoPE cos / sin | UINT8 ×1536 |
| `input_layer5` / `6` | K 用 RoPE cos / sin | UINT8 ×256 |

- 既定値は `KV_CACHE_SIZE=2048`, `PREFILL_INPUT_TOKENS_SIZE=96`, `NUM_ATTENTION_MASK=12`, `NUM_KEY_VALUE_HEADS=2` です。
- **KV キャッシュは入出力に現れず、デバイスの DRAM 上に保持されます。**
- HEF の中には `tokenizer.json`、`embeddings.bin`、`rope_theta_data.bin`、`hailo-config.json` が外部リソースとして埋め込まれています。[実機確認/ソース確認]

---

## 2. Hailo GenAI の実行アーキテクチャ

```
 Raspberry Pi 5 (host)                         Hailo-10H (デバイス内 Linux, aarch64)
 ┌──────────────────────────┐   PCIe Gen3x1   ┌────────────────────────────────────────┐
 │ アプリ (hailo-ollama 等)  │                 │ hailort_server (genai server)          │
 │  └ hailort::genai::LLM   │ ── RPC ───────▶ │  ├ tokenizer (tokenizer.json)          │
 │     (RPC クライアント)    │   port 12145    │  ├ embedding lookup (embeddings.bin)   │
 │                          │                 │  ├ RoPE / mask 生成 (pre_process)       │
 │  └ hailort::VDevice /    │                 │  ├ InferModel: __prefill / __tbt        │
 │    InferModel (汎用)      │ ──────────────▶ │  │   + KV cache (device DRAM)           │
 └──────────────────────────┘                 │  └ sampling (post_process)              │
                                              └────────────────────────────────────────┘
```

- `libhailort` に含まれる GenAI の `LLM` クラスは、`LLM_Create_Request(hef_path, lora_name)`、`LLM_Generator_Generate_Request`、`LLM_Tokenize_Request`、`LLM_Acquire_KV_Cache_Request` などを送る **RPC クライアント**です。[実機確認: ライブラリ内の文字列]
- 実際の LLM ループは `hailort/hailort_server/genai/llm/` にあり、デバイス上で動きます。[ソース確認/公開情報]
- HailoRT のソースは公開されています: https://github.com/hailo-ai/hailort （MIT。タグ v5.0.0〜v5.5.0）
  - クライアント: `hailort/libhailort/src/genai/llm/llm.cpp`
  - サーバー: `hailort/hailort_server/genai/llm/{llm_server.cpp, pre_process.cpp, post_process.cpp, llm_inference_manager.cpp, …}`
  - 共通部: `hailort/common/genai/`（tokenizer, embedding_tables, protobuf スキーマ）

**サーバーが HEF をどう動かしているか**（`llm_inference_manager.cpp` / `llm_server.cpp`）[ソース確認]
- `vdevice->create_infer_model(hef, "<model>__prefill")` を呼び、続けて `model->set_enable_kv_cache(true)` を設定 → configure → bindings → `run()`
- prefill の後に `update_cache_offset(+chunk)` を呼び、tbt の後に `update_cache_offset(1)` を呼ぶ
- リセットは `init_cache(0)`、巻き戻しは `update_cache_offset(-n)`
- コンテキストの保存・復元は `get_cache_buffers()` / `update_cache_buffer()` で行う

**いずれも `/usr/include/hailo/infer_model.hpp` で公開されている API です。** ホスト側から同じ呼び出しを行えば、同じことを再現できる可能性が高いです。[推測。PoC での検証が必要]

### 公開 GenAI API（`llm.hpp`）でできること・できないこと
- できる: `generate()`（テキストまたは JSON メッセージを入力してテキストをストリーミング出力）、`tokenize()`、`save_context()` / `load_context()`、`clear_context()`、temperature / top_p / top_k / frequency_penalty / seed の指定、停止トークンの設定
- `optimize_memory_on_device=true` にすると、トークナイズと埋め込み参照がクライアント（ホスト）側に移ります。
- **できない: ロジットの取得、1 トークンずつの外部制御。** そのため、この API の上では llama.cpp の sampler や grammar（JSON schema 制約）を使えません。

---

## 3. 公式モデルと性能 [公開情報]

出典: https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst （v5.5.0、全モデルともコンテキスト 2048）

| モデル | 量子化 | TTFT (s) | tok/s |
|---|---|---|---|
| Llama3.2-1B | A8W4 | 0.35 | 9.82 |
| Qwen2-1.5B | A8W4 | 0.32 | 8.02 |
| Qwen2.5-1.5B | A8W4 | 0.37 | 7.32 |
| Qwen2.5-Coder-1.5B | A8W4 | 0.32 | 8.13 |
| DeepSeek-R1-Distill-Qwen-1.5B | A8W4 | 1.45 | 7.59 |
| Qwen3-1.7B | A8W4 | 0.62 | 4.72 |
| Qwen3-4B-2507 | A16W4 | 1.53 | 2.07 |
| **Gemma4-E2B**（テキストのみ） | A16W4 | 0.55 | 5.47 |
| Qwen3-VL-4B | A16W4 | 3.59 | 2.29 |
| Llama3.2-3B（v5.1.1 のみ。その後削除） | — | 1.47 | 2.67 |

- VLM: Qwen2-VL-2B, Qwen3-VL-2B/4B。音声: Whisper Tiny / Base / Small / Medium。
- **v5.5 の HEF の多くは HailoRT 5.5.0 専用です。** この環境（5.3.0）で Gemma4-E2B などの最新 HEF を使うには、HailoRT・ドライバ・ファームウェアのアップグレードが必要です。
- Hailo-10H の仕様: INT4 で 40 TOPS、INT8 で 20 TOPS、典型的な消費電力 2.5W。AI HAT+ 2 は 8GB DRAM を搭載し、「約 6B パラメータまで」とされています。
  - https://hailo.ai/products/ai-accelerators/hailo-10h-ai-accelerator/
  - https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html
- 第三者評価: "The Pi's built-in CPU trounces the Hailo 10H"。Qwen2.5-Coder-1.5B だけが CPU に近い速度でした。https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2

---

## 4. 新しいモデル（MoE / Gemma 4 / Qwen3.5）を HEF で動かせるか

| モデル系統 | 公式 HEF | HailoRT ランタイムの対応 | 判定 |
|---|---|---|---|
| **Gemma 4 E2B** | ✅ あり（v5.5.0, `gemma4:e2b`, 3.11GB, A16W4, テキストのみ, ツール呼び出しなし） | PLE（per-layer embeddings）、sliding window アテンショングループ、コードブック圧縮埋め込みに対応済み | **動く**（HailoRT 5.5.0 への更新が必要） |
| Gemma 4 E4B 以上 / Gemma 3 / 3n | ❌ 見当たらない | sliding window や PLE の仕組みはある | **Hailo の HEF 提供待ち** |
| **Qwen3 dense**（1.7B, 4B-2507, VL-2B/4B） | ✅ あり | 対応済み（mRoPE、deepstack も） | **動く** |
| **Qwen3.5**（dense: 0.8B/2B/4B/9B/27B、MoE: 35B-A3B 以上） | ❌ なし | Gated DeltaNet（線形アテンション、3:1 ハイブリッド）の再帰状態を扱うコードがない | **現状は不可** |
| **MoE 全般**（Qwen3-30B-A3B, gpt-oss, OLMoE, Granite MoE…） | ❌ なし | ルーティングやエキスパート処理のコードがない。DFC が動的な top-k ルーティングに対応しているかの文書もない | **現状は不可** |

補足:
- **容量の制約**: 30B-A3B 級の MoE は 4bit でも 15GB 以上あり、8GB の DRAM に載りません。[推測] 現実的なのは数 B 以下の小型 MoE だけです。
- Qwen3.5 については https://huggingface.co/blog/mlabonne/qwen35 を参照。
- 自作の MoE を DFC 5.3.0 でコンパイルしたという自己公開のホワイトペーパーはありますが、検証されていません。https://axonml-hailo.pages.dev/whitepapers/research/chimera__hailo10h_whitepaper.html

### 4.1 x86 で自分で HEF を作れるか
- **公式見解: LLM の自前コンパイルは非サポート**（LoRA アダプタのみ可）。時期も示されていません。
  - https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368
  - https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497
- Hailo 社内のフローは、prefill / tbt の構成と KV キャッシュ構造を含む事前最適化済みの HAR から始まり、QuaRot + GPTQ で量子化しています。https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/
- DFC（Dataflow Compiler）は x86_64 Linux 専用で、Developer Zone に登録すれば無償で入手できます。Hailo-10H 向けは v5.x です（Model Zoo は v5.4.0）。目安は Ubuntu 22.04/24.04、RAM 16〜32GB、GPU は任意です。[公開情報、公式要件は未確認]
- **コミュニティの実験**: https://github.com/l-nmch/hailo-10h-llm-compiler
  - DFC 5.3.0 の KV キャッシュ機能（`set_kv_cache_global_params`）を使って `__prefill` / `__tbt` の HEF を生成し、hailo-ollama で動かせています。
  - ただし、まともに出力されるのは TinyStories-25M だけです。hidden size 576 以上では劣化し、Gemma 系の交互アテンションには非対応で、「highly experimental」とされています。
- Transformer のエンコーダ（MiniLM など）を DFC 5.3.0 でコンパイルした報告はあります。ただし 16bit 層でアロケータがクラッシュする、8bit で精度が落ちる、大きな中間テンソルで割り当てに失敗する、といった問題が報告されています。Hailo スタッフは「グラフを切って CPU で処理せよ」と助言しています。[公開情報]

---

## 5. 「Hailo の対応待ち」か「llama.cpp の C++ 実装で対応できる」か

### 5.1 実装方式の比較

| 方式 | 内容 | Hailo 対応待ち？ | llama.cpp との統合度 | 難易度 / リスク |
|---|---|---|---|---|
| **A. GenAI API ラッパー** | llama-server などから `hailort::genai::LLM` を呼ぶ | 不要 | 低い（sampler、grammar、ロジット、`n_probs` などが使えない。実質 hailo-ollama と同じ） | 低 |
| **B. HEF 直接駆動（推奨）** | `pre_process.cpp` 相当（埋め込み、マスク、RoPE の量子化）と KV キャッシュ操作を llama.cpp 側の C++ に実装し、`__prefill` / `__tbt` を `InferModel` で直接実行。UINT8 ×4 のロジットを逆量子化して llama.cpp に返す | **公式 HEF なら不要** | **高い**（llama.cpp の tokenizer、chat template、sampler、grammar、server、slot がそのまま使える） | 中。未文書の内部仕様（量子化パラメータ、`hailo-config.json`）への依存がある。HailoRT の更新で壊れる可能性がある |
| **C. 層単位のハイブリッド分割** | ggml グラフのうち dense 部分（アテンションの射影や FFN の GEMM）を小さな HEF に分けて Hailo で実行し、ルーティングや DeltaNet の再帰は CPU で処理 | DFC が使えれば不要 | 高い | **高い**。DFC の制約、8bit の精度、層ごとの呼び出しレイテンシ（数十〜数百回/トークン）、KV キャッシュの扱い。CPU 単体より遅くなる可能性が高い [推測] |
| D. 新アーキテクチャの丸ごと HEF 化 | MoE や Qwen3.5 を 1 つの HEF にする | **必要**（公式フローが非公開） | — | llama.cpp 側では解決できない |

### 5.2 判断
- **dense の公式 HEF（Qwen2/2.5/3、Llama3.2、DeepSeek-R1-Distill、Gemma4-E2B）→ 方式 B で、llama.cpp の C++ 実装だけで対応できる可能性が高い。**
  - 根拠: デバイス上のサーバー自体が公開 API（`create_infer_model`、`set_enable_kv_cache`、`update_cache_offset`、`init_cache`、`get_cache_buffers`）だけで HEF を動かしていて、そのソースが MIT で読めるため。
  - 未検証の最大リスクは「LLM の HEF をホストの `InferModel` から直接 configure できるか」です（GenAI 用のスケジューラ必須の制約、デバイス側サーバーとの排他など）。これは第2段階の PoC で最初に確認します。
- **Gemma 4 E4B 以上 / Gemma 3 / Qwen3.5 / MoE → HEF 自体が存在しないので、Hailo の対応（HEF 提供または LLM コンパイルフローの公開）を待つ必要がある。**
  - llama.cpp 側の工夫（方式 C）で回避する道はありますが、性能面で割に合わない見込みです。研究テーマとしてなら可能です。
  - 小型 dense の Qwen3.5（0.8B / 2B）で「DeltaNet 層は CPU、gated attention + FFN は Hailo」という分割を試すのは、方式 C の中では最も現実的な実験候補です。ただし前提として、DFC で Transformer ブロックを十分な精度でコンパイルできる必要があります。

### 5.3 既存の llama.cpp × Hailo の取り組み [公開情報]
- Hailo 公式の fork: https://github.com/hailo-ai/llama.cpp
  - 変更は「mtmd : add optional Hailo NPU vision encoder」だけです（`-DLLAMA_HAILO=ON`、`--mmproj` に `.hef` を指定）。Qwen3-VL の画像エンコーダ用で、**LLM 本体のバックエンドはありません。**
- コミュニティ: https://github.com/hackdefendr/llama.cpp （`tools/hailo`）
  - GenAI API をラップした独立サーバー（方式 A 相当）で、ggml や sampler は使っていません。

---

## 6. 方式 B を llama.cpp に組み込む設計案（たたき台）

llama.cpp の中では、OpenVINO バックエンド（`ggml/src/ggml-openvino/`）が「グラフをまとめて別ランタイムで実行する」タイプとして最も近い前例です。ただし Hailo の場合は HEF がモデル全体を事前コンパイルしたものなので、**ggml の演算単位の offload ではなく「モデル丸ごと 1 つの演算」として扱う**のが自然です。

1. **モデルファイル（GGUF）**
   - 元の HF モデルから vocab / tokenizer / chat template / ハイパーパラメータだけを持つ GGUF を作ります（重みなし、または埋め込みテーブルだけ）。
   - メタデータに `hailo.hef_path` を追加します。埋め込み・RoPE・トークナイザは HEF 内の `embeddings.bin`、`rope_theta_data.bin`、`tokenizer.json` を使うこともできます。
2. **アーキテクチャ** `LLM_ARCH_HAILO`（`src/models/hailo.cpp`）
   - グラフは「入力トークン → `ggml_custom_4d`（コールバック内で prefill または tbt を実行）→ logits `[n_vocab, n_outputs]`」の 1 ノードだけです。
   - 当初は CPU バックエンド上のカスタム演算で十分で、専用の `ggml-hailo` バックエンドは必須ではありません。
3. **メモリ（KV）** `llama_memory_i` を実装した `llama_memory_hailo`
   - 位置の管理: `seq_rm` → `update_cache_offset(-n)` / `init_cache`
   - 状態の保存・復元: `state_write` / `state_read` → `get_cache_buffers` / `update_cache_buffer`
   - 制約: シーケンスは 1 本だけ（`--parallel 1`）、`n_ctx ≤ 2048`、context shift なし。
4. **バッチ**
   - prefill は 96 トークン単位（端数はパディングするか tbt で処理）、decode は 1 トークン単位です。
   - `n_ubatch` を 96 に合わせ、ロジットは最後のトークンの分だけ返します。
5. **出力**
   - UINT8 ×4 を連結し、vstream の量子化情報（scale / zero point）で float に逆量子化してから、llama.cpp の sampler に渡します。

---

## 7. 次の段階（提案）

| 段階 | 内容 | 判定基準 |
|---|---|---|
| **2. PoC（llama.cpp 外）** ✅ 完了 | Pi 上の単体 C++ プログラムで、Qwen2.5-1.5B の HEF を `InferModel` で直接実行（`pre_process.cpp` を移植）し、greedy でテキストを生成する | **成功**: 正しい出力、decode 6.6 tok/s（公式 7.32）、TTFT 378 ms。詳細は第9章 |
| 3. llama.cpp 統合 | 第6章の `LLM_ARCH_HAILO` とカスタム演算、`llama_memory_hailo` を実装し、llama-server から利用する | sampler / grammar / slot save が動くか |
| 4. 環境更新（任意） | HailoRT / ドライバ / ファームウェアを 5.5.0 に揃え、Gemma4-E2B の HEF を試す | 5.1.1 用シンボリックリンクの整理も含む |
| 5. 研究（任意） | 方式 C: DFC（x86）で Transformer ブロックをコンパイルし、Qwen3.5-0.8B のハイブリッド実行を検証する | 精度と速度を CPU 単体と比較する |

---

## 8. 未確認・リスク一覧
- ~~ホストの `InferModel` から LLM の HEF を直接 configure できるか~~ → **できる**ことを第2段階で確認（第9章）。ただし hailo-ollama との同時利用は未検証
- `get_cache_buffers()` をホストから呼ぶとデバイスとの通信が切断される → コンテキストの保存・復元（llama.cpp の slot save）は別の方法を考える必要がある
- `hailo-config.json` の各パラメータ（`frame_repeat`、量子化パラメータなど）は非公開の仕様で、HailoRT の版によって変わる可能性がある
- 呼び出し 1 回あたりのレイテンシ、ネットワークグループの切り替えコスト（公表値なし）
- DFC 5.x の公式なサポート演算一覧と、EULA の個人利用・商用利用の条件
- この環境では hailort 5.3.0 と gen-ai-model-zoo 5.1.1 の版が混在している（手作業のシンボリックリンクで動作）

---

## 9. 第2段階 PoC の結果（2026-11-10）

PoC のコード: `/home/tamai/develop/hailo-llm-poc/`（詳細は同フォルダの README.md）

- **ホストから LLM の HEF を直接実行できました。** Qwen2.5-1.5B-Instruct の HEF を、公開 `InferModel` API と前処理の移植（約 150 行）だけで駆動し、正しいテキストを生成できました。ロジット（float、151936 次元）はホストで受け取れます。
- Hailo-10H では、ホストの `VDevice` / `InferModel` も RPC クライアント（`InferModelHrpcClient`）で、実行はデバイス上の `hailort_server` が担当します。公式 GenAI サーバーと同じ API 呼び出しが、ホストから RPC 越しにそのまま通ります。
- 性能:

| 項目 | PoC | 公式（hailo-ollama, MODELS.rst） |
|---|---|---|
| TTFT（41 トークン） | 378 ms | 370 ms（プロンプト長などの測定条件は不明） |
| decode | 6.6 tok/s（デバイス 135 ms + ホスト 約 15 ms / トークン） | 7.32 tok/s |
| セットアップ | 約 30 秒（HEF 2.36GB の転送 + configure） | — |

- 分かった制約:
  - `get_cache_buffers()` をホストから呼ぶと通信が切断される（デバイスは無事）。
  - 外部リソース（`embeddings.bin`、`rope_theta_data.bin`、`hailo-config.json`、`tokenizer.json`）は、HEF をメモリから開いた場合にだけ取得できる。
- **結論: 方式 B（第5章）は実現可能。** llama.cpp への統合（第3段階、第6章の設計）に進めます。

### 9.x 追加検証の結果（2026-11-10）
- 巻き戻し（`update_cache_offset(-n)`＋ホスト状態の再構築）は、新規評価と logit が完全一致（プレフィックス 10〜300 トークン）。会話のプレフィックス再利用が可能。
- 2048 トークンを超えるとデバイスは動き続けるが出力が崩れる。コンテキストのスライドや要約はホスト側（llama.cpp 側）で行う必要がある。
- **ホストメモリが最大のリスク**: ロード時ピーク約 6.9GB、常駐約 4.5GB（8GB の Pi では hailo-ollama との同時利用は現実的でない）。`create_infer_model(path)` のみ H10 で動作し、HEF を丸ごと読む。llama.cpp 統合でも同じ制約を受ける。
- 詳細は PoC リポジトリ（nayukinet-AI-Lab/hailo-llm-poc）の README。

## 10. 第3段階の結果（2026-11-10〜12）

llama.cpp バックエンド（`LLM_ARCH_HAILO`）として実装し、Issue #3〜#6 と #12 で次のことを確認しました。使い方と制約は `docs/hailo.md` を参照してください。

### 10.1 実現したこと
| Issue | 内容 | 結果 |
|---|---|---|
| #3 | Gemma4-E2B を動かす | HailoRT / ドライバ / FW を 5.5.0 に更新。5.5.0 の前処理（複数のアテンショングループ、sliding window マスク、PLE、パックされた埋め込み）を移植。デコード 5.5 tok/s（公式 5.47）、TTFT 0.46 秒、ロード 約 21 秒、ロード中の空きメモリ最低 約 3.7GB |
| #4 | サーバーのプロンプトキャッシュ | 状態の復元に失敗しても成功に見え、誤答が出る不具合を修正（保存は 4 バイトのマーカー、復元は必ず失敗として扱い、プロンプトを再処理） |
| #5 | （不採用） | 「実施しない」としてクローズ |
| #6 | コンテキストが 2048 を超えても続ける | 中間の削除を仮想履歴に記録し、次の評価で共通プレフィックスまで巻き戻して再 prefill（約 77 tok/s）。編集後の列を最初から評価した結果とビット一致（Qwen2.5 と Gemma4、`shifttest`）。`llama-server --context-shift` で 1100 トークンを 2 回のシフトで生成 |

- ホストメモリ: HEF を 1 回だけ読んで共有するパッチ（`hailo-llm-poc/patches/`）で、ピーク 約 6.9GB → 約 2.4GB（Qwen）、ロード 約 25 秒 → 約 12 秒。
- システムの hailort を 5.5.0 に揃えた（`/usr/lib/libhailort.so.5.5.0`、`hailortcli`、ヘッダ。deb は 5.3.0 のまま `apt-mark hold`）。`hailo-ollama` も 5.5.0 のライブラリで起動する。退避した 5.3.0 は `~/backup-hailo-5.3.0/`。
- Gemma4 の構成（HEF から読み取った値）: 2 つのアテンショングループ（sliding: KV 2048・窓 512、full: KV 2048）、トークン埋め込みは 2-bit パックのコードブック（262144×1536）、PLE は 4-bit パック（262144×8960）、出力は uint8 の 8 スライス（各 32768）。

### 10.2 Gemma4-E4B は自作 HEF で動かせるか（Issue #12）
**結論: 現時点では動かせる見込みが立たない。** 公式の E4B HEF は未公開（`Gemma4-E4B-Instruct.hef` は 404）で、自作の道も閉じていた。

- 公式見解は「Dataflow Compiler は GenAI 非対応、時期未定」（コミュニティ掲示板、2026-05/06）。E4B のコンパイルを試みた報告は複数あるが成功例はない。
- 試験環境: WSL2（x86_64、32 コア、RAM 46GB、RTX 4070 Ti SUPER 16GB）に、DFC 5.3.0 の Docker イメージを構築。非公式の `l-nmch/hailo-10h-llm-compiler`（MIT、実証は TinyStories-25M のみ）のパイプラインを、監査（ネットワーク・サブプロセス・削除処理なし）のうえで使った。
- 試験: Gemma4 の寸法の **Llama 型 1 層**（重みはランダム、語彙 32000）。ONNX 出力〜KV-cache 量子化（step 1〜5）は通り、SDK_NATIVE の cosine は 1.0。量子化済み HAR は 5.1GB。**HEF のコンパイル（step 6）が、すべての構成で 25 分〜1 時間強かけて失敗した。**

| 試験 | 寸法（1 層） | 結果 |
|---|---|---|
| E4B 寸法（seq 128/prefill 32） | hidden 2560、中間 10240、heads 8、kv 2、head_dim 256 | `__tbt` で L4 容量不足（利用可能 32、必要 37） |
| 同（64/16） | 同上 | Reshape の入出力ファクタ非対応 |
| 同（32/8） | 同上 | `Value doesn't fit in field` |
| E2B 寸法 | hidden 1536、中間 6144、kv 1、head_dim 256（134M） | 分割失敗（`Automri finished with too many resources`） |
| 標準 head_dim | hidden 2560、heads 20、kv 4、head_dim 128（258M） | 同上 |

- 注意: この試験は **Gemma4 の構造ではなく、Gemma4 の寸法に合わせた Llama 型の層**で、量子化レシピも**コミュニティ版の既定レシピ**（小さなモデル向け）だった。つまり「Gemma4 だから失敗」とは言えず、寸法（hidden 1536 以上）かレシピのどちらか（または両方）が原因。Hailo 公式の Qwen2-1.5B 用レシピ（リポジトリの `recipes/` にある）で、公式 HEF のある Qwen2.5-1.5B を試す追加検証を Issue #16 で行う。
- 公式 E2B と同じ寸法の 1 層（134M）すらコンパイルできないので、E4B 固有の問題ではなく、**現状の公開ツールチェーンでは hidden が約 1536 以上の層を扱えない**。コミュニティ版の実証範囲（hidden ≤ 288 が実機で正常、576 以上は精度劣化、24 層で分割エラー）とも整合する。公式の E2B/E4B は社内ツールチェーンで作られていると考えられる。
- 仮に 1 層が通っても、Gemma4 固有の構造（PLE、KV 共有 18 層、全体アテンション head_dim 512、部分 RoPE、softcapping）は別途の ONNX 出力部と、5.5.0 のランタイム契約（config）の作り込みが要る。
- デバイス側（Pi 5 の 8GB、HailoRT 5.5.0、前処理）は E2B の実績から E4B にも対応できる見込みで、HEF は 4〜5GB、デコードは 2.5〜3 tok/s 程度と見積もる。

**再開の条件**: 公式の E4B HEF が公開される、または DFC の新版が GenAI/Gemma4 に対応する。公開されたら `hefinfo55` で構造を確認し、E2B と同じ手順でスタブ GGUF を作って試す。

### 10.3 Qwen3 系と LoRA（Issue #14、2026-11-12）
- **動いたもの**: 公式 `Qwen3-1.7B-Instruct.hef`（v5.5.0、2.96GB）。中身は **Qwen3-VL-2B の言語部分**で、Qwen2.5 と同じ構造のため PoC の前処理を変えずに動いた。デコード 約 4.7 tok/s、ロード 約 21 秒。`tests rollback`・`shifttest`・サーバーのスモークテストはすべて合格（logit 完全一致）。
- **動かなかったもの**: `Qwen3-4B-Instruct-2507`（v5.5.0 で 5.66GB、v5.4.0 で 5.47GB）。`InferModel` 経由では、デバイスの `hailort_server` が OOM Kill される。原因は、`create_infer_model` が network group ごとに HEF 全体を送り、デバイス側で HEF が 2 つ分確保されること（デバイス RAM 8GB、予約を除いて約 7GB）。同じ HEF が公式の GenAI API（HEF を 1 回だけ送る）では動いたので、HEF 自体は正常。目安として、**このバックエンドの対象は HEF が約 3.5GB 以下のモデル**（Gemma4-E2B の 3.34GB は 2 倍で約 6.7GB となり、ぎりぎり収まる）。
- Qwen3.5 は公式 HEF が公開されていない。
- **LoRA は付けられない**: HailoRT の `lora_name` は、HEF にコンパイル済みの別 network group（`<lora_name>__prefill` / `__tbt`）を選ぶだけで、実行時にアダプタを渡す口はない。手元の公式 HEF に LoRA 用の枠もない。LoRA を載せるには DFC での再コンパイルが必要で、DFC 5.3.0 では 1 層もコンパイルできなかった（10.2）。橘ありすのデータ（`arisu_chan_*.jsonl`）による LoRA の作成と装着は、条件に合わないため実施していない。

#### デバイス側の二重確保と、ファームウェアにパッチを当てられるか（Issue #14 の補足）
- **ホスト側の二重確保（Issue #4）とは別の問題**。ホスト側（libhailort が HEF を network group ごとに読み直してコピーする）は、HEF を 1 回だけ読んで共有するパッチで解消済み。今回のは、**Hailo デバイス内部の Linux（`hailort_server`）の RAM**（8GB、予約を除いて約 7GB）の話。
- 根拠: `VDeviceHrpcClient::create_infer_model(path, name)` は、呼び出しのたびに HEF 全体をデバイスへ送る。サーバー側の `VDeviceCreateInferModelHandler::parse_request` は、送られるたびに HEF と同じ大きさの DMA バッファを確保し、`Hef` として保持し続ける（`vdevice->create_infer_model(m_hef_buffer, m_name)`）。1 つの LLM は `__prefill` と `__tbt` で 2 回呼ぶので、デバイス側に HEF が 2 つ分ある。
  - Qwen3-4B（5.66GB）: `hailortcli logs runtime` に `Out of memory: Killed process (hailort_server) ... shmem-rss:7071188kB` と出る（v5.4.0 の 5.47GB でも同じ）。
  - Gemma4-E2B（3.34GB）は 2 倍で約 6.7GB となり、約 7GB にぎりぎり収まる。Qwen3-VL-2B（2.96GB）は余裕。
  - 公式の GenAI API（`hailort::genai::LLM`）は HEF を 1 回だけ送り、サーバー側で 1 つの `Hef` から両方を作るので、同じ 5.66GB の HEF が動く（ロード 21 秒）。
  - 注意: 「2 つ分」はソースの読解と OOM 時の数字からの推定で、デバイスのメモリを直接測ったものではない。
- **ホスト側のパッチでは直せない**。ホストが HEF を 1 回しか読まなくても、送信は network group ごとに行われ、サーバーは受け取った分を確保する。
- **ファームウェアへのパッチは現実的でない**（判断）:
  - `/lib/firmware/hailo/hailo10h/` の中身は、`fitImage`（カーネル、12MB）、`image-fs`（ルートファイルシステム、ext2、101MB）、`scu_fw.bin`、署名済みの `u-boot-*.dtb.signed`、`customer_certificate.bin`。`hailort_server` は `image-fs` の中にあると考えられる。
  - `fitImage` には `sha256,rsa3072` の署名があり、ブートの鎖が署名で守られている。改変したイメージは起動しない可能性が高く、壊すとデバイスが起動しなくなる恐れもある。
  - `hailort_server` のソースは公開されているが、デバイスに載せる手段は、署名されたイメージをドライバ経由で書き込む方法だけ。
  - 確認していないこと: `image-fs` の書き換えで署名が通るか、署名なしの開発用ブートがあるか、署名検証の厳密さ。これらを調べるのは、ブートの保護を回避する方向の作業になるので行っていない。
- **パッチなしで使える手**: ① HEF が約 3.5GB 以下のモデルを使う（現状の線引き）。② 大きいモデルは公式の GenAI API（hailo-ollama）で使う（logits は取れない）。③ Hailo に報告する（「`create_infer_model` を network group ごとに呼ぶと、デバイス側で HEF が network group の数だけ確保される。同じ HEF は共有してほしい」）。直せるのは Hailo だけ。

### 10.4 残っている課題
- HEF のロード時間が公式値（12.5 秒）より長い（Gemma4: 20.6 秒。ディスク読み込みが支配的）。
- HEF の二重確保について Hailo へ報告するかどうか（ユーザーの判断）。ホスト側に加え、**デバイス側にも network group ごとの二重確保がある**（10.3）。
- 状態の保存・復元は未対応（サーバーのプロンプトキャッシュは再処理にフォールバック）。

## 参考リンク
- Gemma 4 E4B（Hugging Face）: https://huggingface.co/google/gemma-4-E4B-it
- コミュニティの議論（E4B）: https://community.hailo.ai/t/gemma-4-e4b-4-bit-quantized-model-support/19056
- HailoRT（ソース）: https://github.com/hailo-ai/hailort （調査に使ったファイルの部分コピー: `/home/tamai/develop/hailort-src/`）
- hailo-ollama / GenAI Model Zoo: https://github.com/hailo-ai/hailo_model_zoo_genai
- 公式モデル一覧と性能: https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst
- Hailo ブログ（LLM on Hailo-10H）: https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/
- Raspberry Pi AI HAT+ 2: https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/
- コミュニティ LLM コンパイラ: https://github.com/l-nmch/hailo-10h-llm-compiler
- Hailo 公式 llama.cpp fork: https://github.com/hailo-ai/llama.cpp
- Jeff Geerling のレビュー: https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2
