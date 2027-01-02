# AETHER

**A fast, lightweight Rust and Metal 4.1 LLM inference engine built from scratch for Apple Silicon.**

AETHER compiles into a single **`3.1 MB` native binary** (`933 KB` Metal shader library, ~16k LOC) with zero Python runtime, zero framework overhead, and **100% documented Apple APIs** (`Metal 4.1` / `MTLGPUFamilyApple11` GPU Neural Accelerators). It is architected around unified-memory bandwidth limits, L2-resident tile schedules, speculative tree decoding, and persistent prefix caching.

---

## Key Features

- **Native GS256 K-Permuted Tile-128 Packing**: Automatically detects native group-size-256 quantization metadata at load time, reducing 30B INT4 weight traffic from `14.91 GB` to `13.67 GB` per forward pass (`-8.3%`).
- **Mega-Fused W4A8 Prefill Kernels**: Fuses `gate_proj`, `up_proj`, `SwiGLU`, and per-group-256 INT8 activation quantization inside a single 16 KB threadgroup-memory kernel (`33.8 TOPS` on M6 NAX), eliminating BF16 MLP intermediate round-trips.
- **Affine-8 KV Cache (Default) & BF16 Option**: Fused in-register QK-Norm + RoPE + Affine-8 (`uint8` + packed `half2` scale/min) KV quantization cuts KV VRAM, long-context decode bandwidth, and RadixAttention cache storage by nearly **2×** (`--kv-cache q8`, default; `--kv-cache bf16` for full 16-bit precision).
- **D-Sharded Direct-Tensor FlashAttention**: Native BF16 and Affine-8 Q8 prefill & split-KV decode kernels with lazy row rescaling, fused output-gate epilogues, and modulo-safe sliding-window ring wrap (`17–18 TFLOPS` on M6).
- **DFlash-2 Speculative Tree Decoding**: GPU-side top-k candidate selection, pairwise-scored multi-hop speculative trees, hybrid suffix lookup, deferred O(1) non-aliasing KV compaction, and unbiased greedy and stochastic tree verification.
- **Persistent RadixAttention Prefix Cache (RAM + NVMe SSD)**: Block-hashed prefix tree (`64`-token blocks) with `5.5×` global-only RAM compression outside the sliding window and leaf-first LRU eviction — delivering up to **`311×` TTFT speedup** at 32K context inside 1 GB RAM.
- **OpenAI-Compatible Local HTTP Server**: Built-in zero-dependency `aether serve` exposing `/v1/chat/completions` (streaming SSE, reasoning/content split, tool calling), `/v1/completions`, `/v1/models`, and `/health`, backed automatically by persistent RadixAttention prefix caching.
- **Memory-Safe & Watchdog-Guarded**: `#![forbid(unsafe_code)]` across the CLI, HTTP server, and format loaders (`Safetensors`, `GGUF v3`), bounds-checked zero-copy `mmap`, strict sequence and buffer bounds validation, and a hard GPU working-set budget guard.

---

## Benchmarks

Measured on an **Apple M6 Mac mini** (`12` GPU cores, `32 GB` unified memory, `145.1 GB/s` measured DRAM bandwidth, Metal 4.1) running **`Muse-Glimmer-1.5-30B-QAD-INT4`** with **`DFlash-2`** (`BF16` KV cache).

### Public 64-Turn Benchmark Suite (HumanEval, GSM8K, MT-Bench)

Warm persistent runs on identical prompts, chat templates, and sampling temperatures (`HumanEval` 20 tasks, `GSM8K` 20 tasks, `MT-Bench` 16 questions / 24 turns):

| Suite | AETHER Mean Decode | AETHER Weighted | Tokens / Cycle (τ) | Cycle Latency | Accuracy | Splash 1.9.1 Mean Decode | vs Splash |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HumanEval (20)** | **67.10 t/s** | 57.48 t/s | 6.53 | 113.6 ms | 85% pass@1 | 55.13 t/s | **+21.7%** |
| **GSM8K (20)** | **62.32 t/s** | 57.21 t/s | 6.51 | 113.8 ms | 90% | 50.74 t/s | **+22.8%** |
| **MT-Bench (24T)** | **42.67 t/s** | 36.65 t/s | 4.23 | 115.4 ms | — | 37.30 t/s | **+14.4%** |
| **Combined (64T)** | **56.45 t/s** | **49.76 t/s** | **5.69** | **114.3 ms** | — | 47.07 t/s | **+19.9%** |

### Long-Context Prefill & Decode (`4K / 12K / 32K`, Cold Prefill)

Matched salted cold-prefill prompts with dual needle-in-a-haystack verification (`20%` and `75%` depth), `256` output tokens, `BF16` KV cache, and zero prefix cache reuse:

| Context | Engine | Prefill TPS | TTFT | Decode TPS | Needles & Coherence | Peak GPU |
|---|---|---:|---:|---:|---|---:|
| **4K** (`4,130` tok) | **AETHER** | **560.9 t/s** | 7.36 s | **45.25 t/s** (`τ=5.31`) | `2/2`, `uniq8=1.0` | `17.94 GB` |
| | Splash 1.9.1 *(ANE FFN offload)* | 664.2 t/s | 6.47 s | 43.46 t/s | `2/2`, `uniq8=1.0` | — |
| | Optimized oMLX | 444.0 t/s | 9.75 s | 33.55 t/s | `2/2`, `uniq8=0.992` | — |
| **12K** (`12,253` tok) | **AETHER** | **545.2 t/s** | 22.47 s | **37.43 t/s** (`τ=4.55`) | `2/2`, `uniq8=1.0` | `17.94 GB` |
| | Splash 1.9.1 *(ANE FFN offload)* | 658.4 t/s | 18.87 s | 32.59 t/s | `2/2`, `uniq8=1.0` | — |
| | Optimized oMLX | 439.2 t/s | 28.37 s | 25.24 t/s | `2/2`, `uniq8=1.0` | — |
| **32K** (`33,239` tok) | **AETHER** | **495.5 t/s** | 67.08 s | **42.03 t/s** (`τ=5.43`) | `2/2`, `uniq8=1.0` | `17.94 GB` |
| | Splash 1.9.1 *(ANE FFN offload)* | 589.7 t/s | 56.66 s | 38.61 t/s | `2/2`, `uniq8=1.0` | — |
| | Optimized oMLX | 412.3 t/s | 81.12 s | 24.21 t/s | `2/2`, `uniq8=1.0` | — |

> AETHER runs strictly on documented Metal 4.1 APIs with zero private Neural Engine frameworks and zero weight duplication, matching Splash's `4K → 32K` attention scaling curve (`-11.7%` vs `-11.2%`) while leading on decode across all tested contexts.

### Persistent Prefix Caching & Multi-Turn Workloads

Measured with a `1024 MB` RAM LRU budget and NVMe SSD persistence, with bit-exact greedy parity across sliding-window wrap boundaries (`>2,560` tokens):

| Workload | Cold TTFT | Cached TTFT | Speedup | Cached Tokens | Verification |
|---|---:|---:|---:|---:|---|
| **4K** (`4,172` tok) | 7.94 s | **206 ms** | **38.5×** | 4,096 | `2/2` needles |
| **16K** (`16,350` tok) | 31.21 s | **249 ms** | **125.4×** | 16,256 | `2/2` needles |
| **32K** (`33,479` tok) | 79.03 s | **254 ms** | **311.1×** | 33,408 | `2/2` needles |
| **8-Turn Multi-Agent Coding** | 62.32 s *(prefill)* / 85.16 s *(wall)* | **9.81 s** *(prefill)* / **33.72 s** *(wall)* | **6.35×** *(prefill)* / **2.53×** *(wall)* | — | `43.16 t/s` decode |

### Ultra-Long Context (`128K–256K`) & Continuous Decode

Verified on a `32 GB` M6 Mac mini (`BF16` KV cache, `32`-split FlashAttention decode, `10% / 50% / 90%` triple-needle retrieval):

| Benchmark | Context / Output | Decode TPS | τ (tok/cyc) | Needles | `uniq8` | Peak GPU |
|---|---|---:|---:|---|---:|---:|
| **128K Needle-in-a-Haystack** | `130,565` in / `400` out | **31.43 t/s** | 5.05 | `3/3` | `1.000` | `20.61 GB` |
| **256K Needle-in-a-Haystack** | `263,163` in / `400` out | **27.55 t/s** | 5.70 | `3/3` | `1.000` | `20.61 GB` |
| **Continuous 4K-Token Decode** | `8,525` in / `4,096` out | **35.53 t/s** | 4.35 | — | `1.000` | `17.94 GB` (`0 MB` drift) |
| **512K KV Allocation Check** | `528,384` slots | — | — | Verified | — | `24.00 GB` |

---

## Architecture

```text
aether/
├── crates/
│   ├── aether-format/          # Safe (#![forbid(unsafe_code)]) zero-copy Safetensors, GGUF v3,
│   │                           # and tiered NVMe PLE table loaders
│   ├── aether-rt/              # Safe Rust runtime over Metal 4.1 command buffers & residency
│   │   └── src/
│   │       ├── packed.rs       # Unified K-permuted Tile-128 GS64/GS256 weight packer & dispatch
│   │       ├── kv_cache.rs     # Linear global + modulo-safe sliding-window ring KV buffers
│   │       ├── radix_cache.rs  # 2-tier RAM+NVMe RadixAttention prefix cache (5.5x compression)
│   │       ├── spec_tree.rs    # Multi-hop speculative tree builder, suffix index & exact verifier
│   │       └── models/
│   │           ├── muse_glimmer.rs  # Muse-Glimmer-1.5-30B target runtime
│   │           └── dflash2.rs       # DFlash-2 speculative drafter
│   └── aether-cli/             # Native CLI & OpenAI-compatible HTTP server (`serve`, `run`, `info`, `inspect`, `bench`, `bakeoff`)
└── metal/
    ├── runtime/                # Minimal Objective-C++ Metal 4.1 execution runtime (MTL4CommandBuffer,
    │                           # residency sets, atomic GPU memory budget watchdog)
    └── kernels/
        ├── nax_prefill.metal   # 33.8 TOPS W4A8 GS256/GS64 + 16 KB mega-fused SwiGLU+Quant
        ├── nax_skinny.metal    # BF16/INT8 skinny NAX kernels (M=2..32 speculative tree verify)
        ├── fa_m6_attention.metal # D-sharded 2-barrier prefill + 1-pass/32-split tree decode FA
        ├── gemv_decode.metal   # Bandwidth-saturated M=1 GEMV + load-time Tile-128 packing
        ├── spec_tree.metal     # GPU top-k, draft-vocab gather, argmax & capture extraction
        ├── ops_transformer.metal # Fused centered RMSNorm+residual, QK-norm+RoPE+KV scatter, SwiGLU
        └── gated_deltanet.metal  # TreeWY 16-node speculative Gated DeltaNet kernels
```

---

## Quick Start

### Prerequisites

- Apple Silicon Mac with **Metal 4.1** support (`macOS` + Xcode with Metal Toolchain: `xcodebuild -downloadComponent MetalToolchain`)
- [Rust](https://rustup.rs/) (`edition = 2024`)
- `cmake` and `ninja` (`brew install cmake ninja`)

### Build & Test

`cargo build --release` compiles all `.metal` shaders into `aether_kernels.metallib` and links the static Metal 4.1 runtime automatically:

```bash
git clone https://github.com/markovnikov314/aether.git
cd aether
cargo build --release
cargo test --release
```

### Usage

#### Start the OpenAI-Compatible API Server
```bash
./target/release/aether serve \
  --model /path/to/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit \
  --draft /path/to/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit \
  --port 8000 \
  --max-seq 32768 \
  --kv-cache q8
```

Affine-8 KV cache (`--kv-cache q8`, alias `8`) and RadixAttention prefix caching are enabled by default in `aether serve` (pass `--kv-cache bf16` for full 16-bit KV, `--prefix-cache-dir ~/.cache/aether-radix` for NVMe persistence across restarts, `--api-key <token>` or `AETHER_API_KEY` for Bearer auth, and `--no-prefix-cache` to disable prefix caching).

Supported endpoints:
- `GET  /health`
- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, `reasoning_content` / `content` separation, OpenAI `tools` & `tool_calls`, `usage` & `timings`)
- `POST /v1/completions` (streaming SSE & non-streaming)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit",
    "messages": [{"role": "user", "content": "Explain FlashAttention in two sentences."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "stream": true
  }'
```

#### Device Info & Bandwidth Check
```bash
./target/release/aether info
```

#### Inspect Model Checkpoints (Safetensors / GGUF v3)
```bash
./target/release/aether inspect /path/to/model
```

#### Run Inference (with DFlash-2 Speculative Decoding)
```bash
./target/release/aether run \
  --model /path/to/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit \
  --draft /path/to/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit \
  --prompt "Explain how FlashAttention avoids materializing the N x N score matrix." \
  --max-tokens 256 \
  --max-seq 32768
```

Set `AETHER_MODEL_DIR` and `AETHER_DRAFT_DIR` (or place checkpoints under `~/models/`) to omit `--model` and `--draft`.

#### Enable Persistent RadixAttention Prefix Caching (RAM + NVMe)
```bash
./target/release/aether run \
  --model /path/to/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit \
  --draft /path/to/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit \
  --prefix-cache \
  --prefix-cache-dir ~/.cache/aether-radix \
  --prefix-ram-mb 1536 \
  --prefix-disk-mb 4096 \
  --max-seq 65536 \
  --prompt "..."
```

#### Warm JSONL Batch Runner
```bash
./target/release/aether bench-jsonl --max-seq 65536 --prefix-cache <<'EOF'
{"prompt":"<|begin_of_text|>...","max_tokens":256,"temperature":0.0,"top_p":1.0,"seed":42}
EOF
```

#### Kernel Micro-Benchmarks
```bash
./target/release/aether bakeoff
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
