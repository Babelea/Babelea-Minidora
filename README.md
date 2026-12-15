# Babelea-Minidora (`v0.7.0`)

**Minidora-Dedicated Deterministic Exoskeleton, Native FP16 (`F16C + AVX2`) Dual-Architecture Engine, Codebase AST Call-Graph Distiller & Persistent Heterogeneous Specialist Swarm (`.bswarm` Stigmergy, `N = 1 .. ∞`)** in 100% pure Rust (`[dependencies]` completely empty), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** across all upstream checkpoints automatically:

- **`MiniDoraGLACommModel` FP16 (`8,172,068` params, `131` tensors: `127` `F16` + `4` `F32`, `15.61 MiB` on-disk / `16.67 MiB` runtime weights, latest HF `main` `53404e26`) & F32 (`31.19 MiB`, `1a04148c`)**: Frozen 4-layer `PNRLM4` encoder + 4-layer **Causal Depthwise `Conv1d(k=7)` + 8-Head Gated Linear Attention (`GLA`, $S_t^{(h)} = \alpha_t^{(h)} S_{t-1}^{(h)} + k_t^{(h)} \otimes v_t^{(h)} \in \mathbb{R}^{32 \times 32}$) + SwiGLU (`256 -> 1024 -> 256`)** + `CrossLayerCommRouter` (`router_weights = [0.6501, 0.0500, 0.0500, 0.2499]` on `53404e26`). Executed with native half-precision **`F16C + AVX2 + FMA` register-level `matvec_f16` (`-46.5%` weight RAM, `1.34x–1.42x` faster end-to-end QA)** and exact $O(1)$ incremental recurrence (`156 KiB` F32 / `78 KiB` `.bswarm` FP16 state per agent).
- **`PNRLM4ForByteRGB` (`3,420,160` params, `48` tensors, `13.68 MB`, legacy HF `8dcf5efc`)**: 4-layer Byte-RGB nonlinear low-rank recurrent model (`4 KiB` F32 / `2 KiB` FP16 state per agent, `### ユーザー:` SFT).

## Key Capabilities (`v0.7.0`, Zero External Crates, Zero Model Training)

- **Native `F16` / `BF16` / `F32` SafeTensors & `F16C + AVX2` Half-Bandwidth Execution (`src/safetensors.rs`, `src/pnrlm4.rs`)**: Hardware `_mm256_cvtph_ps` (`F16C`) decoding, round-to-nearest-even `f32_to_f16` serializer, and compact `WeightBuf::F16` on-the-fly SIMD matrix-vector kernels across both `PNRLM4` and `GLA` layers.
- **Persistent Heterogeneous Specialist Swarm & Multi-Wave Stigmergic Relay (`src/stigmergy.rs`, `swarm-init`, `swarm-ask`)**: Partitions modules and memory domains across $N$ non-collapsed persistent specialist `AgentState`s serialized in FP16 `.bswarm` pods (`2.9 ms` disk load, `9.39x` cumulative GLA associative effective rank expansion from `5.80` to `54.46` vs. monolithic `N=1`), probes read-only GLA associative energy $\|q^\top S^{(a)}\|_2$ without heap-clone overhead, relays recalled callees/symbols across a Stigmergic Blackboard (`Wave 1 -> Wave 2 -> ...`) to wake dormant cross-file specialists, and supports $O(1)$ single-specialist multi-turn `--remember` updates (`9/10` untouched specialists remain bit-identical).
- **Zero-Dependency Multi-Language Codebase Call-Graph Mode (`src/code_ast.rs`, `ingest --code <path>`)**: Extracts Rust (`.rs`), Python (`.py`), TypeScript/JS (`.ts/.tsx/.js`), and Go (`.go`) function/method/struct/enum signatures and priority-ranked directed `caller -> callee` edges into module-tagged Neveremem entries (`subject: code:<module>`).
- **Zero-Training Reasoning Layer (`src/reasoning.rs`)**: Unsupervised All-but-the-Top (`k=2`) Whitened `SpanMaxSim`, zero-dictionary Katakana ↔ English Metaphone bridge, 2–3 hop directional entity chains, possessive/code-symbol `U4` abstention gates, and symbolic ISO date/math operators.

## Measured Benchmarks (`model_8m_fp16.safetensors` `53404e26` & Legacy `3.42M` `8dcf5efc`)

| Benchmark Suite | Cases | `3.42M` F32 | `8.17M` F32 | `8.17M` Native FP16 (`53404e26`) |
| :--- | :--- | :--- | :--- | :--- |
| `examples/sample_qa_bench.jsonl` | 6 | **`6 / 6`** (`1.0000`) | **`6 / 6`** (`1.0000`) | **`6 / 6`** (`1.0000`, `-29.6%` time) |
| `examples/hard_qa_bench.jsonl` (v1: 5 categories) | 40 | **`39 / 40`** (`0.9983`) | **`39 / 40`** (`0.9983`) | **`39 / 40`** (`0.9983`, `-25.5%` time) |
| `examples/hard_qa_bench_v2.jsonl` (v2: `xscript`, `hop`, `calc`, `multi`) | 32 | **`32 / 32`** (`1.0000`) | **`32 / 32`** (`1.0000`) | **`32 / 32`** (`1.0000`, `-25.2%` time) |

### Self-Codebase Call-Graph & Stigmergic Emergence Ablation (`examples/code_qa_bench.jsonl`, 16 Cases on `./src`)

| Architecture Mode | Total Accuracy | Signatures (`4`) | Cross-File Callees (`4`) | Multi-Wave Chains (`4`) | Avg Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Flat `ask` (`150`-tok, no `.bswarm`) | `4 / 16` (`25.0%`) | `3 / 4` | `0 / 4` | `0 / 4` | `810.3 ms` |
| 1-Wave Specialist Swarm (`--waves 1`) | `8 / 16` (`50.0%`) | `4 / 4` | `0 / 4` | `0 / 4` | `63.0 ms` |
| **Multi-Wave Persistent Swarm (`--waves 7`)** | **`16 / 16` (`100.0%`)** | **`4 / 4`** | **`4 / 4`** | **`4 / 4`** (`U4` `4/4`) | **`63.4 ms`** |

## Quick Start

```bash
cargo test --release --all-targets
cargo build --release

# Download latest FP16 8.17M MiniDoraGLACommModel (15.61 MiB)
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors

# Ingest a codebase, initialize a persistent 10-specialist FP16 .bswarm pod, and trace cross-file call paths
./target/release/babelea-minidora ingest --memory ./code_mem --code ./src
./target/release/babelea-minidora swarm-init --memory ./code_mem --weights model.safetensors --out ./code.bswarm --agents 10
./target/release/babelea-minidora swarm-ask --swarm ./code.bswarm --weights model.safetensors \
  --query '`PersistentSwarmPod::query_stigmergic` から `gla_head_step` までの呼び出し経路は？'
```

## Specification & License

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification. Licensed under [MIT](LICENSE).
