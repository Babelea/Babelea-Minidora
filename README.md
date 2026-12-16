# Babelea-Minidora (`v0.9.0` — Unified `Babelea v0.2.0` Base)

**Minidora-Dedicated Deterministic Exoskeleton, Universal `F16C + AVX2` Half-Bandwidth Engine, Zero-Parameter `8×32×32` Virtual GLA & `.bvocab` Closed-Form Ridge Vocabulary Layer, Codebase AST Call-Graph Distiller & Persistent Heterogeneous Specialist Swarm (`.bswarm` Stigmergy, `N = 1 .. ∞`)** built directly on top of the complete **`Babelea v0.2.0`** deterministic token-space knowledge & LSM memory engine (`.bpack` v2, `.bmem` v3, 3-tier LSM `OverlayEngine`, `babelea serve` MCP JSON-RPC 2.0, `passthrough: true` conversational routing), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** across all upstream checkpoints automatically:

- **Current Upstream `PNRLM4ForByteRGB` `3.42M` (`3,420,160` params, `48` `F32` tensors, `13.68 MB` on-disk -> **`7.55 MiB` L3-resident `WeightBuf::F16` runtime weights (`-42.1%`)**, latest HF `main` **`b2ff79a2`** Symbolic Rule Grounding SFT & legacy `8dcf5efc`)**: 4-layer Byte-RGB nonlinear low-rank recurrent model (`4 KiB` base state + lazy `32 KiB` **Babelea `8×32×32` Virtual GLA Associative KV Sidecar**, executed via native **`F16C + AVX2 + FMA` `matvec_f16`**).
- **`MiniDoraGLACommModel` `8.17M` FP16 (`8,172,068` params, `131` tensors: `127` `F16` + `4` `F32`, `15.61 MiB` on-disk / `16.67 MiB` runtime weights, HF `53404e26`) & F32 (`31.19 MiB` -> `16.67 MiB` runtime FP16, HF `1a04148c`)**: Frozen 4-layer `PNRLM4` encoder + 4-layer **Causal Depthwise `Conv1d(k=7)` + 8-Head Gated Linear Attention (`GLA`, $S_t^{(h)} = \alpha_t^{(h)} S_{t-1}^{(h)} + k_t^{(h)} \otimes v_t^{(h)} \in \mathbb{R}^{32 \times 32}$) + SwiGLU (`256 -> 1024 -> 256`)** + `CrossLayerCommRouter` (`156 KiB` F32 / `78 KiB` `.bswarm` FP16 state per agent).

## Key Capabilities (`v0.9.0` — Complete `Babelea v0.2.0` Core + Minidora Exoskeleton)

- **Native FP16 Babelea Dedicated Vocabulary Layer & Universal `8×32×32` Virtual GLA Bank (`src/vocab_layer.rs`, `src/pnrlm4.rs`, `.bvocab`, `vocab-init`, `vocab-ask`, `--vocab`)**: Offloads open-class domain vocabulary, coined terms, and code identifiers onto Babelea without neural gradient descent across **both `3.42M` (`b2ff79a2`) and `8.17M` (`53404e26`)**:
  - **Zero-Parameter `8×32×32` Virtual GLA Associative KV Sidecar on `3.42M`**: Even when running upstream `3.42M` (`PNRLM4ForByteRGB`, which has no neural GLA weights), Babelea attaches a lazy `32 KiB` `8×32×32` outer-product associative KV bank (`AgentState.gla`) populated with zero-mean unit-norm bindings $\beta \, k^{(h)}(w) \otimes v^{(h)}(s)$, achieving exact bilinear target isolation (`0.4500` vs. `0.0000` on live `3.42M` `b2ff79a2`; `0.4946` vs. `0.0703` = `7.04x` on `8.17M` `53404e26`) and powering `.bswarm` specialist GLA readout probing on `3.42M`.
  - **RGB-3 Phase-Locked Known-Anchor State Replacement & Monotonic Multi-Byte Copy Jump**: Maps arbitrary-length OOV spans (e.g. 7-byte `"AegisDB"` where `7 % 3 == 1`) onto 16 pure `0 mod 3` native Japanese/code syntactic anchors when stepping `AgentState` and `ByteEngramCursor`, eliminating both OOD hidden-state shock and `mod 3` Byte-RGB phase drift on downstream Japanese particles/copulas (`"です。"`, `"を起動する。"`).
  - **Backprop-Free Cholesky Ridge Projector in `WeightBuf::F16`**: Solves $(X^\top X + \lambda I) W = X^\top Y$ via `f64` Cholesky factorization in `~5.8 ms` on CPU, packs $W^\top$ into `128 KiB` IEEE-754 FP16 (`WeightBuf::F16`, `F16C + AVX2 + FMA`), and serializes compact `.bvocab` FP16 pods with 64-bit FNV-1a checksums.
- **Universal `F16C + AVX2` Half-Bandwidth Execution (`src/safetensors.rs`, `src/pnrlm4.rs`)**: Automatically packs heavy `F32` block matrices on load (and retains native `F16` SafeTensors directly) into `WeightBuf::F16` for hardware `_mm256_cvtph_ps` (`F16C`) + `_mm256_fmadd_ps` (`FMA`) 4-row unrolled execution—shrinking `3.42M` (`b2ff79a2`) runtime weights to **`7.55 MiB`** (`-42.1%`, fully L3-cache-resident) and `8.17M` (`53404e26`) to **`16.67 MiB`** (`-46.5%`).
- **Persistent Heterogeneous Specialist Swarm & Multi-Wave Stigmergic Relay (`src/stigmergy.rs`, `swarm-init`, `swarm-ask`)**: Partitions modules and memory domains across $N$ non-collapsed persistent specialist `AgentState`s serialized in FP16 `.bswarm` pods (`2.9 ms` disk load, `9.39x` cumulative GLA associative effective rank expansion), relays recalled callees/symbols across a Stigmergic Blackboard (`Wave 1 -> Wave 2 -> ...`), and supports $O(1)$ single-specialist multi-turn `--remember` updates.
- **Zero-Dependency Multi-Language Codebase Call-Graph Mode (`src/code_ast.rs`, `ingest --code <path>`)** & **Zero-Training Reasoning Layer (`src/reasoning.rs`)**: Rust/Python/TS/JS/Go AST call-graph distiller, All-but-the-Top (`k=2`) Whitened `SpanMaxSim`, zero-dictionary Katakana ↔ English Metaphone bridge, 2–3 hop directional entity chains, `U4` abstention gates, and symbolic ISO date/math operators.

## Measured Benchmarks Across Current `3.42M` (`b2ff79a2`) & `8.17M` (`53404e26`)

| Benchmark Suite | Cases | Current `3.42M` (`b2ff79a2`, `7.55 MiB` `F16C` + Virtual GLA) | `8.17M` Native FP16 (`53404e26`, `16.67 MiB` `F16C`) |
| :--- | :--- | :--- | :--- |
| `examples/sample_qa_bench.jsonl` | 6 | **`6 / 6`** (`1.0000`) | **`6 / 6`** (`1.0000`) |
| `examples/hard_qa_bench.jsonl` (v1: 5 categories) | 40 | **`39 / 40`** (`0.9983`, `U4` `8/8`) | **`39 / 40`** (`0.9983`, `U4` `8/8`) |
| `examples/hard_qa_bench_v2.jsonl` (v2: `xscript`, `hop`, `calc`, `multi`) | 32 | **`32 / 32`** (`1.0000`) | **`32 / 32`** (`1.0000`) |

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

# Download current upstream 3.42M PNRLM4ForByteRGB (b2ff79a2 -> packed to 7.55 MiB F16C in RAM)
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors

# Compile a zero-gradient FP16 Babelea vocabulary pod (.bvocab) with 8x32x32 Virtual GLA & Copy Jump
./target/release/babelea-minidora vocab-init --memory ./code_mem --weights model.safetensors \
  --vocab-add "AegisDB=対象の|決済プライマリストレージ" --out ./domain.bvocab
./target/release/babelea-minidora vocab-ask --vocab ./domain.bvocab --memory ./code_mem \
  --weights model.safetensors --query "決済基盤のプライマリストレージは何ですか？"

# Ingest a codebase, initialize a persistent 10-specialist FP16 .bswarm pod, and trace cross-file call paths
./target/release/babelea-minidora ingest --memory ./code_mem --code ./src
./target/release/babelea-minidora swarm-init --memory ./code_mem --weights model.safetensors --out ./code.bswarm --agents 10
./target/release/babelea-minidora swarm-ask --swarm ./code.bswarm --weights model.safetensors \
  --query '`PersistentSwarmPod::query_stigmergic` から `gla_head_step` までの呼び出し経路は？'
```


### Unified `Babelea v0.2.0` + `Minidora` CLI

Both `babelea-minidora` and `babelea` binaries expose the complete `Babelea v0.2.0` subcommand suite (`init`, `run`, `export`, `inspect`, `query-pack`, `serve`, `eval-smoke`, `hook`, `pipe`, `sync`, `tune`, `bench`, `mem-ingest`, `mem-decay`, `mem-index`) alongside all Minidora neural/exoskeleton subcommands (`ask`, `answer`, `generate`, `vocab-init`, `vocab-ask`, `swarm-init`, `swarm-ask`, `ingest`, `inject`, and `--weights` / `minidora-*` modes for `inspect`, `pipe`, `tune`, `bench`):

```bash
# End-to-end Babelea v0.2.0 .bpack pipe (with conversational passthrough: true) -> Minidora Swarm Reader
./target/release/babelea pipe knowledge.bpack --emit-slots --reason < queries.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors
```

## Specification & License

See [`docs/SPEC.md`](docs/SPEC.md) for the `Babelea v0.2.0` knowledge-layer specification and [`docs/MINIDORA_SPEC.md`](docs/MINIDORA_SPEC.md) for the Minidora Exoskeleton, Virtual GLA, `.bvocab`, and `.bswarm` mathematical specification. Licensed under [MIT](LICENSE).
