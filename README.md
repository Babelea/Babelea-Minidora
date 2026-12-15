# Babelea-Minidora (`v0.6.0`)

**Minidora-Dedicated Deterministic Exoskeleton, Byte-RGB Engram Hybrid Fusion, Zero-Training Multi-Hop/Symbolic Reasoning & $O(1)$ Dual-Architecture Swarm Engine (`3.42M` & `8.17M`, `N = 1 .. ∞`)** in 100% pure Rust (`[dependencies]` completely empty), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** across **both** upstream checkpoints automatically:

- **`MiniDoraGLACommModel` (`8,172,068` params, `131` tensors, `32.70 MB`, latest HF `main` `1a04148c`)**: Frozen 4-layer `PNRLM4` encoder + 4-layer **Causal Depthwise `Conv1d(k=7)` + 8-Head Gated Linear Attention (`GLA`, $S_t^{(h)} = \alpha_t^{(h)} S_{t-1}^{(h)} + k_t^{(h)} \otimes v_t^{(h)} \in \mathbb{R}^{32 \times 32}$) + SwiGLU (`256 -> 1024 -> 256`)** + `CrossLayerCommRouter` + JSON chat SFT (`{"user": ..., "assistant": "`). Executed in **exact $O(1)$ incremental time per pixel (`156 KiB` state/agent, AVX2+FMA accelerated)** instead of upstream Python's $O(T^2)$ window recomputation.
- **`PNRLM4ForByteRGB` (`3,420,160` params, `48` tensors, `13.68 MB`, legacy HF `8dcf5efc`)**: 4-layer Byte-RGB nonlinear low-rank recurrent model (`4 KiB` state/agent, `### ユーザー:` SFT).

## Key Capabilities (`v0.6.0`, Zero External Crates, Zero Model Training)

- **Automatic Dual `3.42M` / `8.17M` Engine & Associative Fast-Weight Superposition (`src/pnrlm4.rs`)**: Auto-detects 48-tensor vs. 131-tensor `SafeTensors` on load, switches native prompt framing (`### ユーザー:` vs. RGB-3 phase-aligned `{"user": ..., "assistant": "`), runs fused 4-register AVX2 GLA outer-product updates & `LayerNorm`, and linearly superposes active cohorts' `128 KiB` GLA $K^\top V$ matrices ($S_{\text{swarm}} = \sum_k w_k S^{(k)}$).
- **Zero-LLM Write-Time Distillation (`babelea-minidora ingest`)**: Segments raw conversation turns or notes into frontmatter-equipped `entries/*.md` (`fact | episode | intention`, `core | surface | settled`), grounds relative dates (`[YYYY-MM-DD]`), confirms duplicates, **automatically supersedes conflicting older same-topic `surface` facts to `settled`**, links 1-hop `related` edges, and rebuilds `INDEX.md` + `index.json`.
- **Unsupervised All-but-the-Top Whitened `SpanMaxSim` & Zero-Dict Phonological Metaphone (`src/reasoning.rs`)**: Power-iteration top-2 principal component removal (`44.4% -> 61.9%` pure neural Top-1 retrieval) plus pure phonological Katakana ↔ English consonant-skeleton matching (`キャッシュ ↔ cache`, `データベース ↔ database`, `ステージング ↔ staging`, `レートリミット ↔ rate limit`).
- **2–3 Hop Directional Entity-Chain Chasing, Symbolic Micro-Operators & Coordinated Multi-Clause Synthesis**: Traces `RHS(S_1) -> LHS(S_2) -> LHS(S_3)` chains, gates missing possessive attributes (`U4`), computes unordered `YYYY-MM-DD` `latest`/`earliest`, day-delta subtraction (`何日間`), unit-aligned sums (`合計`/`total`), counts (`何回`/`何件`), and pairs `AとB` / `A and B` clauses.

## Measured Benchmarks Across Both Frozen Checkpoints (`--agents 8`, 78 Cases Total)

| Benchmark Suite | Cases | `3.42M` (`PNRLM4`) F1 | `8.17M` (`GLAComm`) F1 | Exact Matches (Both Models) |
| :--- | :--- | :--- | :--- | :--- |
| `examples/sample_qa_bench.jsonl` | 6 | **`1.0000`** | **`1.0000`** | **`6 / 6`** |
| `examples/hard_qa_bench.jsonl` (v1: 5 categories) | 40 | **`0.9983`** | **`0.9983`** | **`39 / 40`** (`U4` `8 / 8`) |
| `examples/hard_qa_bench_v2.jsonl` (v2: `xscript`, `hop`, `calc`, `multi`) | 32 | **`1.0000`** | **`1.0000`** | **`32 / 32`** |

## Quick Start

```bash
cargo test --release --all-targets
cargo build --release

# Download latest 8.17M MiniDoraGLACommModel (or legacy 3.42M PNRLM4ForByteRGB)
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors

# Run all 72 hard adversarial QA cases
cat examples/hard_qa_bench.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 8 --decoder hybrid
cat examples/hard_qa_bench_v2.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 8 --decoder hybrid
```

## Specification & License

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification. Licensed under [MIT](LICENSE).
