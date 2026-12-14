# Babelea-Minidora (`v0.5.0`)

**Minidora-Dedicated Deterministic Exoskeleton, Byte-RGB Engram Hybrid Fusion, Zero-Training Multi-Hop/Symbolic Reasoning & Arbitrary-$N$ Swarm Reader (`N = 1 .. ∞`)** in 100% pure Rust (`[dependencies]` completely empty), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** (`PNRLM4ForByteRGB`, **3,420,160** shared parameters, zero weight modifications, zero gradient training) with a built-in **Neveremem 100-token structural memory engine** and zero-LLM write-time `ingest`.

## Why a Minidora-Dedicated Exoskeleton + Zero-Training Reasoning Layer?

Empirical introspection of frozen `summerAIO/minidora` (`PNRLM4ForByteRGB`) reveals five physical properties of a 3.42M attention-free Byte-RGB recurrent model:

1. **Short-Horizon Decay Bias (`25 / 1024` Slow Registers)**: Median decay $a_d = \sigma(\text{la}_d)$ is `0.1556` in Layer 0 and `0.250–0.260` in Layers 1–3; only **25 dimensions** (`8 + 6 + 6 + 5`) across all 4 layers have $a_d \ge 0.95$. Feeding `[Fact] -> [Query]` wipes out `~97%` of fact dimensions ($0.25^{18} \approx 10^{-11}$) before decoding starts.
2. **Anisotropic Hidden-State Cone (`mean_cos = 0.663`)**: Unwhitened mean-pooled trajectories cluster in a narrow cone dominated by UTF-8 `0xE3` prefixes and Japanese particles (`44.4%` raw Top-1). Unsupervised **All-but-the-Top (`k = 2`) Whitening + `SpanMaxSim`** collapses anisotropy to `0.128` and lifts pure neural Top-1 retrieval to **`61.9%` (`+17.5 pt`)** with zero training.
3. **Mod-3 Byte-RGB Channel Sensitivity (`e0`, `e1`, `e2`)**: Dropping trailing `1..=2` remainder bytes shifts UTF-8 sequences into the wrong RGB embedding table.
4. **Non-Shared Majority-Vote Inversion**: Averaging across distinct non-shared fact slots suppresses the single informed cohort as an outlier ($\mathcal{O}(1/N)$ signal dilution).
5. **No QK Copy Heads or Symbolic Arithmetic**: Free recurrent decoding cannot reliably execute 2–3 hop entity chasing, unordered ISO date sorting/subtraction, numeric summation, or cross-script Katakana↔ASCII matching without deterministic scaffolding.

`Babelea-Minidora v0.5.0` solves all five purely in zero-dependency Rust around **100% untouched `model.safetensors`**:

- **Zero-LLM Write-Time Distillation (`babelea-minidora ingest`)**: Segments raw conversation turns or notes into frontmatter-equipped `entries/*.md` (`fact | episode | intention`, `self | counterpart | world`, `core | surface | settled`, `salience`), grounds relative dates (`[YYYY-MM-DD]`), confirms duplicates, **automatically supersedes conflicting older same-topic `surface` facts to `settled`**, links 1-hop `related` edges, and rebuilds `INDEX.md` + `index.json`.
- **Unsupervised All-but-the-Top Whitened `SpanMaxSim` & Zero-Dict Phonological Metaphone (`src/reasoning.rs`)**: Power-iteration top-2 principal component removal on per-pixel `256`-dim trajectories plus pure phonological Katakana ↔ English consonant-skeleton matching (`キャッシュ ↔ cache`, `データベース ↔ database`, `ステージング ↔ staging`, `レートリミット ↔ rate limit`, zero hardcoded word table).
- **2–3 Hop Directional Entity-Chain Chasing & Possessive `U4` Gate**: Traces `RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]` transitive chains (`本番DB -> db-prod-03 -> 東京第2ゾーン`, `ワーカー -> k8s-batch-east -> pool-g5 -> NVIDIA A10G`) while gating entity-shared missing possessive attributes (`決済APIの担当者の自宅住所は？` -> `U4` abstain).
- **Symbolic Temporal/Numeric Micro-Operators & Coordinated Multi-Clause Synthesis**: Deterministic `YYYY-MM-DD` `latest`/`earliest`, exact day-delta subtraction (`何日間`), unit-aligned numeric sum (`合計` / `total`), occurrence/item counting (`何回` / `何件`), and submodular `AとB` / `A and B` multi-clause pairing.
- **`Exoskeleton × Engram` Hybrid Contrastive Lattice (`--decoder hybrid`, default)**: Fuses `ByteEngramCursor` pointer-copied candidates (`generate_grounded`) directly into the Null-contrastive Byte-RGB Lattice ($\tilde{\ell} = (1+\lambda)\ell_{\text{swarm}} - \lambda\ell_0$).

## Measured Benchmarks on Frozen `summerAIO/minidora` (`--agents 8`, Zero Training)

| Benchmark Suite | Categories & Cases | `v0.4.0` Macro F1 | `v0.5.0` Macro F1 | `v0.5.0` Exact Matches |
| :--- | :--- | :--- | :--- | :--- |
| `examples/hard_qa_bench_v2.jsonl` | **32 cases**: Cross-script (`xscript`), 2–3 Hop (`hop`), Date/Math (`calc`), Multi-clause (`multi`) | `0.4341` | **`1.0000`** | **`32 / 32`** (`+56.59 pt`) |
| `examples/hard_qa_bench.jsonl` | **40 cases**: Temporal `[CURRENT]/[PAST]`, Digit/Negation, `Fact×Intention`, `U4` Traps, English/Code | `0.9983` | **`0.9983`** | **`39 / 40`** (`U4` `8 / 8`) |
| `examples/sample_qa_bench.jsonl` | **6 cases**: Core baseline QA + `U4` abstention | `1.0000` | **`1.0000`** | **`6 / 6`** |

## Quick Start

```bash
cargo test --release --all-targets
cargo build --release

# Download unmodified summerAIO/minidora (13.68 MB)
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors

# Run both adversarial benchmarks (72 hard cases total)
cat examples/hard_qa_bench.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 8 --decoder hybrid
cat examples/hard_qa_bench_v2.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 8 --decoder hybrid
```

## Specification & License

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification. Licensed under [MIT](LICENSE).
