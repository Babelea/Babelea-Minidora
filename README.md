# Babelea-Minidora (`v0.3.0`)

**Minidora-Dedicated Deterministic Exoskeleton & Arbitrary-$N$ Swarm Reader (`N = 1 .. ∞`)** in 100% pure Rust (`[dependencies]` completely empty), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** (`PNRLM4ForByteRGB`, **3,420,160** shared parameters, zero weight modifications, zero sidecar neural weights) with a built-in **Neveremem 100-token structural memory engine**.

## Why a Minidora-Dedicated Exoskeleton?

Empirical introspection of frozen `summerAIO/minidora` (`PNRLM4ForByteRGB`) reveals four physical properties of a 3.42M attention-free Byte-RGB recurrent model:

1. **Short-Horizon Decay Bias (`25 / 1024` Slow Registers)**: Median decay $a_d = \sigma(\text{la}_d)$ is `0.1556` in Layer 0 and `0.250–0.260` in Layers 1–3; only **25 dimensions** (`8 + 6 + 6 + 5`) across all 4 layers have $a_d \ge 0.95$. Feeding `[Fact] -> [Query]` wipes out `~97%` of fact dimensions ($0.25^{18} \approx 10^{-11}$) before decoding starts.
2. **Mod-3 Byte-RGB Channel Sensitivity (`e0`, `e1`, `e2`)**: Dropping trailing `1..=2` remainder bytes or misaligning byte offsets shifts UTF-8 sequences into the wrong RGB embedding table.
3. **Non-Shared Majority-Vote Inversion**: Averaging or cosine-voting across distinct non-shared fact slots suppresses the single informed cohort as an outlier ($\mathcal{O}(1/N)$ signal dilution).
4. **Prior Dominance Without QK Copy Heads**: Without attention copy heads, unconstrained free decoding defaults to high-frequency SFT priors unless paired with Null-agent contrastive subtraction and evidence lattice guidance.

`Babelea-Minidora v0.3.0` solves all four purely in deterministic Rust around **100% untouched `model.safetensors`**:

- **Layer 1 — RGB-3 Phase-Locked Micro-Slot Compiler**: Lossless `0x20` mod-3 byte alignment (`len % 3 == 0`), `core` persona/style register extraction (`PoliteJa` / `PlainJa` / `English` without leaking tone prompts into factual slots), `[CURRENT]` / `[PAST]` temporal polarity tagging, and `Intention` separation.
- **Layer 2 — Dual-Band State Resonance & `U4` Gate**: Introspects `blks.{0..3}.la` at load time to locate the `25` long-horizon channels ($a_d \ge 0.95$), combining deterministic anchor overlap with frozen `minidora`'s `256`-dim pixel-mean trajectory cosine and `25`-dim slow-register cosine + bidirectional 1-hop entity bridging.
- **Layer 3 — Query-First State Fork & Cohort-Separated Arbitrary-$N$ Swarm**: Encodes `### ユーザー:\n{Query}` **once** (`O(1)`), forks the `4 KB` `AgentState` across any integer `N` agents (`--agents N`, prime or composite) + 1 Null Baseline Agent $A_0$, injects `MicroSlot_k` immediately before decoding, denoises intra-cohort siblings via $O(M \cdot E)$ cosine centrality, and selects inter-cohort winners via sparse resonance softmax.
- **Layer 4 — Contrastive Evidence-Lattice RGB Decoder**: Deterministic topic-anchor priming, actionable `Intention` + `Fact` synthesis, Null-agent contrastive sub-byte `r -> g -> b` scoring $\tilde{\ell} = (1+\lambda)\ell_{\text{swarm}} - \lambda\ell_0$ with shared-prefix checkpoint caching, must-anchor coverage protection, and UTF-8 boundary-safe termination (`0%` garbled codepoints).
- **Layer 5 — Gradient-Free Auto-Tuner (`babelea-minidora tune`)**: Optimizes all deterministic `MinidoraTuningProfile` parameters against frozen `model.safetensors` on any QA + `U4` abstention JSONL benchmark (`0.9778` macro F1 on `examples/sample_qa_bench.jsonl`).

## Quick Start

### 1. Build & Test

```bash
cargo test --release
cargo build --release
```

### 2. Download Frozen `summerAIO/minidora` (`13.68 MB`, Unmodified)

```bash
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors
```

### 3. Neveremem 100-Token Memory + Arbitrary-$N$ Exoskeleton QA (`ask`, `inject`, `index`, `decay`)

```bash
./target/release/babelea-minidora index --memory examples/sample_memory
./target/release/babelea-minidora ask \
  --memory examples/sample_memory \
  --weights model.safetensors \
  --query "雨が降ったらどうする？" \
  --agents 17 \
  --show-injected
```

### 4. Temporal `[CURRENT]` / `[PAST]` Grounded QA & `babelea pipe` Streaming

```bash
./target/release/babelea-minidora answer \
  --weights model.safetensors \
  --query "本番環境はどこで動いていますか？" \
  --pack "[CURRENT] 本番環境は東京リージョンで稼働している。\n[PAST] 旧環境は大阪リージョンだった。" \
  --agents 32

cat examples/sample_qa_bench.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 16
```

### 5. Deterministic Exoskeleton Auto-Tuning (`tune`) & Swarm Throughput Benchmark (`bench`)

```bash
./target/release/babelea-minidora tune \
  --weights model.safetensors \
  --qa examples/sample_qa_bench.jsonl \
  --agents 8 \
  --rounds 3 \
  --out tuning.json

./target/release/babelea-minidora bench \
  --weights model.safetensors \
  --agents 16,64,256 \
  --steps 32
```

## Specification

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification of the 5-layer Minidora Exoskeleton, Neveremem 100-token engine, arbitrary-$N$ cohort consensus, and `MinidoraTuningProfile` optimization.

## License

[MIT](LICENSE)
