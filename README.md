# Babelea-Minidora (`v0.4.0`)

**Minidora-Dedicated Deterministic Exoskeleton, Byte-RGB Engram Hybrid Fusion & Arbitrary-$N$ Swarm Reader (`N = 1 .. ∞`)** in 100% pure Rust (`[dependencies]` completely empty), wrapping **100% frozen [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)** (`PNRLM4ForByteRGB`, **3,420,160** shared parameters, zero weight modifications) with a built-in **Neveremem 100-token structural memory engine** and zero-LLM write-time `ingest`.

## Why a Minidora-Dedicated Exoskeleton + Engram Hybrid?

Empirical introspection of frozen `summerAIO/minidora` (`PNRLM4ForByteRGB`) reveals four physical properties of a 3.42M attention-free Byte-RGB recurrent model:

1. **Short-Horizon Decay Bias (`25 / 1024` Slow Registers)**: Median decay $a_d = \sigma(\text{la}_d)$ is `0.1556` in Layer 0 and `0.250–0.260` in Layers 1–3; only **25 dimensions** (`8 + 6 + 6 + 5`) across all 4 layers have $a_d \ge 0.95$. Feeding `[Fact] -> [Query]` wipes out `~97%` of fact dimensions ($0.25^{18} \approx 10^{-11}$) before decoding starts.
2. **Mod-3 Byte-RGB Channel Sensitivity (`e0`, `e1`, `e2`)**: Dropping trailing `1..=2` remainder bytes or misaligning byte offsets shifts UTF-8 sequences into the wrong RGB embedding table.
3. **Non-Shared Majority-Vote Inversion**: Averaging or cosine-voting across distinct non-shared fact slots suppresses the single informed cohort as an outlier ($\mathcal{O}(1/N)$ signal dilution).
4. **Prior Dominance Without QK Copy Heads**: Without attention copy heads, unconstrained free decoding defaults to high-frequency SFT priors unless paired with Null-agent contrastive subtraction, Byte-RGB Engram cursor boosting, and evidence lattice guidance.

`Babelea-Minidora v0.4.0` solves all four purely in deterministic Rust around **100% untouched `model.safetensors`**:

- **Zero-LLM Write-Time Distillation (`babelea-minidora ingest`)**: Deterministically segments raw conversation turns or notes into frontmatter-equipped `entries/*.md` (`fact | episode | intention`, `self | counterpart | world`, `core | surface | settled`, `salience`), performs additive relative-date grounding (`[YYYY-MM-DD]`), confirms duplicates, **automatically supersedes older conflicting same-topic `surface` facts to `settled`**, links 1-hop `related` edges, and rebuilds `INDEX.md` + `index.json`.
- **Layer 1 — RGB-3 Phase-Locked Micro-Slot Compiler**: Lossless `0x20` mod-3 byte alignment (`len % 3 == 0`), `core` persona/style register extraction (`PoliteJa` / `PlainJa` / `English` without leaking tone prompts into factual slots), `[CURRENT]` / `[PAST]` + `Depth::Settled` temporal polarity propagation, `<|endoftext|>` `.bpack` splitting, and `Intention` separation.
- **Layer 2 — Dual-Band State Resonance & Attribute-Aware `U4` Gate**: Introspects `blks.{0..3}.la` at load time to locate the `25` long-horizon channels ($a_d \ge 0.95$), combining anchor overlap with frozen `minidora`'s `256`-dim pixel-mean trajectory cosine and `25`-dim slow-register cosine, plus an **Attribute-Aware `U4` Gate** that catches entity-shared missing-attribute traps (e.g. querying monthly cost or phone number when only server region is stored).
- **Layer 3 — Query-First State Fork & Cohort-Separated Arbitrary-$N$ Swarm**: Encodes `### ユーザー:\n{Query}` **once** (`O(1)`), forks the `4 KB` `AgentState` across any integer `N` agents (`--agents N`, prime or composite) + 1 Null Baseline Agent $A_0$, injects `MicroSlot_k` immediately before decoding, denoises intra-cohort siblings via $O(M \cdot E)$ cosine centrality (or optional GRPO-trained `RlConsensusMixer`), and selects inter-cohort winners via sparse resonance softmax.
- **Layer 4 — `Exoskeleton × Engram` Hybrid Contrastive Lattice (`--decoder hybrid`, default)**: Injects `ByteEngramCursor`'s MAX-pooled 3-byte pointer-copied path (`generate_grounded` with sentence-level hallucination-tail trimming) directly into the Contrastive Evidence-Lattice alongside topic-anchored, polite-inflected, and `Fact × Intention` candidates, scored by $\tilde{\ell} = (1+\lambda)\ell_{\text{swarm}} - \lambda\ell_0$.
- **Layer 5 — Adversarial Benchmark & Auto-Tuner (`babelea-minidora tune` + `train_rl_mixer_numpy.py --qa`)**: Achieves **`0.9983` macro F1 (`39 / 40` exact matches, `8 / 8` `U4` abstention accuracy)** on the 5-category adversarial benchmark `examples/hard_qa_bench.jsonl` and **`1.0000` macro F1** on `examples/sample_qa_bench.jsonl` with frozen `summerAIO/minidora`.

## Quick Start

### 1. Build & Test

```bash
cargo test --release --all-targets
cargo build --release
```

### 2. Download Frozen `summerAIO/minidora` (`13.68 MB`, Unmodified)

```bash
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors
```

### 3. Zero-LLM Write-Time `ingest` -> Temporal Supersession -> `ask` (`N = 17` Swarm)

```bash
./target/release/babelea-minidora ingest \
  --memory ./my_memory \
  --today 2026-12-10 \
  --text "私は丁寧な日本語で話す。本番環境は大阪リージョンで稼働している。玄関の傘立てに青い折りたたみ傘を常備している。"

./target/release/babelea-minidora ingest \
  --memory ./my_memory \
  --today 2026-12-14 \
  --text "昨日、本番環境は東京リージョンへ移行した。雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。"

./target/release/babelea-minidora ask \
  --memory ./my_memory \
  --weights model.safetensors \
  --query "本番環境はどこで動いていますか？" \
  --today 2026-12-14 \
  --agents 17 \
  --decoder hybrid
```

### 4. Adversarial 40-Case Benchmark (`hard_qa_bench.jsonl`), `tune`, & GRPO `RlConsensusMixer`

```bash
cat examples/hard_qa_bench.jsonl \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --agents 8 --decoder hybrid

./target/release/babelea-minidora tune \
  --weights model.safetensors \
  --qa examples/hard_qa_bench.jsonl \
  --agents 8 \
  --rounds 2 \
  --out examples/tuned_profile.json

python3 python/train_rl_mixer_numpy.py \
  --weights model.safetensors \
  --qa examples/hard_qa_bench.jsonl \
  --epochs 300 \
  --out rl_mixer.safetensors
```

### 5. Swarm Throughput Benchmark (`bench`)

```bash
./target/release/babelea-minidora bench \
  --weights model.safetensors \
  --agents 16,64,256 \
  --steps 32
```

## Specification

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification of the 5-layer Minidora Exoskeleton, `ByteEngramCursor` Hybrid Fusion, write-time `ingest` supersession rules, arbitrary-$N$ cohort consensus, and `MinidoraTuningProfile` / GRPO `RlConsensusMixer` optimization.

## License

[MIT](LICENSE)
