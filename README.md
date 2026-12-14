# Babelea-Minidora

**Zero-dependency Rust Arbitrary-$N$ Swarm Reader (`N = 1 .. ∞`)** with a built-in **Neveremem 100-token structural memory engine**, pairing deterministic fact/intention injection (`<= 100` tokens) with [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) (`PNRLM4ForByteRGB`, **3,420,160** shared parameters).

## Architecture Highlights

- **Scale to Any Number of Agents (`--agents N`, $N \in \{1, 2, \dots, \infty\}$)**:
  - **Linear-Time $O(N \cdot E)$ Exact Cosine Centrality**: Computes exact average pairwise cosine centrality via the inner-product linearity identity $\frac{1}{N}\sum_{j=1}^N \langle u_i, u_j \rangle = \langle u_i, \frac{1}{N}\sum_{j=1}^N u_j \rangle$ in **$O(N \cdot E)$ time** (zero $O(N^2)$ attention bottleneck even at hundreds or thousands of agents).
  - **Balanced Ragged Tree Reduction (`AutoTree`)**: Any arbitrary integer `--agents N` (including primes such as `17` or `97`, or `100`, `256`, `512`) automatically partitions into balanced contiguous sub-clusters (`N = 17, fanout = 8` $\to$ `[5, 6, 6]` $\to$ `3` $\to$ `1`) with zero 1-agent orphans and zero over-smoothing.
  - **Flexible Topologies**: Supports `--agents N [--fanout F]`, single-tier `--mode flat:N`, arbitrary multi-tier `--mode 12x5` / `4x4x4`, and legacy `single` / `3/8` / `3/8/8`.
  - **Size-Invariant `RlConsensusMixer` (~131K params)**: Because policy scoring and difference-gated pulling operate per-agent against the group mean field, a single trained `rl_mixer.safetensors` works across **any** $N$ and any tree depth without retraining.
- **Neveremem 100-Token Structural Memory Engine (`src/neveremem.rs`)**:
  - Parses Markdown entries (`entries/<id>.md`) with frontmatter (`type: fact | episode | intention`, `depth: surface | settled | core`, `salience: 1..5`, `pin`, `ttl_days`, `locked`, `event_date`, `related`, `keywords`).
  - **100% Frontmatter & Label Stripping**: Strips all frontmatter, headings, and meta-labels so injected text enters as seamless first-person ground knowledge within **100 tokens**.
  - **Cohort-Anchored Non-Shared Distribution**: Distributes injected items across balanced cohorts of the $N$ agents (with 1 noise-free deterministic anchor agent + scaled stochastic exploration trajectories per cohort), keeping each agent's `4 KB` recurrent state completely unsaturated.
- **Zero External Crate Dependencies**: 100% pure Rust 2021 `std` (`[dependencies]` is empty). Streams directly from `babelea pipe` JSONL with `U4` (`[EVIDENCE: INSUFFICIENT]`) deterministic abstention.

## Quick Start

### 1. Build & Test

```bash
cargo test --release
cargo build --release
```

### 2. Download `summerAIO/minidora` (`13.68 MB`)

```bash
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
```

### 3. Run with Any Number of Swarm Agents (`--agents N`)

```bash
# Arbitrary prime count (17 agents -> balanced [5, 6, 6] -> 3 -> 1 tree, 58.14M effective)
./target/release/babelea-minidora generate \
  --weights model.safetensors \
  --prompt "雨が降ったらどうすればいいですか？" \
  --agents 17

# 100 agents with auto balanced fanout-8 tree (342.0M effective, still 13.05 MiB physical weights!)
./target/release/babelea-minidora generate \
  --weights model.safetensors \
  --prompt "雨が降ったらどうすればいいですか？" \
  --agents 100

# Custom explicit 3-tier hierarchy (4 x 4 x 4 = 64 agents) or flat single-tier (flat:32)
./target/release/babelea-minidora generate --weights model.safetensors --prompt "こんにちは" --mode 4x4x4
./target/release/babelea-minidora generate --weights model.safetensors --prompt "こんにちは" --mode flat:32
```

### 4. Neveremem 100-Token Memory + Arbitrary-$N$ Swarm QA

```bash
./target/release/babelea-minidora index --memory examples/sample_memory
./target/release/babelea-minidora ask \
  --memory examples/sample_memory \
  --weights model.safetensors \
  --query "雨が降ったらどうすればいいですか？" \
  --budget 100 \
  --agents 24 \
  --show-injected
```

### 5. Streaming Pipe (`babelea pipe` -> 100-Token Compressor -> $N$-Agent Swarm)

```bash
cat queries.jsonl \
  | babelea pipe world.bpack --budget 100 --top-k 8 --gate \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --budget 100 --agents 16
```

## Specification

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification of $O(N \cdot E)$ consensus, balanced ragged tree reduction, Neveremem 100-token injection, and size-invariant GRPO `RlConsensusMixer` training.

## License

[MIT](LICENSE)
