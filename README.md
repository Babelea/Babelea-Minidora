# Babelea-Minidora

**Zero-dependency Rust Swarm Reader (`single` / `3/8` / `3/8/8`)** pairing [**Babelea**](https://github.com/deshihito/Babelea)'s deterministic token-space fact packs with [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) (`PNRLM4ForByteRGB`, **3,420,160** shared parameters).

## Highlights

- **Zero External Crate Dependencies**: 100% pure Rust 2021 `std` (`[dependencies]` is completely empty)—includes a native `F32`/`F16` `.safetensors` loader, 4-layer Byte-RGB low-rank nonlinear recurrent scan, Xorshift32 exploration noise matching the upstream CUDA kernel, and `std::thread::scope` multi-threaded Swarm execution.
- **Non-Shared Context Swarm (`1` / `3/8` / `3/8/8`)**:
  - `single`: 1 agent (`3.42M`, `4 KB` state)
  - `3/8`: 8 agents (`27.36M` effective, `32 KB` state) — assigns up to 8 atomic facts from a Babelea pack into separate private agent states (preventing 4 KB recurrent state saturation) and reaches consensus purely via final-layer hidden state (`256`-dim) mutual communication.
  - `3/8/8`: 64 agents (`218.88M` effective, `256 KB` state) — 2-tier fractal hierarchy (8 fact clusters × 8 stochastic rollout trajectories) reusing the exact 8-way consensus operator across both tiers.
- **Direct `babelea pipe` & `U4` Gate Integration**: Consumes `babelea pipe` JSONL streams directly and short-circuits on `[EVIDENCE: INSUFFICIENT]` (`confidence == "insufficient"`).
- **Pluggable RL Consensus Mixer**: Supports zero-shot cosine-centrality consensus out of the box, plus optional learned `RlConsensusMixer` weights (`--mixer rl_mixer.safetensors`, ~131K params) exported from `python/train_rl_mixer.py`.

## Quick Start

### 1. Build & Test

```bash
cargo test --release
cargo build --release
```

### 2. Download `summerAIO/minidora` Weights (`13.68 MB`)

```bash
curl -L -o model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
./target/release/babelea-minidora inspect --weights model.safetensors
```

### 3. Standalone Swarm Generation (`single` / `3/8` / `3/8/8`)

```bash
./target/release/babelea-minidora generate \
  --weights model.safetensors \
  --prompt "雨が降ったらどうすればいいですか？" \
  --mode 3/8

./target/release/babelea-minidora generate \
  --weights model.safetensors \
  --prompt "雨が降ったらどうすればいいですか？" \
  --mode 3/8/8
```

### 4. Grounded QA & Streaming with `babelea pipe`

```bash
./target/release/babelea-minidora answer \
  --weights model.safetensors \
  --mode 3/8 \
  --query "現在の本番サーバーのリージョンはどこですか？" \
  --pack "[CURRENT] 2026-12: 本番環境を東京リージョンへ移行完了 | [PAST] 旧環境は大阪リージョン"

# Stream directly from Babelea U7 JSONL pipe:
cat queries.jsonl \
  | babelea pipe world.bpack --budget 500 --top-k 8 --gate \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --mode 3/8
```

## Architecture Specification

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification of `PNRLM4ForByteRGB`, Byte-RGB `(r -> g -> b)` sub-byte cascade, fractal `3/8/8` consensus, and GRPO/MARL mixer training.

## License

MIT
