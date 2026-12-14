# Babelea-Minidora

**Zero-dependency Rust Swarm Reader (`single` / `3/8` / `3/8/8`)** with a built-in **Neveremem 100-token structural memory engine**, pairing deterministic fact/intention injection (`<= 100` tokens total, `~12.5` tokens per agent) with [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) (`PNRLM4ForByteRGB`, **3,420,160** shared parameters).

## Architecture Highlights

- **Neveremem 100-Token Structural Memory Engine (`src/neveremem.rs`)**:
  - Parses Markdown entries (`entries/<id>.md`) with frontmatter (`type: fact | episode | intention`, `depth: surface | settled | core`, `salience: 1..5`, `pin`, `ttl_days`, `locked`, `event_date`, `related`, `keywords`).
  - **100% Frontmatter & Label Stripping**: Strips all frontmatter, headings, and `"記憶:"` / `"根拠:"` labels so injected text enters as seamless first-person ground knowledge.
  - **Strict 100-Token Budget (`--budget 100`)**: Fuses `depth: core` entries into a single continuous premise, ranks `surface` ahead of `settled` via BM25 + 1-hop `related` expansion + additive relative-date grounding (`[YYYY-MM-DD]`), preserves conflicting numbers/negations during deduplication, and includes `pin: true` + active `intention` states—strictly within **100 tokens**.
  - **Deterministic Lifecycle (`index` & `decay`)**: Generates `INDEX.md` (`<= 2,000` tokens) + `index.json`, and runs deterministic 30d/90d decay, `surface -> settled` sinking, and `archive/` migration.
- **Why 100 Tokens × `3/8` (or `3/8/8`) Swarm Solves 3.42M State Saturation**:
  - Distributing a 100-token Neveremem pack across **8 non-shared agent slots** means each `minidora` instance ingests only **~12–15 tokens (~5–8 Byte-RGB pixels)** into its `4 KB` recurrent state—eliminating recurrent state overwrite while combining all 8 facts + intentions via **final-layer hidden state (`256`-dim) mutual communication**.
  - `single`: 1 agent (`3.42M`, `4 KB` state)
  - `3/8`: 8 agents (`27.36M` effective, `32 KB` state)
  - `3/8/8`: 64 agents (`218.88M` effective, `256 KB` state, 2-tier 8×8 fractal consensus)
- **Zero External Crate Dependencies**: 100% pure Rust 2021 `std` (`[dependencies]` is empty). Also streams directly from `babelea pipe` JSONL with `U4` (`[EVIDENCE: INSUFFICIENT]`) deterministic abstention.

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

### 3. Neveremem 100-Token Memory + Swarm QA (`ask`, `inject`, `index`, `decay`)

Create `<memory-repo>/entries/*.md`:

```markdown
---
id: server-region
type: fact
subject: world
updated: 2026-12-14
salience: 5
status: active
related: [deploy-plan]
---

本番環境は東京リージョンで稼働している。
```

Run 100-token deterministic injection + `3/8` Swarm inference:

```bash
./target/release/babelea-minidora index --memory ./mem
./target/release/babelea-minidora ask \
  --memory ./mem \
  --weights model.safetensors \
  --query "本番環境はどこで動いていますか？" \
  --budget 100 \
  --mode 3/8 \
  --show-injected
```

### 4. Streaming Pipe (`babelea pipe` -> 100-Token Compressor -> Swarm)

```bash
cat queries.jsonl \
  | babelea pipe world.bpack --budget 100 --top-k 8 --gate \
  | ./target/release/babelea-minidora pipe --weights model.safetensors --budget 100 --mode 3/8
```

## Specification

See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical specification of the Neveremem 100-token engine, `PNRLM4ForByteRGB` Byte-RGB cascade, `3/8/8` fractal consensus, and GRPO `RlConsensusMixer` training.

## License

[MIT](LICENSE)
