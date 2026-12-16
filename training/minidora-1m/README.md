# Babelea-Minidora-1M

**Babelea 連携前提の極小 1M パラメータ（989,568 params）Byte-RGB 日本語対話モデル（`PNRLM4ForByteRGB`）** の学習・評価・ゼロ依存 Pure-Rust 推論リポジトリです。

## 設計コンセプト

- **知識は Babelea、言語と接続は 1M モデル**: 事実記憶・知識検索を [Babelea](https://github.com/Babelea/Babelea)（`.bpack` / `.bvocab` / Virtual GLA / Cholesky Ridge / `.bswarm`）側へ分離し、ニューラル側を **Byte-RGB (`V=256`) + 4層 Low-Rank Recurrence (`PNRLM4ForByteRGB`)** の **989,568 パラメータ**（F32 `3.96 MB` / F16 `1.98 MB`）に極小化しています。
- **Fused CUDA Forward+Backward BPTT カーネル**: `HD=32` を維持し、Warp-Shuffle (`__shfl_xor_sync`) による単一カーネルで BPTT を実行することで PyTorch の Python ループオーバーヘッドを撤廃しています（Colab L4/A100 で 8,000 steps が約 1〜2 分）。
- **Babelea ネイティブ v2 学習カリキュラム**:
  - `0 mod 3` RGB-3 位相ロック整列（`{query}{spaces}\n### アシスタント:\n{answer}<|end|>`）
  - サンプル単位の完全状態リセット（連結パックによるクロスサンプル残留を排除）
  - 回答区間重視 SFT Loss（プロンプト `0.15` / アシスタント回答 `1.0`）
  - `.bvocab` 16 アンカー＋任意名詞の根拠コピー・`[根拠]` スロット抽出・根拠なし棄権 QA（12,000 ペア）
  - `.bswarm` 連続潜在状態融合に耐える初期状態 `h0` 摂動学習

## アーキテクチャ仕様

| 項目 | 値 |
| :--- | :--- |
| モデル形式 | `PNRLM4ForByteRGB`（`Babelea-Minidora` / `summerAIO/minidora` 互換 48 テンソル） |
| 次元設定 | `E=128, MF=384, NL=4, HD=32, NH=4, RK=4, V=256` |
| 総パラメータ数 | **989,568**（約 0.99M） |
| 重みサイズ | F32 `3.96 MB` / F16 `1.98 MB` |
| 再帰状態サイズ | `4 × 128 × 4 bytes = 2.0 KiB` / エージェント（O(1)） |

## ディレクトリ構成

- `notebooks/minidora_1m_babelea_v2_colab.ipynb` — Google Colab GPU（L4 / A100 / T4）用 1 クリック学習ノートブック
- `train/train_minidora_1m_v2.py` — Fused Warp-Shuffle CUDA BPTT 学習スクリプト（v2）
- `train/pnrlm4_cpu_kernel.cpp` + `train/train_minidora_1m_fastcpu.py` — CPU（AVX-512/OpenMP）向け Fused BPTT 学習エンジン
- `eval/eval_minidora_1m.py` — NumPy 単体で動作する評価・In-Context Copy ベンチマーク
- `rust/` — **ゼロ依存 Pure-Rust 推論エンジン**（`E=128` 1M / `E=256` 3.42M 動的対応）

## クイックスタート

### 1. Rust 推論エンジンで推論する（ゼロ依存）

```bash
cd rust
cargo run --release -- /path/to/minidora_1m_babelea_v2.safetensors "あなたの名前は？"
```

### 2. Python (NumPy) で評価ベンチマークを回す

```bash
python3 eval/eval_minidora_1m.py /path/to/minidora_1m_babelea_v2.safetensors
```

### 3. Google Colab GPU で再学習する

`notebooks/minidora_1m_babelea_v2_colab.ipynb` を Google Colab で開き、GPU ランタイム（L4 / A100 / T4）を選択して「すべて実行」してください。

## ライセンス

MIT License
