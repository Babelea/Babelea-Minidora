# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.2 — Neveremem 100-Token Engine）

## 1. 目的と全体構成

**Babelea-Minidora** は、**Neveremem 構造記憶仕様（厳密100トークン予算・frontmatter完全剥離・意思 `intention` 状態管理）** を内蔵し、極小アテンションフリーモデル `summerAIO/minidora`（`PNRLM4ForByteRGB` / 物理パラメータ数 **3,420,160**）を重み共有Swarm（`single` / `3/8` / `3/8/8`）として駆動する、**外部依存クレート完全ゼロの純粋Rustエンジン**（MIT License）である。

| モード | 個体数 | 実効規模 | 物理重み (F32 / F16) | 内部状態メモリ | 1個体あたりの注入量（100トークン予算時） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `single` | 1 | 3.42M | 13.05 MiB / 6.52 MiB | 4.0 KB | 最大 100 tok |
| `3/8` | 8 | 27.36M相当 | 13.05 MiB / 6.52 MiB | 32.0 KB | **平均 12.5 tok（約5〜8 RGBピクセル / 非共有スロット）** |
| `3/8/8` | 64 | 218.88M相当 | 13.05 MiB / 6.52 MiB | 256.0 KB | **8事実クラスタ（各12.5 tok）× 各8探索ロールアウト** |

## 2. Neveremem 100トークン仕様エンジンとSwarm非共有コンテキストの結合原理

1. **100トークン予算 × 8分割による状態上書きの完全排除**:
   3.42Mのアテンションフリーモデル（内部状態 `4層 × 256次元 = 4 KB`）に長文コンテキストを単一ストリームで流すと古い状態が指数減衰で揮発する。Neverememエンジンで注入総量を **100トークン以下** に絞り、さらに8個体の非共有スロットへ1エントリ（1事実または1意思 `intention`）ずつ分配することで、1個体あたりの負荷を **約12.5トークン（UTF-8日本語で約10〜15文字＝3〜5ピクセル）** に極小化し、記憶飽和をゼロにする。
2. **Frontmatter・ラベル完全剥離と3層注入**:
   - **Core層（`depth: core`）**: 最大10件を区切りなしの1つの地の文に融合し、全個体の基底前提として配置。
   - **Relevant層（`surface` > `settled`）**: BM25＋`keywords` 加点＋`related` 1ホップ伝播＋相対日付の絶対ISO付加（`[YYYY-MM-DD]`）により選出。重複排除時は数値不一致（`4` vs `8`）と否定不一致（`好き` vs `好きではない`）を保護する。
   - **Always層（`pin: true` & active `intention`）**: 継続中の意思（`〜するつもりだ`）を状態としてそのままSwarm個体に持たせ、最終層隠れ状態 $H \in \mathbb{R}^{256}$ の相互通信に合流させる。
3. **決定的減衰と索引生成（モデルの判断を挟まない保守）**:
   - `episode`: 30日未更新で `salience - 1`（`0` で `archive/` 退避）。
   - `fact`: 90日未更新で `salience - 1`（下限 `1`、削除しない）。
   - `fact` / `episode`: 30日未更新で `surface -> settled` に自動沈降。
   - `intention`: `done` / `dropped` および `ttl_days` 超過エントリは即 `archive/` へ移動。`locked: true` は不変。

## 3. CLI & パイプライン仕様

- **Neveremem リポジトリ直接応答**:
  `babelea-minidora ask --memory ./mem --weights model.safetensors --query "..." --budget 100 --mode 3/8`
- **索引更新・決定的減衰**:
  `babelea-minidora index --memory ./mem`
  `babelea-minidora decay --memory ./mem --today 2026-12-14`
- **Babelea `.bpack` JSONL パイプ直結（100トークン再圧縮＋`U4` 棄権ゲート）**:
  `babelea pipe world.bpack --budget 100 --top-k 8 --gate | babelea-minidora pipe --weights model.safetensors --budget 100 --mode 3/8`
