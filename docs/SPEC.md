# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.1）

## 1. 目的と全体構成

**Babelea-Minidora** は、決定論的トークン空間知識レイヤ **Babelea**（ニューラル重みゼロ・`mmap` `.bpack`・劣モジュラ飽和予算パッキング・`[EVIDENCE: INSUFFICIENT]` 信頼度ゲート）の後段に直結する、**外部依存ゼロの純粋Rust製 アテンションフリー群知能（Swarm）Reader** である。

ベースモデルには `summerAIO/minidora`（`PNRLM4ForByteRGB` / 物理パラメータ数 **3,420,160**）を採用し、単一の3.42M重みをメモリ上で共有したまま以下の3スケールで駆動する。

| モード | 個体数 | 実効パラメータ規模 | 物理重み (F32 / F16) | 内部状態メモリ | 構造 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `single` | 1 | 3.42M | 13.05 MiB / 6.52 MiB | 4.0 KB | 単体 `PNRLM4ForByteRGB` |
| `3/8` | 8 | 27.36M相当 | 13.05 MiB / 6.52 MiB | 32.0 KB | 非共有8事実スロット × 最終層隠れ状態 $H$ 相互通信 |
| `3/8/8` | 64 | 218.88M相当 | 13.05 MiB / 6.52 MiB | 256.0 KB | 8事実クラスタ × 各8探索軌道の2階層フラクタル合意 |

## 2. なぜ Babelea × Minidora Swarm なのか

1. **非共有コンテキストによる4KB状態飽和の回避（潜在空間Map-Reduce）**:
   500トークン分の検索結果チャンクを1本のプロンプトとして3.42M単体モデルに入力すると、4KBの固定長リカレント状態が上書き飽和して複数の事実が混線する。Babeleaが抽出した上位8件のアトミック事実（`[CURRENT]` / `[PAST]` 遷移チェーンや `.bsrc` 抜粋）を8個体（`3/8/8` では8クラスタ）へ **1個体1事実の非共有コンテキスト** として個別投入し、最終層隠れ状態 `x_last`（256次元）の相互通信のみで合意形成させることで、1個体あたりの記憶負荷を数十文字に抑えたまま多根拠統合を実現する。
2. **Byte-RGB（3バイト1ピクセル）によるトークナイザ完全排除**:
   UTF-8日本語文字がちょうど3バイトである特性を活かし、`(r, g, b)` 3バイト単位の入力と $r \to g \to b$ 条件付き自己回帰カスケードで文字化けを防止する。外部トークナイザ辞書が0バイトであるため、Babeleaと同じく単一Rustバイナリで完結する。
3. **フラクタル2階層合意（`3/8/8`）**:
   64個体をフラットに平均化すると過同期（Over-smoothing）が起きるが、`8個体 → 1クラスタ代表意思` を8組束ねて `8クラスタ代表 → 全体合意意思` を作る2段ツリー構造とすることで、同じ8入力の相互通信オペレータ（ゼロショット・コサイン中心性合意または学習済み `RlConsensusMixer`）を上下階層でそのまま再利用できる。
4. **`U4` 決定論的信頼度ゲートの厳密遵守**:
   `babelea pipe --gate` が `[EVIDENCE: INSUFFICIENT]` または `"confidence": "insufficient"` を返した場合、ニューラル推論をショートサーキットして決定論的に棄権応答を返し、根拠なしハルシネーションをゼロにする。

## 3. パイプライン接続仕様（`babelea pipe` 直結）

```bash
cat queries.jsonl \
  | babelea pipe knowledge.bpack --budget 500 --top-k 8 --gate \
  | babelea-minidora pipe --weights model.safetensors --mode 3/8
```

- **入力JSONL**（`babelea pipe` 出力互換）:
  `{"id":"0","query":"...","pack":"[CURRENT] ...","tokens":128,"hits":5,"confidence":"high","coverage":0.92,"latency_us":210}`
- **出力JSONL**:
  `{"id":"0","mode":"3/8","gated":false,"answer":"...","pack_tokens":128,"hits":5,"reader_latency_us":45200}`

## 4. RL合意ポリシー（`RlConsensusMixer`）拡張仕様

`python/train_rl_mixer.py` により、`minidora` 本体（3.42M）を凍結したまま8入力の合意ゲート・サリエンス重み（`w_score`, `w_gate`, `w_msg`：計 131,328 パラメータ $\approx 0.13\text{M}$）のみを GRPO / MARL で学習し、`--mixer rl_mixer.safetensors` としてRustバイナリに読み込ませることができる。`3/8/8` モードでは同一の0.13MミキサーがTier 1（クラスタ内8個体）とTier 2（クラスタ間8代表）の双方に再帰適用される。
