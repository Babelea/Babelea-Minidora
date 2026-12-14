# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.3 — Minidora-Dedicated Deterministic Exoskeleton v0.3.0）

## 1. 設計原則：Minidora完全凍結 × ガチガチ専用外骨格

**Babelea-Minidora v0.3.0** は、極小アテンションフリーモデル [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)（`PNRLM4ForByteRGB` / 物理パラメータ数 **3,420,160** / 48テンソル）の重みと順伝播数式を **1bit も変更せず・追加ニューラル重みファイルも不要** としたまま、その物理定数を決定論的に逆利用して任意個体数 $N \ge 1$ の Swarm 読解精度（Token/Char F1 および `U4` 棄権精度）を最大化する純粋 Rust 外骨格（外部依存クレート完全ゼロ・MIT License）である。

## 2. 凍結 `summerAIO/minidora` の実測物理特性と外骨格の対応

| 凍結 `minidora` の物理特性（実測値） | 素のSwarmで起きる問題 | v0.3.0 外骨格（Exoskeleton）の解決機構 |
| :--- | :--- | :--- |
| 各層の減衰中央値 $a_d \in [0.156, 0.260]$、`a_d >= 0.95` は全1,024次元中 **25次元**（`8+6+6+5`）のみ | `Fact → Query` 順ではクエリ通過中に短期250次元が $0.25^{18} \approx 10^{-11}$ に揮発 | **Query-First State Fork**：クエリを1回符号化して4KB状態を $N+1$ 分岐し、生成直前に事実スロットを直近注入 |
| Byte-RGB 3チャネル独立埋め込み（`e0, e1, e2`） | `len % 3 != 0` の余り切り捨てによるUTF-8破損とチャネル位相ズレ | **RGB-3 Phase Lock**：`0..=2` 個の `0x20` パディングで全スロットを3B境界へ無損失整列 |
| 非共有事実スロットに対する多数決合意 | 1コホートのみが正解事実を持つ場合、多数決で外れ値として $\mathcal{O}(1/N)$ に抑制 | **コホート2段階分離**：同一事実コホート内のみ $O(M \cdot E)$ コサイン中心性でノイズ除去し、異種コホート間は共鳴度スパース選択 |
| アテンション（QKコピー機構）なし | 無制約生成では汎用会話の事前分布が勝ち、初見の数値・固有名詞が脱落 | **対照ラティス復号**：基準個体 $A_0$ のロジット減算 $\tilde{\ell}=(1+\lambda)\ell_{\text{swarm}}-\lambda\ell_0$ ＋ 主題アンカー ＋ 必須語彙カバレッジ保護 |

## 3. 5層アーキテクチャ詳細

1. **Layer 1（`compile_from_injection` / `compile_from_raw_pack`）**
   - Neveremem `depth: core` の話し方指定（例：`"丁寧な日本語で話す"`）を `StyleRegister`（`PoliteJa` / `PlainJa` / `English`）へ分離し、事実スロットへのメタ語彙混入を遮断。
   - `[CURRENT]` / `[PAST]` の時間極性と `Intention`（`〜つもりだ` 等）を構造ロール `SlotRole` として保持したままメタラベルを100%剥離し、`pack_aligned_rgb3` で3バイト境界にロック。
2. **Layer 2（Dual-Band State Resonance & `U4` Gate）**
   - 起動時に `blks.{0..3}.la` から $\sigma(\text{la}_d) \ge \theta_{\text{slow}}$（既定 `0.95` → 25次元）の座標を抽出。
   - 語彙アンカー一致度 $S_{\text{lex}}$、256次元ピクセル平均軌跡コサイン $\cos(\bar{h}_q, \bar{h}_k)$、25次元スロー状態コサイン $\cos(h_{\text{slow},q}, h_{\text{slow},k})$、および1ホップ共有エンティティ伝播から共鳴度 $R_k$ を算出し、根拠不足時は生成ステップ `0` で `U4` 棄権を返す。
3. **Layer 3（Query-First State Fork & Arbitrary-$N$ Swarm）**
   - `--agents N`（任意の自然数 $N = 1 \dots \infty$、素数 $N=17$ 等も端数孤立ゼロの均等コホート分割）および `--fanout F` / `--mode AxBxC` に対応。
   - 同一コホート内のランク0個体を `noise = 0.0`（決定論アンカー）、兄弟個体を `0.6..1.4 * base_noise`（CUDA互換 Xorshift32 探索）で並列駆動（`std::thread::scope`）。
4. **Layer 4（Contrastive Evidence-Lattice RGB Decoder）**
   - 疑問詞前の主題プレフィックス抽出、行動意図 `Intention` と事実 `CurrentFact` の自然文統合、`StyleRegister::PoliteJa` に応じた丁寧体活用、および共通プレフィックスの状態チェックポイント再利用により高速・文字化けゼロ（UTF-8境界保証）で復号。
5. **Layer 5（`MinidoraTuningProfile` & `babelea-minidora tune`）**
   - 凍結 `model.safetensors` に対して、10個の決定論パラメータを JSON プロファイルとして外部注入可能とし、`babelea-minidora tune --qa bench.jsonl` の座標パターン探索で自動最適化する。
