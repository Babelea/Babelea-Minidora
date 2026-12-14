# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.4 — Exoskeleton × Engram Hybrid & Write-Time Ingest v0.4.0）

## 1. 設計原則：Minidora完全凍結 × ガチガチ専用外骨格 × Engram融合

**Babelea-Minidora v0.4.0** は、極小アテンションフリーモデル [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora)（`PNRLM4ForByteRGB` / 物理パラメータ数 **3,420,160** / 48テンソル）の重みと順伝播数式を **1bit も変更しない** まま、その物理定数を決定論的に逆利用して任意個体数 $N \ge 1$ の Swarm 読解精度（Char/Token F1 および `U4` 棄権精度）を最大化する純粋 Rust 知能層（外部依存クレート完全ゼロ・MIT License）である。

## 2. 凍結 `summerAIO/minidora` の実測物理特性と v0.4.0 解決機構

| 凍結 `minidora` の物理特性（実測値） | 素のSwarm / 単体Engramで起きる問題 | v0.4.0 Hybrid 外骨格の解決機構 |
| :--- | :--- | :--- |
| 各層の減衰中央値 $a_d \in [0.156, 0.260]$、`a_d >= 0.95` は全1,024次元中 **25次元**（`8+6+6+5`）のみ | `Fact → Query` 順ではクエリ通過中に短期250次元が $0.25^{18} \approx 10^{-11}$ に揮発 | **Query-First State Fork**：クエリを1回符号化して4KB状態を $N+1$ 分岐し、生成直前に事実スロットを直近注入 |
| Byte-RGB 3チャネル独立埋め込み（`e0, e1, e2`） | `len % 3 != 0` の余り切り捨てによるUTF-8破損とチャネル位相ズレ | **RGB-3 Phase Lock**：`0..=2` 個の `0x20` パディングで全プロンプト・スロットを3B境界へ無損失整列 |
| 非共有事実スロットに対する多数決合意 | 1コホートのみが正解事実を持つ場合、多数決で外れ値として $\mathcal{O}(1/N)$ に抑制 | **コホート2段階分離**：同一事実コホート内のみ $O(M \cdot E)$ コサイン中心性（または GRPO `RlConsensusMixer`）で統合し、異種コホート間は共鳴度スパース選択 |
| アテンション（QKコピー機構）なし | 自由生成ではSFT事前分布や英語文末後の幻覚（babble tail）が混入 | **`Exoskeleton × Engram` Hybrid ラティス**：`ByteEngramCursor` ポインタ生成候補（根拠外末尾除去済み）を対照ラティス候補へ直接融合し、$\tilde{\ell}=(1+\lambda)\ell_{\text{swarm}}-\lambda\ell_0$ で大域最適解を選択 |
| エンティティ共有時の未記載属性ハルシネーション | 主語（例：`本番環境`）だけ一致し質問属性（`月額コスト`・`電話番号`）が無いパックで既存属性を誤答 | **Attribute-Aware `U4` Gate**：価格・日時/期限・連絡先などの疑問属性と上位スロットの属性整合を検証し、未記載時は生成ステップ `0` で確定棄権 |

## 3. ゼロLLM書き込み蒸留エンジン（`babelea-minidora ingest`）

`src/neveremem.rs` の `ingest_raw_text_to_repo` は外部LLM呼び出しゼロで生テキスト・会話ログを構造化 `entries/*.md` に変換する：

1. **文分割・メタ装飾剥離**：箇条書き・話者ラベル・`<|endoftext|>`・`[CURRENT]/[PAST]` を除去し原子文へ分解。
2. **自動分類**：`EntryType`（`fact | episode | intention`）、`subject`（`self | counterpart | world`）、`depth`（話し方等の自己規範は `core` + `locked: true`、通常事実は `surface`）、`salience`（`1..=5`）を決定論付与。
3. **加算的相対日時解決**：`昨日` / `3日前` / `5 days ago` 等を原文改変なしで末尾 `[YYYY-MM-DD]` として接地。
4. **重複確認と時間的上書き（Supersession）**：同一内容の再入力は `updated` 更新・`settled -> surface` 浮上で確認し、同一主題（`extract_statement_topic_head`）で数値・否定極性・ドメイン値が衝突する旧 `surface` 事実は自動的かつ非破壊に `depth: settled` へ沈降させ 1-hop `related` で新旧を双方向リンクする。`InjectionPack.settled_flags` により、現在質問では新事実が優先され、過去質問（`以前〜でしたか？`）では `settled` 履歴が正確に復元される。

## 4. 5カテゴリ敵対的ベンチマーク実測値（`examples/hard_qa_bench.jsonl`、全40問）

凍結 `summerAIO/minidora`（SHA `8dcf5efc`、`--agents 8`、`budget = 100` tokens）における比較実測値：

- **カテゴリ構成（各8問 × 5 = 40問）**：時間遷移 `[CURRENT]/[PAST]` & ISO日付（`temp-01..08`）、数値・否定競合（`conf-01..08`）、事実×行動意図ルーティング（`int-01..08`）、高類似エンティティ共有 `U4` 棄権トラップ（`u4-01..08`）、英語・コード識別子 `<|endoftext|>` パック（`en-01..08`）。
- **`--decoder engram` 単体**：Macro F1 **`0.7172`**
- **`--decoder hybrid`（`v0.4.0` 既定：`Exoskeleton × Engram` 融合 + `examples/tuned_profile.json`）**：Macro F1 **`0.9983`**（**39 / 40 完全一致**、`U4` 棄権トラップ **8 / 8 = 100%**、`examples/sample_qa_bench.jsonl` では **`1.0000`**）。
- **Pure-NumPy GRPO `RlConsensusMixer` 学習（`python/train_rl_mixer_numpy.py --qa examples/hard_qa_bench.jsonl`）**：Query-First State Fork 上の `256` 次元隠れ状態のみから正解コホートを当てる Top-1 識別精度を任意個体数 $N \in \{4, 8, 13, 17, 24, 32\}$ 平均で **`40.6% -> 46.9%`** へ引き上げ、`safetensors` 形式で出力。
