# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.6 — Dual 3.42M / 8.17M `MiniDoraGLACommModel` $O(1)$ Engine v0.6.0）

## 1. 設計原則：Minidora完全凍結 × 新旧デュアル自動判別 × $O(1)$ 因果再帰

**Babelea-Minidora v0.6.0** は、[`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) の旧 **`3.42M` 版（`PNRLM4ForByteRGB` / 48テンソル / `8dcf5efc`）** と新 **`8.17M` 版（`MiniDoraGLACommModel` / 131テンソル / `1a04148c`）** の双方を `SafeTensors` ヘッダから自動判別し、重みと数式を1bitも改変せず完全互換（bit/FP精度一致）のまま駆動する純粋 Rust 知能層（外部依存クレート完全ゼロ・MIT License）である。

## 2. 新 `8.17M`（`MiniDoraGLACommModel`）の $O(1)$ 再帰状態化と高速化

公式 Python 実装（`modeling_pnrlm4.py`）の `generate_text()` は 1 ピクセル生成ごとに最大192ピクセルの全履歴を先頭から再計算する $O(T^2)$ 実装となっているが、`v0.6.0`（`src/pnrlm4.rs`）では以下の3要素からなる **`156 KiB` / 個体の厳密 $O(1)$ 因果状態マシン** として実装している：

1. **基底 `PNRLM4` 4層ベクトル状態（`4 KiB`）**：40個の基底エンコーダテンソル（旧 `3.42M` と1bit単位で同一）。Layer-2 スロット事前ランキング（`extract_dual_band_signature`）ではこの基底エンコーダのみを走らせることで、白色化 `SpanMaxSim` の Top-1 精度（`61.9%`）を100%保ったまま 2.5 倍高速に共鳴度を選別する。
2. **ラグ整列 `CausalConv1d(k=7)` 履歴バッファ（`24 KiB`）**：各アダプタ層の直近6ピクセル $h_{t-6} \dots h_{t-1}$ を常に相対ラグ順で保持するため、スロット長の異なる異種コホート間で `AgentState::add_scaled` による状態融合を行っても時間位相が一切ズレない。
3. **8ヘッド Gated Linear Attention 外積連想メモリ（`128 KiB`、AVX2+FMA 4レジスタ融合カーネル）**：
   $$S_t^{(l,h)} = \alpha_t^{(l,h)} S_{t-1}^{(l,h)} + k_t^{(l,h)} \otimes v_t^{(l,h)} \in \mathbb{R}^{32 \times 32}, \quad o_t^{(l,h)} = q_t^{(l,h)} S_t^{(l,h)}$$
   読み出し演算 $q^\top S$ が $S$ に関して線形であるため、Query-First State Fork 後に複数コホートの状態を加重和 $S_{\text{swarm}} = \sum_k w_k S^{(k)}$ で重畳すると、複数スロットの Key-Value 記憶が非破壊で同一 `32×32` 行列内に同時保持される。
4. **プロンプト形式＆対照温度の自動切替**：`3.42M` では `### ユーザー:` 形式、`8.17M` では3バイトRGB境界に無損失パディングした有効 JSON チャット形式 `{"user": "...", "assistant": "` および出力ヘッドのエントロピー差に合わせた対照温度スケーリング（`0.52`）へ自動切替する。

## 3. 旧 `3.42M` / 新 `8.17M` 横断ベンチマーク実測値（`--agents 8`、全78問）

| ベンチマーク | 問題数 | 旧 `3.42M` (`48` tensors) | 新 `8.17M` (`131` tensors) | 完全一致数（両モデル同一） |
| :--- | :--- | :--- | :--- | :--- |
| `examples/sample_qa_bench.jsonl` | 6問 | **`1.0000`** | **`1.0000`** | **`6 / 6`** |
| `examples/hard_qa_bench.jsonl` (v1: 5カテゴリ) | 40問 | **`0.9983`** | **`0.9983`** | **`39 / 40`** (`U4` `8 / 8`) |
| `examples/hard_qa_bench_v2.jsonl` (v2: 日英音素・3段ホップ・日付集計・複文) | 32問 | **`1.0000`** | **`1.0000`** | **`32 / 32`** |
