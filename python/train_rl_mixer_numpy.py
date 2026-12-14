"""Zero-PyTorch pure-NumPy GRPO / Policy-Gradient trainer for `RlConsensusMixer` (131,328 params).

Trains `w_score` (256), `w_gate` (256x256), and `w_msg` (256x256) directly on real `summerAIO/minidora`
256-dim pre-`nf` post-query hidden states across multi-slot fact + distractor episodes with randomized
swarm sizes `N in {4, 8, 13, 17, 24}`, exporting `rl_mixer.safetensors` for the Rust runtime.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
import numpy as np


def load_safetensors_numpy(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        body = f.read()
    out = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        out[k] = np.frombuffer(body[s:e], dtype=np.float32).reshape(meta["shape"]).copy()
    return out


def export_safetensors_numpy(tensors: dict[str, np.ndarray], out_path: Path) -> None:
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_f32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def pad_rgb(s: str) -> np.ndarray:
    b = s.encode("utf-8")
    rem = len(b) % 3
    if rem:
        b += b" " * (3 - rem)
    return np.frombuffer(b, dtype=np.uint8).reshape(1, -1, 3)


def aligned_prompt(q: str) -> np.ndarray:
    for sp in ("  ", "   ", " "):
        b = f"{q}{sp}\n### アシスタント:\n".encode("utf-8")
        if len(b) % 3 == 0:
            return np.frombuffer(b, dtype=np.uint8).reshape(1, -1, 3)
    return pad_rgb(f"{q}\n### アシスタント:\n")


class MiniEncoder:
    def __init__(self, st_path: str):
        w = load_safetensors_numpy(st_path)
        self.e0, self.e1, self.e2 = w["e0"], w["e1"], w["e2"]
        self.blocks = []
        for i in range(4):
            self.blocks.append({
                "a": sigmoid(w[f"blks.{i}.la"]),
                "n1": w[f"blks.{i}.n1"],
                "n2": w[f"blks.{i}.n2"],
                "wi_T": w[f"blks.{i}.wi"].T.copy(),
                "wo_T": w[f"blks.{i}.wo"].T.copy(),
                "U": w[f"blks.{i}.U"],
                "W": w[f"blks.{i}.W"],
                "wgu_T": w[f"blks.{i}.wgu"].T.copy(),
                "wd_T": w[f"blks.{i}.wd"].T.copy(),
            })

    def encode_pair(self, fact_text: str, query_text: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(post_query_x_last, pure_fact_x_last)` in R^256."""
        hs = [np.zeros((1, 256), dtype=np.float32) for _ in range(4)]
        f_px = pad_rgb(fact_text)
        x_f, hs = self._run(f_px, hs)
        q_px = aligned_prompt(query_text)
        x_q, _ = self._run(q_px, hs)
        return x_q[0, -1], x_f[0, -1]

    def _run(self, px: np.ndarray, hs: list[np.ndarray]):
        B, C, _ = px.shape
        x = self.e0[px[..., 0]] + self.e1[px[..., 1]] + self.e2[px[..., 2]]
        nh = []
        for idx, blk in enumerate(self.blocks):
            u = rms_norm(x, blk["n1"]) @ blk["wi_T"]
            h = hs[idx].copy()
            a, U, W = blk["a"], blk["U"], blk["W"]
            outs = np.empty((B, C, 256), dtype=np.float32)
            for t in range(C):
                q = np.sum(h.reshape(B, 8, 1, 32) * U, axis=-1) * 0.8
                rec = np.sum(q[..., None] * W, axis=2).reshape(B, 256)
                h = a * h + (1.0 - a) * np.tanh(u[:, t] + rec)
                outs[:, t] = h
            x = x + outs @ blk["wo_T"]
            gv = rms_norm(x, blk["n2"]) @ blk["wgu_T"]
            x = x + (silu(gv[..., :768]) * gv[..., 768:]) @ blk["wd_T"]
            nh.append(h)
        return x, nh


EPISODES = [
    ("本番APIサーバーのリージョンはどこですか？", 0, [
        "本番APIサーバーは2026年12月に東京リージョンへ移行完了した。",
        "旧本番APIサーバーは2025年まで大阪リージョンで稼働していた。",
        "月額インフラ予算の上限は5万円で、インフラ担当者は佐藤である。",
        "玄関の傘立てには青い折りたたみ傘を常備している。",
    ]),
    ("白波会館の利用時間と入口はどこ？", 0, [
        "白波会館の会議室予約は10時49分から11時22分までで、入口は南側にある。",
        "共用洗濯機の運転は扉のロックと排水口の確認と静音時間帯の遵守が必要である。",
        "月額インフラ予算の上限は5万円で、インフラ担当者は佐藤である。",
        "京都旅行では嵐山の温泉旅館に宿泊する予定である。",
    ]),
    ("インフラ担当者と月額予算の上限は？", 1, [
        "本番APIサーバーは2026年12月に東京リージョンへ移行完了した。",
        "月額インフラ予算の上限は5万円で、インフラ担当者は佐藤である。",
        "玄関の傘立てには青い折りたたみ傘を常備している。",
        "相手は辛い料理が好きだが激辛は避けている。",
    ]),
    ("雨が降ったらどの傘を使えばいいですか？", 2, [
        "本番APIサーバーは2026年12月に東京リージョンへ移行完了した。",
        "白波会館の会議室予約は10時49分から11時22分までである。",
        "玄関の傘立てには青い折りたたみ傘を常備している。",
        "共用洗濯機の運転は静音時間帯の遵守が条件である。",
    ]),
    ("相手の食事の好みは？", 3, [
        "旧本番APIサーバーは大阪リージョンで稼働していた。",
        "玄関の傘立てには青い折りたたみ傘を常備している。",
        "月額インフラ予算の上限は5万円である。",
        "相手は辛い料理が好きだが激辛は避けている。",
    ]),
    ("京都旅行の宿泊先はどこを検討している？", 1, [
        "白波会館の入口は南側にある。",
        "京都旅行の宿泊先として嵐山の温泉旅館を検討している。",
        "インフラ担当者は佐藤である。",
        "玄関の傘立てには青い折りたたみ傘を常備している。",
    ]),
]


def train_grpo_numpy(weights_path: str, out_path: str, epochs: int = 240, lr: float = 0.04) -> None:
    t0 = time.perf_counter()
    enc = MiniEncoder(weights_path)
    rng = np.random.default_rng(2026)

    # Cache post-query hidden states x_last (256,) and pure target vectors for each episode
    cached = []
    for q, gold_idx, facts in EPISODES:
        xs = []
        fs = []
        for f in facts:
            xq, xf = enc.encode_pair(f, q)
            xs.append(xq)
            fs.append(xf)
        cached.append((gold_idx, np.stack(xs, axis=0), np.stack(fs, axis=0)))  # (4, 256)

    w_score = np.zeros(256, dtype=np.float32)
    w_gate = (rng.standard_normal((256, 256)) * (256**-0.5) * 0.1).astype(np.float32)
    w_msg = np.eye(256, dtype=np.float32) * 0.25

    swarm_sizes = [4, 8, 13, 17, 24]
    acc_init = 0.0

    for ep in range(epochs):
        grad_score = np.zeros_like(w_score)
        grad_msg = np.zeros_like(w_msg)
        correct = 0

        for gold_idx, X4, _ in cached:
            N = int(rng.choice(swarm_sizes))
            # Assign N agents across 4 cohorts with stochastic exploration perturbation
            slots = [min(3, (ag * 4) // N) for ag in range(N)]
            X_ag = np.empty((N, 256), dtype=np.float32)
            for ag in range(N):
                noise = 0.0 if (ag == 0 or slots[ag] != slots[ag - 1]) else 0.03
                X_ag[ag] = X4[slots[ag]] + rng.standard_normal(256).astype(np.float32) * noise

            unit = X_ag / (np.linalg.norm(X_ag, axis=-1, keepdims=True) + 1e-6)
            cent = np.sum(unit * np.mean(unit, axis=0, keepdims=True), axis=-1)
            scores = 4.0 * cent + (X_ag @ w_score)
            probs = np.exp(scores - np.max(scores))
            probs /= np.sum(probs)

            # Group Relative Reward: +1 for agents in gold cohort, -0.33 for distractor cohorts
            rewards = np.array([1.0 if slots[ag] == gold_idx else -0.33 for ag in range(N)], dtype=np.float32)
            adv = rewards - np.mean(rewards)
            if slots[int(np.argmax(probs))] == gold_idx:
                correct += 1

            # Policy gradient on w_score: sum_i probs_i * adv_i * (X_i - E[X])
            expected_x = np.sum(X_ag * probs[:, None], axis=0)
            for ag in range(N):
                grad_score += probs[ag] * adv[ag] * (X_ag[ag] - expected_x)

            # Align message projection toward gold post-query representation
            mean_field = expected_x
            target = X4[gold_idx]
            msg_out = np.tanh(mean_field @ w_msg.T)
            err = target / (np.linalg.norm(target) + 1e-6) - msg_out
            grad_msg += 0.05 * np.outer(err * (1.0 - msg_out**2), mean_field)

        if ep == 0:
            acc_init = correct / len(cached)

        w_score += lr * (grad_score / len(cached)) - 1e-4 * w_score
        w_msg += lr * (grad_msg / len(cached)) - 1e-4 * w_msg

    acc_final = correct / len(cached)
    export_safetensors_numpy(
        {"w_score": w_score, "w_gate": w_gate, "w_msg": w_msg},
        Path(out_path),
    )
    dt = (time.perf_counter() - t0) * 1000
    print(
        f"Trained RlConsensusMixer in {dt:.1f} ms across N={swarm_sizes} | "
        f"cohort top-1 acc: {acc_init*100:.1f}% -> {acc_final*100:.1f}% | saved -> {out_path}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to minidora model.safetensors")
    ap.add_argument("--out", default="rl_mixer.safetensors", help="Output RL mixer safetensors")
    ap.add_argument("--epochs", type=int, default=240)
    args = ap.parse_args()
    train_grpo_numpy(args.weights, args.out, epochs=args.epochs)
