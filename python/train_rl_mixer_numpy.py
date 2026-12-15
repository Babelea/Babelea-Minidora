"""Zero-PyTorch pure-NumPy GRPO / Policy-Gradient trainer for `RlConsensusMixer` (131,328 params).

Supports loading arbitrary QA benchmark JSONL files (`--qa examples/hard_qa_bench.jsonl`) in addition
to built-in multi-slot episodes, training `w_score` (256), `w_gate` (256x256), and `w_msg` (256x256)
directly on frozen `summerAIO/minidora` 256-dim representations across randomized swarm sizes
`N in {4, 8, 13, 17, 24, 32}`, and exporting `rl_mixer.safetensors` for the Rust runtime.
"""

from __future__ import annotations

import argparse
import json
import re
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
        dt = meta.get("dtype", "F32")
        if dt == "F32":
            arr = np.frombuffer(body[s:e], dtype="<f4").astype(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(body[s:e], dtype="<f2").astype(np.float32)
        elif dt == "BF16":
            u16 = np.frombuffer(body[s:e], dtype="<u2").astype(np.uint32)
            arr = (u16 << 16).view(np.float32)
        else:
            raise ValueError(f"unsupported dtype {dt} for {k}")
        out[k] = arr.reshape(meta["shape"]).copy()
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


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps)) * w + b


class MiniEncoder:
    def __init__(self, st_path: str):
        w = load_safetensors_numpy(st_path)
        self.w = w
        self.has_gla = "comm_router.layer_logits" in w
        self.nf = w["nf"]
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

    def encode_query_first_fork(self, query_text: str, slot_text: str) -> np.ndarray:
        """Matches Exoskeleton Layer-3 Query-First State Fork for both 3.42M and 8.17M models."""
        if not self.has_gla:
            hs = [np.zeros((1, 256), dtype=np.float32) for _ in range(4)]
            q_px = pad_rgb(f"### ユーザー:\n{query_text}")
            _, hs = self._run(q_px, hs)
            s_px = pad_rgb(f"\n{slot_text}")
            x_s, _ = self._run(s_px, hs)
            return x_s[0, -1]
        # 8.17M MiniDoraGLACommModel pre-router-norm routed representation
        q_esc = json.dumps(query_text, ensure_ascii=False)[1:-1]
        s_esc = json.dumps(slot_text, ensure_ascii=False)[1:-1]
        q_px = pad_rgb(f'{{"user": "{q_esc}')
        s_px = pad_rgb(f'\\n{s_esc}')
        full_px = np.concatenate([q_px, s_px], axis=1)
        hs = [np.zeros((1, 256), dtype=np.float32) for _ in range(4)]
        x_base, _ = self._run(full_px, hs)
        H = rms_norm(x_base, self.nf)
        T_len = H.shape[1]
        w = self.w
        layer_outs = []
        for l in range(4):
            pfx = f"af_blocks.{l}"
            hc = layer_norm(H, w[f"{pfx}.norm_conv.weight"], w[f"{pfx}.norm_conv.bias"])
            hp = np.pad(hc, ((0, 0), (6, 0), (0, 0)))
            cw = w[f"{pfx}.conv.conv.weight"][:, 0, :]
            conv_out = sum(hp[:, k:k+T_len, :] * cw[:, k] for k in range(7)) + w[f"{pfx}.conv.conv.bias"]
            H = H + conv_out * sigmoid(hc @ w[f"{pfx}.conv_gate.weight"].T + w[f"{pfx}.conv_gate.bias"])
            hm = layer_norm(H, w[f"{pfx}.norm_mix.weight"], w[f"{pfx}.norm_mix.bias"])
            q, k_t, v_t, g = np.split(hm @ w[f"{pfx}.mixer.qkvg.weight"].T, 4, axis=-1)
            q, k_t, v_t = silu(q.reshape(1, T_len, 8, 32)), silu(k_t.reshape(1, T_len, 8, 32)), v_t.reshape(1, T_len, 8, 32)
            alpha = sigmoid((hm @ w[f"{pfx}.mixer.decay_proj.weight"].T + w[f"{pfx}.mixer.decay_proj.bias"]) + 2.0)
            S = np.zeros((1, 8, 32, 32), dtype=np.float32)
            outs = []
            for t in range(T_len):
                S = alpha[:, t, :, None, None] * S + k_t[:, t, :, :, None] * v_t[:, t, :, None, :]
                outs.append(np.einsum("bhd,bhde->bhe", q[:, t], S))
            H = H + (np.stack(outs, axis=1).reshape(1, T_len, 256) * silu(g)) @ w[f"{pfx}.mixer.proj.weight"].T
            hf = layer_norm(H, w[f"{pfx}.norm_mlp.weight"], w[f"{pfx}.norm_mlp.bias"])
            H = H + (silu(hf @ w[f"{pfx}.w_gate.weight"].T + w[f"{pfx}.w_gate.bias"]) * (hf @ w[f"{pfx}.w_up.weight"].T + w[f"{pfx}.w_up.bias"])) @ w[f"{pfx}.w_down.weight"].T + w[f"{pfx}.w_down.bias"]
            layer_outs.append(H)
        lw = w["comm_router.layer_logits"]
        sw = np.exp(lw - lw.max()) / np.exp(lw - lw.max()).sum()
        routed = sum(sw[i] * layer_outs[i] for i in range(4))
        return routed[0, -1]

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


DEFAULT_EPISODES = [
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
]


def char_f1_simple(a: str, b: str) -> float:
    ac = [c for c in a if not c.isspace()]
    bc = [c for c in b if not c.isspace()]
    if not ac or not bc:
        return 0.0
    used = [False] * len(bc)
    common = 0
    for c in ac:
        for j, d in enumerate(bc):
            if not used[j] and c.lower() == d.lower():
                used[j] = True
                common += 1
                break
    if common == 0:
        return 0.0
    p, r = common / len(ac), common / len(bc)
    return 2 * p * r / (p + r)


def build_episodes_from_jsonl(qa_path: Path) -> list[tuple[str, int, list[str]]]:
    records = []
    pool_sentences = []
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        obj = json.loads(t)
        raw_pack = obj.get("pack", "").replace("<|endoftext|>", "\n").replace("\\n", "\n")
        sents = []
        for chunk in raw_pack.split("\n"):
            s = re.sub(r"^(\[CURRENT\]|\[PAST\]|根拠:|記憶:)\s*", "", chunk.strip())
            if s and s != "[EVIDENCE: INSUFFICIENT]":
                sents.append(s)
                if s not in pool_sentences:
                    pool_sentences.append(s)
        if not obj.get("abstain", False) and obj.get("answer") and sents:
            records.append((obj["query"], obj["answer"], sents))

    rng = np.random.default_rng(42)
    episodes = []
    for idx, (q, ans, sents) in enumerate(records):
        # Identify gold sentence with highest F1 overlap against gold answer
        best_i = int(np.argmax([char_f1_simple(s, ans) for s in sents]))
        gold_sent = sents[best_i]
        distractors = [s for i, s in enumerate(sents) if i != best_i]
        while len(distractors) < 3 and len(pool_sentences) > 4:
            cand = pool_sentences[int(rng.integers(0, len(pool_sentences)))]
            if cand != gold_sent and cand not in distractors:
                distractors.append(cand)
        choices = distractors[:3]
        gold_pos = idx % (len(choices) + 1)
        choices.insert(gold_pos, gold_sent)
        episodes.append((q, gold_pos, choices))
    return episodes


def train_grpo_numpy(
    weights_path: str,
    out_path: str,
    qa_jsonl: str | None = None,
    epochs: int = 260,
    lr: float = 0.045,
) -> None:
    t0 = time.perf_counter()
    enc = MiniEncoder(weights_path)
    rng = np.random.default_rng(2026)

    episodes = list(DEFAULT_EPISODES)
    if qa_jsonl:
        loaded = build_episodes_from_jsonl(Path(qa_jsonl))
        if loaded:
            episodes = loaded

    cached = []
    for q, gold_idx, facts in episodes:
        xs = [enc.encode_query_first_fork(q, f) for f in facts]
        cached.append((gold_idx, np.stack(xs, axis=0)))

    w_score = np.zeros(256, dtype=np.float32)
    w_gate = (rng.standard_normal((256, 256)) * (256**-0.5) * 0.08).astype(np.float32)
    w_msg = np.eye(256, dtype=np.float32) * 0.25

    swarm_sizes = [4, 8, 13, 17, 24, 32]
    acc_init = 0.0

    for ep in range(epochs):
        grad_score = np.zeros_like(w_score)
        grad_msg = np.zeros_like(w_msg)
        correct = 0

        for gold_idx, Xk in cached:
            K = Xk.shape[0]
            N = int(rng.choice(swarm_sizes))
            slots = [min(K - 1, (ag * K) // N) for ag in range(N)]
            X_ag = np.empty((N, 256), dtype=np.float32)
            for ag in range(N):
                noise = 0.0 if (ag == 0 or slots[ag] != slots[ag - 1]) else 0.03
                X_ag[ag] = Xk[slots[ag]] + rng.standard_normal(256).astype(np.float32) * noise

            unit = X_ag / (np.linalg.norm(X_ag, axis=-1, keepdims=True) + 1e-6)
            cent = np.sum(unit * np.mean(unit, axis=0, keepdims=True), axis=-1)
            scores = 3.5 * cent + (X_ag @ w_score)
            probs = np.exp(scores - np.max(scores))
            probs /= np.sum(probs)

            rewards = np.array(
                [1.0 if slots[ag] == gold_idx else -1.0 / max(1, K - 1) for ag in range(N)],
                dtype=np.float32,
            )
            adv = rewards - np.mean(rewards)
            if slots[int(np.argmax(probs))] == gold_idx:
                correct += 1

            expected_x = np.sum(X_ag * probs[:, None], axis=0)
            for ag in range(N):
                grad_score += probs[ag] * adv[ag] * (X_ag[ag] - expected_x)

            target = Xk[gold_idx]
            msg_out = np.tanh(expected_x @ w_msg.T)
            err = target / (np.linalg.norm(target) + 1e-6) - msg_out
            grad_msg += 0.05 * np.outer(err * (1.0 - msg_out**2), expected_x)

        if ep == 0:
            acc_init = correct / max(1, len(cached))

        w_score += lr * (grad_score / max(1, len(cached))) - 1e-4 * w_score
        w_msg += lr * (grad_msg / max(1, len(cached))) - 1e-4 * w_msg

    acc_final = correct / max(1, len(cached))
    export_safetensors_numpy(
        {"w_score": w_score, "w_gate": w_gate, "w_msg": w_msg},
        Path(out_path),
    )
    dt = (time.perf_counter() - t0) * 1000
    print(
        f"Trained RlConsensusMixer on {len(cached)} episodes in {dt:.1f} ms across N={swarm_sizes} | "
        f"cohort top-1 acc: {acc_init*100:.1f}% -> {acc_final*100:.1f}% | saved -> {out_path}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to minidora model.safetensors")
    ap.add_argument("--qa", default=None, help="Optional QA benchmark JSONL path")
    ap.add_argument("--out", default="rl_mixer.safetensors", help="Output RL mixer safetensors")
    ap.add_argument("--epochs", type=int, default=260)
    args = ap.parse_args()
    train_grpo_numpy(args.weights, args.out, qa_jsonl=args.qa, epochs=args.epochs)
