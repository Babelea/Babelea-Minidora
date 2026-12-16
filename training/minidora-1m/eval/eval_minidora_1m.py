#!/usr/bin/env python3
"""Standalone zero-dependency (NumPy only) evaluator for PNRLM4ForByteRGB safetensors."""

import json
import os
import struct
import sys
import time
import numpy as np


def load_safetensors(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        raw = f.read()
    params = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        dt = np.float32 if meta["dtype"] == "F32" else np.float16
        params[k] = np.frombuffer(raw[s:e], dtype=dt).reshape(meta["shape"]).astype(np.float32)
    return params


def generate(params, query: str, max_pixels: int = 72, temp: float = 0.0, top_p: float = 0.85, rep_penalty: float = 1.15, seed: int = 42):
    E = params["nf"].shape[0]
    MF = params["blks.0.wd"].shape[1]
    NH, RK, HD = params["blks.0.U"].shape
    NL = sum(1 for k in params if k.endswith(".la"))
    rng = np.random.default_rng(seed)

    def np_rms(x, w):
        return x / np.sqrt(np.mean(x * x) + 1e-6) * w

    def step_all(x, states):
        for l in range(NL):
            pfx = f"blks.{l}."
            u = (params[pfx + "wi"] @ np_rms(x, params[pfx + "n1"])).reshape(NH, HD)
            a = 1.0 / (1.0 + np.exp(-params[pfx + "la"])).reshape(NH, HD)
            q = 0.8 * np.einsum("hd,hrd->hr", states[l], params[pfx + "U"])
            ht = u + np.einsum("hr,hrd->hd", q, params[pfx + "W"])
            h_new = a * states[l] + (1.0 - a) * np.tanh(ht)
            states[l] = h_new
            x = x + (params[pfx + "wo"] @ h_new.reshape(E))
            gv = params[pfx + "wgu"] @ np_rms(x, params[pfx + "n2"])
            g, v = gv[:MF], gv[MF:]
            x = x + (params[pfx + "wd"] @ ((g / (1.0 + np.exp(-g))) * v))
        return x

    def sample_byte(logits, recent):
        logits = logits.astype(np.float64).copy()
        if rep_penalty != 1.0 and recent:
            for b_val in set(recent[-24:]):
                logits[b_val] = logits[b_val] / rep_penalty if logits[b_val] > 0 else logits[b_val] * rep_penalty
        if temp <= 0.0:
            return int(np.argmax(logits))
        logits = logits / temp
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()
        idx = np.argsort(probs)[::-1]
        sp = probs[idx]
        cut = np.cumsum(sp) > top_p
        cut[0] = False
        sp[cut] = 0.0
        sp /= sp.sum()
        return int(rng.choice(idx, p=sp))

    q = query.strip()
    raw_p = None
    for n_sp in range(3):
        cand = f"{q}{' ' * n_sp}\n### アシスタント:\n".encode("utf-8")
        if len(cand) % 3 == 0:
            raw_p = cand
            break
    if raw_p is None:
        raw_p = f"{q}\n### アシスタント:\n".encode("utf-8")
        raw_p += b" " * ((3 - len(raw_p) % 3) % 3)

    t0 = time.perf_counter()
    states = [np.zeros((NH, HD), dtype=np.float32) for _ in range(NL)]
    x = np.zeros((E,), dtype=np.float32)
    for i in range(0, len(raw_p), 3):
        x = params["e0"][raw_p[i]] + params["e1"][raw_p[i + 1]] + params["e2"][raw_p[i + 2]]
        x = step_all(x, states)

    out_bytes = bytearray()
    n_gen = 0
    for _ in range(max_pixels):
        H = np_rms(x, params["nf"])
        r = sample_byte(params["wr"] @ H + params["br"], out_bytes)
        rh = H + params["cr"][r]
        g = sample_byte(params["wg"] @ rh + params["bg"], out_bytes)
        b = sample_byte(params["wb"] @ (rh + params["cg"][g]) + params["bb"], out_bytes)
        out_bytes.extend([r, g, b])
        n_gen += 1
        if b"<|end|>" in out_bytes:
            break
        x = params["e0"][r] + params["e1"][g] + params["e2"][b]
        x = step_all(x, states)
    dt = time.perf_counter() - t0
    text = bytes(out_bytes).decode("utf-8", errors="ignore")
    if "<|end|>" in text:
        text = text.split("<|end|>", 1)[0]
    return text, n_gen, dt


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 eval/eval_minidora_1m.py <weights.safetensors>")
        sys.exit(1)
    path = sys.argv[1]
    params = load_safetensors(path)
    n_params = sum(v.size for v in params.values())
    print(f"Loaded {path}: {len(params)} tensors, {n_params:,} params ({os.path.getsize(path)/1e6:.2f} MB)")

    copy_tests = [
        ("データの設定はサーバーで管理されています。\n質問: データの設定はどこで管理されていますか？", "サーバー"),
        ("システムの処理でエラーが発生した場合、プロトコルを実行します。\n質問: エラーが発生したときの対応は？", "プロトコル"),
        ("東京のモジュールに関する数値はファイルに記録されています。\n質問: 東京のモジュールの数値の記録先を教えてください。", "ファイル"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: 担当者の値は何ですか？", "佐藤"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: サーバーの値は何ですか？", "大阪"),
        ("[根拠] 関数の設定は配列です。\n質問: 構造体について教えてください。", "記載がありません"),
    ]
    print("\n=== Babelea In-Context Copy & Abstention Benchmark (greedy) ===")
    hits = 0
    for q, exp in copy_tests:
        ans, npx, dt = generate(params, q, max_pixels=64, temp=0.0, rep_penalty=1.1)
        ok = exp in ans
        hits += int(ok)
        print(f"  [{'PASS' if ok else 'MISS'}] Q: {q.replace(chr(10), ' / ')}")
        print(f"         A: {ans} ({npx} px / {dt*1000:.1f} ms)")
    print(f"  => Score: {hits}/{len(copy_tests)}")

    print("\n=== Japanese Conversation (temp=0.35) ===")
    for q in ["こんにちは", "あなたの名前は？", "機械学習とは何ですか？簡単に教えてください。", "Rustの特徴を教えてください。"]:
        ans, npx, dt = generate(params, q, max_pixels=72, temp=0.35)
        print(f"  Q: {q}\n  A: {ans} ({npx} px / {dt*1000:.1f} ms)\n")


if __name__ == "__main__":
    main()
