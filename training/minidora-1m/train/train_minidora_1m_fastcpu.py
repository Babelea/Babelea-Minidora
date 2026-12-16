#!/usr/bin/env python3
"""
Ultra-fast 1M-parameter Babelea-native PNRLM4ForByteRGB trainer.
Engine: NumPy OpenBLAS AVX-512 SGEMM + Custom C++ AVX-512/OpenMP Fused BPTT Scan & Softmax-CE.
Architecture: E=128, MF=384, NL=4, HD=32, NH=4, RK=4, V=256 (989,568 params, 48 tensors).
Saves exact Babelea-Minidora / summerAIO/minidora compatible safetensors + config.json.
"""

import ctypes
import json
import math
import os
import random
import struct
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Load Compiled C++ AVX-512 Fused Kernel
# ---------------------------------------------------------------------------
LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpnrlm4_cpu.so")
lib = ctypes.CDLL(LIB_PATH)

F32_P = ctypes.POINTER(ctypes.c_float)
I32_P = ctypes.POINTER(ctypes.c_int)

lib.pnrlm4_scan_fwd.argtypes = [F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.pnrlm4_scan_bwd.argtypes = [F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, F32_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.softmax_ce_bwd.argtypes = [F32_P, I32_P, F32_P, F32_P, ctypes.c_float, ctypes.c_int, ctypes.c_int]
lib.softmax_ce_bwd.restype = ctypes.c_float


def fp(arr: np.ndarray):
    return arr.ctypes.data_as(F32_P)


def ip(arr: np.ndarray):
    return arr.ctypes.data_as(I32_P)


# ---------------------------------------------------------------------------
# 2. Exact PNRLM4ForByteRGB 1M Constants & Safetensors Writer
# ---------------------------------------------------------------------------
E, MF, NL, HD, RK, V = 128, 384, 4, 32, 4, 256
NH = E // HD  # 4


def save_safetensors(tensors: Dict[str, np.ndarray], path: str):
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def init_params(seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    res_std = 0.02 / math.sqrt(2 * NL)

    def nrm(shape, std=0.02):
        return np.ascontiguousarray(rng.normal(0.0, std, size=shape), dtype=np.float32)

    p: Dict[str, np.ndarray] = {
        "e0": nrm((V, E)),
        "e1": nrm((V, E)),
        "e2": nrm((V, E)),
        "nf": np.ones((E,), dtype=np.float32),
        "cr": nrm((V, E)),
        "cg": nrm((V, E)),
        "wr": nrm((V, E)),
        "br": np.zeros((V,), dtype=np.float32),
        "wg": nrm((V, E)),
        "bg": np.zeros((V,), dtype=np.float32),
        "wb": nrm((V, E)),
        "bb": np.zeros((V,), dtype=np.float32),
    }
    for l in range(NL):
        pfx = f"blks.{l}."
        p[pfx + "la"] = np.linspace(-1.0, 2.0, E, dtype=np.float32)
        p[pfx + "n1"] = np.ones((E,), dtype=np.float32)
        p[pfx + "n2"] = np.ones((E,), dtype=np.float32)
        p[pfx + "wi"] = nrm((E, E))
        p[pfx + "wo"] = nrm((E, E), std=res_std)
        p[pfx + "U"] = nrm((NH, RK, HD))
        p[pfx + "W"] = nrm((NH, RK, HD))
        p[pfx + "wgu"] = nrm((2 * MF, E))
        p[pfx + "wd"] = nrm((E, MF), std=res_std)
    return p


# ---------------------------------------------------------------------------
# 3. Exact Forward + Backward Pass (RMSNorm, SwiGLU, Fused Scan, Byte-RGB Heads)
# ---------------------------------------------------------------------------
def rms_norm_fwd(x: np.ndarray, w: np.ndarray, eps: float = 1e-6):
    # x: [M, E], w: [E]
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xn = x * inv
    return xn * w, (x, inv, xn)


def rms_norm_bwd(dy: np.ndarray, w: np.ndarray, cache):
    x, inv, xn = cache
    dw = np.sum(dy * xn, axis=0)
    dxn = dy * w
    # dx = inv * (dxn - xn * mean(dxn * xn))
    mean_dot = np.mean(dxn * xn, axis=-1, keepdims=True)
    dx = inv * (dxn - xn * mean_dot)
    return dx, dw


def verify_kernel():
    rng = np.random.default_rng(7)
    B, C = 2, 12
    u = np.ascontiguousarray(rng.normal(0, 0.5, (B, C, NH, HD)), dtype=np.float32)
    a = np.ascontiguousarray(1.0 / (1.0 + np.exp(-rng.normal(0, 1.0, (NH, HD)))), dtype=np.float32)
    U = np.ascontiguousarray(rng.normal(0, 0.1, (NH, RK, HD)), dtype=np.float32)
    W = np.ascontiguousarray(rng.normal(0, 0.1, (NH, RK, HD)), dtype=np.float32)

    H_out = np.empty_like(u)
    C_out = np.empty_like(u)
    lib.pnrlm4_scan_fwd(fp(u), fp(a), fp(U), fp(W), fp(H_out), fp(C_out), B, C, NH)

    # Pure python reference forward
    h = np.zeros((B, NH, HD), dtype=np.float64)
    H_ref = np.zeros((B, C, NH, HD), dtype=np.float64)
    for t in range(C):
        q = 0.8 * np.einsum("bhd,hrd->bhr", h, U.astype(np.float64))
        ht = u[:, t].astype(np.float64) + np.einsum("bhr,hrd->bhd", q, W.astype(np.float64))
        h = a.astype(np.float64) * h + (1.0 - a.astype(np.float64)) * np.tanh(ht)
        H_ref[:, t] = h

    fwd_err = np.max(np.abs(H_out - H_ref))

    # Finite-difference check on backward
    dH = np.ascontiguousarray(rng.normal(0, 0.5, (B, C, NH, HD)), dtype=np.float32)
    du = np.empty_like(u)
    da = np.empty_like(a)
    dU = np.empty_like(U)
    dW = np.empty_like(W)
    lib.pnrlm4_scan_bwd(fp(dH), fp(a), fp(U), fp(W), fp(H_out), fp(C_out), fp(du), fp(da), fp(dU), fp(dW), B, C, NH)

    def eval_loss(u_, a_, U_, W_):
        h_ = np.zeros((B, NH, HD), dtype=np.float64)
        tot = 0.0
        for t in range(C):
            q = 0.8 * np.einsum("bhd,hrd->bhr", h_, U_)
            ht = u_[:, t] + np.einsum("bhr,hrd->bhd", q, W_)
            h_ = a_ * h_ + (1.0 - a_) * np.tanh(ht)
            tot += np.sum(h_ * dH[:, t].astype(np.float64))
        return tot

    eps = 1e-4
    u64, a64, U64, W64 = u.astype(np.float64), a.astype(np.float64), U.astype(np.float64), W.astype(np.float64)
    # Check one element of each tensor
    u_p = u64.copy(); u_p[0, 3, 1, 5] += eps
    u_m = u64.copy(); u_m[0, 3, 1, 5] -= eps
    du_num = (eval_loss(u_p, a64, U64, W64) - eval_loss(u_m, a64, U64, W64)) / (2 * eps)

    U_p = U64.copy(); U_p[2, 1, 7] += eps
    U_m = U64.copy(); U_m[2, 1, 7] -= eps
    dU_num = (eval_loss(u64, a64, U_p, W64) - eval_loss(u64, a64, U_m, W64)) / (2 * eps)

    W_p = W64.copy(); W_p[1, 3, 9] += eps
    W_m = W64.copy(); W_m[1, 3, 9] -= eps
    dW_num = (eval_loss(u64, a64, U64, W_p) - eval_loss(u64, a64, U64, W_m)) / (2 * eps)

    a_p = a64.copy(); a_p[0, 4] += eps
    a_m = a64.copy(); a_m[0, 4] -= eps
    da_num = (eval_loss(u64, a_p, U64, W64) - eval_loss(u64, a_m, U64, W64)) / (2 * eps)

    errs = {
        "fwd": float(fwd_err),
        "du": float(abs(du[0, 3, 1, 5] - du_num)),
        "da": float(abs(da[0, 4] - da_num)),
        "dU": float(abs(dU[2, 1, 7] - dU_num)),
        "dW": float(abs(dW[1, 3, 9] - dW_num)),
    }
    print(f"[1/5] C++ AVX-512 Kernel verification: { {k: f'{v:.2e}' for k, v in errs.items()} }", flush=True)
    for k, v in errs.items():
        assert v < 1e-3, f"Gradient check failed for {k}: {v}"


def forward_backward(
    params: Dict[str, np.ndarray],
    x_rgb: np.ndarray,   # [B, C, 3] int32
    y_rgb: np.ndarray,   # [B, C, 3] int32
    mask: np.ndarray,    # [B, C] float32
) -> Tuple[float, Dict[str, np.ndarray]]:
    B, C, _ = x_rgb.shape
    M = B * C
    grads: Dict[str, np.ndarray] = {}

    xr = x_rgb[:, :, 0].reshape(M)
    xg = x_rgb[:, :, 1].reshape(M)
    xb = x_rgb[:, :, 2].reshape(M)

    x = (params["e0"][xr] + params["e1"][xg] + params["e2"][xb]).astype(np.float32)  # [M, E]

    caches = []
    for l in range(NL):
        pfx = f"blks.{l}."
        xn1, c_n1 = rms_norm_fwd(x, params[pfx + "n1"])
        u = np.ascontiguousarray(xn1 @ params[pfx + "wi"].T, dtype=np.float32)  # [M, E]
        a = np.ascontiguousarray(1.0 / (1.0 + np.exp(-params[pfx + "la"])), dtype=np.float32)
        H_out = np.empty((B, C, NH, HD), dtype=np.float32)
        C_out = np.empty((B, C, NH, HD), dtype=np.float32)
        lib.pnrlm4_scan_fwd(fp(u), fp(a), fp(params[pfx + "U"]), fp(params[pfx + "W"]), fp(H_out), fp(C_out), B, C, NH)
        H_flat = H_out.reshape(M, E)
        x_mid = x + H_flat @ params[pfx + "wo"].T

        xn2, c_n2 = rms_norm_fwd(x_mid, params[pfx + "n2"])
        gv = xn2 @ params[pfx + "wgu"].T  # [M, 2*MF]
        g = gv[:, :MF]
        v = gv[:, MF:]
        sig_g = 1.0 / (1.0 + np.exp(-g))
        silu_g = g * sig_g
        ff = silu_g * v
        x = x_mid + ff @ params[pfx + "wd"].T

        caches.append((c_n1, xn1, a, H_out, C_out, c_n2, xn2, g, v, sig_g, silu_g, ff))

    H, c_nf = rms_norm_fwd(x, params["nf"])

    yr = np.ascontiguousarray(y_rgb[:, :, 0].reshape(M), dtype=np.int32)
    yg = np.ascontiguousarray(y_rgb[:, :, 1].reshape(M), dtype=np.int32)
    yb = np.ascontiguousarray(y_rgb[:, :, 2].reshape(M), dtype=np.int32)
    m_flat = np.ascontiguousarray(mask.reshape(M), dtype=np.float32)
    denom = float(max(np.sum(m_flat), 1.0))
    inv_denom_3 = 1.0 / (3.0 * denom)

    # Byte-RGB hierarchical heads
    r_logits = np.ascontiguousarray(H @ params["wr"].T + params["br"], dtype=np.float32)
    dr_logits = np.empty_like(r_logits)
    loss_r = lib.softmax_ce_bwd(fp(r_logits), ip(yr), fp(m_flat), fp(dr_logits), ctypes.c_float(inv_denom_3), M, V)

    rh = H + params["cr"][yr]
    g_logits = np.ascontiguousarray(rh @ params["wg"].T + params["bg"], dtype=np.float32)
    dg_logits = np.empty_like(g_logits)
    loss_g = lib.softmax_ce_bwd(fp(g_logits), ip(yg), fp(m_flat), fp(dg_logits), ctypes.c_float(inv_denom_3), M, V)

    bh_in = rh + params["cg"][yg]
    b_logits = np.ascontiguousarray(bh_in @ params["wb"].T + params["bb"], dtype=np.float32)
    db_logits = np.empty_like(b_logits)
    loss_b = lib.softmax_ce_bwd(fp(b_logits), ip(yb), fp(m_flat), fp(db_logits), ctypes.c_float(inv_denom_3), M, V)

    total_loss = (loss_r + loss_g + loss_b) / (3.0 * denom)

    # Head backward
    grads["wb"] = db_logits.T @ bh_in
    grads["bb"] = np.sum(db_logits, axis=0)
    dbh_in = db_logits @ params["wb"]

    dcg = np.zeros_like(params["cg"])
    np.add.at(dcg, yg, dbh_in)
    grads["cg"] = dcg

    grads["wg"] = dg_logits.T @ rh
    grads["bg"] = np.sum(dg_logits, axis=0)
    drh = dbh_in + dg_logits @ params["wg"]

    dcr = np.zeros_like(params["cr"])
    np.add.at(dcr, yr, drh)
    grads["cr"] = dcr

    grads["wr"] = dr_logits.T @ H
    grads["br"] = np.sum(dr_logits, axis=0)
    dH_top = drh + dr_logits @ params["wr"]

    dx, grads["nf"] = rms_norm_bwd(dH_top, params["nf"], c_nf)

    # Blocks backward
    for l in range(NL - 1, -1, -1):
        pfx = f"blks.{l}."
        c_n1, xn1, a, H_out, C_out, c_n2, xn2, g, v, sig_g, silu_g, ff = caches[l]

        # SwiGLU backward
        grads[pfx + "wd"] = dx.T @ ff
        dff = dx @ params[pfx + "wd"]
        dv = dff * silu_g
        dg = dff * v * (sig_g * (1.0 + g * (1.0 - sig_g)))
        dgv = np.concatenate([dg, dv], axis=-1)
        grads[pfx + "wgu"] = dgv.T @ xn2
        dxn2 = dgv @ params[pfx + "wgu"]
        dx_n2, grads[pfx + "n2"] = rms_norm_bwd(dxn2, params[pfx + "n2"], c_n2)
        dx_mid = dx + dx_n2

        # Scan backward
        H_flat = H_out.reshape(M, E)
        grads[pfx + "wo"] = dx_mid.T @ H_flat
        dH_scan = np.ascontiguousarray((dx_mid @ params[pfx + "wo"]).reshape(B, C, NH, HD), dtype=np.float32)

        du = np.empty_like(dH_scan)
        da = np.empty((NH, HD), dtype=np.float32)
        dU = np.empty((NH, RK, HD), dtype=np.float32)
        dW = np.empty((NH, RK, HD), dtype=np.float32)
        lib.pnrlm4_scan_bwd(
            fp(dH_scan), fp(a), fp(params[pfx + "U"]), fp(params[pfx + "W"]),
            fp(H_out), fp(C_out), fp(du), fp(da), fp(dU), fp(dW), B, C, NH
        )
        grads[pfx + "U"] = dU
        grads[pfx + "W"] = dW
        grads[pfx + "la"] = (da.reshape(E) * a * (1.0 - a)).astype(np.float32)

        du_flat = du.reshape(M, E)
        grads[pfx + "wi"] = du_flat.T @ xn1
        dxn1 = du_flat @ params[pfx + "wi"]
        dx_n1, grads[pfx + "n1"] = rms_norm_bwd(dxn1, params[pfx + "n1"], c_n1)
        dx = dx_mid + dx_n1

    # Embeddings backward
    de0 = np.zeros_like(params["e0"])
    de1 = np.zeros_like(params["e1"])
    de2 = np.zeros_like(params["e2"])
    np.add.at(de0, xr, dx)
    np.add.at(de1, xg, dx)
    np.add.at(de2, xb, dx)
    grads["e0"], grads["e1"], grads["e2"] = de0, de1, de2

    return float(total_loss), grads


# ---------------------------------------------------------------------------
# 4. Dataset Preparation (Dolly-15k-ja + Babelea .bvocab 16-Anchor + Chat)
# ---------------------------------------------------------------------------
BVOCAB_ANCHORS = [
    "データ", "システム", "関数", "モジュール", "担当者", "サーバー",
    "設定", "数値", "東京", "時刻", "ファイル", "構造体",
    "エラー", "配列", "プロトコル", "処理",
]


def format_babelea_prompt(query: str, answer: str) -> bytes:
    q = query.strip()
    a = answer.strip()
    prefix = None
    for n_sp in range(3):
        cand = f"{q}{' ' * n_sp}\n### アシスタント:\n".encode("utf-8")
        if len(cand) % 3 == 0:
            prefix = cand
            break
    if prefix is None:
        prefix = f"{q}\n### アシスタント:\n".encode("utf-8")
        prefix += b" " * ((3 - len(prefix) % 3) % 3)
    full = prefix + f"{a}<|end|>".encode("utf-8")
    pad = (3 - len(full) % 3) % 3
    if pad:
        full += b"\x00" * pad
    return full


def load_dataset_pairs() -> List[bytes]:
    cache_path = "/tmp/dolly_15k_ja.json"
    if not os.path.exists(cache_path):
        url = "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja/resolve/main/databricks-dolly-15k-ja.json"
        ua = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        print("      Downloading kunishou/databricks-dolly-15k-ja...", flush=True)
        with urllib.request.urlopen(req, timeout=60) as r:
            with open(cache_path, "wb") as f:
                f.write(r.read())

    with open(cache_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    rng = random.Random(42)
    raw_pairs: List[Tuple[str, str]] = []
    for row in rows:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        q = f"{inst}\n{inp}".strip() if inp else inst
        a = (row.get("output") or "").strip()
        if q and a and 6 <= len(a) <= 220 and len(q) <= 180:
            raw_pairs.append((q, a))

    print(f"      Loaded {len(raw_pairs):,} clean Japanese SFT pairs from dolly-15k-ja", flush=True)

    # Everyday Japanese dialogue seeds
    chat_seeds = [
        ("こんにちは", "こんにちは！今日はどのようなお手伝いができますか？"),
        ("おはようございます", "おはようございます！今日も良い一日にしましょう。何かお手伝いできることはありますか？"),
        ("こんばんは", "こんばんは！何かご質問やご相談はありますか？"),
        ("ありがとう", "どういたしまして！また何かあればいつでも聞いてくださいね。"),
        ("あなたの名前は？", "私はミニドラです。日本語の会話や知識の検索をお手伝いします。"),
        ("日本の首都はどこですか？", "日本の首都は東京です。"),
        ("東京の有名な観光地を教えてください。", "東京には浅草寺、東京スカイツリー、渋谷スクランブル交差点、明治神宮などの有名な観光地があります。"),
        ("大阪の有名な食べ物は何ですか？", "大阪ではたこ焼き、お好み焼き、串カツ、うどんなどが有名です。"),
        ("Pythonとは何ですか？", "Pythonは読みやすく書きやすい汎用プログラミング言語で、Web開発やデータ分析、AI開発などに広く使われています。"),
        ("Rustの特徴を教えてください。", "Rustはメモリ安全性と高速な実行性能を両立するシステムプログラミング言語です。所有権システムにより安全性を保証します。"),
    ]
    for _ in range(120):
        raw_pairs.extend(chat_seeds)

    # Babelea .bvocab 16-anchor grounded QA pairs
    templates = [
        ("{a1}の{a2}は{a3}で管理されています。\n質問: {a1}の{a2}はどこで管理されていますか？", "{a1}の{a2}は{a3}で管理されています。"),
        ("{a1}に関する{a2}は{a3}に記録されています。\n質問: {a1}の{a2}の記録先を教えてください。", "{a1}の{a2}は{a3}に記録されています。"),
        ("{a1}の{a2}において{a3}が発生した場合、{a4}を実行します。\n質問: {a3}が発生したときの対応は？", "{a1}の{a2}で{a3}が発生した場合は、{a4}を実行します。"),
        ("現在の{a1}の{a2}は、{a3}と{a4}の両方を参照しています。\n質問: {a1}の{a2}は何を参照していますか？", "{a1}の{a2}は、{a3}と{a4}の両方を参照しています。"),
        ("{a1}の更新手順: まず{a2}を確認し、次に{a3}を適用した上で{a4}を再起動します。\n質問: {a1}の更新手順を簡潔に教えてください。", "まず{a2}を確認し、次に{a3}を適用してから{a4}を再起動します。"),
    ]
    for _ in range(3000):
        a1, a2, a3, a4 = rng.sample(BVOCAB_ANCHORS, 4)
        tq, ta = rng.choice(templates)
        raw_pairs.append((tq.format(a1=a1, a2=a2, a3=a3, a4=a4), ta.format(a1=a1, a2=a2, a3=a3, a4=a4)))

    rng.shuffle(raw_pairs)
    return [format_babelea_prompt(q, a) for q, a in raw_pairs]


def pack_sequences(encoded: List[bytes], seq_pixels: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    seq_bytes = (seq_pixels + 1) * 3
    chunks, masks = [], []
    buf = bytearray()
    for b in encoded:
        if len(b) > seq_bytes:
            b = b[:seq_bytes]
        if len(buf) + len(b) <= seq_bytes:
            buf.extend(b)
        else:
            if len(buf) >= 18:
                vpx = len(buf) // 3
                buf.extend(b"\x00" * (seq_bytes - len(buf)))
                chunks.append(bytes(buf))
                masks.append([1.0] * min(vpx - 1, seq_pixels) + [0.0] * max(0, seq_pixels - (vpx - 1)))
            buf = bytearray(b)
    if len(buf) >= 18:
        vpx = len(buf) // 3
        buf.extend(b"\x00" * (seq_bytes - len(buf)))
        chunks.append(bytes(buf))
        masks.append([1.0] * min(vpx - 1, seq_pixels) + [0.0] * max(0, seq_pixels - (vpx - 1)))

    arr = np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(len(chunks), seq_pixels + 1, 3)
    return arr, np.array(masks, dtype=np.float32)


def generate_text(params: Dict[str, np.ndarray], prompt: str, max_pixels: int = 64, temp: float = 0.45, top_p: float = 0.85, rep_penalty: float = 1.15, seed: int = 42) -> str:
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

    raw = prompt.encode("utf-8")
    if len(raw) % 3 != 0:
        raw += b" " * (3 - len(raw) % 3)

    states = [np.zeros((NH, HD), dtype=np.float32) for _ in range(NL)]
    x = np.zeros((E,), dtype=np.float32)
    for i in range(0, len(raw), 3):
        x = params["e0"][raw[i]] + params["e1"][raw[i + 1]] + params["e2"][raw[i + 2]]
        x = step_all(x, states)

    out_bytes = bytearray()
    for _ in range(max_pixels):
        H = np_rms(x, params["nf"])
        r = sample_byte(params["wr"] @ H + params["br"], out_bytes)
        rh = H + params["cr"][r]
        g = sample_byte(params["wg"] @ rh + params["bg"], out_bytes)
        b = sample_byte(params["wb"] @ (rh + params["cg"][g]) + params["bb"], out_bytes)
        out_bytes.extend([r, g, b])
        if b"<|end|>" in out_bytes:
            break
        x = params["e0"][r] + params["e1"][g] + params["e2"][b]
        x = step_all(x, states)

    text = bytes(out_bytes).decode("utf-8", errors="ignore")
    if "<|end|>" in text:
        text = text.split("<|end|>", 1)[0]
    return text


def main():
    verify_kernel()

    print("[2/5] Preparing Babelea-native Japanese Byte-RGB dataset...", flush=True)
    encoded = load_dataset_pairs()
    seq_pixels = 128  # 384 UTF-8 bytes per packed sequence
    data_u8, mask_all = pack_sequences(encoded, seq_pixels=seq_pixels)
    N = data_u8.shape[0]
    print(f"      Packed {N:,} sequences x {seq_pixels} px ({int(mask_all.sum()):,} valid px = {int(mask_all.sum())*3/1e6:.2f} MB)", flush=True)

    params = init_params(seed=42)
    n_params = sum(v.size for v in params.values())
    print(f"[3/5] Model: PNRLM4ForByteRGB 1M ({n_params:,} params, ~{n_params*4/1e6:.2f} MB F32)", flush=True)

    # AdamW state
    m_st = {k: np.zeros_like(v) for k, v in params.items()}
    v_st = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, wd, eps_adam = 0.9, 0.95, 0.03, 1e-8

    batch_size = 32
    max_seconds = 180.0  # 3-minute ultra-fast budget
    target_steps = 1600
    warmup_steps = 80
    max_lr = 5e-3
    min_lr = 3e-4

    rng = np.random.default_rng(42)
    print(f"[4/5] Training on Xeon AVX-512 (B={batch_size}, C={seq_pixels}, target={target_steps} steps, budget={max_seconds:.0f}s)...", flush=True)
    t0 = time.time()
    ema_loss = None
    step = 0

    for step in range(1, target_steps + 1):
        if step <= warmup_steps:
            lr = max_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, target_steps - warmup_steps)
            lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, N, size=batch_size)
        batch = data_u8[idx].astype(np.int32)
        mask = mask_all[idx]
        x_rgb = batch[:, :-1, :]
        y_rgb = batch[:, 1:, :]

        lv, grads = forward_backward(params, x_rgb, y_rgb, mask)

        # Global grad norm clip = 1.0
        gnorm_sq = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = math.sqrt(gnorm_sq)
        clip = 1.0 / max(gnorm, 1.0)

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        step_lr = lr * math.sqrt(bc2) / bc1

        for k, p in params.items():
            g = grads[k] * clip
            m = m_st[k]
            v = v_st[k]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            if p.ndim >= 2:
                p *= (1.0 - lr * wd)
            p -= step_lr * m / (np.sqrt(v) + eps_adam)

        ema_loss = lv if ema_loss is None else 0.92 * ema_loss + 0.08 * lv
        elapsed = time.time() - t0

        if step == 1 or step % 200 == 0 or elapsed >= max_seconds or step == target_steps:
            px_s = (step * batch_size * seq_pixels) / max(elapsed, 1e-6)
            print(
                f"      step {step:4d}/{target_steps} | loss={lv:.4f} (ema={ema_loss:.4f}) "
                f"| lr={lr:.2e} | {px_s:,.0f} px/s ({px_s*3/1e3:.1f} KB/s) | {elapsed:.1f}s",
                flush=True,
            )
            if elapsed >= max_seconds:
                break

    total_time = time.time() - t0
    final_px_s = (step * batch_size * seq_pixels) / max(total_time, 1e-6)
    print(f"      Done: {step} steps in {total_time:.1f}s ({final_px_s:,.0f} px/s)", flush=True)

    out_dir = "/working_dir/c_1a3d1493e43caccb/artifacts/file_generation/ttl=63d/output"
    os.makedirs(out_dir, exist_ok=True)
    out_weights = os.path.join(out_dir, "minidora_1m_babelea.safetensors")
    out_config = os.path.join(out_dir, "minidora_1m_config.json")
    save_safetensors(params, out_weights)

    cfg = {
        "architectures": ["PNRLM4ForByteRGB"],
        "model_type": "pnrlm4_byte_rgb",
        "E": E,
        "MF": MF,
        "NL": NL,
        "HD": HD,
        "NH": NH,
        "RK": RK,
        "V": V,
        "n_params": int(n_params),
        "babelea_native": True,
        "final_loss": round(float(ema_loss), 4),
        "train_steps": int(step),
        "train_time_sec": round(total_time, 2),
        "throughput_px_per_sec": round(final_px_s, 1),
        "engine": "C++ AVX-512/OpenMP Fused BPTT + NumPy OpenBLAS",
    }
    with open(out_config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[5/5] Saved {out_weights} ({os.path.getsize(out_weights)/1e6:.2f} MB, {len(params)} tensors)", flush=True)

    test_prompts = [
        "こんにちは\n### アシスタント:\n",
        "日本の首都はどこですか？\n### アシスタント:\n",
        "Rustの特徴を教えてください。\n### アシスタント:\n",
        "データの設定はサーバーで管理されています。\n質問: データの設定はどこで管理されていますか？\n### アシスタント:\n",
        "システムの処理においてエラーが発生した場合、プロトコルを実行します。\n質問: エラーが発生したときの対応は？\n### アシスタント:\n",
    ]
    print("\n=== Sample Generations (temp=0.45, top_p=0.85, rep_penalty=1.15) ===", flush=True)
    for p in test_prompts:
        q_show = p.split("\n### アシスタント:\n")[0].replace("\n", " / ")
        ans = generate_text(params, p, max_pixels=64, temp=0.45, top_p=0.85, rep_penalty=1.15)
        print(f"Q: {q_show}")
        print(f"A: {ans}\n", flush=True)


if __name__ == "__main__":
    main()
