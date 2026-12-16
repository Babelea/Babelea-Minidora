#!/usr/bin/env python3
"""
Babelea-Minidora 1M (PNRLM4ForByteRGB) v2 — Ultra-Fast Fused CUDA BPTT Trainer.
Upgrades over v1:
  1. Per-sample clean state reset (zero cross-sample anchor leakage).
  2. Weighted Assistant-Focus SFT Loss (prompt=0.15, assistant=1.0, pad=0.0).
  3. Diverse Babelea .bvocab 16-anchor + random-entity copy & abstention QA (12,000 pairs).
  4. .bswarm latent-state resilience (light h0 Gaussian perturbation on 25% of steps).
  5. 8,000-step cosine schedule + automated In-Context Anchor Copy benchmark.
"""

import json
import math
import os
import random
import time
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# 1. Fused CUDA Forward + Backward BPTT Kernel (HD=32 warp-shuffle, RK=4)
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

__global__ void pnrlm4_scan_fwd_kernel(
    const float* __restrict__ u,
    const float* __restrict__ h0,
    const float* __restrict__ a,
    const float* __restrict__ U,
    const float* __restrict__ W,
    float* __restrict__ H_out,
    float* __restrict__ C_out,
    float* __restrict__ h_last,
    int B, int C, int NH
) {
    int warp_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int d = threadIdx.x & 31;
    if (warp_id >= B * NH) return;

    int b = warp_id / NH;
    int nh = warp_id % NH;

    float a_d = a[nh * 32 + d];
    float one_m_a = 1.0f - a_d;

    float U0 = U[(nh * 4 + 0) * 32 + d];
    float U1 = U[(nh * 4 + 1) * 32 + d];
    float U2 = U[(nh * 4 + 2) * 32 + d];
    float U3 = U[(nh * 4 + 3) * 32 + d];

    float W0 = W[(nh * 4 + 0) * 32 + d];
    float W1 = W[(nh * 4 + 1) * 32 + d];
    float W2 = W[(nh * 4 + 2) * 32 + d];
    float W3 = W[(nh * 4 + 3) * 32 + d];

    float h = h0[(b * NH + nh) * 32 + d];
    int stride_t = NH * 32;
    int base = (b * C * NH + nh) * 32 + d;

    for (int t = 0; t < C; ++t) {
        float q0 = 0.8f * warp_sum(h * U0);
        float q1 = 0.8f * warp_sum(h * U1);
        float q2 = 0.8f * warp_sum(h * U2);
        float q3 = 0.8f * warp_sum(h * U3);

        int idx = base + t * stride_t;
        float ht = u[idx] + q0 * W0 + q1 * W1 + q2 * W2 + q3 * W3;
        float c = tanhf(ht);
        h = a_d * h + one_m_a * c;

        H_out[idx] = h;
        C_out[idx] = c;
    }
    h_last[(b * NH + nh) * 32 + d] = h;
}

__global__ void pnrlm4_scan_bwd_kernel(
    const float* __restrict__ dH,
    const float* __restrict__ h0,
    const float* __restrict__ a,
    const float* __restrict__ U,
    const float* __restrict__ W,
    const float* __restrict__ H_out,
    const float* __restrict__ C_out,
    float* __restrict__ du,
    float* __restrict__ dh0,
    float* __restrict__ da,
    float* __restrict__ dU,
    float* __restrict__ dW,
    int B, int C, int NH
) {
    int warp_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int d = threadIdx.x & 31;
    if (warp_id >= B * NH) return;

    int b = warp_id / NH;
    int nh = warp_id % NH;

    float a_d = a[nh * 32 + d];
    float one_m_a = 1.0f - a_d;

    float U0 = U[(nh * 4 + 0) * 32 + d];
    float U1 = U[(nh * 4 + 1) * 32 + d];
    float U2 = U[(nh * 4 + 2) * 32 + d];
    float U3 = U[(nh * 4 + 3) * 32 + d];

    float W0 = W[(nh * 4 + 0) * 32 + d];
    float W1 = W[(nh * 4 + 1) * 32 + d];
    float W2 = W[(nh * 4 + 2) * 32 + d];
    float W3 = W[(nh * 4 + 3) * 32 + d];

    float dh_next = 0.0f;
    float da_acc = 0.0f;
    float dU0 = 0.0f, dU1 = 0.0f, dU2 = 0.0f, dU3 = 0.0f;
    float dW0 = 0.0f, dW1 = 0.0f, dW2 = 0.0f, dW3 = 0.0f;

    int stride_t = NH * 32;
    int base = (b * C * NH + nh) * 32 + d;
    float h0_d = h0[(b * NH + nh) * 32 + d];

    for (int t = C - 1; t >= 0; --t) {
        int idx = base + t * stride_t;
        float dh = dH[idx] + dh_next;
        float h_prev = (t > 0) ? H_out[idx - stride_t] : h0_d;
        float c = C_out[idx];

        da_acc += dh * (h_prev - c);
        float dc = dh * one_m_a;
        float dht = dc * (1.0f - c * c);
        du[idx] = dht;

        float q0 = 0.8f * warp_sum(h_prev * U0);
        float q1 = 0.8f * warp_sum(h_prev * U1);
        float q2 = 0.8f * warp_sum(h_prev * U2);
        float q3 = 0.8f * warp_sum(h_prev * U3);

        dW0 += dht * q0;
        dW1 += dht * q1;
        dW2 += dht * q2;
        dW3 += dht * q3;

        float dq0 = warp_sum(dht * W0);
        float dq1 = warp_sum(dht * W1);
        float dq2 = warp_sum(dht * W2);
        float dq3 = warp_sum(dht * W3);

        dU0 += 0.8f * dq0 * h_prev;
        dU1 += 0.8f * dq1 * h_prev;
        dU2 += 0.8f * dq2 * h_prev;
        dU3 += 0.8f * dq3 * h_prev;

        float dh_q = 0.8f * (dq0 * U0 + dq1 * U1 + dq2 * U2 + dq3 * U3);
        dh_next = dh * a_d + dh_q;
    }

    dh0[(b * NH + nh) * 32 + d] = dh_next;
    atomicAdd(&da[nh * 32 + d], da_acc);
    atomicAdd(&dU[(nh * 4 + 0) * 32 + d], dU0);
    atomicAdd(&dU[(nh * 4 + 1) * 32 + d], dU1);
    atomicAdd(&dU[(nh * 4 + 2) * 32 + d], dU2);
    atomicAdd(&dU[(nh * 4 + 3) * 32 + d], dU3);
    atomicAdd(&dW[(nh * 4 + 0) * 32 + d], dW0);
    atomicAdd(&dW[(nh * 4 + 1) * 32 + d], dW1);
    atomicAdd(&dW[(nh * 4 + 2) * 32 + d], dW2);
    atomicAdd(&dW[(nh * 4 + 3) * 32 + d], dW3);
}

std::vector<torch::Tensor> pnrlm4_scan_fwd(
    torch::Tensor u, torch::Tensor h0, torch::Tensor a,
    torch::Tensor U, torch::Tensor W
) {
    int B = u.size(0);
    int C = u.size(1);
    int NH = u.size(2);
    auto H_out = torch::empty_like(u);
    auto C_out = torch::empty_like(u);
    auto h_last = torch::empty_like(h0);

    int total_warps = B * NH;
    int threads = 256;
    int warps_per_block = threads / 32;
    int blocks = (total_warps + warps_per_block - 1) / warps_per_block;

    pnrlm4_scan_fwd_kernel<<<blocks, threads>>>(
        u.data_ptr<float>(), h0.data_ptr<float>(), a.data_ptr<float>(),
        U.data_ptr<float>(), W.data_ptr<float>(),
        H_out.data_ptr<float>(), C_out.data_ptr<float>(), h_last.data_ptr<float>(),
        B, C, NH
    );
    return {H_out, C_out, h_last};
}

std::vector<torch::Tensor> pnrlm4_scan_bwd(
    torch::Tensor dH, torch::Tensor h0, torch::Tensor a,
    torch::Tensor U, torch::Tensor W,
    torch::Tensor H_out, torch::Tensor C_out
) {
    int B = dH.size(0);
    int C = dH.size(1);
    int NH = dH.size(2);

    auto du = torch::empty_like(dH);
    auto dh0 = torch::empty_like(h0);
    auto da = torch::zeros_like(a);
    auto dU = torch::zeros_like(U);
    auto dW = torch::zeros_like(W);

    int total_warps = B * NH;
    int threads = 256;
    int warps_per_block = threads / 32;
    int blocks = (total_warps + warps_per_block - 1) / warps_per_block;

    pnrlm4_scan_bwd_kernel<<<blocks, threads>>>(
        dH.data_ptr<float>(), h0.data_ptr<float>(), a.data_ptr<float>(),
        U.data_ptr<float>(), W.data_ptr<float>(),
        H_out.data_ptr<float>(), C_out.data_ptr<float>(),
        du.data_ptr<float>(), dh0.data_ptr<float>(),
        da.data_ptr<float>(), dU.data_ptr<float>(), dW.data_ptr<float>(),
        B, C, NH
    );
    return {du, dh0, da, dU, dW};
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> pnrlm4_scan_fwd(
    torch::Tensor u, torch::Tensor h0, torch::Tensor a,
    torch::Tensor U, torch::Tensor W);
std::vector<torch::Tensor> pnrlm4_scan_bwd(
    torch::Tensor dH, torch::Tensor h0, torch::Tensor a,
    torch::Tensor U, torch::Tensor W,
    torch::Tensor H_out, torch::Tensor C_out);
"""

print("[1/5] Compiling fused CUDA Forward+Backward BPTT kernel...")
t_compile = time.time()
pnrlm4_ext = load_inline(
    name="pnrlm4_fused_scan_v2",
    cpp_sources=[CPP_SRC],
    cuda_sources=[CUDA_SRC],
    functions=["pnrlm4_scan_fwd", "pnrlm4_scan_bwd"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)
print(f"      Compiled in {time.time() - t_compile:.2f}s")


class FusedPNRLM4Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, h0, a, U, W):
        u_f = u.contiguous().float()
        h0_f = h0.contiguous().float()
        a_f = a.contiguous().float()
        U_f = U.contiguous().float()
        W_f = W.contiguous().float()
        H_out, C_out, _ = pnrlm4_ext.pnrlm4_scan_fwd(u_f, h0_f, a_f, U_f, W_f)
        ctx.save_for_backward(h0_f, a_f, U_f, W_f, H_out, C_out)
        ctx.orig_dtype = u.dtype
        return H_out.to(u.dtype)

    @staticmethod
    def backward(ctx, dH):
        h0_f, a_f, U_f, W_f, H_out, C_out = ctx.saved_tensors
        du, dh0, da, dU, dW = pnrlm4_ext.pnrlm4_scan_bwd(
            dH.contiguous().float(), h0_f, a_f, U_f, W_f, H_out, C_out
        )
        dt = ctx.orig_dtype
        return du.to(dt), dh0.to(dt), da.to(a_f.dtype), dU.to(U_f.dtype), dW.to(W_f.dtype)


# ---------------------------------------------------------------------------
# 2. Exact PNRLM4ForByteRGB 1M Architecture (989,568 params, 48 tensors)
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (norm * w.float()).to(x.dtype)


class PNRLM4Block(nn.Module):
    def __init__(self, E: int = 128, MF: int = 384, HD: int = 32, RK: int = 4, NL: int = 4):
        super().__init__()
        self.E = E
        self.NH = E // HD
        self.HD = HD
        self.RK = RK

        # Wider multi-scale decay init (sigmoid(-1.5)=0.18 .. sigmoid(3.0)=0.95) for stronger context retention
        self.la = nn.Parameter(torch.linspace(-1.5, 3.0, E))
        self.n1 = nn.Parameter(torch.ones(E))
        self.n2 = nn.Parameter(torch.ones(E))
        self.wi = nn.Parameter(torch.randn(E, E) * 0.02)
        self.wo = nn.Parameter(torch.randn(E, E) * (0.02 / math.sqrt(2 * NL)))
        self.U = nn.Parameter(torch.randn(self.NH, RK, HD) * 0.02)
        self.W = nn.Parameter(torch.randn(self.NH, RK, HD) * 0.02)
        self.wgu = nn.Parameter(torch.randn(2 * MF, E) * 0.02)
        self.wd = nn.Parameter(torch.randn(E, MF) * (0.02 / math.sqrt(2 * NL)))

    def forward(self, x: torch.Tensor, swarm_noise: float = 0.0) -> torch.Tensor:
        B, C, E = x.shape
        u = F.linear(rms_norm(x, self.n1), self.wi).view(B, C, self.NH, self.HD)
        if swarm_noise > 0.0:
            h0 = torch.randn(B, self.NH, self.HD, device=x.device, dtype=u.dtype) * swarm_noise
        else:
            h0 = torch.zeros(B, self.NH, self.HD, device=x.device, dtype=u.dtype)
        a = torch.sigmoid(self.la).view(self.NH, self.HD)
        H = FusedPNRLM4Scan.apply(u, h0, a, self.U, self.W).reshape(B, C, E)
        x = x + F.linear(H, self.wo)
        g, v = F.linear(rms_norm(x, self.n2), self.wgu).chunk(2, dim=-1)
        x = x + F.linear(F.silu(g) * v, self.wd)
        return x

    @torch.no_grad()
    def step(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = F.linear(rms_norm(x, self.n1), self.wi).view(self.NH, self.HD)
        a = torch.sigmoid(self.la).view(self.NH, self.HD)
        q = 0.8 * torch.einsum("hd,hrd->hr", h, self.U)
        ht = u + torch.einsum("hr,hrd->hd", q, self.W)
        h_new = a * h + (1.0 - a) * torch.tanh(ht)
        x = x + F.linear(h_new.reshape(1, self.E), self.wo)
        g, v = F.linear(rms_norm(x, self.n2), self.wgu).chunk(2, dim=-1)
        x = x + F.linear(F.silu(g) * v, self.wd)
        return x, h_new


class PNRLM4ForByteRGB(nn.Module):
    def __init__(self, E: int = 128, MF: int = 384, NL: int = 4, HD: int = 32, RK: int = 4, V: int = 256):
        super().__init__()
        self.E, self.MF, self.NL, self.HD, self.RK, self.V = E, MF, NL, HD, RK, V
        self.NH = E // HD

        self.e0 = nn.Parameter(torch.randn(V, E) * 0.02)
        self.e1 = nn.Parameter(torch.randn(V, E) * 0.02)
        self.e2 = nn.Parameter(torch.randn(V, E) * 0.02)
        self.blks = nn.ModuleList([PNRLM4Block(E, MF, HD, RK, NL) for _ in range(NL)])
        self.nf = nn.Parameter(torch.ones(E))
        self.cr = nn.Parameter(torch.randn(V, E) * 0.02)
        self.cg = nn.Parameter(torch.randn(V, E) * 0.02)
        self.wr = nn.Parameter(torch.randn(V, E) * 0.02)
        self.br = nn.Parameter(torch.zeros(V))
        self.wg = nn.Parameter(torch.randn(V, E) * 0.02)
        self.bg = nn.Parameter(torch.zeros(V))
        self.wb = nn.Parameter(torch.randn(V, E) * 0.02)
        self.bb = nn.Parameter(torch.zeros(V))

    def forward(self, x_rgb: torch.Tensor, y_rgb: torch.Tensor, weights: torch.Tensor, swarm_noise: float = 0.0) -> torch.Tensor:
        x = F.embedding(x_rgb[:, :, 0], self.e0) + F.embedding(x_rgb[:, :, 1], self.e1) + F.embedding(x_rgb[:, :, 2], self.e2)
        for blk in self.blks:
            x = blk(x, swarm_noise=swarm_noise)
        H = rms_norm(x, self.nf)

        yr = y_rgb[:, :, 0]
        yg = y_rgb[:, :, 1]
        yb = y_rgb[:, :, 2]

        r_logits = F.linear(H, self.wr, self.br)
        rh = H + F.embedding(yr, self.cr)
        g_logits = F.linear(rh, self.wg, self.bg)
        b_logits = F.linear(rh + F.embedding(yg, self.cg), self.wb, self.bb)

        w = weights.reshape(-1).float()
        denom = w.sum().clamp_min(1.0)
        loss_r = (F.cross_entropy(r_logits.reshape(-1, self.V).float(), yr.reshape(-1), reduction="none") * w).sum() / denom
        loss_g = (F.cross_entropy(g_logits.reshape(-1, self.V).float(), yg.reshape(-1), reduction="none") * w).sum() / denom
        loss_b = (F.cross_entropy(b_logits.reshape(-1, self.V).float(), yb.reshape(-1), reduction="none") * w).sum() / denom
        return (loss_r + loss_g + loss_b) / 3.0

    @torch.no_grad()
    def generate(self, query: str, max_pixels: int = 80, temp: float = 0.35, top_p: float = 0.85, rep_penalty: float = 1.15) -> str:
        self.eval()
        dev = self.e0.device
        q = query.strip()
        raw = None
        for n_sp in range(3):
            cand = f"{q}{' ' * n_sp}\n### アシスタント:\n".encode("utf-8")
            if len(cand) % 3 == 0:
                raw = cand
                break
        if raw is None:
            raw = f"{q}\n### アシスタント:\n".encode("utf-8")
            raw += b" " * ((3 - len(raw) % 3) % 3)

        states = [torch.zeros(self.NH, self.HD, device=dev) for _ in range(self.NL)]
        x = None
        for i in range(0, len(raw), 3):
            x = (self.e0[raw[i]] + self.e1[raw[i+1]] + self.e2[raw[i+2]]).unsqueeze(0)
            for l, blk in enumerate(self.blks):
                x, states[l] = blk.step(x, states[l])

        out_bytes = bytearray()

        def sample_byte(logits: torch.Tensor, recent: bytearray) -> int:
            logits = logits.float().clone()
            if rep_penalty != 1.0 and recent:
                for b_val in set(recent[-24:]):
                    logits[b_val] = logits[b_val] / rep_penalty if logits[b_val] > 0 else logits[b_val] * rep_penalty
            if temp <= 0.0:
                return int(logits.argmax().item())
            logits = logits / temp
            probs = F.softmax(logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cum > top_p
            cutoff[0] = False
            sorted_probs[cutoff] = 0.0
            sorted_probs /= sorted_probs.sum()
            choice = torch.multinomial(sorted_probs, 1).item()
            return int(sorted_idx[choice].item())

        for _ in range(max_pixels):
            H = rms_norm(x, self.nf).squeeze(0)
            r = sample_byte(F.linear(H, self.wr, self.br), out_bytes)
            rh = H + self.cr[r]
            g = sample_byte(F.linear(rh, self.wg, self.bg), out_bytes)
            b = sample_byte(F.linear(rh + self.cg[g], self.wb, self.bb), out_bytes)
            out_bytes.extend([r, g, b])
            if b"<|end|>" in out_bytes:
                break
            x = (self.e0[r] + self.e1[g] + self.e2[b]).unsqueeze(0)
            for l, blk in enumerate(self.blks):
                x, states[l] = blk.step(x, states[l])

        text = bytes(out_bytes).decode("utf-8", errors="ignore")
        if "<|end|>" in text:
            text = text.split("<|end|>", 1)[0]
        return text


# ---------------------------------------------------------------------------
# 3. Babelea-Native v2 Dataset (Per-Sample Clean Reset + Weighted SFT Loss)
# ---------------------------------------------------------------------------
BVOCAB_ANCHORS = [
    "データ", "システム", "関数", "モジュール", "担当者", "サーバー",
    "設定", "数値", "東京", "時刻", "ファイル", "構造体",
    "エラー", "配列", "プロトコル", "処理",
]

EXTRA_ENTITIES = [
    "大阪", "名古屋", "福岡", "札幌", "京都", "横浜",
    "佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺",
    "ログ", "キャッシュ", "ノード", "ポート", "スレッド", "キュー",
    "API", "DB", "CLI", "JSON", "TLS", "HTTP",
]


def encode_sample_with_weights(
    query: str, answer: str, seq_pixels: int = 160, prompt_w: float = 0.15
) -> Tuple[bytes, List[float]]:
    """Encodes a single sample with clean 0-mod-3 alignment and assistant-weighted loss."""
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

    ans_bytes = f"{a}<|end|>".encode("utf-8")
    pad_a = (3 - len(ans_bytes) % 3) % 3
    if pad_a:
        ans_bytes += b"\x00" * pad_a

    full = prefix + ans_bytes
    seq_bytes = (seq_pixels + 1) * 3
    if len(full) > seq_bytes:
        full = full[:seq_bytes]

    prefix_px = len(prefix) // 3
    valid_px = len(full) // 3
    if len(full) < seq_bytes:
        full = full + b"\x00" * (seq_bytes - len(full))

    # Target at position i predicts pixel i+1
    # Positions predicting prompt pixels -> prompt_w; positions predicting answer pixels -> 1.0; padding -> 0.0
    w = []
    for i in range(seq_pixels):
        target_px = i + 1
        if target_px >= valid_px:
            w.append(0.0)
        elif target_px < prefix_px:
            w.append(prompt_w)
        else:
            w.append(1.0)
    return full, w


def synthesize_babelea_grounded_pairs(rng: random.Random, count: int = 12000) -> List[Tuple[str, str]]:
    """Generates diverse in-context copy, multi-slot, and abstention pairs for Babelea."""
    pool = BVOCAB_ANCHORS + EXTRA_ENTITIES
    templates = [
        # 1. Location / management exact copy
        (
            "{a1}の{a2}は{a3}で管理されています。\n質問: {a1}の{a2}はどこで管理されていますか？",
            "{a1}の{a2}は{a3}で管理されています。",
        ),
        # 2. Record destination exact copy
        (
            "{a1}に関する{a2}は{a3}に記録されています。\n質問: {a1}の{a2}の記録先を教えてください。",
            "{a1}の{a2}は{a3}に記録されています。",
        ),
        # 3. Error / trigger -> action exact copy
        (
            "{a1}の{a2}で{a3}が発生した場合、{a4}を実行します。\n質問: {a3}が発生したときの対応は？",
            "{a1}の{a2}で{a3}が発生した場合は、{a4}を実行します。",
        ),
        # 4. Dual reference exact copy
        (
            "現在の{a1}は{a2}と{a3}の両方を参照しています。\n質問: {a1}は何を参照していますか？",
            "{a1}は{a2}と{a3}の両方を参照しています。",
        ),
        # 5. Direct key-value slot (Babelea pipe style)
        (
            "[根拠] {a1}: {a2} / {a3}: {a4}\n質問: {a1}の値は何ですか？",
            "根拠によると、{a1}は{a2}です。",
        ),
        (
            "[根拠] {a1}: {a2} / {a3}: {a4}\n質問: {a3}の値は何ですか？",
            "根拠によると、{a3}は{a4}です。",
        ),
        # 6. Responsible person / owner copy
        (
            "{a1}の担当は{a2}、{a3}の担当は{a4}です。\n質問: {a1}の担当は誰ですか？",
            "{a1}の担当は{a2}です。",
        ),
        (
            "{a1}の担当は{a2}、{a3}の担当は{a4}です。\n質問: {a3}の担当は誰ですか？",
            "{a3}の担当は{a4}です。",
        ),
        # 7. Step sequence copy
        (
            "{a1}の手順は、まず{a2}を確認し、次に{a3}を実行します。\n質問: {a1}の手順を教えてください。",
            "まず{a2}を確認し、次に{a3}を実行します。",
        ),
        # 8. Abstention when missing from premise (Babelea grounded discipline)
        (
            "[根拠] {a1}の{a2}は{a3}です。\n質問: {a4}について教えてください。",
            "提示された根拠には{a4}に関する記載がありません。",
        ),
    ]
    pairs = []
    for i in range(count):
        # 60% pure BVOCAB_ANCHORS, 40% mixed with EXTRA_ENTITIES for open-vocabulary copy generalization
        src = BVOCAB_ANCHORS if (i % 5 < 3) else pool
        a1, a2, a3, a4 = rng.sample(src, 4)
        tq, ta = rng.choice(templates)
        pairs.append((tq.format(a1=a1, a2=a2, a3=a3, a4=a4), ta.format(a1=a1, a2=a2, a3=a3, a4=a4)))
    return pairs


def load_v2_dataset(seq_pixels: int = 160, max_hf_samples: int = 32000) -> Tuple[torch.Tensor, torch.Tensor]:
    from datasets import load_dataset

    rng = random.Random(42)
    raw_pairs: List[Tuple[str, str]] = []

    candidates = [
        ("kunishou/databricks-dolly-15k-ja", "train", "dolly"),
        ("fujiki/japanese_alpaca_data", "train", "alpaca"),
        ("llm-jp/oasst1-21k-ja", "train", "oasst"),
    ]
    for ds_name, split, kind in candidates:
        if len(raw_pairs) >= max_hf_samples:
            break
        try:
            print(f"      Loading {ds_name}...")
            ds = load_dataset(ds_name, split=split)
            added = 0
            for row in ds:
                q, a = "", ""
                if kind in ("dolly", "alpaca"):
                    inst = (row.get("instruction") or "").strip()
                    inp = (row.get("input") or "").strip()
                    q = f"{inst}\n{inp}".strip() if inp else inst
                    a = (row.get("output") or "").strip()
                elif kind == "oasst":
                    convs = row.get("conversations") or []
                    if len(convs) >= 2:
                        q = (convs[0].get("value") or "").strip()
                        a = (convs[1].get("value") or "").strip()
                # Fit cleanly inside 160 pixels (480 bytes) without truncation
                if q and a and 4 <= len(a) <= 130 and len(q) <= 110:
                    raw_pairs.append((q, a))
                    added += 1
                    if len(raw_pairs) >= max_hf_samples:
                        break
            print(f"      -> Added {added:,} pairs from {ds_name}")
        except Exception as e:
            print(f"      -> Skipped {ds_name}: {e}")

    # Natural Japanese conversation seeds (balanced upsampling)
    chat_seeds = [
        ("こんにちは", "こんにちは！今日はどのようなお手伝いができますか？"),
        ("おはようございます", "おはようございます！今日も良い一日にしましょう。何かお手伝いできることはありますか？"),
        ("こんばんは", "こんばんは！何かご質問やご相談はありますか？"),
        ("ありがとう", "どういたしまして！また何かあればいつでも聞いてくださいね。"),
        ("あなたの名前は？", "私はミニドラです。Babeleaと連携して日本語の会話や知識の検索をお手伝いします。"),
        ("日本の首都はどこですか？", "日本の首都は東京です。"),
        ("機械学習とは何ですか？簡単に教えてください。", "機械学習とは、大量のデータからコンピュータが自動的に規則やパターンを学習し、予測や判断を行う技術のことです。"),
        ("Pythonとは何ですか？", "Pythonは読みやすく書きやすい汎用プログラミング言語で、Web開発やデータ分析、AI開発などに広く使われています。"),
        ("Rustの特徴を教えてください。", "Rustはメモリ安全性と高速な実行性能を両立するシステムプログラミング言語です。所有権システムにより安全性を保証します。"),
    ]
    for _ in range(40):
        raw_pairs.extend(chat_seeds)

    raw_pairs.extend(synthesize_babelea_grounded_pairs(rng, count=12000))
    rng.shuffle(raw_pairs)

    chunks = []
    weights_list = []
    for q, a in raw_pairs:
        b, w = encode_sample_with_weights(q, a, seq_pixels=seq_pixels, prompt_w=0.15)
        chunks.append(b)
        weights_list.append(w)

    raw_bytes = b"".join(chunks)
    data_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(len(chunks), seq_pixels + 1, 3)
    w_tensor = torch.tensor(weights_list, dtype=torch.float16)
    print(f"      Total clean per-sample sequences: {len(chunks):,} x {seq_pixels} px")
    return data_u8, w_tensor


# ---------------------------------------------------------------------------
# 4. Main Training Loop
# ---------------------------------------------------------------------------
def main():
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    use_bf16 = cc_major >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[0/5] GPU: {gpu_name} (SM {cc_major}.{cc_minor}, AMP={amp_dtype})")

    print("[2/5] Preparing Babelea-native v2 dataset (per-sample reset + weighted SFT loss)...")
    t_ds = time.time()
    seq_pixels = 160
    data_u8, w_all = load_v2_dataset(seq_pixels=seq_pixels, max_hf_samples=32000)
    N = data_u8.size(0)
    print(f"      Dataset ready in {time.time()-t_ds:.1f}s ({N:,} samples)")

    data_gpu = data_u8.to("cuda", non_blocking=True)
    w_gpu = w_all.to("cuda", non_blocking=True)

    model = PNRLM4ForByteRGB(E=128, MF=384, NL=4, HD=32, RK=4, V=256).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[3/5] Model: PNRLM4ForByteRGB 1M v2 ({n_params:,} params, ~{n_params*4/1e6:.2f} MB F32)")

    batch_size = 128
    total_steps = 8000
    warmup_steps = 300
    max_lr = 3.5e-3
    min_lr = 1e-4

    opt = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    print(f"[4/5] Training {total_steps} steps (B={batch_size}, C={seq_pixels} px, .bswarm h0-noise=25%)...")
    torch.cuda.synchronize()
    t0 = time.time()
    ema_loss = None

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr = max_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N, (batch_size,), device="cuda")
        batch = data_gpu[idx].long()
        weights = w_gpu[idx]
        x_rgb = batch[:, :-1, :]
        y_rgb = batch[:, 1:, :]

        # .bswarm latent-state resilience: inject light h0 noise on 25% of steps after warmup
        swarm_noise = 0.02 if (step > warmup_steps and step % 4 == 0) else 0.0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = model(x_rgb, y_rgb, weights, swarm_noise=swarm_noise)

        if use_bf16:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        lv = loss.item()
        ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv

        if step % 800 == 0 or step == 1 or step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t0
            px_s = (step * batch_size * seq_pixels) / max(elapsed, 1e-6)
            print(
                f"      step {step:4d}/{total_steps} | loss={lv:.4f} (ema={ema_loss:.4f}) "
                f"| lr={lr:.2e} | {px_s:,.0f} px/s ({px_s*3/1e6:.2f} MB/s) | {elapsed:.1f}s"
            )

    torch.cuda.synchronize()
    total_time = time.time() - t0
    final_px_s = (total_steps * batch_size * seq_pixels) / total_time
    print(f"      Finished {total_steps} steps in {total_time:.1f}s ({final_px_s:,.0f} px/s)")

    # Save exact PNRLM4ForByteRGB safetensors (F32) + config.json
    state_dict = {k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()}
    out_weights = "minidora_1m_babelea_v2.safetensors"
    out_config = "config_v2.json"
    save_file(state_dict, out_weights)
    cfg = {
        "architectures": ["PNRLM4ForByteRGB"],
        "model_type": "pnrlm4_byte_rgb",
        "version": "v2",
        "E": 128,
        "MF": 384,
        "NL": 4,
        "HD": 32,
        "NH": 4,
        "RK": 4,
        "V": 256,
        "n_params": n_params,
        "babelea_native": True,
        "per_sample_reset": True,
        "assistant_weighted_loss": True,
        "swarm_state_noise": 0.02,
        "final_loss": round(ema_loss, 4),
        "train_steps": total_steps,
        "train_time_sec": round(total_time, 2),
        "gpu": gpu_name,
    }
    with open(out_config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[5/5] Saved {out_weights} ({os.path.getsize(out_weights)/1e6:.2f} MB, {len(state_dict)} tensors) & {out_config}")

    # Automated In-Context Anchor Copy & Abstention Benchmark
    copy_tests = [
        ("データの設定はサーバーで管理されています。\n質問: データの設定はどこで管理されていますか？", "サーバー"),
        ("システムの処理でエラーが発生した場合、プロトコルを実行します。\n質問: エラーが発生したときの対応は？", "プロトコル"),
        ("東京のモジュールに関する数値はファイルに記録されています。\n質問: 東京のモジュールの数値の記録先を教えてください。", "ファイル"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: 担当者の値は何ですか？", "佐藤"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: サーバーの値は何ですか？", "大阪"),
        ("[根拠] 関数の設定は配列です。\n質問: 構造体について教えてください。", "記載がありません"),
    ]
    print("\n=== Babelea In-Context Copy & Abstention Benchmark (greedy temp=0.0) ===")
    hits = 0
    for q, expected in copy_tests:
        ans = model.generate(q, max_pixels=64, temp=0.0, rep_penalty=1.1)
        ok = expected in ans
        hits += int(ok)
        print(f"  [{'PASS' if ok else 'MISS'}] Q: {q.replace(chr(10), ' / ')}")
        print(f"         A: {ans} (expect: {expected})")
    print(f"  => Score: {hits}/{len(copy_tests)}")

    print("\n=== General Japanese Conversation Check (temp=0.35) ===")
    for q in ["こんにちは", "あなたの名前は？", "機械学習とは何ですか？簡単に教えてください。", "Rustの特徴を教えてください。"]:
        ans = model.generate(q, max_pixels=72, temp=0.35, top_p=0.85, rep_penalty=1.15)
        print(f"  Q: {q}\n  A: {ans}\n")


if __name__ == "__main__":
    main()
