#!/usr/bin/env python3
"""
Babelea-Minidora 1M (PNRLM4ForByteRGB) — Full-Corpus 2-Stage Production Trainer.

Architecture:
  E=128, MF=384, NL=4, HD=32, NH=4, RK=4, V=256 (989,568 params, 48 tensors)
  F32: 3.96 MB | F16: 1.98 MB | O(1) state: 2.0 KiB / agent

Engine:
  - Custom Warp-Shuffle (HD=32) Fused CUDA Forward + Backward BPTT kernel
  - TF32 + BF16/FP16 AMP + Fused CUDA AdamW
  - Automatic checkpoint save & resume (Google Drive friendly)

Curriculum:
  Stage 1 (Pretrain): Streaming Japanese Wikipedia (wikimedia/wikipedia 20231101.ja)
                      at C=256 pixels (768 UTF-8 bytes) for deep Japanese grammar & fluency.
  Stage 2 (SFT):      Multi-dataset Japanese dialogue & instruction SFT
                      (magpie-sft-v1.0, dolly-15k-ja, japanese_alpaca, oasst1-21k-ja,
                       hh-rlhf-12k-ja, Tengentoppa-sft-v1.0)
                      + 30,000 Babelea-native .bvocab / open-entity Copy, Multi-Slot,
                        2-Hop & Abstention QA pairs
                      + Per-sample clean state reset
                      + Assistant-weighted SFT loss (prompt=0.10, answer=1.0, pad=0.0)
                      + .bswarm latent-state h0 perturbation resilience
                      + Held-out validation loss + automated In-Context Copy benchmark
                      + Dual F32 (3.96 MB) & F16 (1.98 MB) safetensors export
"""

import argparse
import csv
import json
import math
import os
import random
import time
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# 0. Presets
# ---------------------------------------------------------------------------
PRESETS = {
    "fast": {
        "pretrain_steps": 6000,
        "sft_steps": 8000,
        "pretrain_batch": 128,
        "sft_batch": 128,
        "pretrain_seq_px": 256,
        "sft_seq_px": 192,
        "max_hf_sft_per_ds": 25000,
        "babelea_synth_count": 20000,
        "pretrain_lr": 4.0e-3,
        "sft_lr": 2.0e-3,
    },
    "full": {
        "pretrain_steps": 18000,
        "sft_steps": 16000,
        "pretrain_batch": 128,
        "sft_batch": 128,
        "pretrain_seq_px": 256,
        "sft_seq_px": 192,
        "max_hf_sft_per_ds": 60000,
        "babelea_synth_count": 30000,
        "pretrain_lr": 4.0e-3,
        "sft_lr": 1.8e-3,
    },
    "ultra": {
        "pretrain_steps": 40000,
        "sft_steps": 25000,
        "pretrain_batch": 192,
        "sft_batch": 128,
        "pretrain_seq_px": 256,
        "sft_seq_px": 224,
        "max_hf_sft_per_ds": 100000,
        "babelea_synth_count": 45000,
        "pretrain_lr": 4.5e-3,
        "sft_lr": 1.5e-3,
    },
}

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

_PNRLM4_EXT = None


def get_ext():
    global _PNRLM4_EXT
    if _PNRLM4_EXT is None:
        print("[CUDA] Compiling fused warp-shuffle BPTT kernel...", flush=True)
        t0 = time.time()
        _PNRLM4_EXT = load_inline(
            name="pnrlm4_fused_scan_full_v3",
            cpp_sources=[CPP_SRC],
            cuda_sources=[CUDA_SRC],
            functions=["pnrlm4_scan_fwd", "pnrlm4_scan_bwd"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
        print(f"[CUDA] Compiled in {time.time() - t0:.2f}s", flush=True)
    return _PNRLM4_EXT


class FusedPNRLM4Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, h0, a, U, W):
        ext = get_ext()
        u_f = u.contiguous().float()
        h0_f = h0.contiguous().float()
        a_f = a.contiguous().float()
        U_f = U.contiguous().float()
        W_f = W.contiguous().float()
        H_out, C_out, _ = ext.pnrlm4_scan_fwd(u_f, h0_f, a_f, U_f, W_f)
        ctx.save_for_backward(h0_f, a_f, U_f, W_f, H_out, C_out)
        ctx.orig_dtype = u.dtype
        return H_out.to(u.dtype)

    @staticmethod
    def backward(ctx, dH):
        ext = get_ext()
        h0_f, a_f, U_f, W_f, H_out, C_out = ctx.saved_tensors
        du, dh0, da, dU, dW = ext.pnrlm4_scan_bwd(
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

        self.la = nn.Parameter(torch.linspace(-1.5, 3.2, E))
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

    def forward(
        self,
        x_rgb: torch.Tensor,
        y_rgb: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        swarm_noise: float = 0.0,
    ) -> torch.Tensor:
        x = (
            F.embedding(x_rgb[:, :, 0], self.e0)
            + F.embedding(x_rgb[:, :, 1], self.e1)
            + F.embedding(x_rgb[:, :, 2], self.e2)
        )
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

        if weights is None:
            loss_r = F.cross_entropy(r_logits.reshape(-1, self.V).float(), yr.reshape(-1))
            loss_g = F.cross_entropy(g_logits.reshape(-1, self.V).float(), yg.reshape(-1))
            loss_b = F.cross_entropy(b_logits.reshape(-1, self.V).float(), yb.reshape(-1))
        else:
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
            x = (self.e0[raw[i]] + self.e1[raw[i + 1]] + self.e2[raw[i + 2]]).unsqueeze(0)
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
# 3. Stage 1: Streaming Japanese Full-Corpus Byte-RGB Provider
# ---------------------------------------------------------------------------
def japanese_pretrain_batch_stream(batch_size: int, seq_px: int, seed: int = 42) -> Iterator[torch.Tensor]:
    """Streams clean 0-mod-3 Japanese Wikipedia chunks continuously without filling disk."""
    from datasets import load_dataset

    seq_bytes = (seq_px + 1) * 3
    ds = None
    for name, cfg in [
        ("wikimedia/wikipedia", "20231101.ja"),
        ("izumi-lab/wikipedia-ja-20230720", None),
    ]:
        try:
            print(f"[Stage 1] Opening streaming Japanese corpus: {name} ({cfg or 'default'})...", flush=True)
            if cfg:
                ds = load_dataset(name, cfg, split="train", streaming=True)
            else:
                ds = load_dataset(name, split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=4096)
            break
        except Exception as e:
            print(f"          Fallback from {name}: {e}", flush=True)

    assert ds is not None, "Failed to open any Japanese pretraining corpus!"

    buf = bytearray()
    batch_chunks: List[bytes] = []

    while True:
        for row in ds:
            text = (row.get("text") or "").strip()
            if len(text) < 80:
                continue
            raw = (text + "\n\n").encode("utf-8")
            # Keep every document aligned to 0 mod 3 boundary
            rem = len(raw) % 3
            if rem:
                raw += b" " * (3 - rem)
            buf.extend(raw)
            while len(buf) >= seq_bytes:
                batch_chunks.append(bytes(buf[:seq_bytes]))
                del buf[:seq_bytes]
                if len(batch_chunks) == batch_size:
                    joined = b"".join(batch_chunks)
                    batch_chunks.clear()
                    yield torch.frombuffer(bytearray(joined), dtype=torch.uint8).reshape(batch_size, seq_px + 1, 3)


# ---------------------------------------------------------------------------
# 4. Stage 2: Full Babelea-Native Multi-Dataset SFT + Grounding Curriculum
# ---------------------------------------------------------------------------
BVOCAB_ANCHORS = [
    "データ", "システム", "関数", "モジュール", "担当者", "サーバー",
    "設定", "数値", "東京", "時刻", "ファイル", "構造体",
    "エラー", "配列", "プロトコル", "処理",
]

OPEN_ENTITIES = [
    "大阪", "名古屋", "福岡", "札幌", "京都", "横浜", "仙台", "神戸",
    "佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村",
    "ログ", "キャッシュ", "ノード", "ポート", "スレッド", "キュー", "トークン", "インデックス",
    "API", "DB", "CLI", "JSON", "TLS", "HTTP", "gRPC", "SQL",
    "3000番", "8080番", "120ms", "99.9%", "v0.2.0", "2026年", "32MB", "4コア",
]


def encode_sft_sample(query: str, answer: str, seq_px: int, prompt_w: float = 0.10) -> Tuple[bytes, List[float]]:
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
    seq_bytes = (seq_px + 1) * 3
    if len(full) > seq_bytes:
        full = full[:seq_bytes]

    prefix_px = len(prefix) // 3
    valid_px = len(full) // 3
    if len(full) < seq_bytes:
        full = full + b"\x00" * (seq_bytes - len(full))

    w = []
    for i in range(seq_px):
        tpx = i + 1
        if tpx >= valid_px:
            w.append(0.0)
        elif tpx < prefix_px:
            w.append(prompt_w)
        else:
            w.append(1.0)
    return full, w


def synthesize_babelea_curriculum(rng: random.Random, count: int) -> List[Tuple[str, str]]:
    pool = BVOCAB_ANCHORS + OPEN_ENTITIES
    templates = [
        ("{a1}の{a2}は{a3}で管理されています。\n質問: {a1}の{a2}はどこで管理されていますか？", "{a1}の{a2}は{a3}で管理されています。"),
        ("{a1}に関する{a2}は{a3}に記録されています。\n質問: {a1}の{a2}の記録先を教えてください。", "{a1}の{a2}は{a3}に記録されています。"),
        ("{a1}の{a2}で{a3}が発生した場合、{a4}を実行します。\n質問: {a3}が発生したときの対応は？", "{a1}の{a2}で{a3}が発生した場合は、{a4}を実行します。"),
        ("現在の{a1}は{a2}と{a3}の両方を参照しています。\n質問: {a1}は何を参照していますか？", "{a1}は{a2}と{a3}の両方を参照しています。"),
        ("[根拠] {a1}: {a2} / {a3}: {a4}\n質問: {a1}の値は何ですか？", "根拠によると、{a1}は{a2}です。"),
        ("[根拠] {a1}: {a2} / {a3}: {a4}\n質問: {a3}の値は何ですか？", "根拠によると、{a3}は{a4}です。"),
        ("{a1}の担当は{a2}、{a3}の担当は{a4}です。\n質問: {a1}の担当は誰ですか？", "{a1}の担当は{a2}です。"),
        ("{a1}の担当は{a2}、{a3}の担当は{a4}です。\n質問: {a3}の担当は誰ですか？", "{a3}の担当は{a4}です。"),
        ("{a1}の手順は、まず{a2}を確認し、次に{a3}を実行します。\n質問: {a1}の手順を教えてください。", "まず{a2}を確認し、次に{a3}を実行します。"),
        # 2-hop grounding
        ("{a1}は{a2}に属しており、{a2}の責任者は{a3}です。\n質問: {a1}が属する組織の責任者は誰ですか？", "{a1}は{a2}に属しており、その責任者は{a3}です。"),
        # Multi-fact selection
        ("[根拠]\n- {a1}: {a2}\n- {a3}: {a4}\n質問: {a1}と{a3}の設定をまとめて教えてください。", "{a1}は{a2}、{a3}は{a4}です。"),
        # Strict abstention
        ("[根拠] {a1}の{a2}は{a3}です。\n質問: {a4}について教えてください。", "提示された根拠には{a4}に関する記載がありません。"),
    ]
    pairs = []
    for i in range(count):
        src = BVOCAB_ANCHORS if (i % 5 < 2) else pool
        a1, a2, a3, a4 = rng.sample(src, 4)
        tq, ta = rng.choice(templates)
        pairs.append((tq.format(a1=a1, a2=a2, a3=a3, a4=a4), ta.format(a1=a1, a2=a2, a3=a3, a4=a4)))
    return pairs


def load_full_sft_dataset(seq_px: int, max_per_ds: int, synth_count: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from datasets import load_dataset

    rng = random.Random(42)
    raw_pairs: List[Tuple[str, str]] = []
    max_q_chars = int(seq_px * 0.45)
    max_a_chars = int(seq_px * 0.55)

    sources = [
        ("llm-jp/magpie-sft-v1.0", "train", "conversations"),
        ("kunishou/databricks-dolly-15k-ja", "train", "dolly"),
        ("fujiki/japanese_alpaca_data", "train", "dolly"),
        ("llm-jp/oasst1-21k-ja", "train", "conversations"),
        ("llm-jp/hh-rlhf-12k-ja", "train", "conversations"),
        ("DeL-TaiseiOzaki/Tengentoppa-sft-v1.0", "train", "messages"),
    ]

    for ds_name, split, kind in sources:
        try:
            print(f"[Stage 2] Loading {ds_name} (cap={max_per_ds:,})...", flush=True)
            ds = load_dataset(ds_name, split=split, streaming=True)
            added = 0
            for row in ds:
                q, a = "", ""
                if kind == "dolly":
                    inst = (row.get("instruction") or "").strip()
                    inp = (row.get("input") or "").strip()
                    q = f"{inst}\n{inp}".strip() if inp else inst
                    a = (row.get("output") or "").strip()
                elif kind == "conversations":
                    convs = row.get("conversations") or []
                    if len(convs) >= 2:
                        q = (convs[0].get("value") or convs[0].get("content") or "").strip()
                        a = (convs[1].get("value") or convs[1].get("content") or "").strip()
                elif kind == "messages":
                    msgs = row.get("messages") or row.get("conversations") or []
                    if len(msgs) >= 2:
                        q = (msgs[0].get("content") or msgs[0].get("value") or "").strip()
                        a = (msgs[1].get("content") or msgs[1].get("value") or "").strip()
                if q and a and 4 <= len(a) <= max_a_chars and 2 <= len(q) <= max_q_chars:
                    raw_pairs.append((q, a))
                    added += 1
                    if added >= max_per_ds:
                        break
            print(f"          -> Added {added:,} pairs from {ds_name}", flush=True)
        except Exception as e:
            print(f"          -> Skipped {ds_name}: {e}", flush=True)

    chat_seeds = [
        ("こんにちは", "こんにちは！今日はどのようなお手伝いができますか？"),
        ("おはようございます", "おはようございます！今日も良い一日にしましょう。何かお手伝いできることはありますか？"),
        ("こんばんは", "こんばんは！何かご質問やご相談はありますか？"),
        ("ありがとう", "どういたしまして！また何かあればいつでも聞いてくださいね。"),
        ("あなたの名前は？", "私はミニドラです。Babeleaと連携して日本語の会話や知識の検索をお手伝いします。"),
    ]
    for _ in range(30):
        raw_pairs.extend(chat_seeds)

    raw_pairs.extend(synthesize_babelea_curriculum(rng, count=synth_count))
    rng.shuffle(raw_pairs)

    val_n = min(1000, max(200, len(raw_pairs) // 50))
    val_pairs = raw_pairs[:val_n]
    train_pairs = raw_pairs[val_n:]

    def pack_list(pairs):
        chunks, ws = [], []
        for q, a in pairs:
            b, w = encode_sft_sample(q, a, seq_px=seq_px, prompt_w=0.10)
            chunks.append(b)
            ws.append(w)
        arr = torch.frombuffer(bytearray(b"".join(chunks)), dtype=torch.uint8).reshape(len(chunks), seq_px + 1, 3)
        wt = torch.tensor(ws, dtype=torch.float16)
        return arr, wt

    tr_x, tr_w = pack_list(train_pairs)
    va_x, va_w = pack_list(val_pairs)
    print(f"[Stage 2] Ready: train={tr_x.size(0):,}, val={va_x.size(0):,} (seq_px={seq_px})", flush=True)
    return tr_x, tr_w, va_x, va_w


# ---------------------------------------------------------------------------
# 5. Checkpoint & Export Helpers
# ---------------------------------------------------------------------------
def export_safetensors(model: PNRLM4ForByteRGB, save_dir: str, tag: str, meta: dict):
    os.makedirs(save_dir, exist_ok=True)
    sd_f32 = {k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()}
    sd_f16 = {k: v.half().contiguous() for k, v in sd_f32.items()}

    p_f32 = os.path.join(save_dir, f"minidora_1m_{tag}_f32.safetensors")
    p_f16 = os.path.join(save_dir, f"minidora_1m_{tag}_f16.safetensors")
    p_cfg = os.path.join(save_dir, f"config_{tag}.json")

    save_file(sd_f32, p_f32)
    save_file(sd_f16, p_f16)
    with open(p_cfg, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(
        f"[Export] Saved {os.path.basename(p_f32)} ({os.path.getsize(p_f32)/1e6:.2f} MB) "
        f"& {os.path.basename(p_f16)} ({os.path.getsize(p_f16)/1e6:.2f} MB)",
        flush=True,
    )


def save_ckpt(path: str, model: nn.Module, opt: torch.optim.Optimizer, stage: str, step: int, best_val: float):
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "stage": stage,
            "step": step,
            "best_val": best_val,
        },
        tmp,
    )
    os.replace(tmp, path)


@torch.no_grad()
def eval_val_loss(model: PNRLM4ForByteRGB, va_x: torch.Tensor, va_w: torch.Tensor, amp_dtype, batch_size: int = 128) -> float:
    model.eval()
    losses = []
    for i in range(0, va_x.size(0), batch_size):
        b = va_x[i : i + batch_size].to("cuda", non_blocking=True).long()
        w = va_w[i : i + batch_size].to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lv = model(b[:, :-1, :], b[:, 1:, :], w)
        losses.append(lv.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def run_benchmark(model: PNRLM4ForByteRGB) -> Tuple[int, int]:
    copy_tests = [
        ("データの設定はサーバーで管理されています。\n質問: データの設定はどこで管理されていますか？", "サーバー"),
        ("システムの処理でエラーが発生した場合、プロトコルを実行します。\n質問: エラーが発生したときの対応は？", "プロトコル"),
        ("東京のモジュールに関する数値はファイルに記録されています。\n質問: 東京のモジュールの数値の記録先を教えてください。", "ファイル"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: 担当者の値は何ですか？", "佐藤"),
        ("[根拠] 担当者: 佐藤 / サーバー: 大阪\n質問: サーバーの値は何ですか？", "大阪"),
        ("ノードはキャッシュに属しており、キャッシュの責任者は高橋です。\n質問: ノードが属する組織の責任者は誰ですか？", "高橋"),
        ("[根拠] 関数の設定は配列です。\n質問: 構造体について教えてください。", "記載がありません"),
    ]
    print("\n=== Babelea In-Context Copy & Abstention Benchmark (greedy) ===", flush=True)
    hits = 0
    for q, exp in copy_tests:
        ans = model.generate(q, max_pixels=64, temp=0.0, rep_penalty=1.1)
        ok = exp in ans
        hits += int(ok)
        print(f"  [{'PASS' if ok else 'MISS'}] Q: {q.replace(chr(10), ' / ')}")
        print(f"         A: {ans} (expect: {exp})", flush=True)
    print(f"  => Copy Score: {hits}/{len(copy_tests)}\n", flush=True)
    return hits, len(copy_tests)


# ---------------------------------------------------------------------------
# 6. Main 2-Stage Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["fast", "full", "ultra"], default="full")
    parser.add_argument("--stage", choices=["both", "pretrain", "sft"], default="both")
    parser.add_argument("--save-dir", default="./minidora_1m_full_out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ckpt-every", type=int, default=2000)
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "ckpt_latest.pt")
    log_csv = os.path.join(args.save_dir, "train_log.csv")

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    use_bf16 = cc_major >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[Init] Preset={args.preset} | Stage={args.stage} | GPU={gpu_name} (SM {cc_major}.{cc_minor}, AMP={amp_dtype})", flush=True)

    get_ext()  # Compile CUDA kernel upfront

    model = PNRLM4ForByteRGB(E=128, MF=384, NL=4, HD=32, RK=4, V=256).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Init] Model: PNRLM4ForByteRGB 1M ({n_params:,} params, F32={n_params*4/1e6:.2f}MB, F16={n_params*2/1e6:.2f}MB)", flush=True)

    resume_stage = None
    resume_step = 0
    best_val = float("inf")
    saved_opt_state = None
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        resume_stage = ck.get("stage")
        resume_step = ck.get("step", 0)
        best_val = ck.get("best_val", float("inf"))
        saved_opt_state = ck.get("opt")
        print(f"[Resume] Loaded checkpoint: stage={resume_stage}, step={resume_step}, best_val={best_val:.4f}", flush=True)

    if not os.path.exists(log_csv):
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow(["stage", "step", "train_loss", "val_loss", "lr", "px_per_sec", "elapsed_sec"])

    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    # -----------------------------------------------------------------------
    # STAGE 1: Full Japanese Pretraining
    # -----------------------------------------------------------------------
    run_pretrain = args.stage in ("both", "pretrain") and not (resume_stage == "sft")
    if run_pretrain:
        total_steps = cfg["pretrain_steps"]
        B = cfg["pretrain_batch"]
        C = cfg["pretrain_seq_px"]
        max_lr = cfg["pretrain_lr"]
        min_lr = max_lr * 0.05
        warmup = min(500, total_steps // 15)

        opt = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02, fused=True)
        start_step = 0
        if resume_stage == "pretrain" and saved_opt_state is not None:
            opt.load_state_dict(saved_opt_state)
            start_step = resume_step
            saved_opt_state = None

        stream = japanese_pretrain_batch_stream(batch_size=B, seq_px=C, seed=42 + start_step)
        print(f"\n[Stage 1] Pretraining steps {start_step+1}..{total_steps} (B={B}, C={C} px = {B*C:,} px/step)...", flush=True)
        torch.cuda.synchronize()
        t0 = time.time()
        ema = None

        for step in range(start_step + 1, total_steps + 1):
            if step <= warmup:
                lr = max_lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            batch = next(stream).to("cuda", non_blocking=True).long()
            x_rgb, y_rgb = batch[:, :-1, :], batch[:, 1:, :]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model(x_rgb, y_rgb)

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
            ema = lv if ema is None else 0.96 * ema + 0.04 * lv

            if step % 500 == 0 or step == start_step + 1 or step == total_steps:
                torch.cuda.synchronize()
                el = time.time() - t0
                done_now = step - start_step
                px_s = (done_now * B * C) / max(el, 1e-6)
                eta = (total_steps - step) * (el / max(done_now, 1))
                print(
                    f"  [Pretrain] step {step:5d}/{total_steps} | loss={lv:.4f} (ema={ema:.4f}) "
                    f"| lr={lr:.2e} | {px_s:,.0f} px/s | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )
                with open(log_csv, "a", newline="") as f:
                    csv.writer(f).writerow(["pretrain", step, round(ema, 4), "", f"{lr:.2e}", round(px_s, 1), round(el, 1)])

            if step % args.ckpt_every == 0 or step == total_steps:
                save_ckpt(ckpt_path, model, opt, "pretrain", step, best_val)

        export_safetensors(
            model,
            args.save_dir,
            "pretrained",
            {
                "architectures": ["PNRLM4ForByteRGB"],
                "stage": "pretrain",
                "preset": args.preset,
                "E": 128, "MF": 384, "NL": 4, "HD": 32, "NH": 4, "RK": 4, "V": 256,
                "n_params": n_params,
                "final_loss": round(ema or 0.0, 4),
                "pretrain_steps": total_steps,
                "gpu": gpu_name,
            },
        )
        resume_step = 0

    # -----------------------------------------------------------------------
    # STAGE 2: Full Babelea-Native SFT + Grounding + .bswarm Resilience
    # -----------------------------------------------------------------------
    if args.stage in ("both", "sft"):
        total_steps = cfg["sft_steps"]
        B = cfg["sft_batch"]
        C = cfg["sft_seq_px"]
        max_lr = cfg["sft_lr"]
        min_lr = max_lr * 0.03
        warmup = min(400, total_steps // 15)

        tr_x, tr_w, va_x, va_w = load_full_sft_dataset(
            seq_px=C,
            max_per_ds=cfg["max_hf_sft_per_ds"],
            synth_count=cfg["babelea_synth_count"],
        )
        N = tr_x.size(0)
        # Keep dataset on CPU pinned memory if huge, or GPU VRAM if < 300 MB
        mem_mb = (tr_x.numel() + tr_w.numel() * 2) / 1e6
        on_gpu = mem_mb < 350.0
        if on_gpu:
            tr_x_dev = tr_x.to("cuda", non_blocking=True)
            tr_w_dev = tr_w.to("cuda", non_blocking=True)
            print(f"[Stage 2] Resident in GPU VRAM ({mem_mb:.1f} MB) for zero-overhead sampling", flush=True)
        else:
            tr_x_dev = tr_x.pin_memory()
            tr_w_dev = tr_w.pin_memory()
            print(f"[Stage 2] Resident in pinned RAM ({mem_mb:.1f} MB)", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02, fused=True)
        start_step = 0
        if resume_stage == "sft" and saved_opt_state is not None:
            opt.load_state_dict(saved_opt_state)
            start_step = resume_step

        print(f"\n[Stage 2] SFT steps {start_step+1}..{total_steps} (B={B}, C={C} px, .bswarm h0-noise=25%)...", flush=True)
        torch.cuda.synchronize()
        t0 = time.time()
        ema = None

        for step in range(start_step + 1, total_steps + 1):
            if step <= warmup:
                lr = max_lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            if on_gpu:
                idx = torch.randint(0, N, (B,), device="cuda")
                batch = tr_x_dev[idx].long()
                weights = tr_w_dev[idx]
            else:
                idx = torch.randint(0, N, (B,))
                batch = tr_x_dev[idx].to("cuda", non_blocking=True).long()
                weights = tr_w_dev[idx].to("cuda", non_blocking=True)

            x_rgb, y_rgb = batch[:, :-1, :], batch[:, 1:, :]
            swarm_noise = 0.02 if (step > warmup and step % 4 == 0) else 0.0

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
            ema = lv if ema is None else 0.95 * ema + 0.05 * lv

            if step % 1000 == 0 or step == start_step + 1 or step == total_steps:
                torch.cuda.synchronize()
                el = time.time() - t0
                done_now = step - start_step
                px_s = (done_now * B * C) / max(el, 1e-6)
                eta = (total_steps - step) * (el / max(done_now, 1))
                v_loss = eval_val_loss(model, va_x, va_w, amp_dtype)
                marker = ""
                if v_loss < best_val:
                    best_val = v_loss
                    marker = " *BEST*"
                    export_safetensors(
                        model,
                        args.save_dir,
                        "full_best",
                        {
                            "architectures": ["PNRLM4ForByteRGB"],
                            "stage": "sft_best",
                            "preset": args.preset,
                            "E": 128, "MF": 384, "NL": 4, "HD": 32, "NH": 4, "RK": 4, "V": 256,
                            "n_params": n_params,
                            "babelea_native": True,
                            "val_loss": round(best_val, 4),
                            "train_loss": round(ema, 4),
                            "sft_step": step,
                            "gpu": gpu_name,
                        },
                    )
                print(
                    f"  [SFT]      step {step:5d}/{total_steps} | tr={ema:.4f} | val={v_loss:.4f}{marker} "
                    f"| lr={lr:.2e} | {px_s:,.0f} px/s | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )
                with open(log_csv, "a", newline="") as f:
                    csv.writer(f).writerow(["sft", step, round(ema, 4), round(v_loss, 4), f"{lr:.2e}", round(px_s, 1), round(el, 1)])

            if step % args.ckpt_every == 0 or step == total_steps:
                save_ckpt(ckpt_path, model, opt, "sft", step, best_val)

        hits, total_bench = run_benchmark(model)
        export_safetensors(
            model,
            args.save_dir,
            "full_final",
            {
                "architectures": ["PNRLM4ForByteRGB"],
                "stage": "sft_final",
                "preset": args.preset,
                "E": 128, "MF": 384, "NL": 4, "HD": 32, "NH": 4, "RK": 4, "V": 256,
                "n_params": n_params,
                "babelea_native": True,
                "best_val_loss": round(best_val, 4),
                "final_train_loss": round(ema or 0.0, 4),
                "copy_benchmark": f"{hits}/{total_bench}",
                "gpu": gpu_name,
            },
        )

        print("=== General Japanese Conversation Check (temp=0.35) ===", flush=True)
        for q in [
            "こんにちは",
            "あなたの名前は？",
            "機械学習とは何ですか？簡単に教えてください。",
            "Rustの特徴を教えてください。",
            "東京の観光名所を3つ挙げてください。",
        ]:
            print(f"  Q: {q}\n  A: {model.generate(q, max_pixels=80, temp=0.35, top_p=0.85, rep_penalty=1.15)}\n", flush=True)


if __name__ == "__main__":
    main()
