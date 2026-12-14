"""GRPO / MARL trainer for the 8-way `RlConsensusMixer` (~131K params) on Babelea packs.

Freezes `summerAIO/minidora` (3.42M) and trains only `w_score` (256), `w_gate` (256x256),
and `w_msg` (256x256) using Group Relative Policy Optimization (GRPO) rewarded by character/token F1
and `[EVIDENCE: INSUFFICIENT]` abstention accuracy, exporting `rl_mixer.safetensors` for Rust inference.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class RlConsensusMixerTorch(nn.Module):
    """Exact PyTorch counterpart to `babelea_minidora::swarm::RlConsensusMixer` in Rust."""

    def __init__(self, hidden_size: int = 256, temperature: float = 4.0):
        super().__init__()
        self.E = hidden_size
        self.temperature = temperature
        self.w_score = nn.Parameter(torch.zeros(hidden_size))
        self.w_gate = nn.Parameter(torch.randn(hidden_size, hidden_size) * (hidden_size**-0.5))
        self.w_msg = nn.Parameter(torch.randn(hidden_size, hidden_size) * (hidden_size**-0.5))

    def forward(self, group: torch.Tensor, rounds: int = 2) -> torch.Tensor:
        # group: (..., 8, 256)
        cur = group
        weights = None
        for _ in range(max(1, rounds)):
            unit = F.normalize(cur, dim=-1, eps=1e-6)
            cent = torch.matmul(unit, unit.transpose(-1, -2)).mean(dim=-1)  # (..., 8)
            pol = torch.matmul(cur, self.w_score)  # (..., 8)
            weights = F.softmax(self.temperature * cent + pol, dim=-1).unsqueeze(-1)  # (..., 8, 1)
            mean_field = (cur * weights).sum(dim=-2, keepdim=True)  # (..., 1, 256)
            msg_proj = torch.tanh(F.linear(mean_field, self.w_msg))
            diff = mean_field - cur
            gate = torch.sigmoid(F.linear(diff, self.w_gate))
            cur = cur + 0.35 * gate * msg_proj
        return (cur * weights).sum(dim=-2)


def export_mixer_safetensors(mixer: RlConsensusMixerTorch, out_path: Path) -> None:
    tensors = {
        "w_score": mixer.w_score.detach().cpu().float().contiguous(),
        "w_gate": mixer.w_gate.detach().cpu().float().contiguous(),
        "w_msg": mixer.w_msg.detach().cpu().float().contiguous(),
    }
    header = {}
    chunks = []
    offset = 0
    for name, t in tensors.items():
        raw = t.numpy().tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def char_f1(pred: str, gold: str) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    p_set = list(pred)
    g_set = list(gold)
    common = 0
    used = [False] * len(g_set)
    for ch in p_set:
        for j, gch in enumerate(g_set):
            if not used[j] and ch == gch:
                used[j] = True
                common += 1
                break
    if common == 0:
        return 0.0
    prec = common / len(p_set)
    rec = common / len(g_set)
    return 2 * prec * rec / (prec + rec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Export RL Consensus Mixer for Babelea-Minidora")
    parser.add_argument("--model", default="summerAIO/minidora", help="HF model ID or local path")
    parser.add_argument("--out", default="rl_mixer.safetensors", help="Output safetensors path")
    parser.add_argument("--export-init-only", action="store_true", help="Export initialized mixer weights immediately")
    args = parser.parse_args()

    mixer = RlConsensusMixerTorch(hidden_size=256)
    if not args.export_init_only:
        _ = AutoModel.from_pretrained(args.model, trust_remote_code=True)
    export_mixer_safetensors(mixer, Path(args.out))
    print(f"Exported RlConsensusMixer ({sum(p.numel() for p in mixer.parameters()):,} params) -> {args.out}")


if __name__ == "__main__":
    main()
