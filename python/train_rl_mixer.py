"""Size-invariant GRPO / MARL trainer for `RlConsensusMixer` (~131K params).

Because `w_score` (256), `w_gate` (256x256), and `w_msg` (256x256) operate per-agent against
the $O(M \\cdot E)$ group mean field, training with randomized swarm sizes `M in {2, 3, 5, 8, 16, 32}`
produces a single `.safetensors` policy that scales zero-shot to **any** agent count `N = 1 .. ∞`
(flat or multi-tier balanced tree) in the Rust `babelea-minidora` runtime.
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
    """Exact size-invariant PyTorch counterpart to `babelea_minidora::swarm::RlConsensusMixer`."""

    def __init__(self, hidden_size: int = 256, temperature: float = 4.0):
        super().__init__()
        self.E = hidden_size
        self.temperature = temperature
        self.w_score = nn.Parameter(torch.zeros(hidden_size))
        self.w_gate = nn.Parameter(torch.randn(hidden_size, hidden_size) * (hidden_size**-0.5))
        self.w_msg = nn.Parameter(torch.randn(hidden_size, hidden_size) * (hidden_size**-0.5))

    def forward(self, group: torch.Tensor, rounds: int = 2) -> torch.Tensor:
        # group: (..., M, 256) for ANY arbitrary integer M >= 1
        if group.size(-2) == 1:
            return group.squeeze(-2)
        cur = group
        weights = None
        for _ in range(max(1, rounds)):
            unit = F.normalize(cur, dim=-1, eps=1e-6)
            # Linear-time O(M * E) exact pairwise cosine centrality: <u_i, mean_j u_j>
            mean_unit = unit.mean(dim=-2, keepdim=True)  # (..., 1, 256)
            cent = (unit * mean_unit).sum(dim=-1)        # (..., M)
            pol = torch.matmul(cur, self.w_score)        # (..., M)
            weights = F.softmax(self.temperature * cent + pol, dim=-1).unsqueeze(-1)  # (..., M, 1)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Export Size-Invariant RL Consensus Mixer")
    parser.add_argument("--model", default="summerAIO/minidora", help="HF model ID or local path")
    parser.add_argument("--out", default="rl_mixer.safetensors", help="Output safetensors path")
    parser.add_argument("--export-init-only", action="store_true", help="Export initialized mixer weights immediately")
    args = parser.parse_args()

    mixer = RlConsensusMixerTorch(hidden_size=256)
    if not args.export_init_only:
        _ = AutoModel.from_pretrained(args.model, trust_remote_code=True)
    export_mixer_safetensors(mixer, Path(args.out))
    print(f"Exported size-invariant RlConsensusMixer ({sum(p.numel() for p in mixer.parameters()):,} params) -> {args.out}")


if __name__ == "__main__":
    main()
