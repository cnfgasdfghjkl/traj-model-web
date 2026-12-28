"""Decode the base64 sample checkpoint shipped in this repo and load it in PyTorch.

Usage:
    python models/decode_checkpoint.py [path_to_b64] [output_pth]

Then load in your own code:
    ckpt = torch.load("traj_model_300k.pth", map_location="cpu", weights_only=True)
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load_checkpoint(path: str | Path = HERE / "traj_model_300k.pth.b64") -> dict:
    raw = base64.b64decode(Path(path).read_bytes())
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "traj_model_300k.pth.b64"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "traj_model_300k.pth"
    raw = base64.b64decode(src.read_bytes())
    dst.write_bytes(raw)
    print(f"decoded {src.name} -> {dst} ({len(raw):,} bytes)")
