"""TrajModel — a small sliding-trajectory generative model with adjustable size.

Input:  the last WINDOW normalized displacements (dx, dy)
Output: a mixture of Gaussians for the next displacement (K components: weight / mean / std)
The parameter count is controlled by `hidden` and can range from about 10K to 1M
(default: 1M).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# ---- Data encoding constants (must match train.py and the frontend) ----
CANVAS = 512.0     # canvas side length in pixels
POINTS = 256       # points per resampled trajectory (64 -> 256 for denser, more hand-like strokes)
BASE_SCALE = 16.0  # legacy normalization factor from the 64-point version, kept for weight compatibility
SCALE = BASE_SCALE * (POINTS - 1) / 63.0   # rescaled so per-step scale matches the old weights
WINDOW = 16        # number of recent displacements used as input
N_MIX = 5          # number of Gaussian mixture components
LAYERS = 2


def resample_polyline(points, n: int = POINTS):
    """Resample a pixel polyline by arc length to n equally spaced points."""
    pts = [list(map(float, p)) for p in points]
    if len(pts) < 2:
        return [pts[0][:] for _ in range(n)] if pts else []
    d = [0.0]
    for i in range(1, len(pts)):
        d.append(d[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = d[-1]
    if total <= 1e-9:
        return [pts[0][:] for _ in range(n)]
    out = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(d) - 2 and d[j + 1] < target:
            j += 1
        seg = d[j + 1] - d[j]
        f = 0.0 if seg <= 1e-9 else (target - d[j]) / seg
        out.append([pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f,
                    pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f])
    return out


# Allowed parameter range (user requirement: 10K ~ 1M)
MIN_PARAMS = 10_000
MAX_PARAMS = 1_000_000
DEFAULT_PARAMS = 1_000_000


def params_for_hidden(hidden: int, layers: int = LAYERS, n_mix: int = N_MIX) -> int:
    """Return the trainable parameter count of this GRU + MLP model for a given hidden size."""
    # GRU: layer 1 takes 2-dim input, remaining layers take `hidden`
    gru = 3 * (hidden * 2 + hidden * hidden + 2 * hidden)          # layer 1
    gru += (layers - 1) * 3 * (hidden * hidden + hidden * hidden + 2 * hidden)
    head = (hidden * 256 + 256) + (256 * n_mix * 5 + n_mix * 5)    # fc1 + fc2
    return gru + head


def hidden_for_params(target: int, layers: int = LAYERS, n_mix: int = N_MIX) -> int:
    """Invert hidden_for_params: find the hidden size whose parameter count is closest to target
    and stays inside [10K, 1M]."""
    target = max(MIN_PARAMS, min(MAX_PARAMS, int(target)))
    best_h, best_d = None, None
    lo, hi = 2, 2048
    while lo <= hi:
        mid = (lo + hi) // 2
        p = params_for_hidden(mid, layers, n_mix)
        if MIN_PARAMS <= p <= MAX_PARAMS:
            d = abs(p - target)
            if best_d is None or d < best_d:
                best_h, best_d = mid, d
        if p < target:
            lo = mid + 1
        else:
            hi = mid - 1
    if best_h is None:
        return 2
    return best_h


def encode_displacements(points) -> torch.Tensor:
    """(T,2) pixel coordinates -> (T-1,2) normalized displacements (float32 tensor)."""
    t = torch.as_tensor(points, dtype=torch.float32)
    if t.dim() != 2 or t.shape[1] != 2:
        raise ValueError("points must be a (T,2) array of 2D coordinates")
    return (t[1:] - t[:-1]) * (SCALE / CANVAS)


class TrajModel(nn.Module):
    def __init__(self, hidden: int | None = None, layers: int = LAYERS, n_mix: int = N_MIX,
                 target_params: int | None = None):
        super().__init__()
        if hidden is None:
            hidden = hidden_for_params(target_params or DEFAULT_PARAMS, layers, n_mix)
        self.hidden = hidden
        self.layers = layers
        self.n_mix = n_mix
        self.gru = nn.GRU(2, hidden, num_layers=layers, batch_first=True)
        self.fc1 = nn.Linear(hidden, 256)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(256, n_mix * 5)

    def forward(self, x: torch.Tensor):
        """x: (B, T, 2) normalized displacement sequence.

        Returns (logit, mux, muy, logsx, logsy), each of shape (B, T, K).
        """
        out, _ = self.gru(x)
        out = self.act(self.fc1(out))
        out = self.fc2(out)
        logit, mux, muy, logsx, logsy = out.chunk(5, dim=-1)
        return logit, mux, muy, logsx, logsy

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def hidden_from_state_dict(sd: dict) -> tuple[int, int]:
    """Recover (hidden, layers) from a state_dict so checkpoints of any size can be loaded."""
    w = sd.get("gru.weight_ih_l0")
    if w is None:
        raise ValueError("state_dict is missing gru.weight_ih_l0")
    hidden = int(w.shape[0] // 3)
    layers = 0
    while f"gru.weight_ih_l{layers}" in sd:
        layers += 1
    return hidden, max(1, layers)


# ---------- Loss / sampling ----------

def mdn_nll(params, target: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of a diagonal Gaussian mixture. target: (B, T, 2)."""
    logit, mux, muy, logsx, logsy = params
    log_pi = torch.log_softmax(logit, dim=-1)
    lsx = logsx.clamp(-4.5, 0.7)
    lsy = logsy.clamp(-4.5, 0.7)
    sx = torch.exp(lsx)
    sy = torch.exp(lsy)
    dx = target[..., 0:1] - mux
    dy = target[..., 1:2] - muy
    log_g = (-0.5 * (dx / sx) ** 2 - 0.5 * (dy / sy) ** 2
             - lsx - lsy - math.log(2.0 * math.pi))
    return -torch.logsumexp(log_pi + log_g, dim=-1).mean()


@torch.no_grad()
def sample_displacements_batch(model: TrajModel, contexts: torch.Tensor,
                               n_steps: int = POINTS - 1, temperature: float = 1.0,
                               generator: torch.Generator | None = None) -> torch.Tensor:
    """Batched sampling: contexts (B, WINDOW, 2) -> displacements (B, n_steps, 2)."""
    model.eval()
    ctx = contexts.detach().clone().float()
    B = ctx.shape[0]
    out = []
    t = max(float(temperature), 1e-3)
    for _ in range(n_steps):
        logit, mux, muy, logsx, logsy = model(ctx)
        probs = torch.softmax(logit[:, -1] / t, dim=-1)
        if generator is not None:
            k = torch.multinomial(probs, 1, generator=generator).squeeze(1)  # (B,)
            nd = torch.randn(B, 2, generator=generator)
        else:
            k = torch.multinomial(probs, 1).squeeze(1)
            nd = torch.randn(B, 2)
        bi = torch.arange(B)
        sx = torch.exp(logsx[:, -1].clamp(-4.5, 0.7))[bi, k] * t
        sy = torch.exp(logsy[:, -1].clamp(-4.5, 0.7))[bi, k] * t
        dx = mux[bi, -1, k] + nd[:, 0] * sx
        dy = muy[bi, -1, k] + nd[:, 1] * sy
        d = torch.stack([dx, dy], dim=-1)
        out.append(d)
        ctx = torch.cat([ctx[:, 1:, :], d.unsqueeze(1)], dim=1)
    return torch.stack(out, dim=1)


@torch.no_grad()
def sample_displacements(model: TrajModel, context: torch.Tensor,
                         n_steps: int = POINTS - 1, temperature: float = 1.0,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Single-trajectory sampling (kept for compatibility). context: (WINDOW, 2). Returns (n_steps, 2)."""
    return sample_displacements_batch(model, context.unsqueeze(0), n_steps, temperature,
                                      generator)[0]


def displacements_to_points(disp: torch.Tensor) -> torch.Tensor:
    """Normalized displacements -> pixel polyline starting at the origin (T,2)."""
    d = disp.detach().float() * (CANVAS / SCALE)
    zeros = torch.zeros(1, 2, dtype=d.dtype)
    return torch.cat([zeros, torch.cumsum(d, dim=0)], dim=0)
