"""Training state and incremental training.

One round is fixed at 30 steps: 3 trajectories x 10 steps each, and the model is
saved once at the end of the round. The .pth bytes can be exported as base64 so the
browser can keep a copy in localStorage.
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import threading
import time
from pathlib import Path

import torch
from torch import nn

from model import (CANVAS, DEFAULT_PARAMS, MAX_PARAMS, MIN_PARAMS, N_MIX, POINTS,
                   SCALE, WINDOW, TrajModel, encode_displacements, hidden_for_params,
                   hidden_from_state_dict, mdn_nll)
from guard import guard, MemoryLow

# 10 steps per trajectory; 3 trajectories make one round (3 x 10 = 30 steps), saved once.
STEPS_PER_TRAJECTORY = 10
TRAJECTORIES_PER_ROUND = 3
STEPS_PER_ROUND = STEPS_PER_TRAJECTORY * TRAJECTORIES_PER_ROUND
# Number of context windows per mini-batch.
BATCH_SIZE = 8


def upsample_points(points, n: int = POINTS):
    """Upgrade a legacy 64-point trajectory to 256 points with Catmull-Rom interpolation
    so the hand-drawn curve stays smooth."""
    P = [tuple(map(float, p)) for p in points]
    if len(P) < 3:
        return [list(p) for p in P]
    ext = [P[0]] + P + [P[-1]]
    segs = len(P) - 1
    out = []
    for k in range(n):
        t = k / (n - 1) * segs
        i = int(t)
        f = t - i
        if i >= segs:
            i, f = segs - 1, 1.0
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        def cr(a, b, c, d):
            return 0.5 * (2 * b + (-a + c) * f + (2 * a - 5 * b + 4 * c - d) * f * f
                          + (-a + 3 * b - 3 * c + d) * f * f * f)
        out.append([cr(p0[0], p1[0], p2[0], p3[0]), cr(p0[1], p1[1], p2[1], p3[1])])
    return out


class SizeMismatchError(ValueError):
    """The .pth stored in the browser does not match the server model size."""


class StaleModelError(ValueError):
    """The .pth stored in the browser is older than the server model."""


class TrajTrainer:
    def __init__(self, base_dir: Path, lr: float = 1e-3):
        self.base_dir = Path(base_dir)
        self.data_path = self.base_dir / "data" / "trajectories.json"
        self.ckpt_path = self.base_dir / "model.pth"
        self.lr = lr
        self.lock = threading.RLock()         # training (held long; re-entrant because save() -> export_bytes())
        self.data_lock = threading.Lock()      # trajectory list / counters (held briefly)
        self.target_params = DEFAULT_PARAMS    # model size chosen by the user (10K~1M)
        self.model = TrajModel(target_params=self.target_params)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.steps = 0
        self.trajectories: list[list[list[float]]] = []
        self.pending: list[list[list[float]]] = []   # submitted but not yet a full round
        self.pending_path = self.base_dir / "data" / "pending.json"
        self._load()

    # ---------- Local persistence (restart / resume) ----------
    def _load(self):
        if self.data_path.exists():
            try:
                self.trajectories = json.loads(self.data_path.read_text("utf-8"))
            except Exception:
                self.trajectories = []
        # Load pending BEFORE upgrading data: save_data() also rewrites pending.json,
        # so the other order would wipe trajectories that are still waiting for a round.
        if self.pending_path.exists():
            try:
                self.pending = json.loads(self.pending_path.read_text("utf-8"))
            except Exception:
                self.pending = []
        # Legacy data was resampled to 64 points: upsample to POINTS (256) and keep a copy.
        if any(len(t) != POINTS for t in self.trajectories):
            backup = self.data_path.with_name("trajectories_64.json")
            if not backup.exists():
                try:
                    backup.write_text(self.data_path.read_text("utf-8"), "utf-8")
                except Exception:
                    pass
            self.trajectories = [
                upsample_points(t, POINTS) if len(t) != POINTS else t
                for t in self.trajectories
            ]
            print(f"[train] upgraded {len(self.trajectories)} legacy trajectories to {POINTS} points "
                  f"(copy kept in trajectories_64.json)")
            self.save_data()
        if any(len(t) != POINTS for t in self.pending):
            self.pending = [
                upsample_points(t, POINTS) if len(t) != POINTS else t
                for t in self.pending
            ]
            self.save_pending()
        if self.ckpt_path.exists():
            try:
                ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
                sd = ckpt["state_dict"]
                # Recover the architecture from the state_dict so checkpoints of any size load.
                hidden, layers = hidden_from_state_dict(sd)
                self.model = TrajModel(hidden=hidden, layers=layers, n_mix=N_MIX)
                self.model.load_state_dict(sd)
                self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
                self.target_params = int(ckpt.get("target_params", self.model.count_parameters()))
                self.steps = int(ckpt.get("steps", 0))
                print(f"[train] loaded local model {self.ckpt_path.name}, steps={self.steps}, "
                      f"hidden={hidden}, params={self.model.count_parameters():,}")
            except Exception as e:
                print("[train] failed to load local model, starting from a fresh one:", e)

    # ---------- Model size (10K~1M, user selectable) ----------
    def set_size(self, target: int) -> dict:
        """Switch model size: validate the range, rebuild the network (fresh weights),
        keep the trajectory data."""
        if target is None:
            raise ValueError("missing target")
        target = int(target)
        if target < MIN_PARAMS or target > MAX_PARAMS:
            raise ValueError(f"parameter count must be between {MIN_PARAMS:,} and {MAX_PARAMS:,}")
        with self.lock:
            hidden = hidden_for_params(target)
            self.model = TrajModel(hidden=hidden, target_params=target)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            self.target_params = target
            self.steps = 0
            self.save()
            return {"params": self.model.count_parameters(), "hidden": hidden,
                    "target_params": target, "steps": 0,
                    "count": len(self.trajectories)}

    def save(self, path: Path | None = None):
        """Save a compact .pth (weights + metadata only, no optimizer state)."""
        path = path or self.ckpt_path
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = self.export_bytes()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, path)

    def save_data(self):
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.data_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.trajectories, ensure_ascii=False), "utf-8")
        os.replace(tmp, self.data_path)
        self.save_pending()

    def save_pending(self):
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.pending_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.pending, ensure_ascii=False), "utf-8")
        os.replace(tmp, self.pending_path)

    # ---------- base64 export / import (browser-side copy) ----------
    def export_bytes(self) -> bytes:
        """Produce the downloadable .pth bytes (safe to load with weights_only).

        Weights are stored as float16, so the whole .pth is ~1.2MB at 300K / ~4MB at 1M;
        base64 fits in the browser's 5MB localStorage budget for the smaller sizes.
        Loading converts back to float32.
        """
        with self.lock:
            ckpt = {
                "model": "TrajModel",
                "version": 1,
                "steps": self.steps,
                "canvas": CANVAS,
                "window": WINDOW,
                "points": POINTS,
                "scale": SCALE,
                "dtype": "float16",
                "target_params": self.target_params,
                "hidden": self.model.hidden,
                "params": self.model.count_parameters(),
                "state_dict": {k: v.detach().cpu().to(torch.float16).clone()
                               for k, v in self.model.state_dict().items()},
            }
        buf = io.BytesIO()
        torch.save(ckpt, buf)
        return buf.getvalue()

    def export_b64(self) -> str:
        return base64.b64encode(self.export_bytes()).decode("ascii")

    def import_b64(self, b64: str, force: bool = False) -> dict:
        """Restore weights from a base64 .pth kept in the browser (synced back on page load).

        Guards against accidental overwrites:
        - different model size (e.g. browser has an old 1M model, server was switched to 300K) -> reject
        - incoming steps < server steps -> reject (the server model is newer)
        force=True skips both checks.
        """
        raw = base64.b64decode(b64)
        buf = io.BytesIO(raw)
        ckpt = torch.load(buf, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError("not a valid model .pth (missing state_dict)")
        sd = ckpt["state_dict"]
        sd = {k: v.to(torch.float32) for k, v in sd.items()}
        hidden, layers = hidden_from_state_dict(sd)
        with self.lock:
            incoming_params = TrajModel(hidden=hidden, layers=layers, n_mix=N_MIX).count_parameters()
            cur_params = self.model.count_parameters()
            incoming_steps = int(ckpt.get("steps", 0))
            if not force:
                if incoming_params != cur_params:
                    raise SizeMismatchError(
                        f"model size mismatch: browser has {incoming_params:,} params, "
                        f"server has {cur_params:,}; refusing to overwrite with the old model")
                if incoming_steps < self.steps:
                    raise StaleModelError(
                        f"browser model steps {incoming_steps} < current {self.steps}; refusing to roll back")
            self.model = TrajModel(hidden=hidden, layers=layers, n_mix=N_MIX)
            self.model.load_state_dict(sd)
            self.target_params = int(ckpt.get("target_params", incoming_params))
            self.steps = int(ckpt.get("steps", self.steps))
            self.model.train()
        # Rebuild the optimizer (optimizer state is not stored in the .pth)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.save()
        return {"steps": self.steps, "count": len(self.trajectories),
                "params": self.model.count_parameters(), "hidden": hidden,
                "target_params": self.target_params}

    # ---------- Data ----------
    def add_trajectory(self, points) -> dict:
        with self.data_lock:
            self.trajectories.append(points)
            self.pending.append(points)
            n = len(self.trajectories)
            self.save_data()
            return {"count": n, "pending": len(self.pending)}

    def has_pending_round(self) -> bool:
        with self.data_lock:
            return len(self.pending) >= TRAJECTORIES_PER_ROUND

    def pending_count(self) -> int:
        with self.data_lock:
            return len(self.pending)

    def stats(self) -> dict:
        # Not under self.lock: a 30-step round takes tens of seconds and status polls must not block.
        return {"steps": self.steps, "count": len(self.trajectories),
                "params": self.model.count_parameters(),
                "pending": len(self.pending),
                "trajectories_per_round": TRAJECTORIES_PER_ROUND,
                "steps_per_trajectory": STEPS_PER_TRAJECTORY}

    # ---------- Incremental training ----------
    def train_round(self):
        """Run one round after 3 trajectories have accumulated: 10 steps per trajectory
        (30 total), saved once at the end of the round.

        Uses the 3 fresh trajectories, each drawing windows from itself.
        Weights are updated incrementally; the model is never re-initialised.
        """
        with self.lock:
            with self.data_lock:
                batch = list(self.pending[:TRAJECTORIES_PER_ROUND])
                rest = self.pending[len(batch):]
                self.pending = rest
            if len(batch) < TRAJECTORIES_PER_ROUND:
                with self.data_lock:
                    self.pending = batch + self.pending
                return {"ok": False, "error": f"need {TRAJECTORIES_PER_ROUND} trajectories for a round"}
            self.model.train()

            losses = []
            steps_done = 0
            for pts in batch:
                s = encode_displacements(pts)
                if s.shape[0] < WINDOW + 1:
                    continue  # skip trajectories that are too short
                for _ in range(STEPS_PER_TRAJECTORY):
                    # Abort the round immediately if memory is low (returns -45)
                    guard.check()
                    xs, ys = [], []
                    for _b in range(BATCH_SIZE):
                        st = random.randint(0, s.shape[0] - WINDOW - 1)
                        xs.append(s[st:st + WINDOW])
                        ys.append(s[st + 1:st + WINDOW + 1])
                    x = torch.stack(xs)
                    y = torch.stack(ys)
                    out = self.model(x)
                    loss = mdn_nll(out, y)
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    losses.append(float(loss.item()))
                    steps_done += 1

            if steps_done == 0:
                return {"ok": False, "error": "trajectories are too short; at least 17 points are required"}
            self.steps += steps_done
            mean_loss = sum(losses) / len(losses) if losses else float("nan")
            with self.data_lock:
                self.save_pending()
            self.save()   # saved once per round
            return {"ok": True, "steps": self.steps, "loss": mean_loss,
                    "added_steps": steps_done, "count": len(self.trajectories),
                    "pending": len(rest)}
