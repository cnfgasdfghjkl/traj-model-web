"""Flask backend: receive trajectories -> background incremental training of TrajModel ->
generate a test image / serve the .pth download."""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_file, send_from_directory

from guard import guard, LOW_MEM_MB, MemoryLow
from PIL import Image, ImageDraw

from model import (CANVAS, POINTS, SCALE, WINDOW, TrajModel,
                   displacements_to_points, sample_displacements_batch)
from train import STEPS_PER_ROUND, SizeMismatchError, StaleModelError, TrajTrainer

# Limit PyTorch to 3 compute threads (4-core phone: leave one core for the OS and HTTP threads).
torch.set_num_threads(3)

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
trainer = TrajTrainer(BASE)

# ---- Background training state ----
_state_lock = threading.Lock()
_state = {
    "busy": False,        # a training round is running
    "phase": "idle",      # idle | training | error
    "message": "",
    "last_loss": None,
    "last_round_steps": 0,
    "last_finished": 0.0,
    "error": None,
    "code": 0,
}


def _set(**kw):
    with _state_lock:
        _state.update(kw)


def _get_state():
    with _state_lock:
        return dict(_state)


def _train_worker():
    t0 = time.time()
    try:
        res = trainer.train_round()
        if res.get("ok"):
            _set(busy=False, phase="idle", message="Training complete",
                 last_loss=res["loss"], last_round_steps=res["added_steps"],
                 last_finished=time.time(), error=None, code=0)
            print(f"[train] done loss={res['loss']:.4f} steps={res['steps']} in {time.time()-t0:.1f}s")
            # Another full round is already queued: continue with the next one.
            if trainer.has_pending_round():
                with _state_lock:
                    _state.update(busy=True, phase="training", message="Training…", error=None, code=0)
                threading.Thread(target=_train_worker, daemon=True).start()
        else:
            _set(busy=False, phase="error", message=res.get("error", "Training failed"),
                 error=res.get("error"), last_finished=time.time())
    except MemoryLow as e:
        # Memory watchdog fired: return -45 and stop training.
        _set(busy=False, phase="error", message=f"Low memory (-45): {e}", error="-45",
             code=-45, last_finished=time.time())
        print(f"[train] low memory, training aborted (-45): {e}")
    except Exception as e:  # noqa
        import traceback
        traceback.print_exc()
        _set(busy=False, phase="error", message=f"Training error: {e}", error=str(e),
             last_finished=time.time())


# ---------------- Memory watchdog ----------------
# When available memory < 500MB every API call returns -45 (HTTP 503 + code:-45) and no training starts.
@app.before_request
def _mem_guard():
    if request.path.startswith("/api/") and guard.refresh():
        return jsonify(ok=False, code=-45, error="Low memory",
                       detail=f"available memory {guard.available:.0f}MB < {LOW_MEM_MB}MB",
                       available_mb=round(guard.available)), 503
    return None


# ---------------- API ----------------

@app.get("/")
def index():
    return send_from_directory(BASE / "static", "index.html")


@app.post("/api/trajectory")
def add_trajectory():
    body = request.get_json(silent=True) or {}
    raw = body.get("points")
    if not isinstance(raw, list) or len(raw) < 2:
        return jsonify(ok=False, error="not enough trajectory points"), 400
    # Clamp to 0..CANVAS 2D coordinates
    pts = []
    for p in raw:
        try:
            x, y = float(p[0]), float(p[1])
        except Exception:
            continue
        pts.append([max(0.0, min(CANVAS, x)), max(0.0, min(CANVAS, y))])
    if len(pts) < 2:
        return jsonify(ok=False, error="invalid trajectory"), 400
    # Resample to a fixed point count by arc length on the server
    pts = resample(pts, POINTS)
    trainer.add_trajectory(pts)
    need = trainer.pending_count()
    started = False

    # One training round per 3 trajectories (10 steps each, 30 total); saved at the end of the round
    with _state_lock:
        if not _state["busy"] and trainer.has_pending_round():
            _state.update(busy=True, phase="training", message="Training…", error=None, code=0)
            t = threading.Thread(target=_train_worker, daemon=True)
            t.start()
            started = True

    resp = dict(trainer.stats())
    resp.update(ok=True, started=started, pending=need)
    if not started and not resp.get("busy"):
        # Not enough for a round yet: tell the frontend how many are still needed
        resp["message"] = f"Collected; {trainer_per_round() - need} more needed for a round"
    return jsonify(resp)


def trainer_per_round():
    from train import TRAJECTORIES_PER_ROUND
    return TRAJECTORIES_PER_ROUND


def resample(points, n):
    """Resample a polyline to n equally spaced points by cumulative arc length."""
    import math
    d = [0.0]
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        d.append(d[-1] + math.hypot(dx, dy))
    total = d[-1]
    if total <= 1e-6:
        return [list(points[0]) for _ in range(n)]
    out = []
    j = 0
    for k in range(n):
        target = total * k / (n - 1)
        while j < len(d) - 2 and d[j + 1] < target:
            j += 1
        seg = d[j + 1] - d[j]
        f = 0.0 if seg <= 1e-9 else (target - d[j]) / seg
        x = points[j][0] + (points[j + 1][0] - points[j][0]) * f
        y = points[j][1] + (points[j + 1][1] - points[j][1]) * f
        out.append([x, y])
    return out


@app.get("/api/status")
def status():
    s = trainer.stats()
    st = _get_state()
    return jsonify(ok=True, steps=s["steps"], count=s["count"], params=s["params"],
                   steps_per_round=STEPS_PER_ROUND,
                   busy=st["busy"], phase=st["phase"], message=st["message"],
                   last_loss=st["last_loss"], last_round_steps=st["last_round_steps"],
                   last_finished=st["last_finished"], error=st["error"],
                   code=st.get("code", 0),
                   target_params=trainer.target_params,
                   hidden=trainer.model.hidden,
                   pending=s["pending"],
                   trajectories_per_round=s["trajectories_per_round"],
                   steps_per_trajectory=s["steps_per_trajectory"],
                   model_file_exists=trainer.ckpt_path.exists())


@app.post("/api/test")
def test():
    """Sample a trajectory from the current model and render it as a black background, white line PNG."""
    body = request.get_json(silent=True) or {}
    n = 1  # exactly one trajectory (per user request)
    temp = float(body.get("temperature", 1.0) or 1.0)
    temp = max(0.3, min(temp, 2.0))
    if trainer.stats()["count"] == 0:
        return jsonify(ok=False, error="no trajectories yet; draw a few and submit them before testing"), 400

    torch.manual_seed(int(time.time() * 1000) & 0x7FFFFFFF)
    gen = torch.Generator().manual_seed(int(time.time() * 1000) & 0x7FFFFFFF)
    model = trainer.model
    model.eval()

    # Starting point: random first point of an existing trajectory so the line lands sensibly on the canvas
    starts = []
    with trainer.data_lock:
        data = list(trainer.trajectories)
    for p in data:
        starts.append((p[0][0], p[0][1]))
    if not starts:
        starts = [((CANVAS - 400) / 2, CANVAS / 2)]

    # Use the head of a real trajectory as context so the sampled style matches the data
    contexts = []
    for p in data:
        disp = encode(p)  # (T-1,2)
        if disp.shape[0] >= WINDOW:
            contexts.append(disp[:WINDOW])

    # Batched sampling (5x faster than looping one by one)
    ctx_list = []
    for i in range(n):
        if contexts:
            ctx_list.append(contexts[i % len(contexts)].clone())
        else:
            ctx_list.append(torch.zeros(WINDOW, 2))
    disp = sample_displacements_batch(model, torch.stack(ctx_list), n_steps=POINTS - 1,
                                      temperature=temp, generator=gen)  # (n, POINTS-1, 2)
    traces = []
    for i in range(n):
        rel = displacements_to_points(disp[i])  # starts at (0,0)
        sx, sy = starts[i % len(starts)]
        pts = [(float(sx + x), float(sy + y)) for x, y in rel.tolist()]
        traces.append(pts)

    fname = f"test_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    render_traces(traces, OUT / fname, temp)
    return jsonify(ok=True, url=f"/view/{fname}", png=f"/outputs/{fname}",
                   n=n, temperature=temp)


def encode(p):
    arr = torch.tensor(p, dtype=torch.float32)
    return (arr[1:] - arr[:-1]) * (SCALE / CANVAS)


def render_traces(traces, path: Path, temperature: float = 1.0):
    """Render a black background, white line image. 2x supersampling then downscale for smooth lines."""
    S = 2
    size = int(CANVAS * S)
    img = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(img)
    n = len(traces)
    for i, pts in enumerate(traces):
        # Brightness: fades slightly across traces so multiple lines stay distinguishable
        b = 255 - int(90 * (i % max(1, n)) / max(1, n - 1)) if n > 1 else 255
        line = [(x * S, y * S) for x, y in pts]
        if len(line) >= 2:
            dr.line(line, fill=b, width=3, joint="curve")
        # Small dot at the starting point
        if line:
            x, y = line[0]
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=b)
    img = img.resize((int(CANVAS), int(CANVAS)), Image.LANCZOS)
    img.save(path, "PNG")


@app.get("/outputs/<path:name>")
def outputs(name):
    return send_from_directory(OUT, name)


@app.get("/view/<path:name>")
def view(name):
    """Test image viewer: large black background white line image + a 'Back to canvas' button."""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Test result - Sliding trajectory generator</title>
<style>
  html,body{{margin:0;background:#0b0b0f;color:#e8e8ef;font-family:system-ui,sans-serif}}
  .bar{{display:flex;align-items:center;gap:12px;padding:10px 14px;border-bottom:1px solid #23232e}}
  a.btn{{color:#fff;background:#3b5bdb;padding:8px 14px;border-radius:8px;text-decoration:none;font-size:14px}}
  .wrap{{display:flex;justify-content:center;padding:16px}}
  img{{width:min(92vw, 512px);height:auto;border:1px solid #2a2a36;border-radius:8px;background:#000}}
  .hint{{padding:0 16px 24px;color:#8d8da0;font-size:13px;text-align:center}}
</style></head><body>
<div class="bar"><a class="btn" href="/">← Back to canvas</a><span>Trajectory generated by the model (black background, white line PNG)</span></div>
<div class="wrap"><img src="/outputs/{name}" alt="generated trajectory"></div>
<div class="hint">512×512 image, sampled from the current .pth model.<a style="color:#7aa2ff" href="/outputs/{name}" target="_blank">Open the full image in a new tab</a></div>
</body></html>"""


@app.post("/api/size")
def set_size():
    """Switch model size: target parameter count, range 10K~1M."""
    body = request.get_json(silent=True) or {}
    target = body.get("target")
    try:
        res = trainer.set_size(target)
        _set(busy=False, phase="idle", message="", error=None, code=0,
             last_loss=None, last_round_steps=0)
        return jsonify(ok=True, **res)
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 400
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500


@app.get("/api/model_b64")
def model_b64():
    """Return the current .pth file as base64 (stored in the browser's localStorage)."""
    if trainer.stats()["steps"] == 0:
        return jsonify(ok=False, error="model has not been trained yet"), 400
    b64 = trainer.export_b64()
    return jsonify(ok=True, b64=b64, bytes=len(b64) * 3 // 4,
                   steps=trainer.stats()["steps"], count=trainer.stats()["count"])


@app.post("/api/model_import")
def model_import():
    """On page load, sync the base64 .pth from the browser's localStorage back to the server."""
    body = request.get_json(silent=True) or {}
    b64 = body.get("b64")
    if not isinstance(b64, str) or len(b64) < 100:
        return jsonify(ok=False, error="invalid b64"), 400
    try:
        res = trainer.import_b64(b64, force=bool(body.get("force")))
        return jsonify(ok=True, **res)
    except SizeMismatchError as e:
        return jsonify(ok=False, code="size_mismatch", error=str(e)), 409
    except StaleModelError as e:
        return jsonify(ok=False, code="stale", error=str(e)), 409
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 400


@app.get("/api/model")
def download_model():
    if not trainer.ckpt_path.exists():
        return jsonify(ok=False, error="model has not been trained yet"), 404
    return send_file(trainer.ckpt_path, as_attachment=True,
                     download_name=f"traj_model_{trainer.model.count_parameters()//1000}K.pth")


@app.post("/api/reset")
def reset():
    """Optional: wipe all data and reset the model (not exposed in the UI, API only)."""
    if not request.get_json(silent=True) or not request.get_json(silent=True).get("confirm"):
        return jsonify(ok=False, error="confirm: true is required"), 400
    with trainer.data_lock:
        trainer.trajectories = []
        trainer.save_data()
    with trainer.lock:
        trainer.model = TrajModel(target_params=trainer.target_params)
        trainer.optimizer = torch.optim.Adam(trainer.model.parameters(), lr=trainer.lr)
        trainer.steps = 0
        trainer.save()
    _set(busy=False, phase="idle", message="", last_loss=None, last_round_steps=0, error=None)
    return jsonify(ok=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    print(f"[traj-app] {trainer.model.count_parameters():,} parameters (hidden={trainer.model.hidden}), "
          f"open http://<device-ip>:{args.port}/")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
