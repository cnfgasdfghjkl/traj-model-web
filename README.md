# Sliding Trajectory Generator

A tiny, interactive **browser + Python** app for training a ~1M-parameter trajectory
generation model on hand-drawn strokes.

Draw a horizontal line with your mouse or finger → submit → the backend incrementally
trains a TrajModel (GRU + Gaussian-mixture head) → test it by sampling a new
trajectory rendered as a black-background, white-line PNG → download the `.pth`.

The whole thing is designed to run on an ordinary Android phone (Termux + Python
3.11+) as well as on a desktop.

## Features

- Fixed 512×512 canvas, mouse and touch drawing (Pointer Events).
- **3 trajectories = 1 training round**, **10 optimizer steps per trajectory**
  (30 steps per round); the model is saved once at the end of the round.
- Model size is selectable: 10K / 30K / 100K / 300K / 800K / 1M parameters
  (actual size is the nearest value in 10K–1M).
- Trajectories are resampled to **256 points** (by arc length) so the generated
  line has hand-drawn micro-jitter instead of straight segments.
- **Test** samples exactly one trajectory and opens a 512×512 black-background,
  white-line PNG viewer with a “Back to canvas” button.
- **Download model** saves the current `.pth`.
- After every round the `.pth` is also stored as **base64 in `localStorage`**
  (`traj_model_pth_b64`), and on page load the browser copy is synced back
  (size / step checks prevent stale or wrong-size models from overwriting the server).
- **Memory watchdog**: when available memory is below 500 MB every `/api/*` call
  returns HTTP 503 with `{"ok": false, "code": -45}`, and the training loop
  aborts a round with `-45` when memory drops mid-round.
- PyTorch is limited to 3 compute threads (4-core phone leaves one core to the OS).

## Project layout

```
traj-app/
├── server.py            Flask backend: API, background training thread, PNG rendering
├── model.py             TrajModel (GRU + mixture density), 10K~1M params selectable
├── train.py             TrajTrainer: incremental training, .pth save/load, base64 in/out
├── guard.py             Memory watchdog: reply -45 when available memory < 500 MB
├── static/
│   └── index.html       Single-page frontend: canvas drawing, stats, test, download
├── data/
│   ├── trajectories.json   all collected trajectories (resampled to 256 points)
│   ├── pending.json        trajectories waiting for a full round (3 needed)
│   └── trajectories_64.json (legacy 64-point copy created when upgrading data)
├── outputs/                generated test PNGs
├── models/
│   ├── traj_model_300k.pth.b64 sample checkpoint as base64 text (300,169 params, 1200 steps)
│   ├── traj_model_300k.pth     placeholder notice (binary .pth must be decoded first)
│   └── decode_checkpoint.py    helper: base64 -> real .pth
└── model.pth               current server checkpoint
```

## Requirements

```
torch
flask
Pillow
```

Install:

```bash
pip install -r requirements.txt
# or, on Termux, where torch is usually preinstalled: pip install flask Pillow
```

## Run

```bash
cd traj-app
python server.py --port 7860
```

Then open `http://127.0.0.1:7860/` on the same device, or
`http://<device-ip>:7860/` from another device on the LAN.

Options: `--host 0.0.0.0` (default), `--port 7860` (default).

## How it works

### Model (`model.py`)

- Input: the last `WINDOW = 16` normalized displacements `(dx, dy)`.
- Output: a mixture of `N_MIX = 5` Gaussians for the next displacement
  (mixture weight + mean + std in x and y).
- Architecture: 2-layer GRU → Linear(hidden, 256) → SiLU → Linear(256, 5 × 5).
- Parameters: `hidden` is solved so the total lands closest to the chosen
  target (10K–1M). Examples: 10K→10,321 · 30K→30,089 · 100K→100,489 ·
  300K→300,169 · 800K→799,665 · 1M→997,940.
- Normalization: `dx_norm = dx_px / CANVAS * SCALE`, where
  `SCALE = 16 * (POINTS - 1) / 63` so a single step has the same scale as the
  original 64-point model (old weights stay usable).
- Sampling: draw the component from the categorical weights, draw
  `x = mean + randn * std`, append and shift the context window. The sampler is
  batched, all trajectories step together.
- Training loss: negative log-likelihood of the mixture (`mdn_nll`).

### Training (`train.py`)

- The trajectory store is `data/trajectories.json`; `data/pending.json` holds the
  trajectories waiting for a full round.
- Every 3 submitted trajectories start one round: each trajectory contributes
  10 Adam steps (batch size 8 windows), 30 steps per round, then `model.pth` is
  saved once.
- The model is updated **incrementally**; weights are never re-initialized
  (except when the user switches model size).
- A trajectory is resampled to 256 points; each training window is 16
  displacements and the target is the following displacement.
- A round runs in a background thread, so `/api/status` keeps responding.

### `.pth` format

```python
ckpt = torch.load("model.pth", map_location="cpu", weights_only=True)
# dict: model, version, steps, canvas, window, points, scale, dtype="float16",
#       target_params, hidden, params, state_dict
```

Loading:

```python
from model import TrajModel

ckpt = torch.load("model.pth", map_location="cpu", weights_only=True)
m = TrajModel(hidden=ckpt["hidden"])
m.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
m.eval()
```

### Generating a trajectory (Python)

```python
import torch
from model import TrajModel, sample_displacements_batch, displacements_to_points

ckpt = torch.load("models/traj_model_300k.pth", map_location="cpu", weights_only=True)
m = TrajModel(hidden=ckpt["hidden"])
m.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
m.eval()

# start context: e.g. the head of a real trajectory, here zeros
ctx = torch.zeros(1, 16, 2)
disp = sample_displacements_batch(m, ctx, n_steps=255, temperature=1.0)
pts = displacements_to_points(disp[0])   # (256, 2) pixel polyline
```

The sample checkpoint `models/traj_model_300k.pth.b64` has 300,169 parameters
(hidden=166) and was trained for 1200 steps. It is stored as **base64 text**
because GitHub's text file API cannot carry binary files. Decode it first:

```bash
python models/decode_checkpoint.py models/traj_model_300k.pth.b64 models/traj_model_300k.pth
# or: base64 -d models/traj_model_300k.pth.b64 > models/traj_model_300k.pth
```

Then:

```python
ckpt = torch.load("models/traj_model_300k.pth", map_location="cpu", weights_only=True)
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Frontend page |
| POST | `/api/trajectory` | `{points:[[x,y],...]}` submit a trajectory; every 3rd starts a round |
| GET | `/api/status` | steps, count, params, pending, busy, loss … |
| POST | `/api/test` | `{n:1,temperature:1.0}` samples one trajectory, returns viewer URL |
| GET | `/api/model` | download the `.pth` |
| GET | `/api/model_b64` | `.pth` as base64 (stored in the browser) |
| POST | `/api/model_import` | `{b64}` restore weights from the browser copy (size/step checked) |
| POST | `/api/size` | `{target: 10000..1000000}` switch model size |
| POST | `/api/reset` | `{confirm:true}` wipe data and reset the model |
| GET | `/view/<name>` | test image viewer |
| GET | `/outputs/<name>` | generated test PNG |

`/api/*` returns `HTTP 503` with `{"ok": false, "code": -45}` when available
memory is below 500 MB (`TRAJ_LOW_MEM_MB` env var overrides the threshold).

## Notes

- The server is a Flask development server (`threaded=True`); it is fine for
  local/LAN use but not for public internet exposure.
- The canvas, resampling, training and sampling run on the same machine as the
  browser (phone). A full 256-point sample takes ~9 s at 300K and ~16 s at 1M on
  a phone CPU.
- Data lives in `data/` and the checkpoint in `model.pth`; both are plain files,
  so the app resumes after a restart.
- This project is released under the MIT License (see `LICENSE`).
