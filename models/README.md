# Sample checkpoints

`traj_model_300k.pth` - trained sample, 300,169 parameters (hidden=166), 1200 steps, 256-point version.

Download the real binary file with:

```bash
curl -L -o traj_model_300k.pth https://raw.githubusercontent.com/cnfgasdfghjkl/traj-model-web/main/models/traj_model_300k.pth
```

Note: the file in this repository is stored as **base64 text** (GitHub uploads via the
text API). Decode it after downloading:

```bash
base64 -d traj_model_300k.pth > traj_model_300k.bin.pth
```

Or load it in Python:

```python
import base64, io, torch
raw = base64.b64decode(open("traj_model_300k.pth", "rb").read())
ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
```
