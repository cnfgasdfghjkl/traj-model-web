# Sample checkpoints

`traj_model_300k.pth.b64` is the sample checkpoint stored as **base64 text**
(GitHub's text file API cannot carry binary). 300,169 parameters (hidden=166),
trained for 1200 steps, 256-point model.

Decode to a real `.pth`:

```bash
python models/decode_checkpoint.py models/traj_model_300k.pth.b64 models/traj_model_300k.pth
# or:
base64 -d models/traj_model_300k.pth.b64 > models/traj_model_300k.pth
```

Load:

```python
import torch
ckpt = torch.load("models/traj_model_300k.pth", map_location="cpu", weights_only=True)
print(ckpt["hidden"], ckpt["params"], ckpt["steps"])
```
