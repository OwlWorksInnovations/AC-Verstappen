"""Export the trained ACRL actor + track spline to a flat binary for the AC cmod.

    python tools/export_actor.py [--checkpoint runs/sac/best.pt] [--out acrl_actor.bin]

The cmod (assettocorsa_mod_loader/mods/acrl_driver) reads this file; no torch in AC.

Layout (little-endian):
  char[8]  magic "ACRLACT1"
  int32    obs_dim, act_dim, n_linear (=4: body.0, body.2, body.4, mean)
  float32  steer_lock_deg, max_steer_rate, control_hz, finish_point
  n_linear x { int32 in, int32 out, int32 relu_after, float32 W[out*in] (row-major), float32 b[out] }
  int32    spline_n
  float64  spline_length
  spline_n x float64 { pos x,y,z, tangent x,y,z, right x,y,z, left_w, right_w, curvature }  (12 doubles)

The spline is the exact one the trainer uses (cli._spline: the CSV built from
fast_lane.ai), so the cmod's obs matches training bit-for-bit up to float32.
Actor body (models._mlp): Linear-ReLU-Linear-ReLU-Linear (no act) -> mean. Drive = tanh(mean).
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from acrl.cli import _spline  # noqa: E402
from acrl.config import load as load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--config", default="configs/akina_downhill.toml")
    ap.add_argument("--out", default="acrl_actor.bin")
    a = ap.parse_args()
    os.chdir(ROOT)
    ck = a.checkpoint or ("runs/sac/best.pt" if os.path.exists("runs/sac/best.pt") else "runs/sac/latest.pt")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    sd = c["actor"]
    cfg = load_config(a.config)
    sp = _spline(cfg)

    layers = [("body.0", 1), ("body.2", 1), ("body.4", 0), ("mean", 0)]
    with open(a.out, "wb") as f:
        f.write(b"ACRLACT1")
        f.write(struct.pack("<3i", int(c["obs_dim"]), int(c["action_dim"]), len(layers)))
        f.write(struct.pack("<4f", cfg.env.steer_lock_deg, cfg.env.max_steer_rate,
                            cfg.env.control_hz, cfg.env.finish_point))
        for name, relu in layers:
            w = sd[name + ".weight"].float().numpy()
            b = sd[name + ".bias"].float().numpy()
            f.write(struct.pack("<3i", w.shape[1], w.shape[0], relu))
            f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())
        arr = np.concatenate([sp.pos, sp.tangent, sp.right_vec, sp.left[:, None], sp.right[:, None],
                              sp.curvature[:, None]], axis=1).astype("<f8")
        f.write(struct.pack("<i", len(arr)))
        f.write(struct.pack("<d", sp.length))
        f.write(arr.tobytes())
    print(f"exported {ck} (env_steps {c.get('env_steps')}, best_rate {c.get('best_rate')}) "
          f"+ spline {len(arr)} pts {sp.length:.1f} m -> {a.out} ({os.path.getsize(a.out)} bytes)")


if __name__ == "__main__":
    main()
