"""Check the C++ obs/actor port in the AC cmod against obs.py + models.Actor.

    python tools/verify_cmod_obs.py <obs_test.exe> <acrl_actor.bin> [--n 2000]

Feeds identical random CaiCarData records (positions sampled near the real spline,
including off-line, backwards and wrap-around cases) to both and reports max errors.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from acrl import obs as obs_mod  # noqa: E402
from acrl.cli import _spline  # noqa: E402
from acrl.config import load as load_config  # noqa: E402
from acrl.models import Actor  # noqa: E402
from acrl.protocol import CaiCarData  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("model")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    os.chdir(ROOT)
    cfg = load_config("configs/akina_downhill.toml")
    sp = _spline(cfg)
    ck = a.checkpoint or ("runs/sac/best.pt" if os.path.exists("runs/sac/best.pt") else "runs/sac/latest.pt")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    actor = Actor(c["obs_dim"], c["action_dim"], cfg.net.hidden, cfg.net.activation)
    actor.load_state_dict(c["actor"])
    actor.eval()
    finish_s = cfg.env.finish_point * sp.length

    rng = np.random.default_rng(1)
    recs, refs = bytearray(), []
    for k in range(a.n):
        car = CaiCarData()
        u = float(rng.uniform(-0.01, 1.01)) if k % 10 else float(rng.choice([0.0, 0.99995, 0.5 / len(sp), 1.0]))
        i = sp._index(u)
        p = sp.pos[i] + rng.normal(0, 3.0, 3)
        look = sp.tangent[i] + rng.normal(0, 0.4, 3)
        if k % 17 == 0:
            look = -look
        car.position.x, car.position.y, car.position.z = p
        car.look.x, car.look.y, car.look.z = look
        car.spline_position = u
        car.speed_kmh = rng.uniform(0, 160)
        for f, s in (("local_velocity", (3, 0.5, 30)), ("local_angular_velocity", (1, 2, 1)), ("acc_g", (1.5, 0.3, 1.5))):
            v = getattr(car, f)
            v.x, v.y, v.z = rng.normal(0, s)
        car.steer = rng.uniform(-900, 900)
        car.gas, car.brake = rng.uniform(0, 1, 2)
        car.gear = int(rng.integers(0, 7))
        car.rpm = rng.uniform(800, 8000)
        for w in range(4):
            wh = car.wheels[w]
            wh.slip_angle_deg, wh.slip_ratio, wh.load, wh.nd_slip = rng.normal(0, 8), rng.normal(0, 0.3), rng.uniform(0, 6000), rng.uniform(0, 3)
        car.wheels_valid_surface = int(rng.integers(0, 16))
        if k == 5:
            car.rpm = float("nan")
        prev = rng.uniform([-1, 0, 0], [1, 1, 1]).astype(np.float32)
        o = obs_mod.extract(car, sp, prev, finish_s, steer_lock_deg=cfg.env.steer_lock_deg)
        with torch.no_grad():
            act, _, _ = actor.sample(torch.as_tensor(o)[None], deterministic=True)
        refs.append((o, act[0].numpy()))
        recs += bytes(car) + struct.pack("<d3f", float(car.spline_position), *prev)

    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        open(fi, "wb").write(recs)
        subprocess.run([a.exe, a.model, fi, fo], check=True)
        out = np.fromfile(fo, dtype="<f4").reshape(-1, 46)
    ro = np.stack([r[0] for r in refs]); ra = np.stack([r[1] for r in refs])
    do = np.abs(out[:, :43] - ro); da = np.abs(out[:, 43:] - ra)
    worst = np.argmax(do.max(axis=0))
    print(f"{len(out)} records  obs max|diff| {do.max():.3g} (feature {obs_mod.OBS_NAMES[worst]})  "
          f"action max|diff| {da.max():.3g}  mean {da.mean():.3g}")
    bad = do.max(axis=1) > 1e-4
    if bad.any():
        j = int(np.argmax(bad))
        cols = np.nonzero(do[j] > 1e-4)[0]
        print(f"{bad.sum()} records differ > 1e-4; first #{j}: " +
              ", ".join(f"{obs_mod.OBS_NAMES[c]} py {ro[j, c]:.6f} c++ {out[j, c]:.6f}" for c in cols))
    ok = do.max() < 1e-4 and da.max() < 1e-4
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
