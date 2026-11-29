"""Add 40 extra pit boxes to a track by cloning its pits kn5.

Copies <track>/<pits>.kn5, renames AC_PIT_0..39 to AC_PIT_<offset>..,
and moves each new pit onto the AI line (spaced along the road) so the
new spawn points never overlap the originals. The result is a separate
kn5 that the track's models_<layout>.ini loads as an extra model.

usage: make_extra_pits.py <src_pits.kn5> <dst.kn5> <fast_lane.ai> [offset=40] [start_m=30] [spacing_m=10]
"""
import re, struct, sys
import numpy as np

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "src"))
from acrl.spline import Spline

src, dst, fast_lane = sys.argv[1:4]
offset = int(sys.argv[4]) if len(sys.argv) > 4 else 40
start_m = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
spacing = float(sys.argv[6]) if len(sys.argv) > 6 else 10.0

sp = Spline.from_fast_lane(fast_lane)
b = bytearray(open(src, "rb").read())
out = bytearray()
pos = 0
n_nodes = 0
for m in re.finditer(rb"AC_PIT_(\d+)", bytes(b)):
    st = m.start()
    old = m.group()
    if struct.unpack_from("<i", b, st - 4)[0] != len(old):
        continue
    k = int(m.group(1))
    new = f"AC_PIT_{k + offset}".encode()
    out += b[pos:st - 4] + struct.pack("<i", len(new)) + new
    pos = st + len(old)
    if struct.unpack_from("<i", b, st - 8)[0] == 1:  # dummy node: rewrite transform
        e = pos
        out += b[pos:e + 5]  # child count + active flag
        mat = list(struct.unpack_from("<16f", b, e + 5))
        s = (start_m + spacing * k) % sp.length
        i = int(round(s / sp.length * len(sp.pos))) % len(sp.pos)
        t = sp.tangent[i].copy(); t[1] = 0.0; t /= np.linalg.norm(t)
        up = np.array([0.0, 1.0, 0.0])
        old_x, old_z = np.array(mat[0:3]), np.array(mat[8:11])
        x = np.cross(up, t)
        if np.dot(np.cross(up, old_z), old_x) < 0:  # keep the original handedness
            x = -x
        mat[0:3], mat[4:7], mat[8:11] = x.tolist(), up.tolist(), t.tolist()
        mat[12:15] = (sp.pos[i] + np.array([0.0, 0.5, 0.0])).tolist()
        out += struct.pack("<16f", *mat)
        pos = e + 5 + 64
        n_nodes += 1
out += b[pos:]
open(dst, "wb").write(out)
print(f"wrote {dst}: {n_nodes} pits renamed +{offset}, placed from {start_m:.0f} m every {spacing:.0f} m")
