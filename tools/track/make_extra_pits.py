"""Add extra pit boxes to a track by cloning its pits kn5.

Copies <track>/<pits>.kn5, renames AC_PIT_0..N-1 to AC_PIT_<offset>.., and
moves each new pit onto the AI line (spaced along the road) so the new spawn
points never overlap the originals. The result is a separate kn5 that the
track's models_<layout>.ini loads as an extra model.

usage: make_extra_pits.py <src_pits.kn5> <dst.kn5> <fast_lane.ai> [offset=40] [start_m=30] [spacing_m=10]

`setup_akina_pits.py` calls the functions below to build a whole set of extra
files; use this script directly only for a single 40-pit clone.
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np


def _iter_pit_names(data: bytes):
    """Yield (pit_index, name_start, name_bytes) for real, length-prefixed names.

    A kn5 stores each dummy node's name twice (node table + reference), so the
    raw regex finds two hits per pit. The length check filters out the junk;
    ``name_start - 8`` is the node type (1 = dummy).
    """
    for m in re.finditer(rb"AC_PIT_(\d+)", data):
        st = m.start()
        name = m.group()
        if struct.unpack_from("<i", data, st - 4)[0] != len(name):
            continue
        yield int(m.group(1)), st, name


def count_pits(src: str | Path) -> int:
    """Next free pit index: the highest AC_PIT_* dummy index plus one.

    For the stock Akina file (AC_PIT_0..39) this is 40, which doubles as the
    node count and the offset for the first clone.
    """
    data = Path(src).read_bytes()
    indices = [
        k
        for k, st, _name in _iter_pit_names(data)
        if struct.unpack_from("<i", data, st - 8)[0] == 1
    ]
    if not indices:
        raise ValueError(f"no AC_PIT_* dummy nodes found in {src}")
    return max(indices) + 1


def clone_pits(
    src: str | Path,
    dst: str | Path,
    spline,
    offset: int = 40,
    start_m: float = 30.0,
    spacing_m: float = 10.0,
) -> int:
    """Write ``dst`` with the source pits renamed to ``offset..offset+N-1``.

    ``spline`` is an ``acrl.spline.Spline``; the new pits are placed on the AI
    line starting at ``start_m`` every ``spacing_m`` metres (wrapping at the
    end of the track). Returns the number of dummy nodes rewritten.
    """
    b = bytearray(Path(src).read_bytes())
    out = bytearray()
    pos = 0
    n_nodes = 0
    for k, st, old in _iter_pit_names(bytes(b)):
        new = f"AC_PIT_{k + offset}".encode()
        out += b[pos:st - 4] + struct.pack("<i", len(new)) + new
        pos = st + len(old)
        if struct.unpack_from("<i", b, st - 8)[0] == 1:  # dummy node: rewrite transform
            e = pos
            out += b[pos:e + 5]  # child count + active flag
            mat = list(struct.unpack_from("<16f", b, e + 5))
            s = (start_m + spacing_m * k) % spline.length
            i = int(round(s / spline.length * len(spline.pos))) % len(spline.pos)
            t = spline.tangent[i].copy()
            t[1] = 0.0
            t /= np.linalg.norm(t)
            up = np.array([0.0, 1.0, 0.0])
            old_x, old_z = np.array(mat[0:3]), np.array(mat[8:11])
            x = np.cross(up, t)
            if np.dot(np.cross(up, old_z), old_x) < 0:  # keep the original handedness
                x = -x
            mat[0:3], mat[4:7], mat[8:11] = x.tolist(), up.tolist(), t.tolist()
            mat[12:15] = (spline.pos[i] + np.array([0.0, 0.5, 0.0])).tolist()
            out += struct.pack("<16f", *mat)
            pos = e + 5 + 64
            n_nodes += 1
    out += b[pos:]
    Path(dst).write_bytes(out)
    return n_nodes


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if len(argv) < 4:
        print(__doc__.strip())
        return 2

    src, dst, fast_lane = argv[1:4]
    offset = int(argv[4]) if len(argv) > 4 else 40
    start_m = float(argv[5]) if len(argv) > 5 else 30.0
    spacing = float(argv[6]) if len(argv) > 6 else 10.0

    # Import here so `setup_akina_pits.py` can reuse the helpers without
    # needing the project's src/ directory on sys.path first.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from acrl.spline import Spline

    sp = Spline.from_fast_lane(fast_lane)
    n_nodes = clone_pits(src, dst, sp, offset, start_m, spacing)
    print(
        f"wrote {dst}: {n_nodes} pits renamed +{offset}, "
        f"placed from {start_m:.0f} m every {spacing:.0f} m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
