"""Track centreline geometry.

AiLoop dumps the AI spline once per session to a CSV:

    spline_pos,x,y,z,left,right

one row per ~1 m, uniformly spaced in spline progress. This module turns that
into the geometric features the policy consumes: lateral offset, heading error,
signed curvature, track width and lookahead curvature.

Conventions (AC is right-handed, +Y up):
  * tangent   = unit vector along increasing spline position
  * right     = normalize(cross(up, tangent))
  * lateral   > 0 when the car is right of the centreline
  * heading   > 0 when the car points right of the tangent
  * curvature > 0 for a right-hand corner
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)


@dataclass
class Spline:
    pos: np.ndarray  # (N, 3) float64, world metres
    s: np.ndarray  # (N,) metres along the centreline, uniform
    left: np.ndarray  # (N,) half-width to the left, metres
    right: np.ndarray  # (N,) half-width to the right, metres
    length: float
    tangent: np.ndarray  # (N, 3)
    right_vec: np.ndarray  # (N, 3)
    curvature: np.ndarray  # (N,) 1/m, signed

    def __post_init__(self) -> None:
        # Python-list copies for the per-car hot path in project() and env step().
        self._pos_l = self.pos.tolist()
        self._tan_l = self.tangent.tolist()
        self._right_l = self.right_vec.tolist()
        self._curv_l = self.curvature.tolist()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_arrays(cls, pos, left, right, length=None) -> "Spline":
        pos = np.asarray(pos, dtype=np.float64)
        n = len(pos)
        if n < 3:
            raise ValueError("spline needs at least 3 points")

        seg = np.diff(pos, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        if length is None:
            length = float(seg_len.sum())
        s = np.arange(n, dtype=np.float64) * (length / n)

        tangent = np.empty_like(pos)
        tangent[:-1] = seg
        tangent[-1] = seg[-1]
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        norm[norm < 1e-9] = 1.0
        tangent /= norm

        right_vec = np.cross(UP, tangent)
        rn = np.linalg.norm(right_vec, axis=1, keepdims=True)
        rn[rn < 1e-9] = 1.0
        right_vec /= rn

        # Signed curvature from the turn rate of the tangent.
        dtheta = np.empty(n, dtype=np.float64)
        cross_y = np.cross(tangent[:-1], tangent[1:]) @ UP
        dot = np.einsum("ij,ij->i", tangent[:-1], tangent[1:])
        dtheta[:-1] = np.arctan2(cross_y, dot)
        dtheta[-1] = dtheta[-2]
        ds = np.maximum(seg_len, 1e-6)
        curvature = np.empty(n, dtype=np.float64)
        curvature[:-1] = dtheta[:-1] / ds
        curvature[-1] = curvature[-2]

        return cls(
            pos=pos,
            s=s,
            left=np.asarray(left, dtype=np.float64),
            right=np.asarray(right, dtype=np.float64),
            length=float(length),
            tangent=tangent,
            right_vec=right_vec,
            curvature=curvature,
        )

    @classmethod
    def load(cls, path: str) -> "Spline":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"spline dump not found: {path}\n"
                "Open the AI Loop app once in Assetto Corsa; it writes this file "
                "automatically at session start."
            )
        rows = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("spline_pos"):
                    continue
                parts = line.split(",")
                if len(parts) < 6:
                    continue
                rows.append([float(v) for v in parts[:6]])
        if len(rows) < 3:
            raise ValueError(f"spline dump has only {len(rows)} usable rows: {path}")
        arr = np.asarray(rows, dtype=np.float64)
        # Samples are uniform in progress; total length comes from the geometry
        # (the closing segment back to sample 0 is not in the dump, so add it).
        pos = arr[:, 1:4]
        closing = float(np.linalg.norm(pos[0] - pos[-1]))
        step = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).mean())
        length = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) + min(closing, step)
        return cls.from_arrays(pos, arr[:, 4], arr[:, 5], length=length)

    @classmethod
    def from_fast_lane(cls, path: str, min_side_m: float = 1.5) -> "Spline":
        """Read a track's ai/fast_lane.ai (AC AI spline, version 7).

        Layout: int32 version, count, lap_time, sample_count; count x
        {float3 pos, float length, int32 id}; int32 extra_count; extra_count x
        18 floats where [5] and [6] are the left/right track half-widths.
        """
        import struct

        with open(path, "rb") as fh:
            b = fh.read()
        version, n = struct.unpack_from("<2i", b, 0)
        if version != 7 or n < 3:
            raise ValueError(f"unsupported fast_lane.ai (version {version}, {n} points): {path}")
        pts = np.frombuffer(
            b, dtype=np.dtype([("p", "<3f4"), ("len", "<f4"), ("id", "<i4")]), count=n, offset=16
        )
        off = 16 + 20 * n
        (ne,) = struct.unpack_from("<i", b, off)
        ex = np.frombuffer(b, dtype="<f4", count=ne * 18, offset=off + 4).reshape(ne, 18)
        pos = pts["p"].astype(np.float64)
        dist = pts["len"].astype(np.float64)
        left = np.maximum(ex[:n, 5].astype(np.float64), min_side_m)
        right = np.maximum(ex[:n, 6].astype(np.float64), min_side_m)
        # Point-to-point layouts (Akina downhill) do not close back to the
        # start, so only add one mean step past the last sample.
        length = float(dist[-1] + dist[-1] / (n - 1))
        # Resample to uniform progress, ~1 m spacing (from_arrays assumes uniform s).
        m = max(500, int(length))
        s_new = np.arange(m) * (length / m)
        pos_u = np.stack([np.interp(s_new, dist, pos[:, k]) for k in range(3)], axis=1)
        return cls.from_arrays(
            pos_u, np.interp(s_new, dist, left), np.interp(s_new, dist, right), length=length
        )

    def save_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        n = len(self.pos)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# length_m={self.length:.2f}\nspline_pos,x,y,z,left,right\n")
            for i in range(n):
                x, y, z = self.pos[i]
                fh.write(f"{i / n:.6f},{x:.3f},{y:.3f},{z:.3f},{self.left[i]:.3f},{self.right[i]:.3f}\n")

    @classmethod
    def synthetic(cls, length: float = 8500.0, n: int | None = None, seed: int = 7) -> "Spline":
        """A winding mountain-ish road, for mock runs and tests."""
        if n is None:
            n = int(length)
        s = np.linspace(0.0, length, n, endpoint=False)
        # Sum of sines gives smoothly varying curvature in both directions.
        heading = (
            0.9 * np.sin(s / 260.0)
            + 0.5 * np.sin(s / 97.0 + 1.3)
            + 0.25 * np.sin(s / 41.0 + 2.1)
        )
        # Elevation: gentle descent, like a downhill pass.
        y = -0.06 * s + 3.0 * np.sin(s / 310.0)
        x = np.cumsum(np.sin(heading)) * (s[1] - s[0])
        z = np.cumsum(np.cos(heading)) * (s[1] - s[0])
        pos = np.stack([x, y, z], axis=1)
        rng = np.random.default_rng(seed)
        width = 4.0 + 0.8 * np.sin(s / 130.0) + rng.normal(0.0, 0.15, size=n)
        left = np.clip(width + 0.3 * np.sin(s / 53.0), 2.0, 7.0)
        right = np.clip(width - 0.3 * np.sin(s / 53.0), 2.0, 7.0)
        return cls.from_arrays(pos, left, right, length=length)

    # -- queries ------------------------------------------------------------

    def _index(self, spline_pos: float) -> int:
        i = int(round(float(spline_pos) * len(self.pos))) % len(self.pos)
        return i

    def progress_m(self, spline_pos: float) -> float:
        return float(spline_pos) * self.length

    def tangent_at(self, spline_pos: float) -> np.ndarray:
        return self.tangent[self._index(spline_pos)]

    def width_at(self, spline_pos: float) -> tuple[float, float]:
        i = self._index(spline_pos)
        return float(self.left[i]), float(self.right[i])

    def curvature_at(self, spline_pos: float, distance_m: float = 0.0) -> float:
        p = float(spline_pos) + distance_m / max(self.length, 1e-6)
        return float(self.curvature[self._index(p)])

    def curvature_ahead(self, spline_pos: float, distances) -> np.ndarray:
        out = np.empty(len(distances), dtype=np.float64)
        for k, d in enumerate(distances):
            out[k] = self.curvature_at(spline_pos, d)
        return out

    def project(self, world_pos, look, spline_pos: float) -> tuple[float, float]:
        """Lateral offset and heading error of a car.

        Uses the car's own reported spline position to pick the reference frame,
        so it stays correct even when the car is far off the racing line.
        """
        # Plain-float maths: this runs 39 x 60 times a second on the control
        # thread, and numpy's per-call overhead on 3-vectors (np.cross alone
        # was a third of the tick) starves the learner thread of the GIL.
        i = self._index(spline_pos)
        cx, cy, cz = self._pos_l[i]
        rx, ry, rz = self._right_l[i]
        tx, ty, tz = self._tan_l[i]
        px, py, pz = (float(v) for v in world_pos)
        lateral = (px - cx) * rx + (py - cy) * ry + (pz - cz) * rz

        fx, fy, fz = (float(v) for v in look)
        n = math.sqrt(fx * fx + fy * fy + fz * fz)
        if n < 1e-6:
            return lateral, 0.0
        fx, fy, fz = fx / n, fy / n, fz / n
        # (t x f) . UP with UP = (0, 1, 0)
        heading = math.atan2(tz * fx - tx * fz, tx * fx + ty * fy + tz * fz)
        return lateral, heading

    def sample_world(self, spline_pos: float) -> tuple[np.ndarray, np.ndarray]:
        i = self._index(spline_pos)
        return self.pos[i].copy(), self.tangent[i].copy()

    def tangent_speed(self, world_vel, spline_pos: float) -> float:
        """Signed speed (m/s) along the track tangent at `spline_pos`."""
        i = self._index(spline_pos)
        tx, ty, tz = self._tan_l[i]
        vx, vy, vz = float(world_vel.x), float(world_vel.y), float(world_vel.z)
        return vx * tx + vy * ty + vz * tz

    def max_curvature_ahead(self, spline_pos: float, distances) -> float:
        """Maximum |curvature| (1/m) over the lookahead `distances`."""
        n = len(self._curv_l)
        inv_len = 1.0 / max(self.length, 1e-6)
        best = 0.0
        sp = float(spline_pos)
        for d in distances:
            i = int(round((sp + d * inv_len) * n)) % n
            c = abs(self._curv_l[i])
            if c > best:
                best = c
        return best

    def find_corners(
        self,
        *,
        min_curv: float = 0.012,
        min_separation_m: float = 80.0,
        smooth_window: int = 15,
        lo_m: float = 0.0,
        hi_m: float | None = None,
    ) -> np.ndarray:
        """Return apex distances (m) of sharp corners along the spline."""
        n = len(self.curvature)
        if n < 5:
            return np.empty(0, dtype=np.float64)
        hi = self.length if hi_m is None else float(hi_m)
        w = max(1, int(smooth_window))
        kernel = np.ones(w, dtype=np.float64) / w
        abs_c = np.convolve(np.abs(self.curvature), kernel, mode="same")

        # Collect local maxima inside [lo_m, hi].
        candidates: list[tuple[float, float]] = []
        for idx in range(1, n - 1):
            s_m = float(self.s[idx])
            if s_m < lo_m or s_m > hi:
                continue
            val = float(abs_c[idx])
            if val >= abs_c[idx - 1] and val >= abs_c[idx + 1]:
                candidates.append((val, s_m))

        # Greedy non-maximum suppression by track distance (sharpest corners first).
        candidates.sort(key=lambda item: item[0], reverse=True)
        above = [item for item in candidates if item[0] >= min_curv]
        pool = above if above else candidates
        chosen: list[float] = []
        for _val, s_m in pool:
            if all(abs(s_m - prev) >= min_separation_m for prev in chosen):
                chosen.append(s_m)
                if not above and len(chosen) >= 5:
                    break
        return np.sort(np.asarray(chosen, dtype=np.float64))

    def __len__(self) -> int:
        return len(self.pos)
