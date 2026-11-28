"""Read the `ai_recorder` Lua app's CSV logs into imitation-learning data.

The recorder writes one row per car per physics tick at 50 Hz:

    t,car,lap,spline,x,y,z,vx,vy,vz,speed,steer,gas,brake,gear,rpm,pit

`speed` is km/h, `steer` is steering-wheel degrees and the rest is world-space.
Rows are grouped into contiguous laps per car; a lap break, a `pit` flag or a
spline jump starts a new segment so the observations never straddle a teleport.

The recorder does not log wheel loads or slip, so the BC observation is the
"recording" subset built by `obs.obs_from_recording`. Those slots are zero and
the RL fine-tune stage learns them. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from . import obs as obs_mod
from .spline import Spline

COLUMNS = (
    "t", "car", "lap", "spline", "x", "y", "z", "vx", "vy", "vz",
    "speed", "steer", "gas", "brake", "gear", "rpm", "pit",
)


@dataclass
class ImitationSet:
    obs: np.ndarray  # (N, OBS_DIM) float32
    action: np.ndarray  # (N, 3) float32, steer/throttle/brake in [-1,1]/[0,1]
    weight: np.ndarray  # (N,) float32, 0 for frames that should be ignored
    segments: int = 0
    rows: int = 0

    def __len__(self) -> int:
        return len(self.obs)


def _read_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return rows
        header = [h.strip().lower() for h in header]
        missing = [c for c in COLUMNS if c not in header and c != "pit"]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}; got {header}")
        idx = {name: header.index(name) for name in header if name in COLUMNS}
        for raw in reader:
            if not raw or len(raw) < len(header):
                continue
            try:
                rec = {name: float(raw[i]) for name, i in idx.items()}
            except ValueError:
                continue
            rows.append(rec)
    return rows


def _segments(rows: list[dict], jump_m: float, spline_len: float) -> Iterable[list[dict]]:
    """Split a per-car row list into contiguous laps."""
    cur: list[dict] = []
    last_t = None
    last_lap = None
    last_s = None
    for row in rows:
        if row.get("pit", 0.0) > 0.5:
            if cur:
                yield cur
            cur = []
            last_t = last_lap = last_s = None
            continue
        # A time gap means the recorder skipped frames (menu, reset, ...).
        if last_t is not None and (row["t"] - last_t) > 0.5:
            if cur:
                yield cur
            cur = []
        # A spline jump means a teleport or a new lap.
        if last_s is not None and abs(row["spline"] - last_s) * spline_len > jump_m:
            if cur:
                yield cur
            cur = []
        if last_lap is not None and row["lap"] != last_lap:
            if cur:
                yield cur
            cur = []
        cur.append(row)
        last_t, last_lap, last_s = row["t"], row["lap"], row["spline"]
    if cur:
        yield cur


def load(
    paths: Iterable[str | Path],
    spline: Spline,
    *,
    finish_point: float = 0.995,
    steer_lock_deg: float = obs_mod.DEFAULT_STEER_LOCK_DEG,
    min_segment_rows: int = 50,
    jump_m: float = 250.0,
) -> ImitationSet:
    """Build (observation, action) pairs from one or more recorder CSVs."""
    finish_s = finish_point * spline.length
    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    n_segments = 0
    n_rows = 0

    for path in paths:
        path = Path(path)
        rows = _read_csv(path)
        if not rows:
            continue
        n_rows += len(rows)
        by_car: dict[int, list[dict]] = {}
        for row in rows:
            by_car.setdefault(int(row["car"]), []).append(row)
        for car_rows in by_car.values():
            car_rows.sort(key=lambda r: r["t"])
            for seg in _segments(car_rows, jump_m, spline.length):
                if len(seg) < min_segment_rows:
                    continue
                n_segments += 1
                prev = np.zeros(3, dtype=np.float32)
                for k, row in enumerate(seg):
                    nxt = seg[k + 1] if k + 1 < len(seg) else None
                    o = obs_mod.obs_from_recording(
                        row,
                        spline,
                        prev,
                        finish_s,
                        next_row=nxt,
                        steer_lock_deg=steer_lock_deg,
                    )
                    a = np.array(
                        [
                            np.clip(float(row["steer"]) / max(steer_lock_deg, 1.0), -1.0, 1.0),
                            np.clip(float(row["gas"]), 0.0, 1.0),
                            np.clip(float(row["brake"]), 0.0, 1.0),
                        ],
                        dtype=np.float32,
                    )
                    # Ignore frames with no speed (grid, pits, spin-outs).
                    w = 1.0 if float(row["speed"]) > 3.0 else 0.0
                    all_obs.append(o)
                    all_act.append(a)
                    all_w.append(np.float32(w))
                    prev = a

    if not all_obs:
        raise ValueError(
            "no usable rows; check that the recorder wrote lap data and that "
            "`spline/` matches the track"
        )
    return ImitationSet(
        obs=np.stack(all_obs).astype(np.float32),
        action=np.stack(all_act).astype(np.float32),
        weight=np.stack(all_w).astype(np.float32),
        segments=n_segments,
        rows=n_rows,
    )


def find_recordings(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.glob("*.csv") if p.is_file())
