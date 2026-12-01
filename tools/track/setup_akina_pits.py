"""Interactive setup for an ACRL run: track, car, tyres and car count.

Run it from the repo root:

    python tools/track/setup_akina_pits.py

It asks for the track/layout, the car, the tyre compound and how many AI cars
you want, then:

- patches that layout to enough pit boxes (whole copies of its pits kn5, so
  Akina goes 40 -> 80/120/160/200; it rounds the requested car count up);
- writes TRACK / LAYOUT / CAR_ID / TYRES / AI_CARS to
  tools/cm-mode/acrl-akina/settings.ini (the launcher reads these);
- writes session.cars and [spline] dump_path/fast_lane to both
  configs/akina_downhill*.toml files.

Every track file it changes is backed up to *.acrl-backup first, and the script
is idempotent: rerun it with a different layout or count and it rebuilds from
those backups.

Non-interactive use (CI, scripts):

    python tools/track/setup_akina_pits.py --yes --track pk_akina \
        --layout akina_downhill --car ks_toyota_ae86 --tyres Street --cars 199

Flags override the prompts; `--dry-run` prints the plan and changes nothing.
Close Assetto Corsa first. On a Steam install under Program Files, run the
shell as administrator if Windows refuses the writes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Sibling import works when run as a script (tools/track is sys.path[0]).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_extra_pits import clone_pits, count_pits  # noqa: E402

DEFAULT_AC = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa")
REPO_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = REPO_ROOT / "tools" / "cm-mode" / "acrl-akina" / "settings.ini"


# -- small helpers -----------------------------------------------------------


def _ask(label: str, default: str) -> str:
    suffix = f" [{default}]" if default not in ("", None) else ""
    answer = input(f"{label}{suffix}: ").strip()
    return answer or str(default)


def _ask_int(label: str, default: int) -> int:
    while True:
        raw = _ask(label, str(default))
        try:
            value = int(raw)
        except ValueError:
            print("  enter a positive integer.")
            continue
        if value > 0:
            return value
        print("  enter a positive integer.")


def _read_settings(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith(";"):
            continue
        m = re.match(r"^\s*([^=]+)=(.*)$", line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _read_with_backup(path: Path) -> tuple[str, Path]:
    """Return the pre-mod text and its backup path, creating the backup once."""
    backup = path.with_name(path.name + ".acrl-backup")
    if not backup.exists():
        if not path.exists():
            raise FileNotFoundError(f"not found: {path}")
        backup.write_bytes(path.read_bytes())
    return backup.read_text(encoding="utf-8-sig"), backup


def _eol(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


# -- track / layout / car discovery -----------------------------------------


def _discover_layouts(ac: Path, track: str) -> list[str]:
    track_dir = ac / "content" / "tracks" / track
    if not track_dir.exists():
        return []
    layouts = {
        ui.parent.name
        for ui in (track_dir / "ui").glob("*/ui_track.json")
        if (track_dir / ui.parent.name / "ai" / "fast_lane.ai").exists()
    }
    if not layouts:
        layouts = {ai.parent.parent.name for ai in track_dir.glob("*/ai/fast_lane.ai")}
    return sorted(layouts)


def _find_pits(track_dir: Path, layout: str) -> Path:
    candidates = sorted(
        p for p in track_dir.glob("pits_*.kn5")
        if not p.name.startswith("pits_acrl_extra")
    )
    if not candidates:
        raise SystemExit(f"no pits_*.kn5 in {track_dir}")
    # Akina: pits_down / pits_up / pits_2way match downhill / uphill / 2way.
    lowered = layout.lower()
    for path in candidates:
        stem = path.stem.lower().removeprefix("pits_")
        if stem and stem in lowered:
            return path
    for path in candidates:
        stem = path.stem.lower().removeprefix("pits_")
        if any(part == stem for part in lowered.split("_")):
            return path
    print(f"[setup] no pits file named like layout '{layout}'; using {candidates[0].name}")
    return candidates[0]


def _available_compounds(ac: Path, car: str) -> list[str]:
    car_dir = ac / "content" / "cars" / car
    tyres: str | None = None
    direct = car_dir / "data" / "tyres.ini"
    if direct.exists():
        tyres = direct.read_text(encoding="latin-1", errors="replace")
    elif (car_dir / "data.acd").exists():
        try:
            sys.path.insert(0, str(REPO_ROOT / "tools" / "acd"))
            from acd import unpack  # type: ignore

            files = unpack(car_dir / "data.acd", car)
            if "tyres.ini" in files:
                tyres = files["tyres.ini"].decode("latin-1", errors="replace")
        except Exception:
            return []
    if not tyres:
        return []
    names = []
    for m in re.finditer(
        r"^\[FRONT(?:_(\d+))?\][^\[]*?^NAME=(.+?)\s*$", tyres, re.M | re.S
    ):
        names.append(m.group(2).strip())
    return names


# -- patchers ----------------------------------------------------------------


SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
MODEL_RE = re.compile(r"^\s*\[MODEL_(\d+)\]\s*$")
FILE_RE = re.compile(r"^\s*FILE\s*=\s*(.+?)\s*$", re.IGNORECASE)


def _is_managed_file(name: str, layout: str) -> bool:
    if name.startswith(f"pits_acrl_extra_{layout}"):
        return True
    # The first version of this tool wrote layout-less files for downhill.
    if layout == "akina_downhill" and re.fullmatch(
        r"pits_acrl_extra(?:\.kn5|_\d+\.kn5)", name
    ):
        return True
    return False


def _strip_managed_models(text: str, layout: str) -> str:
    """Drop [MODEL_n] blocks that load this layout's generated pits files."""
    eol = _eol(text)
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not MODEL_RE.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not SECTION_RE.match(lines[j]):
            j += 1
        block = lines[i:j]
        managed = False
        for line in block:
            m = FILE_RE.match(line)
            if m and _is_managed_file(m.group(1).strip(), layout):
                managed = True
                break
        if not managed:
            out.extend(block)
        i = j
    return eol.join(out)


def _patch_models(
    path: Path, extra_files: list[str], layout: str, dry_run: bool
) -> list[str]:
    text, _backup = _read_with_backup(path)
    text = _strip_managed_models(text, layout)
    eol = _eol(text)

    indices = [int(m.group(1)) for m in re.finditer(r"(?m)^\s*\[MODEL_(\d+)\]\s*$", text)]
    next_index = max(indices, default=-1) + 1

    if text and not text.endswith(("\n", "\r")):
        text += eol
    for name in extra_files:
        text += (
            f"{eol}[MODEL_{next_index}]{eol}"
            f"FILE={name}{eol}"
            f"POSITION=0,0,0{eol}"
            f"ROTATION=0,0,0{eol}"
        )
        next_index += 1

    entries = [
        f"MODEL_{next_index - len(extra_files) + k} -> {name}"
        for k, name in enumerate(extra_files)
    ]
    if not dry_run:
        path.write_text(text, encoding="utf-8", newline="")
    return entries


def _patch_ui(path: Path, pits: int, dry_run: bool) -> None:
    text, _backup = _read_with_backup(path)
    data = json.loads(text)
    data["pitboxes"] = str(pits)
    if not dry_run:
        eol = _eol(text)
        body = json.dumps(data, indent=2, ensure_ascii=False).replace("\n", eol)
        path.write_text(body + eol, encoding="utf-8", newline="")


def _set_key(text: str, key: str, value: str) -> str:
    pattern = rf"(?m)^{re.escape(key)}\s*=.*$"
    line = f"{key}={value}"
    if re.search(pattern, text):
        return re.sub(pattern, lambda _m: line, text, count=1)
    section = re.search(r"(?m)^\[SETTINGS\]\s*$", text)
    if section:
        return text[: section.end()] + "\n" + line + text[section.end() :]
    if text and not text.endswith("\n"):
        text += "\n"
    return text + line + "\n"


def _patch_settings(path: Path, values: dict[str, str | None], dry_run: bool) -> None:
    text = path.read_text(encoding="utf-8-sig") if path.exists() else "[SETTINGS]\n"
    for key, value in values.items():
        if value is not None:
            text = _set_key(text, key, value)
    if not dry_run:
        path.write_text(text, encoding="utf-8")


def _set_spline(text: str, dump_path: str, fast_lane: str) -> str:
    dump_line = f'dump_path = "{dump_path}"'
    fast_line = f'fast_lane = "{fast_lane}"'
    if re.search(r"(?m)^dump_path\s*=", text):
        text = re.sub(r"(?m)^dump_path\s*=.*$", lambda _m: dump_line, text, count=1)
    else:
        text = re.sub(
            r"(?m)^(\[spline\]\s*)$",
            lambda m: m.group(1) + "\n" + dump_line,
            text,
            count=1,
        )
    if re.search(r"(?m)^fast_lane\s*=", text):
        text = re.sub(r"(?m)^fast_lane\s*=.*$", lambda _m: fast_line, text, count=1)
    else:
        text = re.sub(
            r"(?m)^(dump_path\s*=.*)$",
            lambda m: m.group(1) + "\n" + fast_line,
            text,
            count=1,
        )
    return text


def _patch_configs(
    cars: int,
    pits: int,
    dump_path: str,
    fast_lane: str,
    dry_run: bool,
) -> list[str]:
    changed: list[str] = []
    car_list = "[" + ",".join(str(i) for i in range(1, cars + 1)) + "]"
    comment = (
        f"   # {cars} AI: needs {pits} pit boxes "
        "(tools/track/setup_akina_pits.py)"
    )
    for path in sorted((REPO_ROOT / "configs").glob("akina_downhill*.toml")):
        text = path.read_text(encoding="utf-8")
        text, n = re.subn(
            r"(?m)^cars\s*=\s*\[[^\]]*\].*$",
            lambda _m: f"cars = {car_list}{comment}",
            text,
            count=1,
        )
        if n == 0:
            raise SystemExit(f"no 'cars = [...]' line in {path}")
        text = _set_spline(text, dump_path, fast_lane)
        if not dry_run:
            path.write_text(text, encoding="utf-8", newline="")
        changed.append(str(path.relative_to(REPO_ROOT)))
    return changed


# -- main --------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="setup_akina_pits.py",
        description="Ask for track/car/tyres/car count, then patch the track and configs.",
    )
    p.add_argument("--ac", default=None, help=f"Assetto Corsa install (default: {DEFAULT_AC})")
    p.add_argument("--track", default=None, help="track folder name, e.g. pk_akina")
    p.add_argument("--layout", default=None, help="layout folder name, e.g. akina_downhill")
    p.add_argument("--car", default=None, help="car folder name, e.g. ks_toyota_ae86")
    p.add_argument("--tyres", default=None, help="tyre compound name, e.g. Street")
    p.add_argument("--cars", type=int, default=None, help="AI cars (player is extra)")
    p.add_argument("--pits", type=int, default=None,
                   help="total pit boxes; default: round the car count up to a whole pits file")
    p.add_argument("--src-pits", default=None,
                   help="pits kn5 to clone, relative to the track folder")
    p.add_argument("--start-m", type=float, default=30.0,
                   help="where the first extra pit is placed along the AI line")
    p.add_argument("--spacing-m", type=float, default=10.0,
                   help="metres between extra pits (auto-reduced to fit the track)")
    p.add_argument("--yes", action="store_true", help="do not prompt; use flags/settings")
    p.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    return p


def _cleanup_stale_pits(
    track_dir: Path,
    prefix: str,
    layout: str,
    extra_files: list[str],
    dry_run: bool,
) -> list[Path]:
    """Remove extra pit KN5 files no longer referenced by the current setup."""
    managed = set(track_dir.glob(f"{prefix}*.kn5"))
    if layout == "akina_downhill":
        # Clean up files written by the pre-interactive version of this tool.
        legacy = track_dir / "pits_acrl_extra.kn5"
        if legacy.exists():
            managed.add(legacy)
        managed |= set(track_dir.glob("pits_acrl_extra_[0-9]*.kn5"))
    stale = sorted(managed - {track_dir / name for name in extra_files})
    for path in stale:
        if not dry_run:
            path.unlink(missing_ok=True)
        print(f"  removed stale {path.name}")
    return stale


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    settings = _read_settings(SETTINGS_PATH)
    ac_value = args.ac or settings.get("AC_PATH") or os.environ.get("AC_PATH")
    ac = Path(ac_value).expanduser() if ac_value else DEFAULT_AC
    try:
        ac = ac.resolve()
    except OSError:
        pass
    if not ac.exists():
        raise SystemExit(f"Assetto Corsa not found at {ac}; pass --ac <folder>.")

    interactive = not args.yes and sys.stdin.isatty()
    if not interactive and not args.yes:
        print("[setup] stdin is not a terminal; using flags/settings defaults.")

    # --- track / layout -----------------------------------------------------
    track = args.track or settings.get("TRACK") or "pk_akina"
    if interactive:
        track = _ask("Track", track)
    layouts = _discover_layouts(ac, track)
    if not layouts:
        raise SystemExit(
            f"no layouts with ai/fast_lane.ai under {ac / 'content' / 'tracks' / track}"
        )

    default_layout = args.layout or settings.get("LAYOUT") or "akina_downhill"
    if default_layout not in layouts:
        default_layout = layouts[0]
    if interactive and len(layouts) > 1:
        print(f"  layouts: {', '.join(layouts)}")
    layout = _ask("Layout", default_layout) if interactive else default_layout
    if layout not in layouts:
        raise SystemExit(f"layout '{layout}' not found; choose one of: {', '.join(layouts)}")

    # --- car / tyres --------------------------------------------------------
    car = args.car or settings.get("CAR_ID") or "ks_toyota_ae86"
    if interactive:
        car = _ask("Car", car)
    if not (ac / "content" / "cars" / car).exists():
        raise SystemExit(f"car '{car}' not found under {ac / 'content' / 'cars'}")

    compounds = _available_compounds(ac, car)
    default_tyre = args.tyres or settings.get("TYRES") or (
        compounds[0] if compounds else "Street"
    )
    if interactive and compounds:
        print(f"  compounds: {', '.join(compounds)}")
    tyre = _ask("Tyres", default_tyre) if interactive else default_tyre
    if compounds and not any(c.lower() == tyre.lower() for c in compounds):
        raise SystemExit(
            f"tyre '{tyre}' not found for {car}; choose one of: {', '.join(compounds)}"
        )

    # --- cars / pits --------------------------------------------------------
    default_ai = (
        args.cars
        if args.cars is not None
        else (args.pits - 1 if args.pits is not None else int(settings.get("AI_CARS", "199")))
    )
    ai_cars = _ask_int("AI cars (player is extra)", default_ai) if interactive else int(default_ai)
    if ai_cars < 1:
        raise SystemExit("AI cars must be at least 1.")

    track_dir = ac / "content" / "tracks" / track
    src = (
        track_dir / args.src_pits
        if args.src_pits
        else _find_pits(track_dir, layout)
    )
    if not src.exists():
        raise SystemExit(f"pits file not found: {src}")
    fast_lane = track_dir / layout / "ai" / "fast_lane.ai"
    models = track_dir / f"models_{layout}.ini"
    ui = track_dir / "ui" / layout / "ui_track.json"
    for path in (fast_lane, models, ui):
        if not path.exists():
            raise SystemExit(f"not found: {path}")

    base = count_pits(src)
    total_cars = ai_cars + 1
    if args.pits is not None:
        pits = int(args.pits)
        if pits < total_cars:
            raise SystemExit(f"--pits {pits} is too small for {total_cars} cars.")
        if (pits - base) % base:
            raise SystemExit(
                f"{src.name} holds {base} pits; --pits must be {base}, {base * 2}, "
                f"{base * 3}, ... (or omit --pits and the tool rounds up)."
            )
    else:
        pits = ((total_cars + base - 1) // base) * base
        pits = max(pits, base)
        if pits != total_cars:
            print(
                f"[setup] {total_cars} cars -> {pits} pit boxes "
                f"(whole files of {base}); {pits - total_cars} spare."
            )

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from acrl.spline import Spline

    spline = Spline.from_fast_lane(str(fast_lane))
    chunks = (pits - base) // base
    span = chunks * base
    max_spacing = max(5.0, (spline.length - args.start_m - 5.0) / max(1, span - 1))
    if chunks and max_spacing < args.spacing_m:
        print(
            f"[setup] {track}/{layout} is {spline.length:.0f} m; reducing pit "
            f"spacing from {args.spacing_m:.0f} m to {max_spacing:.1f} m."
        )
    spacing = min(args.spacing_m, max_spacing) if chunks else args.spacing_m

    print()
    print(f"[setup] track : {track} / {layout}")
    print(f"[setup] car   : {car} ({tyre})")
    print(f"[setup] cars  : {ai_cars} AI + you = {total_cars} ({pits} pit boxes)")
    print(f"[setup] pits  : {src.name} -> {pits}")
    print(f"[setup] dry run: {args.dry_run}")

    # --- pit files ----------------------------------------------------------
    prefix = f"pits_acrl_extra_{layout}"
    extra_files: list[str] = []
    for c in range(chunks):
        name = f"{prefix}.kn5" if c == 0 else f"{prefix}_{c + 1}.kn5"
        dst = track_dir / name
        offset = base + c * base
        start = args.start_m + c * base * spacing
        if args.dry_run:
            print(
                f"  would write {name}: AC_PIT_{offset}..{offset + base - 1}, "
                f"from {start:.0f} m every {spacing:.1f} m"
            )
        else:
            n = clone_pits(src, dst, spline, offset=offset, start_m=start, spacing_m=spacing)
            print(
                f"  wrote {name}: {n} pits -> AC_PIT_{offset}..{offset + n - 1}, "
                f"from {start:.0f} m every {spacing:.1f} m"
            )
        extra_files.append(name)

    _cleanup_stale_pits(track_dir, prefix, layout, extra_files, args.dry_run)

    # --- track + run config -------------------------------------------------
    entries = _patch_models(models, extra_files, layout, args.dry_run)
    _patch_ui(ui, pits, args.dry_run)

    dump_path = (
        f"spline/{layout}.csv" if track == "pk_akina" else f"spline/{track}_{layout}.csv"
    )
    changed = _patch_configs(
        ai_cars, pits, dump_path, fast_lane.as_posix(), args.dry_run
    )
    _patch_settings(
        SETTINGS_PATH,
        {
            "TRACK": track,
            "LAYOUT": layout,
            "CAR_ID": car,
            "TYRES": tyre,
            "AI_CARS": str(ai_cars),
            "AC_PATH": str(ac),
        },
        args.dry_run,
    )

    print(f"[setup] pitboxes = {pits}")
    if entries:
        print("[setup] model entries: " + ", ".join(entries))
    print(
        f"[setup] backups: {models.name}.acrl-backup, {ui.name}.acrl-backup"
    )
    print(f"[setup] configs: {', '.join(changed)}")
    print(f"[setup] settings: {SETTINGS_PATH.relative_to(REPO_ROOT)}")
    if not args.dry_run:
        print("[setup] done. Start a session with Start-ACRL-Akina.cmd (or the CUDA cmd).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
