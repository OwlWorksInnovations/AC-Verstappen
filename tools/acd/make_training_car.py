"""Create a training-only copy of an AC car with a forced default tyre compound.

    python tools/acd/make_training_car.py <ac_root> <car_id> <compound_name>

Writes content/cars/<car_id>_acrl/: model/skin/sound files are hard-linked
(no extra disk space), data.acd is unpacked into data/ with
[COMPOUND_DEFAULT] INDEX set to the requested compound. AI cars always use the
default compound, so every AI in the session runs those tyres. The original
car is not modified, so online checksums for it are unaffected.
"""
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acd import unpack  # noqa: E402


def link_tree(src: Path, dst: Path) -> None:
    for root, _dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            s, d = Path(root) / f, dst / rel / f
            if d.exists():
                continue
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


def main() -> int:
    ac_root, car_id, compound = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    src = ac_root / "content" / "cars" / car_id
    dst = ac_root / "content" / "cars" / f"{car_id}_acrl"
    if (src / "data.acd").exists():
        files = unpack(src / "data.acd", car_id)
    elif (src / "data").exists():
        # Unpacked/mod cars ship a data/ directory instead of data.acd.
        data_dir = src / "data"
        files = {
            p.relative_to(data_dir).as_posix(): p.read_bytes()
            for p in data_dir.rglob("*")
            if p.is_file()
        }
    else:
        print(f"{car_id}: no data.acd or data/ directory", file=sys.stderr)
        return 1
    if "tyres.ini" not in files:
        print(f"{car_id}: no tyres.ini in the car data", file=sys.stderr)
        return 1
    tyres = files["tyres.ini"].decode("latin-1")

    # Map compound index -> name from [FRONT], [FRONT_1], ...
    names = {}
    for m in re.finditer(r"^\[FRONT(?:_(\d+))?\][^\[]*?^NAME=(.+?)\s*$", tyres, re.M | re.S):
        names[int(m.group(1) or 0)] = m.group(2)
    match = [i for i, n in names.items() if n.lower() == compound.lower()]
    if not match:
        print(f"compound '{compound}' not found; have {names}", file=sys.stderr)
        return 1
    idx = match[0]
    # Keep ONLY the chosen compound: AC/CSP can still hand AI cars other
    # compounds (tyre hints, per-car picks), so a default alone is not enough.
    # Sections are [FRONT]/[REAR]/[THERMAL_FRONT]/[THERMAL_REAR] for index 0
    # and the same with a _N suffix for index N.
    tyre_sec = re.compile(r"^(FRONT|REAR|THERMAL_FRONT|THERMAL_REAR)(?:_(\d+))?$")
    out, keep = [], True
    for line in tyres.splitlines():
        m = re.match(r"^\[([^\]]+)\]", line.strip())
        if m:
            t = tyre_sec.match(m.group(1))
            if t:
                keep = int(t.group(2) or 0) == idx
                if keep:
                    line = f"[{t.group(1)}]"
            else:
                keep = True
        if keep:
            out.append(line)
    tyres = "\n".join(out) + "\n"
    tyres = re.sub(r"(\[COMPOUND_DEFAULT\][^\[]*?INDEX=)\d+", r"\g<1>0", tyres, count=1, flags=re.S)
    files["tyres.ini"] = tyres.encode("latin-1")

    for item in src.iterdir():
        if item.name in ("data.acd", "data"):
            continue
        if item.is_dir():
            link_tree(item, dst / item.name)
        elif not (dst / item.name).exists():
            dst.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, dst / item.name)
            except OSError:
                shutil.copy2(item, dst / item.name)

    data = dst / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    for name, blob in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_bytes(blob)

    # Sound: Kunos cars resolve events by folder name through the global
    # content/sfx/GUIDs.txt. Without a mapping the clone has no sound objects
    # and CSP can crash dereferencing them. Standard clone recipe: rename the
    # bank and ship a local GUIDs.txt with the same GUIDs under the new name.
    new_id = dst.name
    sfx = dst / "sfx"
    old_bank = sfx / f"{car_id}.bank"
    if old_bank.exists():
        new_bank = sfx / f"{new_id}.bank"
        if new_bank.exists():
            new_bank.unlink()
        old_bank.rename(new_bank)
    guids = ac_root / "content" / "sfx" / "GUIDs.txt"
    if guids.exists() and sfx.exists():
        lines = []
        for line in guids.read_text(encoding="utf-8", errors="replace").splitlines():
            if f"event:/cars/{car_id}/" in line:
                lines.append(line.replace(f"event:/cars/{car_id}/", f"event:/cars/{new_id}/"))
            elif line.rstrip().endswith(f"bank:/{car_id}"):
                lines.append(line.replace(f"bank:/{car_id}", f"bank:/{new_id}"))
        (sfx / "GUIDs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Rename in the UI so it is obvious in CM/AC which car this is.
    ui = dst / "ui" / "ui_car.json"
    if ui.exists():
        txt = ui.read_bytes().decode("utf-8-sig", errors="replace")
        txt = re.sub(r'("name"\s*:\s*")([^"]*)"', r'\1\2 (ACRL training)"', txt, count=1)
        ui.unlink()  # break the hard link before writing
        ui.write_text(txt, encoding="utf-8")

    print(f"{dst.name}: default tyres -> [{idx}] {names[idx]} (was {names.get(0)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
