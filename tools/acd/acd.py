"""Minimal Assetto Corsa data.acd reader (unpack only)."""
import struct
import sys
from pathlib import Path


def _tdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def acd_key(folder: str) -> str:
    s = [ord(c) for c in folder]
    n = len(s)
    k = [sum(s)]
    f = 0
    for i in range(0, n - 1, 2):
        f = f * s[i] - s[i + 1]
    k.append(f)
    f = 0
    for i in range(1, n - 3, 3):
        f = _tdiv(f * s[i], s[i + 1] + 27) - 27 - s[i - 1]
    k.append(f)
    f = 0x1683
    for i in range(1, n):
        f -= s[i]
    k.append(f)
    f = 0x42
    for i in range(1, n - 4, 4):
        f = (s[i] + 15) * f * (s[i - 1] + 15) + 22
    k.append(f)
    f = 0x65
    for i in range(0, n - 2, 2):
        f -= s[i]
    k.append(f)
    f = 0xAB
    for i in range(0, n - 2, 2):
        f = f - _tdiv(f, s[i]) * s[i]  # C# remainder (sign of dividend)
    k.append(f)
    f = 0xAB
    for i in range(0, n - 1):
        f = _tdiv(f, s[i]) + s[i + 1]
    k.append(f)
    return "-".join(str(x & 0xFF) for x in k)


def unpack(acd: Path, folder: str) -> dict[str, bytes]:
    b = acd.read_bytes()
    key = acd_key(folder).encode()
    o = 8 if struct.unpack_from("<i", b, 0)[0] < 0 else 0
    out = {}
    while o < len(b):
        (nl,) = struct.unpack_from("<i", b, o); o += 4
        name = b[o:o + nl].decode(); o += nl
        (dl,) = struct.unpack_from("<i", b, o); o += 4
        raw = struct.unpack_from(f"<{dl}i", b, o); o += dl * 4
        out[name] = bytes((v - key[i % len(key)]) & 0xFF for i, v in enumerate(raw))
    return out


if __name__ == "__main__":
    car_dir = Path(sys.argv[1])
    files = unpack(car_dir / "data.acd", car_dir.name)
    if len(sys.argv) > 2:
        sys.stdout.write(files[sys.argv[2]].decode("latin-1"))
    else:
        print("\n".join(sorted(files)))
