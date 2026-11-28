"""acrl - a GT Sophy style driver for Assetto Corsa.

The agent drives an AE86 down Akina by writing control inputs into CSP's Custom
AI shared memory and reading the simulator state back out of it. No game files
are patched and no input injection is used.

Quick start (no game required):

    python -m acrl mock --cars 8 --steps 20000

Against a live session:

    python -m acrl probe --cars 39
    python -m acrl drive --cars 39 --checkpoint runs/bc/best.pt
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
