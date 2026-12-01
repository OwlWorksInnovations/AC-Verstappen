# CUDA laptop branch (`cuda-3050`)

This branch keeps the same policy, reward and crash-focused curriculum as `main`,
but runs the learner on an NVIDIA RTX 3050 and uses the laptop's 32 GB of system
RAM for a bigger replay buffer.

## Files

- `configs/akina_downhill_cuda.toml`
  - `device = "cuda"` — fails fast if PyTorch has no CUDA support.
  - `batch_size = 1024` (up from 512) — the GPU has no problem with the larger batch.
  - `buffer_size = 2_000_000` (up from 1M) — about 730 MB of **system RAM**, not VRAM.
  - `run_dir = "runs/sac-cuda"` — separate checkpoint/buffer/log from the CPU run.
  - Network (`256x256`, 32 quantiles) and `updates_per_step = 0.4` are unchanged
    deliberately: the 3050 has limited VRAM, and a higher update cadence
    previously diverged the critic.
- `Start-ACRL-Akina-CUDA.cmd` — same launcher as the normal one, with `-Config`
  pointing at the CUDA config.

## Setup

Install a CUDA-enabled PyTorch build in the venv, then the normal requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q
```

The last check should print `True` and something like `NVIDIA GeForce RTX 3050
Laptop GPU`. If it prints `False`, the trainer will refuse to start with this
config; either install the CUDA wheel or switch `device` back to `"auto"`.

## Daily use

Double-click `Start-ACRL-Akina-CUDA.cmd`. The first trainer log line should
include `device cuda`, and runs are written to `runs/sac-cuda/`. Nothing is
shared with the CPU run in `runs/sac/`, so you can switch between branches
without reloading another machine's replay buffer.

Do not copy a CPU `buffer.npz` into `runs/sac-cuda/`: replay data from a
different reward/device setup should not seed a fresh run.
