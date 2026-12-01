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

The track patch is per game install, so run the same setup on the laptop too:

```powershell
python tools\track\setup_akina_pits.py
```

(or double-click `Setup-Akina-200-Pits.cmd`) and answer track/car/tyres/AI cars.
It writes the CUDA laptop's AC path, track, car and `AI_CARS` into
`tools/cm-mode/acrl-akina/settings.ini` and points both configs at the chosen
spline. Reward weights live in `[reward]` in both configs; see
`docs/REWARDS.md`.

## Daily use

Double-click `Start-ACRL-Akina-CUDA.cmd`. The first trainer log line should
include `device cuda`, and runs are written to `runs/sac-cuda/`. Nothing is
shared with the CPU run in `runs/sac/`, so you can switch between branches
without reloading another machine's replay buffer.

Do not copy a CPU `buffer.npz` into `runs/sac-cuda/`: replay data from a
different reward/device setup should not seed a fresh run.

## Check whether this machine can handle 200 cars

Two different limits are involved:

- **Cars / game**: AC physics, CSP and the Python env loop run on the CPU.
  CUDA does not speed them up. 199 AI cars need the env loop to keep up with
  60 steps/s.
- **Learner**: the GPU only runs the SAC updates. `updates_per_step` ties
  updates to *environment* steps, so 199 cars need the same ~24 updates/s as
  79 cars -- more cars add transitions per step, not more gradient steps.

On the CUDA machine:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), 'GiB')"
python -m acrl bench --config configs/akina_downhill_cuda.toml --cars 200
```

`bench` prints the device and VRAM, measured gradient updates/s, inference
steps/s for 200 cars, and the replay buffer's system-RAM footprint. Healthy:
more than 24 updates/s (the headroom line should be >1x), and inference well
above 60 steps/s. Run the same command with `--device cpu` on the old machine
to compare.

Then exercise the whole stack without AC:

```powershell
python -m acrl mock --config configs/akina_downhill_cuda.toml --cars 200 --steps 6000 --device cuda
```

`mock` uses a toy physics model, so it proves that CUDA and the Python loop
handle 200 cars -- not that AC will. Finish with a short real session and read
`runs/sac-cuda/metrics.csv`:

- `fps` (environment steps/s) should stay near 60. If it drops, the CPU/AC
  side is the bottleneck; a faster GPU will not fix it.
- `grad_steps` should grow by about `0.4` per env step. If it lags, the GPU
  cannot keep up with `updates_per_step`; lower it (or `batch_size`) instead of
  raising it.
- `nvidia-smi` should show plenty of free VRAM: the 256x256 networks and batch
  1024 use little, and the 2M replay buffer lives in system RAM, not VRAM.

If `bench` fails before running, the CUDA wheel or driver is missing; reinstall
it as shown in Setup (or switch `device` back to `"auto"`).
