# Installation Guide

This guide covers a clean setup on **Windows** (primary) with notes for
Linux/macOS.

> **TL;DR for Windows:** install python.org Python (not the Microsoft Store
> build), create a venv, run `scripts\setup.ps1`, then install the MATLAB
> engine with `pip install matlabengine==<your-MATLAB-version>`.

---

## 1. Prerequisites

| Requirement      | Notes                                                              |
| ---------------- | ------------------------------------------------------------------ |
| MATLAB R2023a+   | With the **Simulink** and **SimEvents** toolboxes. Check with `ver` in MATLAB. |
| Python 3.10–3.12 | Must be a version your MATLAB release supports (see §3). **Use python.org, not the Microsoft Store build.** |
| Git              | To clone this repo and EPyMARL.                                    |

---

## 2. Clone and create a virtual environment

```powershell
# Clone this repo
git clone https://github.com/awiecz/simulink-edge-network-marl-playground
cd simulink-edge-network-marl-playground

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **PowerShell execution policy.** If `Activate.ps1` (or any `.ps1` script in
> this repo) fails with *"running scripts is disabled on this system"*, allow
> scripts for the current session only:
>
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```
>
> This lasts only for the open terminal and does not change machine policy.

Install the Python dependencies:

```powershell
pip install -r requirements.txt
```

On Linux/macOS the venv steps are:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. MATLAB Engine for Python

The MATLAB Engine API for Python is **not** part of `requirements.txt`. There
are two ways to install it; the pip method is strongly preferred.

### Method A (recommended): pip

For **MATLAB R2023a and newer**, MathWorks publishes the engine on PyPI as
`matlabengine`. The package version **must match your MATLAB release**:

| MATLAB release | `pip install matlabengine==` |
| -------------- | ---------------------------- |
| R2023a         | `9.14.x`                     |
| R2023b         | `23.2.x`                     |
| R2024a         | `24.1.x`                     |
| R2024b         | `24.2.x`                     |
| R2025a         | `25.1.x`                     |

```powershell
# Example for R2024b (inside your activated venv):
pip install matlabengine==24.2.*
```

Not sure which versions are available? Ask pip to list them:

```powershell
pip install matlabengine==
```

pip prints the full list of published versions; pick the one matching your
MATLAB release.

### Method B (fallback): install from your MATLAB folder

If the pip package is unavailable for your release, install from the MATLAB
installation directory. Adjust the path to your MATLAB version.

**Windows (run PowerShell as Administrator):**

```powershell
cd "C:\Program Files\MATLAB\R2024b\extern\engines\python"
python -m pip install .
```

**Linux / macOS:**

```bash
cd /usr/local/MATLAB/R2024b/extern/engines/python
python -m pip install .
```

> Use the **same Python interpreter / venv** for this step that you use to run
> the training scripts, otherwise `import matlab.engine` will fail.

### Verify the engine

```python
import matlab.engine
eng = matlab.engine.start_matlab()
print(eng.version())   # prints your MATLAB version string
eng.quit()
```

A quick end-to-end check through the Simulink model:

```powershell
python scripts\smoke_test.py
```

---

## 4. EPyMARL (cloned separately)

This project does **not** redistribute EPyMARL. Clone it yourself and apply the
overlay:

```powershell
git clone https://github.com/uoe-agents/epymarl ..\epymarl
python epymarl_overlay\install_overlay.py ..\epymarl
pip install -r ..\epymarl\requirements.txt
```

See [`../epymarl_overlay/README.md`](../epymarl_overlay/README.md) for details
of what the overlay installs.

---

## 5. OpenAI key (optional — LLM reward shaping only)

Only required when running an `*_llm_shaped` config. Copy the template and fill
in your key:

```powershell
Copy-Item .env.example .env
notepad .env           # set OPENAI_API_KEY=sk-...
```

The `train.ps1` / `train.sh` wrappers **load `.env` automatically**, so you do
not need to export the key manually — just run training as usual.

---

## 6. One-shot setup (Windows)

To do steps 2–4 in a single command:

```powershell
.\scripts\setup.ps1
```

The script creates a venv, installs requirements, clones EPyMARL next to the
repo (if missing), and applies the overlay. It prints a reminder to install the
MATLAB engine (§3) since that step depends on your MATLAB version.

---

## Troubleshooting

| Symptom | Fix |
| ------- | --- |
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (see §2). |
| `import matlab.engine` → `ModuleNotFoundError` | Engine installed into a different interpreter. Activate your venv and reinstall (§3). |
| `matlabengine` pip install fails / no matching version | Use Method B, or check your MATLAB release supports your Python version. |
| `ModuleNotFoundError: No module named 'smaclite'` when running EPyMARL | The overlay makes this import optional — re-run `python epymarl_overlay\install_overlay.py ..\epymarl` against your clone. (Alternatively `pip install git+https://github.com/uoe-agents/smaclite.git`.) |
| `OSError: [WinError 123] ... syntax is incorrect` on first model save | EPyMARL's `unique_token` contains `:` (illegal in Windows paths). The overlay sanitises it — re-run `python epymarl_overlay\install_overlay.py ..\epymarl` against your clone. |
| MATLAB engine import works in a plain shell but not in the venv | You installed it outside the venv. Reinstall while the venv is active. |
| `OPENAI_API_KEY` errors on `*_llm_shaped` runs | Create `.env` from `.env.example` (§5); the train wrappers load it. |
| Smoke test return is outside the expected range | The `.slx` model may have changed; this is a warning, not a failure. |
