<#
.SYNOPSIS
    One-shot Windows setup for simulink-edge-network-marl-playground.

.DESCRIPTION
    Creates a Python virtual environment, installs the Python dependencies,
    clones EPyMARL next to this repo (if not already present), and applies the
    edge-network overlay.

    It does NOT install the MATLAB Engine for Python — that step depends on your
    MATLAB version and is documented in docs\install.md (section 3).

.PARAMETER EpymarlDir
    Where to clone / find EPyMARL. Defaults to ..\epymarl relative to the repo.

.PARAMETER SkipVenv
    Use the current Python environment instead of creating a .venv.

.EXAMPLE
    .\scripts\setup.ps1

.EXAMPLE
    .\scripts\setup.ps1 -EpymarlDir D:\code\epymarl
#>
param(
    [string]$EpymarlDir,
    [switch]$SkipVenv
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent $ScriptDir
if (-not $EpymarlDir) {
    $EpymarlDir = Join-Path (Split-Path -Parent $RepoRoot) "epymarl"
}

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

Write-Host "simulink-edge-network-marl-playground setup" -ForegroundColor Green
Write-Host "  repo:    $RepoRoot"
Write-Host "  epymarl: $EpymarlDir"

# ── 0. Sanity: warn about Microsoft Store Python ──────────────────────────
$pyExe = (& python -c "import sys; print(sys.executable)") 2>$null
if ($pyExe -like "*WindowsApps*") {
    Write-Warning "You are using the Microsoft Store Python ($pyExe)."
    Write-Warning "It cannot host the MATLAB Engine. Install python.org Python first."
    Write-Warning "See docs\install.md section 1. Aborting."
    exit 1
}

# ── 1. Virtual environment ────────────────────────────────────────────────
$python = "python"
if (-not $SkipVenv) {
    $venv = Join-Path $RepoRoot ".venv"
    if (-not (Test-Path $venv)) {
        Write-Step "Creating virtual environment (.venv)"
        & python -m venv $venv
    } else {
        Write-Step "Virtual environment already exists (.venv)"
    }
    $python = Join-Path $venv "Scripts\python.exe"
} else {
    Write-Step "Skipping venv creation (-SkipVenv); using current Python"
}

# ── 2. Python dependencies ────────────────────────────────────────────────
Write-Step "Installing Python dependencies"
& $python -m pip install --upgrade pip
& $python -m pip install -r (Join-Path $RepoRoot "requirements.txt")

# ── 3. EPyMARL clone ──────────────────────────────────────────────────────
if (-not (Test-Path (Join-Path $EpymarlDir "src\main.py"))) {
    Write-Step "Cloning EPyMARL into $EpymarlDir"
    git clone https://github.com/uoe-agents/epymarl.git $EpymarlDir
} else {
    Write-Step "EPyMARL already present at $EpymarlDir"
}

# ── 4. Apply overlay ──────────────────────────────────────────────────────
Write-Step "Applying edge-network overlay to EPyMARL"
& $python (Join-Path $RepoRoot "epymarl_overlay\install_overlay.py") $EpymarlDir

# ── 5. Install EPyMARL's own requirements ─────────────────────────────────
$epymarlReqs = Join-Path $EpymarlDir "requirements.txt"
if (Test-Path $epymarlReqs) {
    Write-Step "Installing EPyMARL requirements"
    & $python -m pip install -r $epymarlReqs
}

# ── Done ──────────────────────────────────────────────────────────────────
Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Install the MATLAB Engine for Python (depends on your MATLAB version):"
Write-Host "        see docs\install.md section 3   (e.g. pip install matlabengine==24.2.*)"
if (-not $SkipVenv) {
    Write-Host "     Activate the venv first:  .\.venv\Scripts\Activate.ps1"
}
Write-Host "  2. (Optional) Copy .env.example to .env and add your OPENAI_API_KEY."
Write-Host "  3. Verify the wiring:     python scripts\smoke_test.py"
Write-Host "  4. Train:                 .\scripts\train.ps1 edge_qmix edge_network"
