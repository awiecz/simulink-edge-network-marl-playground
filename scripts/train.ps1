# Train a MARL algorithm on the Simulink edge-network (PowerShell wrapper).
#
# Usage:
#   .\scripts\train.ps1 <config> <env_config> [extra EPyMARL args...]
#
# Examples:
#   .\scripts\train.ps1 edge_qmix edge_network_complex
#   .\scripts\train.ps1 edge_qmix_llm_shaped edge_network_complex with t_max=4000
#
# Environment variables (override via $env:EPYMARL before calling):
#   EPYMARL        Path to your EPyMARL clone (default: ..\epymarl relative to repo root)
#   MARL_EDGE_SRC  Path to the marl_edge src/ dir  (default: <repo>\src)

param(
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$EnvConfig,
    [Parameter(ValueFromRemainingArguments)][string[]]$ExtraArgs
)

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot   = Split-Path -Parent $ScriptDir
$EpymarlDir = if ($env:EPYMARL)       { $env:EPYMARL }       else { Join-Path (Split-Path -Parent $RepoRoot) "epymarl" }
$SrcDir     = if ($env:MARL_EDGE_SRC) { $env:MARL_EDGE_SRC } else { Join-Path $RepoRoot "src" }

if (-not (Test-Path (Join-Path $EpymarlDir "src\main.py"))) {
    Write-Error "EPyMARL not found at '$EpymarlDir'."
    Write-Error "Clone it:  git clone https://github.com/uoe-agents/epymarl.git $EpymarlDir"
    Write-Error "Then run:  python epymarl_overlay\install_overlay.py $EpymarlDir"
    exit 1
}

$env:PYTHONPATH = "$SrcDir;$($env:PYTHONPATH)"

# Auto-load .env (key=value lines) so LLM-shaped runs pick up OPENAI_API_KEY.
$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $k, $v = $line -split "=", 2
            [System.Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim())
        }
    }
    Write-Host "    Loaded environment from .env"
}

Write-Host "==> Training: config=$Config  env=$EnvConfig"
Write-Host "    PYTHONPATH includes $SrcDir"
Write-Host "    Extra args: $ExtraArgs"
Write-Host ""

Push-Location $EpymarlDir
try {
    python src/main.py --config="$Config" --env-config="$EnvConfig" @ExtraArgs
} finally {
    Pop-Location
}
