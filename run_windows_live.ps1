[CmdletBinding()]
param(
    [switch]$ListWindows,
    [switch]$VerifyCalibration,
    [string]$Window = "Clash Royale",
    [string]$Checkpoint = "submission\checkpoints\epoch_250.pt",
    [string]$Calibration = "",
    [ValidateSet("checkpoint", "teacher", "scripted")] [string]$Policy = "checkpoint",
    [ValidateRange(1, 3600)] [int]$Seconds = 600,
    [ValidateRange(1, 5)] [int]$MaxMatches = 1,
    [ValidateRange(0, 500)] [int]$ClickHoldMs = 40,
    [string]$DebugDir = "",
    [switch]$Act,
    [ValidateSet("", "training-camp", "friendly-battle")] [string]$BattleMode = "",
    [switch]$OppElixir,
    [switch]$IgnoreStaleness,
    [switch]$Serial
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$dml = ".\perception\.venv-dml\Scripts\python.exe"
$plain = ".\perception\.venv\Scripts\python.exe"
$python = if (Test-Path -LiteralPath $dml -PathType Leaf) { $dml } else { $plain }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Perception Python environment not found. Run tools\setup_dev_env.ps1 first."
}

if ($ListWindows) {
    Write-Host "Using Python: $python"
    & $python -u "perception\actuator_windows.py" --list-windows
    exit $LASTEXITCODE
}

if ($VerifyCalibration) {
    $argsList = @("-u", "perception\tools\calibrate_windows.py", "--window", $Window)
    if ($Calibration) { $argsList += @("--calibration", $Calibration) }
    Write-Host "Using Python: $python"
    & $python @argsList
    exit $LASTEXITCODE
}

if ($Policy -eq "checkpoint" -and -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}

if ($Act -and -not $BattleMode) {
    throw "Real mouse input requires -BattleMode training-camp or -BattleMode friendly-battle."
}

if (-not $DebugDir) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $DebugDir = Join-Path $PSScriptRoot "runs\windows-live\run_$stamp"
}

$loopArgs = @(
    "-u", "perception\live\mvp_loop.py",
    "--window", $Window,
    "--actuator", "windows",
    "--policy", $Policy,
    "--seconds", "$Seconds",
    "--max-matches", "$MaxMatches",
    "--click-hold-ms", "$ClickHoldMs",
    "--debug-dir", $DebugDir
)
if ($Policy -eq "checkpoint") {
    $loopArgs += @("--ckpt", $Checkpoint)
}
if ($Calibration) {
    $loopArgs += @("--calibration", $Calibration)
}
if ($OppElixir) {
    $loopArgs += "--opp-elixir"
}
if ($IgnoreStaleness) {
    $loopArgs += "--ignore-staleness"
}
if ($Serial) {
    $loopArgs += "--serial"
}

if ($Act) {
    Write-Host "=== REAL-TIME WINDOWS 11 DEMO ENABLED ===" -ForegroundColor Yellow
    Write-Host "Mode: $BattleMode | Window: '$Window' | Policy: $Policy | Demo limit: $MaxMatches match(es)"
    Write-Host "Between matches the loop pauses (zero clicks) until you start the next practice match."
    Write-Host "Reminder: Automating live Clash Royale accounts violates Supercell's Terms of Service."
    Write-Host "Safety: Press Esc at any time for an immediate stop. Keep the game window foreground."
    Write-Host "Debug output: $DebugDir"
    $loopArgs += @("--act", "--battle-mode", $BattleMode)
} else {
    Write-Host "=== DRY RUN (no mouse clicks will be sent) ===" -ForegroundColor Cyan
    Write-Host "Window: '$Window' | Policy: $Policy | Demo limit: $MaxMatches match(es) | Debug output: $DebugDir"
    $loopArgs += "--dry-run-actuator"
}

Write-Host "Using Python: $python"
& $python @loopArgs
exit $LASTEXITCODE
