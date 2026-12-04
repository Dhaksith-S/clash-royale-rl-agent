[CmdletBinding()]
param(
    [int]$Port = 8770,
    [string]$Checkpoint = "integration\checkpoints\epoch_250.pt",
    [string]$OppDeck = "mirror",
    [int]$Seed = 7,
    [ValidateSet("cpu", "cuda")] [string]$Device = "cpu",
    [switch]$NoOpen
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = ".\perception\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment missing ($python). Restore the repository's perception\.venv before launching."
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint missing ($Checkpoint)."
}

$options = @(
    "python_ai\tools\live_dashboard.py",
    "--checkpoint", (Resolve-Path -LiteralPath $Checkpoint).Path,
    "--opp-deck", $OppDeck,
    "--seed", "$Seed",
    "--device", $Device,
    "--port", "$Port"
)
if (-not $NoOpen) { $options += "--open" }

Write-Host "Starting ELIXIRMIND LIVE on http://127.0.0.1:$Port/"
Write-Host "Safe idle state. Choose Live Simulator, Real Game Observation, or a recorded battle."
& $python -u @options
