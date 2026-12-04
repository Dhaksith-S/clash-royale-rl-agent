[CmdletBinding()]
param(
    [ValidateSet("original", "generalization")]
    [string]$Model = "original",
    [string]$Checkpoint = "",
    [ValidateRange(1, 3600)]
    [int]$Seconds = 420,
    [string]$OutDir = "",
    [string]$Window = "",
    [ValidateRange(1, 15)]
    [int]$CaptureFps = 8,
    [ValidateRange(1, 12)]
    [int]$AnalysisFps = 2
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$live = ".\perception\.venv\Scripts\python.exe"
$train = ".\python_ai\venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $live -PathType Leaf)) {
    throw "Set up the perception environment before recording."
}

if (-not $Window) {
    $titles = @(Get-Process | Where-Object {
        $_.ProcessName -notmatch '^(chrome|msedge|firefox|brave|opera)$' -and
        $_.MainWindowTitle -match '^Clash Royale\s+-\s+'
    } | Select-Object -ExpandProperty MainWindowTitle -Unique)
    if ($titles.Count -ne 1) {
        throw "Open a single rendering Clash Royale game window or pass its exact title with -Window."
    }
    $Window = $titles[0]
}

if (-not $Checkpoint -and $Model -eq "generalization") {
    $Checkpoint = & $train python_ai\tools\compare_checkpoints.py --candidate-path
    if ($LASTEXITCODE -ne 0) { throw "Supply a completed candidate with -Checkpoint." }
}
if (-not $Checkpoint) {
    $Checkpoint = "integration\checkpoints\epoch_250.pt"
    if (-not (Test-Path -LiteralPath $Checkpoint)) {
        $Checkpoint = "submission\checkpoints\epoch_250.pt"
    }
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint missing. Supply a completed checkpoint with -Checkpoint."
}

if (-not $OutDir) {
    $OutDir = Join-Path "integration\battle_validation" ("battle_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
}
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
$raw = Join-Path $OutDir "raw"
$debug = Join-Path $OutDir "analysis"

Write-Host "Read-only capture. Keep the game window restored at a fixed size."
Write-Host "After the capture prints its frame size, enter and play one practice battle manually."
Write-Host "The recorder will save the timestamped PNGs and then analyze them locally."
& $live -u perception\tools\record_match.py --window $Window --seconds $Seconds --fps $CaptureFps --out $raw
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $live -u perception\live\mvp_loop.py --frames $raw --analysis-fps $AnalysisFps --until-eof --policy checkpoint --ckpt $Checkpoint --debug-dir $debug
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Recording and analysis saved under $OutDir"
