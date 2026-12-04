[CmdletBinding()]
param(
    [ValidateRange(1, 9)] [int]$Mode = 7,
    [ValidateSet("original", "generalization")] [string]$Model = "original",
    [string[]]$Checkpoint = @(),
    [string]$Window = "",
    [ValidateRange(1, 3600)] [int]$Seconds = 420,
    [ValidateRange(1, 1000)] [int]$EvalEpisodes = 8,
    [ValidatePattern("^[a-zA-Z0-9_]+$")] [string]$OppDeck = "mirror",
    [ValidateRange(0, 2147483000)] [int]$Seed,
    [ValidateRange(1024, 65534)] [int]$Port = 8765,
    [string]$Frames = "",
    [ValidateSet("original", "pbatch", "auto", "yolo-v8", "yolo-v9")]
    [string]$Detector = "auto",
    [string]$Evidence = "submission\evidence\dashboard_data.json",
    [switch]$Smoke,
    [switch]$Live,
    [ValidateRange(0, 2)] [double]$StepSeconds = 0.15,
    [switch]$NoOpen
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$perceptionPython = ".\perception\.venv\Scripts\python.exe"
$train = ".\python_ai\venv\Scripts\python.exe"
$original = "integration\checkpoints\epoch_250.pt"
if (-not (Test-Path -LiteralPath $original)) { $original = "submission\checkpoints\epoch_250.pt" }
$work = Join-Path $PSScriptRoot "runs\judge-demo"
$web = Join-Path $work "webroot"

function Require-File([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required file missing ($Path)." }
}
function Run-Python([string]$Executable, [string[]]$Arguments) {
    Require-File $Executable
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE while running $($Arguments[0])." }
}
function Resolve-Checkpoint {
    if ($Checkpoint.Count -gt 1) { throw "Supply one checkpoint for this mode." }
    $path = $original
    if ($Checkpoint.Count) {
        $path = $Checkpoint[0]
    } elseif ($Model -eq "generalization") {
        Require-File $train
        $path = & $train python_ai\tools\compare_checkpoints.py --candidate-path
        if ($LASTEXITCODE -ne 0) { throw "Supply a completed candidate with -Checkpoint." }
    }
    Require-File $path
    return $path
}
function Open-Web([string]$Page) {
    if ($NoOpen) {
        Write-Host "Prepared presentation files in $web"
        return
    }
    Require-File $train
    $marker = "royale-judge-presentation-v1"
    Set-Content -LiteralPath (Join-Path $web "judge-health.txt") -Value $marker -Encoding ASCII
    $base = "http://127.0.0.1:$Port"
    function Read-Server {
        try {
            return (Invoke-WebRequest "$base/judge-health.txt" -UseBasicParsing -TimeoutSec 2).Content.Trim()
        } catch { return $null }
    }
    if ((Read-Server) -ne $marker) {
        $probe = [Net.Sockets.TcpClient]::new()
        try {
            $connect = $probe.ConnectAsync("127.0.0.1", $Port)
            try { [void]$connect.Wait(500) } catch {}
            if ($probe.Connected) { throw "Port $Port is occupied. Retry with -Port $($Port + 1)." }
        } finally {
            $probe.Dispose()
        }
        $serverArgs = @("-m", "http.server", "$Port", "--bind", "127.0.0.1")
        Start-Process -FilePath (Resolve-Path -LiteralPath $train).Path -ArgumentList $serverArgs -WorkingDirectory $web -WindowStyle Hidden | Out-Null
        $ready = $false
        for ($attempt = 0; $attempt -lt 12; $attempt++) {
            if ((Read-Server) -eq $marker) { $ready = $true; break }
            Start-Sleep -Milliseconds 250
        }
        if (-not $ready) { throw "Presentation server did not start on port $Port." }
    }
    Write-Host "Opening $base/$Page"
    Start-Process "$base/$Page"
}

switch ($Mode) {
    1 {
        $path = if ($Checkpoint.Count) { Resolve-Checkpoint } else { "" }
        & .\record_battle.ps1 -Model $Model -Checkpoint $path -Window $Window -Seconds $Seconds -Detector $Detector
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    { $_ -in 2, 3 } {
        $output = Join-Path $work ("analysis_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
        $options = @("-u", "perception\live\mvp_loop.py", "--until-eof", "--debug-dir", $output, "--detector", $Detector)
        if (-not $Frames) {
            $Frames = Join-Path $work "fixture"
            if (-not (Test-Path -LiteralPath (Join-Path $Frames "f035.jpg"))) {
                Run-Python $perceptionPython @("perception\tools\make_temporal_fixture.py", "--frame",
                    "perception\tests\assets\tower_numerals_2030_549x976.jpg", "--out", $Frames,
                    "--reveal-at", "12", "--frames", "36")
            }
            $options += @("--frames-fps", "6", "--hand", "deck_pool")
        } else {
            Require-File (Join-Path $Frames "manifest.json")
            $options += @("--analysis-fps", "2")
        }
        $options += @("--frames", $Frames)
        if ($Mode -eq 3) { $options += @("--policy", "checkpoint", "--ckpt", (Resolve-Checkpoint)) }
        Run-Python $perceptionPython $options
    }
    4 {
        Run-Python $train @("python_ai\train_hackathon.py", "--device", "cpu", "--evaluate", (Resolve-Checkpoint))
    }
    5 {
        Require-File "dashboard.html"
        Require-File $Evidence
        New-Item -ItemType Directory -Force -Path $web | Out-Null
        Copy-Item -LiteralPath "dashboard.html" -Destination (Join-Path $web "dashboard.html")
        Copy-Item -LiteralPath $Evidence -Destination (Join-Path $web "dashboard_data.json")
        Open-Web "dashboard.html"
    }
    6 {
        $path = (Resolve-Path -LiteralPath (Resolve-Checkpoint)).Path
        if (-not $PSBoundParameters.ContainsKey("Seed")) { $Seed = 20261204 }
        New-Item -ItemType Directory -Force -Path $work | Out-Null
        $out = Join-Path $work ("heldout_preview_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff") + ".json")
        Run-Python $train @("-m", "python_ai.eval.measure_deck_matchups", "--weights", $path,
            "--episodes", "$EvalEpisodes", "--stage", "4", "--seed", "$Seed", "--out", $out,
            "--decks", "royal_hogs_furnace,graveyard_control,mega_knight_ram")
    }
    7 {
        if (-not $PSBoundParameters.ContainsKey("Seed")) { $Seed = 7 }
        $path = Resolve-Checkpoint
        $viewer = Join-Path $web "web"
        New-Item -ItemType Directory -Force -Path $viewer | Out-Null
        Copy-Item -LiteralPath "web\viewer.html" -Destination (Join-Path $viewer "viewer.html")
        $stem = [IO.Path]::GetFileNameWithoutExtension($path) -replace '[^a-zA-Z0-9_-]', '_'
        $replay = "demo_{0}_{1}_seed{2}.json" -f $stem, $OppDeck, $Seed
        $matchArgs = @("python_ai\tools\demo_match.py", "--checkpoint", $path, "--opp-deck",
            $OppDeck, "--seed", "$Seed", "--device", "cpu", "--out", (Join-Path $web $replay))
        if ($Live) {
            $id = Get-Date -Format "yyyyMMdd_HHmmss_fff"
            $stream = Join-Path $web "live\$id\state.json"
            Copy-Item -LiteralPath "web\live_simulator.html" -Destination $viewer
            Open-Web "web/live_simulator.html?run=$id"
            $matchArgs += @("--live-state", $stream, "--step-seconds",
                $StepSeconds.ToString([Globalization.CultureInfo]::InvariantCulture))
        }
        Run-Python $train $matchArgs
        if (-not $Live) {
            Open-Web "web/viewer.html?replay=$([uri]::EscapeDataString("../$replay"))&autoplay=1"
        }
    }
    8 { Run-Python $train @("python_ai\tools\compare_checkpoints.py") }
    9 {
        Require-File $original
        if (-not $PSBoundParameters.ContainsKey("Seed")) {
            $Seed = if ($Smoke) { 20261130 } else { 20261206 }
        }
        $paths = @($original) + $Checkpoint
        foreach ($path in $paths) { Require-File $path }
        if (-not $Smoke -and $paths.Count -lt 2) {
            throw "Pass a validation-shortlisted candidate with -Checkpoint for the paired final evaluation."
        }
        $evaluationDir = if ($Smoke) {
            Join-Path $work ("evaluator-smoke_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
        } else { "integration\eval\final" }
        $options = @("python_ai\tools\evaluate_final.py", "--episodes", "$EvalEpisodes",
            "--seed", "$Seed", "--out-dir", $evaluationDir, "--checkpoints") + $paths
        if ($Smoke) { $options += "--smoke" }
        Run-Python $train $options
    }
}
