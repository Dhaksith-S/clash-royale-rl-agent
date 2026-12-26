# Real-Time Windows 11 Control Guide

> **Disclaimer:** This project is a research simulator and vision pipeline. Automating play on a real Clash Royale account breaks Supercell's Terms of Service. Keep `--act` restricted to controlled practice modes (`training-camp` or `friendly-battle`).

The repository now supports a full Windows 11 real-time loop using:
- **Capture:** `Windows.Graphics.Capture` ([`perception/capture/window.py`](perception/capture/window.py)) — reads the game window surface directly in physical pixels (DPI-aware, works even if covered during dry runs).
- **Detection & State:** Vendored ONNX unit detector (prefers **DirectML** GPU EP via `.venv-dml` for ~7× lower latency under load) + deployment tracker + opponent cycle reconstruction.
- **Policy:** `MicroRoyaleNet` ([`submission/checkpoints/epoch_250.pt`](submission/checkpoints/epoch_250.pt), 1.9M parameters, 13,977-float observation) running locally on CPU at 1 Hz.
- **Actuation:** Win32 `SendInput` ([`perception/actuator_windows.py`](perception/actuator_windows.py)) with:
  - Per-Monitor DPI v2 physical pixel mapping (`DWMWA_EXTENDED_FRAME_BOUNDS` matched against WGC surface size)
  - Foreground + `WindowFromPoint` hit-test guard before every click
  - Abortable button hold duration (`40 ms` default, configurable via `-ClickHoldMs`) so frame-sampled game windows do not drop clicks, with guaranteed `LEFTUP` release in `finally`
  - Non-blocking async click worker thread so clicking does not stall the 1 Hz LSTM decision loop
  - Geometry re-check between the card tap and the tile tap
  - Global **`Esc`** kill switch and automatic stop when a match ends

## 1. Prerequisites (Windows 11)

1. Run the standard setup if you have not already:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup_dev_env.ps1 -SkipTests
   ```
2. **Recommended for real-time speed:** install `onnxruntime-directml` in `perception\.venv-dml` (see [`perception/README.md`](perception/README.md#execution-providers----venv-dml)). [`run_windows_live.ps1`](run_windows_live.ps1) automatically uses `.venv-dml` when present.
   - Typical detector latency: ~77 ms (DirectML) vs ~536 ms (CPU idle) / ~1,000+ ms (CPU under load).
3. Open Clash Royale (e.g., Google Play Games for PC) in a **restored, non-minimized window** at a fixed size.

## 2. Find the Exact Window Title

```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows_live.ps1 -ListWindows
```

Copy the exact title shown (for example `"Clash Royale"` or `"BlueStacks App Player"`).

## 3. Verify Calibration (Read-Only Overlay)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows_live.ps1 -VerifyCalibration -Window "Clash Royale"
```

Open `runs\windows-calibration\overlay.png` and confirm:
- Green boxes/dots (`S0`–`S3`) sit centered on the 4 hand card slots.
- Yellow circles (`left_bridge`, `right_bridge`, `own_center`, etc.) align with the arena tiles.
- If your window aspect/layout differs from the default Google Play Games profile (`perception/config/profile_gpg_1920x1080.json`), generate a custom profile with `perception/tools/calibrate.py` and pass `-Calibration path\to\profile.json`.

## 4. Live Dry Run (Zero Clicks)

Start a battle manually and run the loop in dry-run mode first:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows_live.ps1 -Window "Clash Royale" -Seconds 240
```

Check the console output:
- `execution provider:` (ideally `DmlExecutionProvider`, otherwise `CPUExecutionProvider`)
- `board age:` stays below `2000 ms`
- `Windows dry run: card slot ... screen (x, y), tile ... screen (x, y)` prints realistic coordinates on your monitor
- Annotated frames and telemetry are saved to `runs\windows-live\run_<timestamp>\`.

## 5. Guarded Real-Time Demo (Limited to 1–5 Matches)

Keep the game window **visible and in the foreground**. Press **`Esc`** at any time for an immediate emergency stop.

Use `-MaxMatches` (1–5, default `1`) to cap the demo. Between matches the loop sends **zero clicks**, resets per-match trackers automatically, and waits until you manually start the next practice match; once `-MaxMatches` matches finish, it exits on its own.

```powershell
# Run a 3-match demo in Training Camp (auto-stops after match 3 finishes)
powershell -ExecutionPolicy Bypass -File .\run_windows_live.ps1 `
    -Window "Clash Royale" `
    -Act `
    -BattleMode training-camp `
    -MaxMatches 3 `
    -Seconds 900
```

Useful optional flags:
- `-MaxMatches 1`..`5` (auto-stops after that many completed matches; capped at 5)
- `-BattleMode friendly-battle` for friendly practice matches
- `-ClickHoldMs 60` if a game window occasionally ignores shorter clicks
- `-Calibration path\to\profile.json` for a custom resolution/layout profile
- `-Policy teacher` to compare against the simulation-ranked utility teacher on the perceived board
- `-OppElixir` to feed the lower-bound vision opponent elixir estimate into the policy (off by default)

## Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `no Windows window with exact title ...` | Run `-ListWindows` and pass the exact title string with `-Window`. |
| `WGC surface ... does not match unambiguous Win32 bounds` | Window is mid-resize or minimized. Restore it to a fixed size and retry. |
| `the game window is not foreground at the click point` | Another window/overlay covered the game or took focus. Click the game window and avoid moving focus while `-Act` is enabled. |
| `SendInput ... Win32 error 5` / UIPI block | The game window is running as Administrator while PowerShell/Python is not. Run both at the same privilege level (avoid running the game elevated unless needed). |
| `window ... is minimized` | Restore the game window before launching capture or control. |
| `stale or repeated board` / slow decisions | CPU detector is exceeding the 1 Hz budget. Switch to DirectML (`.venv-dml`) or close background CPU load. |
| Clicks land slightly off-target | Display scaling or aspect ratio mismatch. Re-run `-VerifyCalibration` and inspect `overlay.png` (note the default GPG profile was refitted to `ArenaLayout.h` on 2026-12-26); supply a custom `-Calibration` profile if your layout differs. |
| Wrong cards detected / poor choices | `epoch_250.pt` expects the exact **2.6 Hog Cycle** deck (Hog Rider, Musketeer, Cannon, Ice Golem, Skeletons, Ice Spirit, The Log, Fireball). |
| Drops clicks after selecting a card | Increase `-ClickHoldMs` (e.g., `60` or `80`). |
