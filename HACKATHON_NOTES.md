# Hackathon demo

Branch `hackathon-prep` starts at `ec28641`. The policy has **1,899,992
parameters**. Fresh runs initialize MicroRoyaleNet, imitate the repository's
rules-only UtilityTeacher, then run recurrent PPO against the built-in C++
heuristic with the same deck on both sides. All model training and inference
run locally.

## Phase results

| Phase | Status | Evidence |
| --- | --- | --- |
| 1. GPU training | PASS | PyTorch `2.14.1+cu130`, CUDA 13.0, `torch.cuda.is_available() == True` on the RTX 4050 Laptop GPU. The 12-environment timed run completed 24,000 transitions in 188.6 s at 127.3 training steps/s and 240.1 rollout-only steps/s. CUDA peaks were 215.7 MiB allocated and 344.0 MiB reserved in PyTorch. |
| 2. Training pipeline | PASS | The from-scratch CUDA smoke ran for 644.1 s on a 600-second budget and finished its final 50-game evaluation. It completed 34 updates and seven checkpoints. Peak VRAM was 232.7 MiB allocated and 324.0 MiB reserved. |
| 3. Dashboard | PASS | Offline Chrome rendered the chart and arena from all seven CUDA smoke-test epochs. Moving the slider by keyboard updated both, and the 390-pixel mobile viewport fit without horizontal overflow. |
| 4. Live capture | BLOCKED | Windows.Graphics.Capture found the named window. A successful capture reported a 593×960 surface and a visually checked game crop of `(80, 48, 513, 912)`. The profile was transferred from the 1920×1080 reference to the 513×912 crop. The lobby showed `Connection lost` / `Please try logging in again!`, and the readers reported `blank,blank,blank,blank` and `0` elixir. Live battle hand, elixir and landmark accuracy still need an in-battle frame. |
| 5. Windows actuator | PASS | The coordinate-only run mapped hand slot 0 to screen `(1531, 895)` and tile `(8, 10)` to `(1599, 588)` at the observed window position. A simulated Esc activated the kill switch. Real clicks require `--act`, an explicitly declared Training Camp or Friendly Battle, and the game window in the foreground. The test sent zero input. |
| 6. Checkpoint policy | PASS | The desktop dry run loaded CUDA epoch 5 and logged `not in game` in the lobby. A 549×976 battle fixture exercised the 13,977-float encoder. CUDA epoch 5 logged four waits. An earlier CPU checkpoint logged Fireball decisions `(6, 19)` and `(13, 17)` plus two waits. The tests sent zero input. Missing opponent placement history and unobserved spend use zeros. Visible opponent units and tower HP still come from perception. |

Phase 1 tuning measured 64.4, 105.3 and 130.5 training steps/s in short runs
with 8, 10 and 12 environments respectively. Throughput includes rollout and
PPO update time. VRAM values measure PyTorch's allocator for the training
process. The demo pipeline caps its PyTorch CUDA allocator at 4 GiB.

### CUDA smoke test

The run is in `runs/hackathon-cuda/`. It collected **13,566 confirmed policy
placements** across 350 evaluation games. Epoch 5 reached 20% wins in this
evaluation suite, which the standalone evaluation command reproduced. A resume
test recovered a missing epoch 1 evaluation byte-for-byte, restored PPO update
5, then saved and evaluated the next checkpoint after update 6.

| Epoch | Games | Win rate | Mean reward | Confirmed policy placements |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50 | 12% | -0.760 | 1,914 |
| 2 | 50 | 10% | -0.800 | 1,916 |
| 3 | 50 | 10% | -0.800 | 1,826 |
| 4 | 50 | 12% | -0.760 | 1,887 |
| 5 | 50 | 20% | -0.600 | 2,055 |
| 6 | 50 | 14% | -0.720 | 2,003 |
| 7 | 50 | 18% | -0.640 | 1,965 |

### Initial CPU smoke test

| Epoch | Games | Win rate | Mean reward | Confirmed policy placements |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50 | 12% | -0.760 | 2,245 |
| 2 | 50 | 10% | -0.800 | 2,300 |
| 3 | 50 | 8% | -0.840 | 2,225 |
| 4 | 50 | 6% | -0.880 | 2,196 |

The CPU run used a 600-second budget and took 817.5 s including the last
evaluation. It used the repo's Rusher, Defender, Cycler and Counter scripts
for imitation. Those results remain in `logs/progress.jsonl` and `checkpoints/`.
Win rates are for the fixed simulator opponent. Each line records one epoch,
50 fixed-seed games, raw mean match reward, and confirmed policy plays as
simulator card ID and an arena tile. The simulator's opponent is fixed across
epochs. The built-in heuristic does not expose its placement coordinates through
the existing Python binding.

## Exact errors and resolutions

- Pip 24.0 rejected the first command with `no such option: --resume-retries`.
  Retrying on the official cu130 index with `--default-timeout=600 --retries 3`
  installed the CUDA package. A cu128 fallback wheel also downloaded and
  remains unused in `runs/hackathon-wheels/`.
- The first CUDA trainer setup failed with `TypeError: can't convert cuda:0
  device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory
  first.` The first rollout then exposed `RuntimeError: Expected all tensors
  to be on the same device, but found at least two devices, cuda:0 and cpu!`.
  Advisor tables and rollout tensors now use their intended devices.
- The first crop-profile write raised `TypeError: Object of type int64 is not
  JSON serializable`. The capture rectangle now uses Python integers.
- The first combined Windows checkpoint run raised
  `ModuleNotFoundError: No module named 'tools.calibrate'`. Moving the shared
  profile helper into `calib.gpg` resolved the package-name collision.
- Headless Edge encountered `Page.goto: Timeout 30000ms exceeded.` The
  offline browser check succeeded in headless Chrome.
- An existing replay test passed a CPU device for the CUDA trainer's network
  and raised `RuntimeError: Expected all tensors to be on the same device,
  but got weight is on cuda:0, different from other tensors on cpu`.
  The test now uses the trainer's device and passed on CUDA. The other
  72 focused trainer and advisor tests passed, as did 92 perception tests.
- The remaining live validation blocker is the game's `Connection lost`
  dialog. The 10-second command below found the window and logged `lobby`,
  a blank hand, and zero elixir.
  ONNX now uses two CPU threads per session in the live loop. The earlier
  lobby checkpoint run had a median board age of 7,502 ms. The final
  checkpoint run measured 1,926 ms with three of nine boards older than the
  2,000 ms freshness threshold. Use the dry-run board-age output to check
  this during a battle.

## Demo commands

Run these from `C:\Class Royale` in PowerShell. The Google Play Games deck
should be Hog Rider, Musketeer, Cannon, Ice Golem, Skeletons, Ice Spirit,
The Log, and Fireball.

### Train from fresh weights

```powershell
.\python_ai\venv\Scripts\python.exe -u python_ai\train_hackathon.py --device cuda --num-envs 12 --seconds 600 --checkpoint-every 5 --checkpoints runs\hackathon-demo\checkpoints --log runs\hackathon-demo\logs\progress.jsonl
```

Add `--resume` when repeating the command for an existing run. The seconds
budget is checked between update and evaluation blocks. A checkpoint whose
evaluation was interrupted is evaluated before training resumes.

### Evaluate the strongest smoke-test checkpoint

```powershell
.\python_ai\venv\Scripts\python.exe python_ai\train_hackathon.py --device cuda --evaluate runs\hackathon-cuda\checkpoints\epoch_005.pt
```

### Open the offline dashboard

```powershell
Start-Process .\dashboard.html
```

Choose `runs\hackathon-cuda\logs\progress.jsonl` in the browser's **Progress
log** picker to show the measured run.

### Check desktop capture

Reconnect the game and enter Training Camp or a Friendly Battle manually. Run the 10-second dry run
while the arena is visible. To share a failed or incomplete run, paste the
`WGC surface` line, the table of decisions with `screen`, `elix` and `hand`,
the board-age summary, and any traceback.

```powershell
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py --window "Clash Royale - DhAKsItH21" --seconds 10
```

### Run the trained policy in dry-run mode

```powershell
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py --window "Clash Royale - DhAKsItH21" --seconds 20 --actuator windows --policy checkpoint --ckpt runs\hackathon-cuda\checkpoints\epoch_005.pt
```

### Enable input in Training Camp

Open the allowed match manually and leave the game window in the foreground.
For a Friendly Battle use `--battle-mode friendly-battle`. Press **Esc** to stop
the Windows loop. Battle mode is operator-confirmed.

```powershell
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py --window "Clash Royale - DhAKsItH21" --seconds 20 --actuator windows --policy checkpoint --ckpt runs\hackathon-cuda\checkpoints\epoch_005.pt --act --battle-mode training-camp
```

### Print calibration and click coordinates

```powershell
.\perception\.venv\Scripts\python.exe perception\tools\calibrate.py --window "Clash Royale - DhAKsItH21" --out runs\hackathon-live\profile_gpg_crop.json
.\perception\.venv\Scripts\python.exe perception\actuator_windows.py --window "Clash Royale - DhAKsItH21" --slot 0 --tile 8 10
```

The transferred profile adapts the reference homography and UI rectangles to
the current crop aspect. Its inherited reprojection error is not a
measurement of this window.
