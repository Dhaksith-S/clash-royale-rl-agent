# Next tasks

## Root cause of the "100% vs weak" generalization gap

`train_hackathon.py` evaluates with `evaluate()`, which is:

* the **same deck on both sides** (`ENGINE(deck, deck, 3600)`),
* against the **C++ builtin heuristic at 1.0× elixir**, and
* 50 games on one fixed seed base (`EVAL_SEED=71501`), sampled, not greedy.

Reproducing that protocol with `net_ab` (greedy, paired openings, same
checkpoint) gives **0.98 (49/50)** — so the number is real, not a bug, but it
only describes the mirror against the builtin heuristic.

The previously reported "weak" numbers came from **different protocols**:
1.35× opponent elixir (a harder setting training never used) and
`measure_deck_matchups` against the **UtilityTeacher at stage 3** playing 15-16
meta decks. Training never saw off-deck opponents or the teacher in the
hackathon run; the checkpoint is a specialist, so that is where it fails.

## Baseline, measured and saved (`integration/eval/baseline/`)

| opponent | protocol | n | win rate |
| --- | --- | --- | --- |
| builtin heuristic, mirror, 1.0× | `net_ab`, greedy, paired openings | 50 | **0.980** |
| builtin heuristic, mirror, 1.35× | `net_ab`, greedy, paired openings | 32 | 0.688 |
| UtilityTeacher stage 3, 16 meta decks | `measure_deck_matchups`, seed 555001 | 3/deck (48) | **0.083** mean |
| — same, per deck | mirror 0.333; Wall Breakers 1.000; all other 14 decks 0.000 | | |

Files: `summary.json`, `epoch_250_teacher3_seed555001.json`. Two earlier
screens (seed 987654, 2 eps/deck: mean 0.133; epoch 207 vs 250: 0.6875,
CI [0.5625, 0.8750]) are in `LIVE_INTEGRATION_REPORT.md`. n=3/deck is a
screen, not a rate.

## Fine-tuning (implemented, smoke-tested, not launched)

`python_ai/train_generalization.py` — reuse-only design:

* Resumes `epoch_250.pt` through `HackathonTrainer` (same PPO, same
  `MicroRoyaleNet`, same 13,977-float observation, 1,899,992 params).
* 8 workers: 3 are the **mirror** (C++ heuristic, DEFAULT_DECK) to protect the
  Hog Cycle matchup; 5 are the **UtilityTeacher** at stage 3/4 playing the meta
  deck pool while *excluding* three held-out decks
  (`royal_hogs_furnace`, `graveyard_control`, `mega_knight_ram`).
* PFSP deck weighting and defensive scenarios are the existing env features.
* Writes only under `runs/hackathon-generalization/`; `--init` is read,
  verified, and copied. The original `runs/hackathon-main/` and
  `integration/checkpoints/epoch_250.pt` are never written.
* Every save also evaluates on held-out seeds (`EVAL_SEED=880001`): 20 mirror
  games + 5 games on each held-out deck, written to
  `runs/hackathon-generalization/eval/eval_epoch_XXX.json`.
* Resume: same command with `--resume`; the script seeds the dir only from the
  same `--init` and refuses a mismatched one.

Smoke result (`--smoke`, already run): seeded epoch 250, update 1251, saved
`runs/hackathon-generalization/smoke/checkpoints/epoch_251.pt`, eval ran
(mirror 1.000/6, held-out 0.000/2 each), 74 s, CUDA peak 76 MiB, 57.9
steps/s across 4 workers.

**Launch command (manual):**

```powershell
.\python_ai\venv\Scripts\python.exe python_ai\train_generalization.py `
  --init "C:/Class Royale/integration/checkpoints/epoch_250.pt" `
  --updates 400 --num-envs 8
```

Schedule: 8 workers × 100 steps/update, `checkpoint_every=25`. 400 updates =
40,000 episodes (5× the original 7,994) ≈ 30-45 min on this machine at the
observed ~1,000 episodes/min. Resources: CPU-bound (8 cores), ~1.5-2 GB RAM,
plus a small CUDA context if a GPU is present (~76 MiB peak in the smoke run).
Evaluate before replacing anything: the new checkpoint must beat epoch 250 on
the held-out decks **and** not regress the mirror (≥0.95 on 50 games).

## Windows / Google Play Games validation

Discrepancy explained: `mvp_loop` *defaults* to BlueStacks
(`--actuator bluestacks`, `--window "BlueStacks App Player"`), and the previous
report used those defaults. The Windows path is not missing — it is
`perception/actuator_windows.py` (`WindowsActuator`, "Click calibrated game
points in a Google Play Games window") plus WGC capture
(`perception/capture/window.py`). Google Play Games on PC is running here as
window title **`Clash Royale - DhAKsItH21`** (477×770), and a read-only WGC run
verified it: 37 frames, 216 ms producer period, detector 183.7 ms, no input
sent.

Read-only battle validation (enter a battle manually first; no `--act`):

```powershell
$gpg = "Clash Royale - DhAKsItH21"
.\perception\.venv\Scripts\python.exe -m live.mvp_loop `
  --window $gpg --actuator windows --seconds 220 `
  --policy checkpoint --ckpt integration\checkpoints\epoch_250.pt `
  --debug-dir integration\battle_validation
```

Or `powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 1` (read-only
capture) / `-Mode 3` (recorded + decisions). If GPG's title changes, find it
with the window enumeration snippet in `LIVE_INTEGRATION_REPORT.md`; it must
match exactly. `--ensure-match` remains BlueStacks-only because it drives ADB.

Records: annotated JPEGs, `board` lines (units, hand, elixir, towers, opponent
deployments/deck/elixir, detection confidence and `detect_ms`), `decision`
lines (slot, tile, why, latency), `observation` lines (non-zero 13,977-vector
tail incl. card-cycle block).

## Demo launcher (`demo.ps1`)

Modes 1-6; `-Model original|generalization` picks epoch 250 or the newest
`runs/hackathon-generalization/checkpoints/epoch_*.pt` (override with
`-Checkpoint`):

1. read-only GPG capture, 2. recorded analysis, 3. recorded + model decisions,
4. autonomous local-simulator mirror evaluation, 5. dashboard,
6. held-out meta-deck evaluation (`-EvalEpisodes`).

## Remaining blockers

- No manual battle has been recorded yet; the WGC path is verified against the
  lobby, not an in-match board.
- Spells remain invisible (`perception/detect/spells.py` is an interface only).
- Fine-tuning is smoke-tested only; its real schedule is the command above.
