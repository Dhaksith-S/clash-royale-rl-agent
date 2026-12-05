# Live integration report — opponent detection to policy inference

The sections below document the Dec. 4 integration milestones. The Dec. 5 application update adds server-owned mode transitions, selected-window WGC, a synchronized Tk execution match and separate counters for OS clicks and engine-confirmed deployments. The first complete local physical seed-7 match reached tick 1,800 with 36 confirmed deployments. Use the current setup and verification pages for the live dashboard. [README](README.md) · [Submission status](SUBMISSION_STATUS.md)

2026-12-04. Scope: continue the existing project, protect the active training
run, and complete opponent deployment detection, state reconstruction and
offline checkpoint inference. Nothing was sent to the official game.

---

## 1. What already existed (verified in the tree)

- **Engine/binding**: `clash_royale_env.pyd` (Python 3.11), 18×34 board,
  13,977-float observation, `inject`, `note_played_card`, tower setters.
- **Policy**: `python_ai/models/net.py` MicroRoyaleNet, 1,899,992 parameters;
  `python_ai/models/perception_encoder.py` maps `GameState` → 13,977 floats and
  leaves the opponent cycle blocks zero by design.
- **Perception**: vendored `perception/clashroyalebuildabot/` (MIT) with the
  97-class ONNX unit detector (`units_M_480x352.onnx`) and card reader;
  `perception/live/adapter.py` already converts bodies to `UnitObservation`s
  (off-board filter, unit→card map, per-unit HP, badge side cross-check).
- **Tracking**: hand/cycle/deck/opponent-elixir trackers are complete and tested
  (`track/cycle.py`, `track/opp_deck.py`, `track/opp_elixir.py`).
- **The gap**: `perception/detect/placements.py` raised
  `DetectorNotTrainedError`. Per-frame enemy bodies existed; the temporal step
  that turns them into "a card was deployed here, now" did not. That is the
  work below.

## 2. Files added or modified

Added:

| File | Purpose |
|---|---|
| `perception/track/unit_tracks.py` | Temporal association of bodies; tracks, baseline board, multi-body grouping |
| `perception/live/opponent_state.py` | Composes tracker + deck/cycle + elixir into one per-match estimate |
| `perception/live/debug_view.py` | Annotated frames (blue ally / red enemy) + `debug.jsonl` |
| `perception/tools/make_temporal_fixture.py` | Builds a "body appears" fixture from one real capture |
| `perception/tests/test_opponent_deployments.py` | 22 focused tests |
| `perception/tests/test_opponent_perception_chain.py` | Real-pixel chain + static-board control |
| `demo.ps1` | Five demo modes, read-only by default |
| `integration/checkpoints/epoch_207.pt` | Isolated copy of a completed checkpoint |
| `integration/frames_appear/`, `integration/debug/` | Fixture and debug output |

Modified:

| File | Change |
|---|---|
| `perception/detect/placements.py` | Stub replaced with tracker-backed deployment detector |
| `perception/live/mvp_loop.py` | Free-running match clock, opponent estimation each board, `--debug-dir`, `--opp-elixir`, per-row opponent column, summary |
| `perception/contracts.py` | `GameState.opp_deployments`, `GameState.opp_elixir_estimate` (defaults, no layout change) |
| `perception/README.md` | Stage-3 status, design, commands, test count |

No change to `python_ai/`, `include/`, `src/`, the active run, its checkpoints,
its logs, the observation layout, or the model architecture.

## 3. Opponent detection implementation

Detection is built on the detector that was already present; no second model
was trained or vendored.

1. **Associate** bodies to tracks: every (track, detection) pair of the same
   team scored by distance (class switch penalised), assigned cheapest-first.
   Detector order cannot change the result. A class flip on a tracked body is a
   label correction, not a second deployment.
2. **Confirm** a new track on its second observation (one-frame phantoms and
   spell flashes cannot confirm).
3. **Prime on the first board**: bodies already visible are followed but never
   reported. This fixed a real bug found by the static-board control, which
   initially reported 3 "deployments" for a motionless board.
4. **Group** multi-body cards (Skeletons ×3 → one event with `bodies=3`) by same
   class, same team, ≤3 tiles, ≤6 ticks.
5. **Side check**: a body whose level badge says ally is never emitted as an
   opponent play, even if the detector's side model disagrees. Being on the
   opponent's half is not used.
6. **Backdate** each event to its first sighting; suppression prevents a second
   event for the same card within 12 ticks / 3.5 tiles.

Events flow into the existing `OpponentDeckTracker` and `OpponentElixirTracker`
(regenerate to the play's tick, then debit), producing observed deployment
history, deck discovery, cycle estimate and a labelled elixir **estimate**.

## 4. Vision models used, and their origin

- `perception/clashroyalebuildabot/models/units_M_480x352.onnx` — vendored from
  **Pbatch/ClashRoyaleBuildABot** (MIT), reached through `live/adapter.py`.
- `side.onnx`, card/elixir/tower readers — same vendored project.
- No pretrained gameplay policy, no external API calls, no new weights
  downloaded. The trained policy is the project's own checkpoint.

## 5. Checkpoint used

`integration/checkpoints/epoch_207.pt`, copied read-only from
`runs/hackathon-main/checkpoints/epoch_207.pt` (22,862,549 bytes).

Verified metadata: `epoch=207`, `episodes_completed=6536`, `obs_size=13977`,
`deck=[15, 6, 25, 40, 24, 72, 33, 7]` (matches `python_ai.deck.DEFAULT_DECK`).
Loaded on **CPU** (`torch.set_num_threads(2)`), `eval()`, under
`torch.no_grad()`, LSTM hidden state reset on match start only. Note that
training has since advanced past this checkpoint (epoch 236 at 21:06), so this
is a verified completed snapshot, not the newest artifact.

## 6. Test results

| Area | Result | Evidence |
|---|---|---|
| Capture and calibration | **PASS (previously)** / **BLOCKED (live)** | Existing Windows.Graphics.Capture path and profiles were not re-run against a live window today; no battle frame was available. |
| Troop identification | **PASS** | Real frame through the vendored detector, 3 enemy bodies, 196–886 ms depending on machine load. Known ~15% class-error rate is inherited from upstream. |
| Team ownership | **PASS (unit)** | Badge-contradiction test: opponent-labelled body with `badge=ally` produces no deployment; missing badge is not a disagreement. |
| Coordinate conversion | **PASS** | Team-1 mirror asserted: engine y 20 → contract y 13 on a 34-row board. |
| Deployment tracking | **PASS** | 22 focused tests: moving body, 1-frame gap, retirement, multi-body, duplicate suppression, class flip. |
| Duplicate deployment prevention | **PASS** | 10-frame moving body → exactly 1 event; static 4-board real-pixel control → 0 events. |
| Missing detections | **PASS** | One-frame gap keeps the track; long gap retires and a return is a new body. |
| Observation encoding | **PASS** | `test_perception_encoder` suite still green; 13,977 floats, layout untouched. |
| Checkpoint loading | **PASS** | Epoch 207 loads, deck/size assertions pass, 1,899,992-parameter net. |
| Recurrent state | **PASS** | Hidden state persists between decisions; reset only on match transition. |
| Action validity | **PASS** | Engine-legal and actuator-reachable masks applied; run chose a spell on slot 2, tile (5,2). |
| Battle-state detection | **PASS** | 2-frame enter debounce observed in replay (`not in game` → `in_game`). |
| Stale-frame rejection | **PASS** | Existing `ActionGate` tests still green. |
| Emergency stop | **PASS (not exercised today)** | Existing Esc-path tests green; no live window. |
| Safe dry run | **PASS** | 2 taps issued in dry run, 0 sent. |

Whole suite: **474 passed, 1 skipped** (69 s on the final run; 94 s under heavier
load) with
`perception/.venv/Scripts/python.exe -m pytest perception/tests -q` from the
repo root. The single skip is the pre-existing unresolved one.

The real-pixel chain test is the important one: a body masked for the first
boards and revealed later yields **exactly one** deployment (Giant, tick = first
sighting), and the same body present from board 1 yields **zero**.

## 7. Detection accuracy and latency

**Accuracy: not claimed.** There is no hand-labelled real battle video in the
repository, so precision/recall cannot be measured. What is measured is
behavioural: 1 appearance → 1 event, 0 appearances → 0 events, and no duplicate
events on 10 consecutive frames of a moving body. Any accuracy figure here
would be fabricated.

Latency measured today on this machine, **with training active**:

| Stage | Measured |
|---|---|
| Unit detector (CPU EP, 2 threads) | 196 ms median (2-board run) / 886 ms median (3 runs, heavier load) / 1127 ms median (12-board run) |
| Adapter (GameState) | 29–206 ms (median by run) |
| Policy decision (CPU, epoch 207) | **13 ms median**, 7 ms min, 344 ms first call |
| Decision loop per iteration | 354–404 ms unloaded; 1.5–1.9 s under detector contention |
| Capture | ~100 ms (previously measured, not re-measured today) |

Sub-second vision + inference was achieved when the box was quiet (196 + 13 ms)
and **not** achieved under full training load (886 + 13 ms). The bottleneck is
the ONNX detector, not the new logic: policy inference is 1.5% of the budget.

## 8. Training process status

Running and untouched: `runs/hackathon-main/checkpoints` advanced from epoch 216
(20:39) to **epoch 243** by the end of this session; GPU 7–12% utilisation,
1,314–1,318 MiB of 6,141 MiB VRAM; progress log not modified. All perception work ran
on CPU with 2 ONNX threads and 2 torch threads. No checkpoint, log, script,
`.pyd` or `python_ai/` file was written.

## 9. Remaining limitations

1. **No live battle frame today.** Google Play Games was not driven into a
   match; no input was sent. Live capture, lobby/battle/connection-loss
   transitions and real-window calibration remain **BLOCKED** on an operator-run
   Training Camp or Friendly Battle.
2. **Spells are invisible** to deployment detection (no body). Fireball/The Log
   plays are therefore missing from the opponent history and the elixir debit.
3. **First-board bodies** are deliberately not reported; joining a match late
   loses the opening plays.
4. **Opponent cycle observation block is still zero.** `GameState` now carries
   the deployment history, but `perception_encoder` does not write it into the
   observation; the documented route is `ClashEnv.note_played_card(1, id)` on a
   persistent estimator/mirror, which is the next step. The elixir *spend* can
   be written with `--opp-elixir`, off by default because it is a lower bound.
5. **Match clock is free-running** from the first in-match board, anchored up to
   one board (~1 s) late; phase uses standard ladder boundaries (assumption).
6. **No precision/recall** until a labelled match is recorded.
7. **Actuator is dry-run only**; `--act` remains opt-in and no authorization for
   automated input to the official game has been established.
8. `integration/` is untracked and contains a checkpoint copy and debug images;
   do not commit it without a decision on checkpoint storage.

## 10. Exact PowerShell commands

Run from `C:\Class Royale`.

```powershell
# Mode 1 — read-only live capture (enter Training Camp/Friendly Battle manually)
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py `
  --window "Clash Royale - DhAKsItH21" --seconds 20 --actuator windows `
  --debug-dir integration\debug

# Mode 2 — recorded analysis with opponent detection (builds the fixture if needed)
.\perception\.venv\Scripts\python.exe perception\tools\make_temporal_fixture.py `
  --frame perception\tests\assets\tower_numerals_2030_549x976.jpg `
  --out integration\frames_appear --reveal-at 12 --frames 36
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py `
  --frames integration\frames_appear --frames-fps 6 --seconds 9 `
  --debug-dir integration\debug --hand deck_pool

# Mode 3 — the same, with the trained checkpoint deciding on CPU
.\perception\.venv\Scripts\python.exe -u perception\live\mvp_loop.py `
  --frames integration\frames_appear --frames-fps 6 --seconds 9 `
  --debug-dir integration\debug --hand deck_pool `
  --policy checkpoint --ckpt integration\checkpoints\epoch_207.pt

# Mode 4 — autonomous play in the LOCAL simulator only (50 fixed-seed games)
.\python_ai\venv\Scripts\python.exe python_ai\train_hackathon.py `
  --device cpu --evaluate integration\checkpoints\epoch_207.pt

# Mode 5 — offline dashboard
Start-Process .\dashboard.html   # then open submission\logs\progress.jsonl

# All five through the launcher
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 3

# Focused verification
.\perception\.venv\Scripts\python.exe -m pytest perception/tests -q
```

## 11. Does training need to be stopped manually?

**No, not for anything implemented here.** Detection, reconstruction, debug
output and CPU policy inference are complete and tested alongside training.
Two optional activities would want the GPU/CPU to themselves and should be run
after training ends or paused deliberately:

- **Mode 4** (`--evaluate`, 50 simulator games) — heavy; use `--device cpu` if
  it must run concurrently, or wait for the run to finish.
- Re-measuring latency without contention, and any DirectML performance work.

The supervisor should stop training themselves if the demo needs the GPU; this
session did not stop, restart or modify it.

## 12. Priority result and next step

Completed this session: **P1 opponent troop detection, P2 deployment event
tracking, P3 reconstruction (deck/cycle/elixir estimate + match clock), P4
checkpoint inference, P7 debugging output and documentation** (mode launcher and
this report). Tested offline only.

Remaining, in order: **P5 end-to-end authorized gameplay validation** (needs a
live Training Camp session and an operator decision on input), then **P6
performance** (detector is 98% of latency; DirectML/ORT threads, re-measure),
then feed `opp_deployments` into the engine's `note_played_card` so the
observation's opponent-cycle block stops being zero.

---

## Addendum — training finished, cycle integration landed (2026-12-04)

Training exited normally at epoch 250 (7994 episodes, 1250 PPO updates,
evaluation 100% on 50/50 simulator matches); all `runs/hackathon-main/`
artifacts were left untouched. `epoch_250.pt` was copied to
`integration/checkpoints/epoch_250.pt` and verified
(`epoch=250`, `episodes_completed=7994`, `obs_size=13977`,
`format=hackathon-v1`, deck `[15,6,25,40,24,72,33,7]`), which is exactly
`python_ai.deck.DEFAULT_DECK` and therefore the live deck.

The opponent-cycle integration is no longer open: `perception/live/opponent_cycle.py`
records confirmed team-1 deployments once each, in chronological order, drops
unknown ids, and `perception_encoder.encode(..., opponent_plays=...)` fills
the two `NUM_CARD_IDS` blocks with the engine's own semantics. A test pins
the live fill equal to `ClashEnv.note_played_card(1, id)`'s observation, and
the whole perception suite is **482 passed, 1 skipped**.

Measured on the isolated `epoch_250.pt`, CPU, training finished:
confirmed Giant + Princess plays change 4 observation features (all inside the
cycle block), logit max |diff| 2.00, probability max |diff| 0.47, and the
chosen slot moves 0 -> 2, with the legal mask unchanged (5/5). On
`epoch_207.pt` the same test moved the logits but not the slot; both results
are reported as measured.

Perception latency (training inactive): detector median 191.6 ms (82.1%),
`build_game_state` 29.7 ms, decode+resize 12.2 ms; policy `decide` median
3.6 ms (min 3.0, max 4.5). The replay loop's per-decision 264 ms is
detection plus the confirmer/actuator path, not the policy.

Generalization (measured independently, after training):

  * epoch 250 vs epoch 207, 8 side-swapped pairings: 0.6875 (11/16 decisions),
    95% CI [0.5625, 0.8750] — the final net is stronger.
  * epoch 250 vs the engine heuristic at 1.35x elixir, 32 paired openings:
    0.6875. This is NOT the reported 100% evaluation win rate; that figure
    came from the training harness, and this independent protocol does not
    reproduce it.
  * epoch 250 across 15 meta opponent decks, unseen seeds (987654), teacher
    stage 3, 2 episodes/deck, greedy: mean win 0.133 (1.000 on the 2.6 mirror,
    0.500 on X-Bow and Wall Breakers, 0.000 on the other 12). Off-deck play is
    the weak spot, not the mirror.

Not yet run: the DirectML provider, and a larger per-deck sample (2 episodes
is a screen, not a rate). Live battle validation remains BLOCKED on a manually
started battle; no input was ever sent to the official game. `NEXT_TASKS.md`
holds the exact commands.

---

## Addendum 2 — generalization, fine-tuning, Windows capture (2026-12-04)

**Root cause of the 100%-vs-weak gap.** `train_hackathon.evaluate` is a
mirror-only protocol: same deck both sides, C++ builtin heuristic, 1.0x elixir,
50 games from one seed base. Re-running that protocol (`net_ab`, greedy,
paired openings, 50 games) gives **0.98**, so the trained number is real but
protocol-specific. The weak numbers came from other protocols: 1.35x opponent
elixir (0.688, n=32) and the UtilityTeacher at stage 3 across 16 meta decks
(mean **0.083**, 48 games, seed 555001; saved under
`integration/eval/baseline/`). Training never met off-deck or teacher
opponents, so the checkpoint is a mirror specialist.

**Fine-tuning.** `python_ai/train_generalization.py` resumes epoch 250 via the
existing `HackathonTrainer` (same PPO, net, 13,977-float observation,
1,899,992 params), with 3/8 mirror workers to protect the Hog Cycle matchup
and 5/8 UtilityTeacher workers on the meta pool (stages 3/4), excluding three
held-out decks. Outputs only under `runs/hackathon-generalization/`; the
`--init` file is read and copied, never modified (SHA-256 verified identical
after this work). Smoke test: resumed at update 1251, saved epoch 251, eval
logged (mirror 1.000/6, held-out 0.000/2 each), 74 s, 57.9 steps/s, CUDA peak
76.3 MiB. Not launched further.

**Windows capture.** The earlier BlueStacks reference was only the CLI default
(`--actuator bluestacks`, `--window "BlueStacks App Player"`); the Windows
actuator and WGC capture already exist and target Google Play Games. Verified
read-only against the live GPG window `Clash Royale - DhAKsItH21` (477x770):
37 frames, 216 ms producer period, detector 183.7 ms, 0 inputs sent.

**Demo.** `demo.ps1` now has `-Model original|generalization` plus modes 1-6
(read-only capture, recorded analysis, recorded + decisions, simulator,
dashboard, held-out matchup evaluation). Mode 3 verified with epoch 250.

Tests after these changes: perception **482 passed, 1 skipped**; training-side
opponent-cycle **8 passed**.
