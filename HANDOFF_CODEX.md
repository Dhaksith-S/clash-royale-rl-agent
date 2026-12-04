# HANDOFF — Clash Royale RL Agent

Last updated: 2026-12-04, during active generalization training. Read this first;
do not repeat the repository investigation.

## 1. Objective

An autonomous Clash Royale agent trained **only in a deterministic local C++
simulator** (no external pretrained weights, no gameplay APIs). The shipped
agent plays the 2.6 Hog Cycle deck:

`Hog Rider, Musketeer, Cannon, Ice Golem, Skeletons, Ice Spirit, The Log, Fireball`
(card ids `15, 6, 25, 40, 24, 72, 33, 7`).

Two workstreams:

1. **Policy / training** in `python_ai/` (CNN+LSTM recurrent PPO).
2. **Perception** in `perception/` (read-only screen capture and state
   reconstruction for the official game, plus simulator-adjacent tooling).

Official-game interaction is **read-only**. Autonomous play is only in the
local simulator. No automated input has ever been sent to the official game.

## 2. Architecture

### Simulator
- C++17 deterministic engine: `src/`, `include/core/`.
- `GameManager`, `ClashEnv`, card registry, `GameLogger` (`save_log` -> JSON
  replay with `cardMeta`, per-tick entities, hands, elixir, `result`).
- Python bindings: `clash_royale_env.pyd`, built from `src/bindings.cpp`
  (`ClashRoyaleEnv`, observation size 13,977).
- Build: CMake + Ninja (`build_ninja/`, `CMakePresets.json`). Do not modify
  while training runs.

### Policy
- `python_ai/models/net.py` — `MicroRoyaleNet`: CNN tower/troop encoder + LSTM
  (hidden 256) + card head + spatial placement head + value head.
- **1,899,992 trainable parameters**, observation **13,977** floats.
- `python_ai/models/policy_io.py` — `load_net` accepts a training checkpoint
  (`{"model": ...}`) or a bare state dict, with a lossless width-extension path.
- Decision path: `policy_head` -> `greedy_from_logits`; one decision advances
  10 simulator ticks (`SKIP = 10`). CPU inference median ~3.6 ms.

### Training
- `python_ai/train_hackathon.py` — original trainer (`HackathonTrainer`, PPO,
  format `hackathon-v1`, checkpoint metadata `epoch`, `update`,
  `episodes_completed`, `deck`).
- `python_ai/train_generalization.py` — fine-tune entry point. Reuses
  `HackathonTrainer`, the same net/obs/PPO, `MicroRoyaleEnv` `opponent` and
  `deck_pool`; **3 mirror workers / 5 teacher workers** at 8 envs.
- Held-out decks (never trained on): `royal_hogs_furnace`,
  `graveyard_control`, `mega_knight_ram`.
- Eval seed `880001`; mirror 20 games + 5 games/deck held-out at teacher stage 4.
- Original training eval protocol: mirror deck, C++ heuristic, 1.0x elixir,
  50 games, `EVAL_SEED=71501`.

### Perception
- `perception/capture/window.py` — Windows Graphics Capture (`WindowSource`).
- `perception/actuator_windows.py` — **only** an actuator for an authorized
  local/test target; the live loop defaults to `--actuator bluestacks` and in
  read-only runs sends nothing (`--actuator windows` still requires a policy;
  use `--seconds` bounded runs).
- `perception/detect/placements.py`, `perception/track/unit_tracks.py`,
  `perception/live/opponent_state.py`, `perception/live/opponent_cycle.py`.
- `OpponentCycle.encode` is wired into `perception_encoder.encode(...,
  opponent_plays=...)`; cycles are part of the 13,977-float observation.
- `perception/live/debug_view.py` writes `board`, `decision`, `observation`
  JSONL plus annotated frames.
- Spell detection: `perception/detect/spells.py` is an **interface only**
  (see §10).

### Viewer
- `web/viewer.html` — existing replay viewer (arena, towers, hands, elixir,
  timer, event log, entity inspector, playback/scrub/speed, result overlay).
- Now also reads `demoMeta` and `?replay=<url>&tick=<n>&autoplay=1` over HTTP.

## 3. Original training results (epoch 250, preserved)

Checkpoint: `integration/checkpoints/epoch_250.pt` (also
`runs/hackathon-main/` and `submission/checkpoints/` lineage). Metadata:
`epoch=250`, `update=1250`, `episodes_completed=7994`, obs 13,977,
`format=hackathon-v1`, SHA-256 prefix `770da7b081ba6034` (matches the source
copy used for integration).

| Protocol | n | Win rate |
|---|---:|---:|
| Original fixed-opponent eval | 50 | 1.000 |
| Independent mirror (heuristic, 1.0x), seed 71501 | 50 | 0.980 |
| Mirror vs 1.35x heuristic | 32 | 0.6875 |
| UtilityTeacher stage 3, 16 meta decks, seed 555001 | 48 (3/deck) | **0.083** mean |

Saved baseline evidence: `integration/eval/baseline/summary.json`,
`integration/eval/baseline/epoch_250_teacher3_seed555001.json`.
Do **not** overwrite epoch 250; it remains the comparison baseline.

## 4. Active generalization training

Command the user started manually (do not stop or modify):

```powershell
python_ai/venv/Scripts/python.exe -u python_ai/train_generalization.py `
  --init "C:/Class Royale/integration/checkpoints/epoch_250.pt" `
  --updates 400 --num-envs 8 --device cuda
```

Output root: `runs/hackathon-generalization/`.
- checkpoints: `runs/hackathon-generalization/checkpoints/epoch_*.pt`
- eval: `runs/hackathon-generalization/eval/eval_epoch_*.json`
- progress log: `runs/hackathon-generalization/progress.jsonl`
- tensorboard: `runs/hackathon-generalization/checkpoints/tensorboard/`

### `--updates 400` means **400 additional updates**

Verified read-only in `train_hackathon.py`:
`target = self.update + args.updates`; resume loads `update=1250`, so the run
stops at **update 1650**. With `--checkpoint-every 25`, expect epochs
**251–266** (16 saves). `epoch` increments with updates, not episodes.

### Corrected runtime / episode estimate

Observed from the first save (epoch 251, `update=1275`, 25 updates):
- episodes 7994 -> 8168 = **+174 episodes per 25 updates**, ~7 episodes/update
- ~7 minutes wall time for those 25 updates including the eval (20 mirror +
  15 teacher games)
- therefore 400 updates ≈ **~2,800 additional episodes** (not 40k) and
  roughly **90–120 minutes** at the observed rate, including 16 evals.
The docstring in `train_generalization.py` still says "~40k episodes, 30–45
min"; that is stale. Do not edit the file while training is active.

Current state at handoff:
- latest checkpoint `epoch_253.pt`: `update=1325`, `episodes=8517`
- evals `epoch_251` and `epoch_252`: **mirror 1.000 (n=20)**, held-out
  **0.000 (n=5/deck)** both. Tiny sample; no transfer evidence yet.
- a stale `eval_epoch_001.json` and a stale `progress.jsonl` epoch-1 line exist
  from an earlier short run; the comparison tool ignores them. Do not delete
  files from the active run while it is training.

## 5. Completed functionality

### A. Visual autonomous simulator demo (Priority 1) — WORKING
New `python_ai/tools/demo_match.py`:
- loads any checkpoint with `load_net` (clean-load reported)
- plays **one complete match** in the C++ simulator with the real policy
  (greedy, no hardcoded decisions)
- opponent is the C++ `HeuristicOpponent`; opponent deck is `mirror` or any
  `meta_decks.json` name
- saves a viewer replay, annotates every decision (`annotate_replay_with_agent_info`)
- adds `demoMeta` (checkpoint, epoch/update, opponent deck, seed, inline
  decisions/plays, outcome) and prints the result

Verified twice with epoch 250:
- seed 7: 180 decisions, 43 cards played, blue win, reward +1.00, 1801 ticks
- seed 12: 168 decisions, 33 cards played, blue win, reward +1.00, 1673 ticks
- `web/viewer.html` loaded over HTTP at tick 0 and tick 600; screenshot
  `integration/viewer_demo_tick600.png` shows troops, tower HP (one red
  princess destroyed), elixir 2.0, hands, playback controls, Agent Brain value
  **+3.377**, and Match Setup (epoch 250 / update 1250 / opponent deck).

`demo.ps1 -Mode 7` starts a hidden local HTTP server and opens the viewer with
`autoplay=1`. It verifies the port actually serves this repo's viewer and fails
clearly if another server occupies it. **This is playback of a completed local
simulation, not live capture.**

### B. Checkpoint comparison (Priority 3) — WORKING
New `python_ai/tools/compare_checkpoints.py` (read-only):
- parses `eval/eval_epoch_*.json`, falls back to `progress.jsonl`
- ignores torn JSON lines and records at/below epoch 250 (prints why)
- reports epoch, update, mirror + n, held-out mean + n/deck, episodes, size,
  checkpoint path
- loads checkpoint metadata safely; partial/corrupt files show `BAD` and are
  never eligible
- recommends by held-out rate first, mirror second, requiring mirror >= 0.85,
  >=10 mirror games, >=5 games/deck, and **>0 held-out wins**; otherwise it
  explicitly says keep epoch 250
- prints a matched fresh-seed protocol (seed `20261205`, 8 games/deck, stage 4,
  plus a 50-game mirror vs epoch 250)

Run (real output at handoff):
`epoch 251 | update 1275 | mirror 1.000 n=20 | held-out 0.000 n/deck=5 | 8168 eps | 22.9M`
-> "keep epoch 250 for now".

### C. Windows battle perception (Priority 2) — PARTIAL
Verified in this/previous session:
- WGC read-only capture against `Clash Royale - DhAKsItH21` (477x770), 37
  frames, ~216 ms producer period, no inputs sent (lobby only).
- Fixture end-to-end run (synthetic temporal fixture built from a real frame):
  exit 0, **10 debug JSON lines, 5 annotated frames**, tower numerals read
  (8 readings, 12 bar fallbacks), **1 opponent deployment detected (Giant)**,
  cycle/observation written, 4 taps recorded **dry-run (none sent)**.
- Debug records include `kind`, `board`, `elapsed_ms`, `age_ms`, `mode`,
  `slot`, `tile`, `why`; a decision row measured `elapsed_ms=1116.5`.
- **Not yet validated inside a real battle.** No battle recording exists
  (`integration/frames/battle_549x976.jpg` is one still; no temporal frames).
  Lobby frames, stale-frame/age handling and match-transition handling are
  implemented but only fixture-tested.

### D. Spells (Fireball / The Log) — NOT IMPLEMENTED
Only `perception/detect/spells.py` interface exists. No labelled temporal
recordings/templates. Do not guess; collect labelled battle frames first.

## 6. Exact working commands

Run from repo root (`C:\Class Royale`). PowerShell.

Visual demo (original model):
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original
```

Visual demo (newest completed generalization checkpoint, any opponent deck):
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model generalization -OppDeck royal_hogs_furnace -Seed 21
```
If port 8765 is busy: add `-Port 8766`. Stop the hidden server with:
```powershell
Get-NetTCPConnection -LocalPort 8765 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess }
```

Regenerate a replay directly (no server):
```powershell
python_ai\venv\Scripts\python.exe python_ai\tools\demo_match.py `
  --checkpoint integration\checkpoints\epoch_250.pt `
  --opp-deck mirror --seed 7 `
  --out replays\demo_epoch250_mirror.json
```
Use an absolute `--checkpoint` if you run from another cwd.

Viewer: `web/viewer.html` (drop a replay JSON, or use the HTTP URL above).
Controls: play/pause, step, scrub, speed; `tick`/`autoplay` URL params.

Checkpoint comparison:
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 8
# or
python_ai\venv\Scripts\python.exe python_ai\tools\compare_checkpoints.py
```

Read-only Windows capture (no input sent; run before manually entering a battle
or while in one; window title must match):
```powershell
perception\.venv\Scripts\python.exe -m live.mvp_loop `
  --window "Clash Royale - DhAKsItH21" --actuator windows --seconds 220 `
  --policy checkpoint --ckpt integration\checkpoints\epoch_250.pt `
  --debug-dir integration\battle_validation
```
This command must run with cwd `perception` (or use
`perception\live\mvp_loop.py`). Outputs `board`/`decision`/`observation` JSONL
and annotated JPGs. It is dry-run by design for the official game.

Recorded/fixture analysis without a policy:
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 2
```
Original training-protocol evaluation (50 mirror games; CPU-heavy, avoid while
training):
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 4 -Model original
```
Held-out deck screening (small sample; avoid while training):
```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 6 -Model generalization -EvalEpisodes 2
```
Dashboard: `demo.ps1 -Mode 5` (offline `dashboard.html`).

## 7. Files added / modified (uncommitted; do not commit/push)

Added this session:
- `record_battle.ps1` (standalone read-only battle recorder)
- `python_ai/tools/evaluate_final.py` (final identical-protocol evaluation)
- `python_ai/tests/test_demo_tools.py` (8 focused tests)
- `python_ai/tools/demo_match.py` (simulator replay generator, real policy)
- `python_ai/tools/compare_checkpoints.py` (log comparison + recommendation)
- `HANDOFF_CODEX.md`
- `replays/demo_epoch_250_mirror_seed7.json`, `..._seed11.json`,
  `..._seed12.json` (generated artifacts; `replays/` may be ignored)
- `integration/viewer_demo.png`, `integration/viewer_demo_tick600.png`
- `integration/debug_battle_fixture/` (fixture run output)

Modified this session:
- `demo.ps1` (modes 7 and 8, `-OppDeck`, `-Seed`, `-Port`, checkpoint size
  guard, viewer/port validation, default mode 7)
- `web/viewer.html` (demo metadata panel/badge, safe `?replay` auto-load,
  `tick`/`autoplay` params)
- `perception/live/debug_view.py` (raw unannotated JPEG, ISO capture time,
  lobby boards with no opponent estimate)
- `perception/live/mvp_loop.py` (write lobby/invalid boards to debug JSONL)

Earlier uncommitted work (also present, from the previous session):
- `python_ai/train_generalization.py` (new)
- `perception/live/opponent_cycle.py`, `perception/live/opponent_state.py`,
  `perception/live/debug_view.py`, `perception/track/unit_tracks.py` (new)
- `perception/detect/spells.py` (interface only)
- `perception/tests/test_opponent_cycle_observation.py`,
  `test_opponent_deployments.py`, `test_opponent_perception_chain.py` (new)
- `perception/tools/check_opponent_observation.py`,
  `perception/tools/make_temporal_fixture.py` (new)
- `python_ai/models/perception_encoder.py`, `perception/contracts.py`,
  `perception/detect/placements.py`, `perception/live/mvp_loop.py`,
  `perception/README.md` (modified)
- `NEXT_TASKS.md`, `LIVE_INTEGRATION_REPORT.md`,
  `integration/eval/baseline/*`, `integration/checkpoints/epoch_250.pt`,
  `integration/checkpoints/epoch_207.pt` (new artifacts)
- `submission/checkpoints/epoch_086.pt`, `epoch_094.pt` were already modified
  at session start; don't overwrite them.

## 8. Tests actually run (this session)

| Check | Result |
|---|---|
| `demo_match.py` full match, epoch 250, seed 7 | PASS — 180 decisions, blue win |
| `demo_match.py` full match, epoch 250, seed 12 | PASS — 168 decisions, blue win |
| Viewer HTTP + auto-load + metadata | PASS — 200/200, screenshots at tick 0/600 |
| `compare_checkpoints.py` on real run | PASS — parsed epoch 251, ignored stale epoch 1 |
| `perception/tests/test_opponent_cycle_observation.py` | **8 passed** |
| `python_ai/tests/test_match_outcome_is_the_only_scorer.py` | **2 passed** |
| `py_compile` both new tools | PASS |
| Fixture `live.mvp_loop` (9 s, deck_pool, dry-run) | PASS — 10 debug lines, 1 Giant deployment |
| `record_battle.ps1` live lobby smoke (8 s) | PASS — CONNECTED, LOBBY, 5 raw + 5 annotated frames, 236.7 ms detect, no input |
| `python_ai/tests/test_demo_tools.py` | **8 passed** (corrupt checkpoint, torn log, stale epoch, bad deck, replay integrity, read-only argv) |
| `evaluate_final.summarize` on real baseline JSON | PASS — 4W/43L/1D, win 0.083, CI [0.033, 0.196] |
| `record_battle.ps1` missing-window path | NOT TESTED (window was present); static argv safety test passes |
| Perception full suite | 482 passed, 1 skipped (previous session; not re-run) |

No failed tests. Unknown/untested: real in-battle capture, generalization
checkpoint beyond epoch 251, viewer on browsers other than headless Chrome.

## 9. Recommended checkpoint selection

1. Let training finish (epoch ~266). Do not interrupt.
2. `demo.ps1 -Mode 8` to see all epochs; ignore the *newest* assumption.
3. Shortlist on held-out mean with >=5 games/deck and mirror >=0.85, preferring
   >0 held-out wins. Epoch 251 currently: 1.000 mirror / 0.000 held-out — keep
   epoch 250.
4. Re-evaluate the shortlist **and epoch 250** on fresh seed `20261205`
   (`measure_deck_matchups`, 8 games/deck, stage 4) and 50-game mirror
   (`net_ab`). Use those paired numbers for the final pick.
5. Replace the shipped model only if mirror stays >=0.95/50 **and** fresh
   held-out beats epoch 250. Copy (never move) the chosen file to a new name;
   never overwrite `integration/checkpoints/epoch_250.pt`.

## 10. Known bugs / limitations

- **No real-battle perception validation.** Only lobby WGC and fixture runs.
  Battle-state transitions, stale frames and connection loss are handled in
  code but unproven on real footage.
- **Spell detection absent.** Fireball/The Log need labelled recordings.
- Fine-tune eval samples are tiny (20 mirror, 5/deck); 0.000 held-out is not a
  stable estimate, it is a lack of evidence.
- Baseline diverse protocol (stage 3, 16 decks) is **not** comparable to
  fine-tune holdout protocol (stage 4, 3 decks). Always run the matched
  protocol before claiming improvement.
- Stale `eval_epoch_001.json` / `progress.jsonl` epoch 1 from an earlier run;
  comparison ignores it. Clean only after training stops.
- `train_generalization.py` docstring runtime/episode estimate is stale (§4).
- `demo.ps1 -Mode 4` runs 50 CPU games; it competes with training.
- Viewer auto-load is HTTP-only (`file://` fetch is blocked); use mode 7.
- A hidden `python -m http.server` persists after mode 7; stop it with the
  documented command.
- `demo_match.py` uses `torch.load(weights_only=False)` through `load_net` for
  trusted local checkpoints only.
- Official game remains read-only; the Windows actuator is not authorized for
  autonomous official play.

## 11. Prioritized tasks for Codex

1. **Let training finish; then run the matched fresh-seed evaluation** for
   epoch 250 and shortlisted epochs. Produce one paired table; do not pick the
   newest by default.
2. **Real battle capture**: manually start a Training Camp/Friendly Battle, run
   the read-only command in §6, inspect `board`/`decision`/`observation` JSONL
   and annotated frames. Add regression fixtures from that footage.
3. **Spell detection** from those labelled frames: Fireball impact (circular
   blast + damage) and The Log (rolling ground spell), with confidence and
   temporal smoothing. Do not guess from single stills.
4. Add unit tests for `demo_match.py` (replay schema + `demoMeta`) and
   `compare_checkpoints.py` (torn lines, stale epochs, partial checkpoint).
5. Update `train_generalization.py` runtime docstring after training completes
   (episode/runtime correction in §4).
6. Optional: Mode 7 live simulator view is playback; a real-time viewer would
   need incremental simulator stepping and is not required for the demo.

## 12. Key technical decisions

- Keep epoch 250 untouched and separate: fine-tuning copies it into
  `runs/hackathon-generalization/checkpoints/` and resumes the copy.
- Reuse `HackathonTrainer` / `MicroRoyaleEnv` rather than a second PPO stack,
  so architecture, obs format and checkpoint compatibility are guaranteed.
- Mix mirror + teacher workers so the 98% mirror skill is not forgotten while
  learning diverse decks; hold out three decks for genuine transfer testing.
- Demo plays a **complete simulated match** and reuses `web/viewer.html`
  instead of building a real-time engine/viewer; this is reliable, inspectable
  and supports any future checkpoint.
- Comparison refuses to recommend zero-held-out-win checkpoints; preserving a
  strong baseline is better than promoting an unproven latest file.
- Read-only capture is dry-run for the official game by design; autonomous
  execution stays in the simulator.

## 13. Addendum — battle recorder, tool tests, final evaluation

### 13.1 Read-only battle recorder — WORKING IN LOBBY, BATTLE UNVERIFIED
`record_battle.ps1` (repo root) is standalone:
- auto-locates the GPG window by `MainWindowTitle` matching
  `^Clash Royale\s+-\s+` (browser titles are excluded), or accepts `-Window`
- resolves `-Model original|generalization` or `-Checkpoint` (newest completed
  >1 MB checkpoint only)
- starts `live.mvp_loop` on CPU with epoch 250, `--actuator windows`, and
  **never passes `--act`**; decisions are dry-run
- writes to `integration\battle_validation\battle_<timestamp>\`:
  `raw_XXXXXX.jpg` (unannotated), `frame_XXXXXX.jpg` (annotated),
  `debug.jsonl`, `capture_stdout.log`, `capture_stderr.log`
- prints capture CONNECTED only after a real board record, and live
  LOBBY / BATTLE / INVALID FRAME transitions
- stops on Enter or `-Seconds`, flushes records per line, then summarizes
  states, frame counts, decisions, observations, deployments, mean detect ms
- prints "No input was sent to the official game."

Verified read-only in the lobby (8 s): CONNECTED, LOBBY, 5 raw + 5 annotated
frames, mean detect 236.7 ms, zero decisions/deployments, no input. A real
battle still needs the account owner to enter one. Battle/invalid transitions
and connection-loss handling are implemented but not yet observed live.

```powershell
powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 420
```

### 13.2 Focused tool tests — 8 PASSED
`python_ai/tests/test_demo_tools.py`: corrupt checkpoint -> error, missing
checkpoint handling, torn/invalid progress lines, stale/baseline eval ignored,
unknown opponent deck rejected, generated replay integrity (ticks, result,
demoMeta, both 8-card decks), `--act` absent from the recorder argv, valid
checkpoint metadata (epoch 250, format, obs 13977).

```powershell
python_ai\venv\Scripts\python.exe -m pytest python_ai\tests\test_demo_tools.py -q
```

### 13.3 Final independent evaluation — IMPLEMENTED, NOT RUN
`python_ai/tools/evaluate_final.py` runs **one identical protocol** for every
checkpoint: all 16 pool decks (includes the 3 held-out decks), UtilityTeacher
stage 4, greedy, `--episodes` games/deck, fresh seed **20261205**. Reports
per-deck W/L/D, mirror row (`hog_26_mirror`), held-out subset, overall win rate
and Wilson 95% CI; skips missing/corrupt/wrong-format checkpoints safely.

```powershell
python_ai\venv\Scripts\python.exe python_ai\tools\evaluate_final.py `
  --checkpoints integration\checkpoints\epoch_250.pt `
                runs\hackathon-generalization\checkpoints\epoch_266.pt `
  --episodes 8 --seed 20261205 --out-dir integration\eval\final
```

Run only after training completes. This protocol does not include the builtin
mirror-vs-heuristic gate; keep the separate 50-game `net_ab` mirror check for
the >=0.95 replacement rule. The script's summarizer was validated on the real
baseline JSON (4W/43L/1D, 0.083, CI [0.033, 0.196]); the subprocess path was
not exercised while training is active.

### 13.4 Remaining issues after this addendum
- Real battle capture and spell detection still need labelled battle footage.
- Recording launcher's missing-window branch is untested (static argv test only).
- `evaluate_final.py` full subprocess run is untested by design (training active).
- Stale `eval_epoch_001.json` / progress epoch 1 still present; ignored by the
  comparison tool. Do not clean active run files while training.
- `train_generalization.py` runtime docstring remains stale (~40k episodes).
