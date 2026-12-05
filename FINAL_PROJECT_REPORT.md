# Final project report

## Recommendation and training status

The launcher defaults to the tracked **epoch 250** checkpoint at `submission/checkpoints/epoch_250.pt`. MicroRoyaleNet uses a CNN, a 256-unit LSTM, and recurrent PPO. It has **1,899,992 trainable parameters** and a **13,977-float observation**. The policy was initialized randomly, warmed up by imitation of simulator-generated play, and trained locally. The original run finished 250 epochs and 1,250 PPO updates with 7,994 completed episodes in about four hours.

The separate CUDA generalization run completed at **epoch 266 (1,650 PPO updates, 10,920 episodes)** on `runs/hackathon-generalization/`. On validation seed `880001` (`compare_checkpoints.py`), **epoch 259** leads the shortlist (`1.000` over `n=20` built-in mirror games and `0.267` over `n=15` held-out stage 4 games, including `0.800` on Graveyard Control), followed by **epoch 254** (`1.000` mirror, `0.200` held-out). Both epoch 250 and the shortlisted epochs pass `25/25 (100%)` standalone greedy mirror checks (`seed=71501`), while the full paired 16-deck stage 4 evaluation (`demo.ps1 -Mode 9 -Seed 20261206`) remains pending before promoting a fine-tuned candidate over `epoch_250.pt`. Both epoch 250 copies still hash to `770da7b081ba60344f85bcd07456ef05da4b76e3159473b531a1ef0a6541489a`.

## Live application & optimization update (`submission-main`)

The interactive dashboard binds read-only WGC to the selected window handle, excludes dashboard and browser surfaces, and publishes MJPEG independently of perception. The server serializes mode changes and stops the previous worker before starting the next mode. Capture and encoder FPS have separate counters. An isolated Windows desktop receives a regular PowerShell launch hint.

PBatch ONNX sessions are reused. The optional card embedder identifies broader card art than the original deck-constrained templates. The runtime displays unknown and off-deck results explicitly. Clock OCR anchors from the visible HUD. The previous wall-clock estimate began at the first recognized battle frame, which gave a wrong countdown when attaching mid-match.

Three seed-7 local GUI runs reached tick 1,800 with Blue winning and 36 confirmed deployments in each. They tested Windows OS input with the project Tk surface in the foreground. A click receipt requires the issued match and decision identities and the intended slot and tile. Engine confirmation requires a recorded card play. The first two runs sent 86 clicks each. The final gate checks the engine's play conditions on a snapshot before input and reduced that count to 72. [Current match and stage measurements](SUBMISSION_STATUS.md)

## Real-game capture and perception

A six-second read-only Windows Graphics Capture smoke landed **inside a real battle**. It saved 48 lossless PNGs at 513×912, with source timestamps at 7.81 FPS and zero reported queue drops, stalls, invalid crops or write failures. Offline analysis sampled 12 boards, wrote six annotated frames and logged five decisions, with zero automated input. The visible hand differed from 2.6 Hog Cycle and the clip started about 32 seconds into regular play. It provides partial perception evidence. A complete practice recording with the intended deck is still required.

| Manual review on the short clip | Earlier analysis | Revised analysis |
| --- | ---: | ---: |
| Battle screen recognition | 12/12 | 12/12 |
| Visible hand-slot identity, off-deck capture | 3/42 | 3/42 |
| Friendly elixir mean absolute error, 12 samples | 0.17 elixir | 0.17 elixir |
| Regular timer mean absolute error, 11 samples | 32.30 s | 0.38 s with a manual anchor |
| Unit identity, side and location within two tiles, four boards | 4 true positives, 10 false positives, 6 misses | Same |
| Unit precision / recall on those four boards | 28.6% / 40.0% | Same |
| Opponent events accepted by the runtime filter | 3 | 0 |

The detector confused Bowler with Archer in two reviewed boards, labelled a friendly Cannon as enemy in one, and intermittently missed the X-Bow. The deck-restricted hand reader recognized the three visible Fireball slots and rejected the other visible slots in this mismatched-deck clip. Two one-elixir errors occurred around the Fireball cast. The short clip does not establish a deployment recall estimate, and the count of withheld candidates is separate from manually established precision and recall. Unit tiles were estimated from the visible grid, so this sample cannot validate arena calibration across skins and window sizes.

The offline loop primes its tracker from the first recognized arena frame, stages deployment confirmation at a 0.55 detector-score threshold, pairs sightings with capture timestamps and withholds contradictory team reads. The offline `--clock-anchor FRAME:SECONDS_REMAINING` accepts a visible regular-time clock reading. The dashboard's timer uses its separate OCR anchor.

Raw PNGs and annotated images stay local. The label set and both scores are under `runs/resume-validation/clip-manual-labels.json`, `clip-score-before.json` and `clip-score-after.json`. The raw source is `runs/resume-validation/recorder-lobby/raw` and revised telemetry is `runs/resume-validation/clip-reanalysis/debug.jsonl`.

## Spell evidence

The clip contains one visually confirmed **friendly Fireball**. The friendly card slot empties, elixir drops from 4 to 0, and a projectile travels toward the enemy lane before impact. The reviewed projectile-to-impact interval runs from frame 37 to 45, around 5.172–6.183 seconds in the capture. A targeting cursor by itself is not a cast. There is no labelled The Log example in this clip.

The offline [annotation tool](perception/tools/annotate_match.html) records frame and event labels, timestamps via the manifest, ownership including unknown, and visual evidence. [Battle labels](perception/tools/battle_labels.py) scores reviewed perception labels and indexes whole-recording splits without allowing a recording in both partitions. One visible spell is insufficient to validate a detector. Spell events are still excluded from confirmed opponent history.

## Performance

| CPU measurement during training | Earlier | Revised |
| --- | ---: | ---: |
| Decode the same 48 lossless source frames to select the same 12, paired alternating runs, 7 samples per arm | 2,740.5 ms median | 674.9 ms median |
| Detector on the real clip, 12 sampled boards per run | 1,205.1 ms median | 1,095.0 ms median |
| State reconstruction on the real clip | 137.9 ms median | 105.4 ms median |
| Policy work on the real clip, five calls per run including cold start | 24.4 ms median | 26.5 ms median |

Decimating before decoding gave a 4.1× improvement in the isolated decode benchmark with identical selected frame indexes, timestamps and image bytes. Detector and policy numbers are single runs under concurrent load. On the six-board all-battle fixture, detector medians were 1,049.5 and 1,113.6 ms, so there is no demonstrated detector speedup. The ONNX session is reused, graphics processing is skipped for non-battle boards and the recorder keeps one lossless raw source instead of writing duplicate debug JPEGs. Offline rows distinguish processing duration from live capture-to-decision latency. Earlier quiet-machine measurements were approximately 191.6 ms detector, 3.6 ms policy, and 264 ms for a recorded decision iteration. The current ONNX build exposes CPU and Azure providers. DirectML and inactive-training benchmarks remain unexecuted.

## Evaluation evidence

| Checkpoint and protocol | Samples | Result |
| --- | ---: | --- |
| Epoch 250 fixed built-in mirror evaluation | 50 | 50 wins |
| Epoch 250 separately executed greedy mirror | 50 | 49 wins |
| Epoch 250 greedy mirror vs 1.35× heuristic | 32 | 22 wins |
| Epoch 250, 16 decks against stage 3 UtilityTeacher | 48 | 4 wins, 43 losses, 1 draw |
| Epoch 254 and 255 validation, each | 20 built-in mirror and 15 held-out | 1.000 mirror, 0.200 held-out |
| Epoch 258 validation | 20 built-in mirror and 15 held-out | 0.950 mirror, 0.067 held-out |

Training validation records match score, with a draw worth half a point. They cannot reconstruct wins, losses and draws separately. Its three held-out decks are Royal Hogs Furnace, Graveyard Control and Mega Knight Ram. They differ from the original 16-deck stage 3 protocol. The current shortlist is **254 and 255**, tied on validation. Prefer 254 as the provisional candidate by the earlier-epoch tie break. Recheck the shortlist after update 1650.

The CPU evaluator smoke used seed 20261130 and played one stage 4 teacher mirror and one built-in mirror. Epoch 250 won both. The original proposed seed 20261205 was already used in the prior smoke's heuristic match. The evaluator now rejects that overlapping range. The paired panel is prepared for **20261206**, with eight matches per deck against stage 4 UtilityTeacher and 50 more built-in mirror matches per checkpoint, paired simulator and teacher seeds, greedy actions and Wilson intervals. Full paired results await training completion. Use a disjoint confirmation range starting at **20262206** if the first panel changes the model choice.

## Simulator and regression verification

The CPU simulator ran epoch 250 from seed 7 to a blue win after 1,801 ticks. The engine supplied each observation to the trained CNN and LSTM. The masked policy picked the card and placement, and the simulator accepted 36 of 43 card attempts over 180 decisions. This run measured 21.46 ms median and 36.20 ms p95 for CPU policy decisions including observation tensor construction. The live mode uses the same decision loop, shows current engine snapshots and saves its complete replay. Chrome observed a separate paced simulator match advance and finish and verified replay inference metadata, dashboard heatmap controls and local annotation export.

| Verification | Result |
| --- | --- |
| Perception suite before the last two regression additions | 489 passed, 1 skipped |
| Final perception suite | 491 passed, 1 skipped in 140.44 s |
| Demo tools, match outcome and policy-side cycle suites | 18 passed |
| Initial testing of new features | Fixed a scorer unpacking error and a PowerShell switch name collision. Both paths were rerun successfully. |
| Real capture smoke | 48 frames, analysis completed, zero input |
| Final fixture launcher and missing-window path | Fixture produced one Giant event, six annotated frames and zero taps. Missing-window smoke returned exit 1 with a restore-window message. |
| Replay fallback and dashboard bundle | Passed. Seed 7 reproduced the published tick count, decision count and outcome. |
| Paired evaluator readiness | Two smoke matches completed. Used-seed rejection checked separately. |
| Full real 2.6 battle, real result/lobby transitions and resize in a full battle, final paired evaluation, DirectML, C++ rebuild/tests | Unexecuted |

## Commands

Run from the repository root in PowerShell.

```powershell
# Live local simulator and completed-match replay
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original -Live
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original

# Training dashboard and CPU fixture with policy
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 5
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 3

# Manual battle recording, followed automatically by offline analysis
powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 420

# After training exits, check the shortlist before using the paired evaluation seed
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 8
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 9 -Checkpoint runs\hackathon-generalization\checkpoints\epoch_254.pt -Seed 20261206
```

Select Hog Rider, Musketeer, Cannon, Ice Golem, Skeletons, Ice Spirit, The Log and Fireball in Google Play Games before starting the recorder. Keep the window restored. When the frame size prints, enter and play one practice battle manually. Keep the game visible at the same size through the result. Analysis runs after recording ends. Open [Battle annotation](perception/tools/annotate_match.html) in Chrome or Edge and choose the new raw folder to label the match.

To score a labelled recording, use `.\perception\.venv\Scripts\python.exe perception\tools\battle_labels.py score --recording <raw-folder> --labels <labels.json> --analysis <debug.jsonl> --out <scores.json>`. For spell datasets, use `battle_labels.py split --train <training-labels> --evaluation <evaluation-labels> --out <dataset.json>` in the same environment and put each full recording on only one side of the split.

## Changes since the published commit

Compared with `bdf261dfa6e29b2df788c7eb8a656e7f3ec14d66`. The current work remains local.

- Capture and recovery. `record_battle.ps1`, `perception/tools/record_match.py`, `perception/capture/frames.py`, `perception/capture/source.py`.
- Perception and diagnostics. `perception/live/mvp_loop.py`, `perception/live/adapter.py`, `perception/live/debug_view.py`, `perception/live/deck_hand.py`, `perception/live/match_state.py`, `perception/track/unit_tracks.py`, `perception/clashroyalebuildabot/detectors/detector.py`.
- Annotation and scoring. `perception/tools/annotate_match.html`, `perception/tools/battle_labels.py`.
- Simulation and evaluation. `demo.ps1`, `python_ai/tools/demo_match.py`, `python_ai/tools/compare_checkpoints.py`, `python_ai/tools/evaluate_final.py`, `web/live_simulator.html`, `web/viewer.html`.
- Tests and documentation. `perception/tests/test_battle_validation.py`, `perception/tests/test_live_adapter.py`, `perception/tests/test_match_state.py`, `perception/tests/test_opponent_deployments.py`, `EVALUATION_GUIDE.md`, `FINAL_PROJECT_REPORT.md`.
