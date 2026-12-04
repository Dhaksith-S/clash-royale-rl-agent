# Verification report

Measurements below use the local Windows build and CPU unless stated otherwise. The separate CUDA fine-tuning process stayed active.

| Check | Observed result |
| --- | --- |
| Perception pytest suite | **482 passed, 1 skipped** in 210.43 s |
| Demo, outcome and training-side opponent-cycle suites | **18 passed** in 14.31 s (8 demo tools, 2 match outcome, 8 cycle tests) |
| Fixture launcher, Mode 3 | Exit 0. Six sampled boards, six annotated images, five policy decisions, one confirmed Giant, zero taps |
| Original simulator replay, seed 7 | Blue win after 1,801 ticks. 180 network decisions, 43 attempted card plays, 36 accepted placements |
| Fine-tuned simulator preview, epoch 254 vs Royal Hogs Furnace, seed 21 | Red win after 834 ticks. 84 network decisions and 14 accepted placements |
| Evaluator smoke, seed 20261204 | The epoch 250 model won one UtilityTeacher mirror and one built-in heuristic mirror match. This verifies the runner on two matches |
| Headless Chrome | Dashboard loaded the measured parameter count and epoch 250 curve. The keyboard changed the heatmap epoch, and the 390 px layout fit. The viewer loaded the simulator replay over HTTP and displayed match metadata and agent value. |
| Missing-window recording smoke | Capture returned exit 1 and reported that the window could not be found |
| Older read-only WGC smoke | Lobby frames were captured. Full battle capture and transition accuracy remain open |

The perception suite includes the perception-side cycle and deployment regressions. The 18 pytest cases are from distinct files under `python_ai/tests`. C++ regression tests were outside this submission check.

## Fixture latency

The same 36-image fixture was sampled at 1 Hz, yielding six boards per run while CUDA training was active. The ONNX CPU session used two threads. Detector medians were **1,075.7 ms before** and **1,051.9 ms after**. Decode and resize were 42.1 and 41.0 ms. State construction was 116.0 and 122.9 ms. The after run measured 17.0 ms median policy time over five calls. These short runs show the detector dominated latency, and background contention prevents a reliable speedup estimate. Earlier measurements with training inactive reported 191.6 ms for detection, 3.6 ms for policy inference and 264 ms for the recorded decision loop.

The annotated screenshot shows a temporal fixture made from a captured frame. The earlier controlled opponent-cycle test showed that adding confirmed plays can change both card logits and the chosen card slot. No labelled full-battle accuracy measurement is available. [Perception source](../../perception/live/mvp_loop.py) · [Cycle-output probe](../../perception/tools/check_opponent_observation.py)
