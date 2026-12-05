# Submission status

## Released configuration

ELIXIRMIND LIVE starts idle on Windows at http://127.0.0.1:8770/. The launcher loads the tracked `submission/checkpoints/epoch_250.pt`. Epoch 259 remains a local validation candidate. The finished generalization run and both copies of the released checkpoint were preserved.

## Local physical match

| Evidence | Result |
| --- | --- |
| Environment | Regular Windows desktop, project-owned Tk surface and the local C++ simulator |
| Policy | Epoch 250, 2.6 Hog Cycle mirror, seed 7 |
| Terminal outcome | Blue wins, tick 1,800 |
| Neural decisions | 180, including 137 waits |
| OS clicks sent and received by Tk | 72 |
| Confirmed deployments | 36 |
| Rejected deployment attempts | 7 at engine preflight, before input |
| Elixir and tower evidence | Recorded examples include Musketeer (4.035 → 0.735) and Hog Rider (4.335 → 1.070). Both red Princess towers were destroyed. |
| Shutdown | The GUI surface closed and the dashboard retained the terminal state. |
| Median latency | 17.31 ms policy and 211.08 ms GUI dispatch/receipt processing. |

Two earlier physical seed-7 runs also reached the same result and 36 deployments. They used 86 clicks each because the seven rejected attempts reached Tk before the engine declined them. The final engine preflight removed those 14 clicks. Direct and dry-run simulation report their own counters. Official-game observation uses Windows Graphics Capture read-only.

## Verification scope

- The running pre-takeover server reported 17.2 capture FPS, 125.7 ms latest-frame age and 938.6 ms detector median in a result-screen sample. Its most recent shadow decision was 2,587.2 ms old at publication.
- On the patched workstation build, a live 579 × 1,029 portrait result-screen sample reported 23.3 encoded FPS and 93.8 ms stream-frame age. The selected game window was captured read-only.
- Chromium verified eight view transitions, fullscreen, Tk and dashboard match synchronization, troop movement, tower damage, elixir spend, terminal cleanup, emergency stop and dry-run isolation with zero page errors. The repeated transitions used recorded game frames because the official window was unavailable during that run.
- The recorded PBatch profile measured 6.94 ms preprocessing, 265.51 ms ONNX inference, 4.99 ms decoding, 73.42 ms HUD work, 0.20 ms tracking, 34.11 ms reconstruction and 419.37 ms observation age as stage medians. Full detector median was 351.5 ms, with 18.26 ms policy inference. The sampled HUD clock read 2:52 and the card embedder distinguished a cycling slot from the visible Hog Rider, Ice Spirit and Fireball.
- A separate five-second replay sample used 2.38 logical processors on average (about 12% of the 20 available) and 311.9 MiB working set. GPU telemetry showed 6% utilization and 1,151 MiB used across the system. The dashboard's ONNX and policy inference both ran on CPU.
- The historical detector comparison used four manually labelled boards. PBatch improved F1 from 33.3% to 70.6%. See the vision report for the evaluation protocol.
- The final perception suite passed **506 tests** with one skip. Policy-side demo, checkpoint and cycle regressions passed **32 tests**. Chromium reported zero page errors. The Mermaid diagram, local README links and dashboard JavaScript parsed successfully.
- Epochs 250, 259 and 266 loaded cleanly on CPU with 1,899,992 parameters. Epoch 250 is the release checkpoint with end-to-end GUI evidence.
- In the separate paired smoke on seed 20261119, both candidates won their single built-in mirror match. Epoch 250 won its single stage-4 UtilityTeacher mirror and epoch 259 lost. The full paired stage-4 evaluation remains the checkpoint promotion test.

[Launch and model setup](README.md) · [Historical benchmarks](VISION_UPGRADE_REPORT.md) · [Evaluation guide](EVALUATION_GUIDE.md)
