# ELIXIRMIND LIVE

**See. Learn. Decide. Deploy.**

[![MIT license](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Windows](https://img.shields.io/badge/Platform-Windows%2011-0078D6)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![C++](https://img.shields.io/badge/Engine-C%2B%2B17-00599C)

![The local simulator playing in the ELIXIRMIND LIVE spectator dashboard](docs/assets/elixirmind-dashboard-live-sim.png)

ELIXIRMIND LIVE is a Windows spectator and reinforcement-learning system for Clash Royale research. It pairs an original trained gameplay policy with a deterministic local battle simulator and a read-only computer-vision pipeline for the official client.

Real-time matches are slow to collect for reinforcement learning, and game video exposes only part of the state. A simulator provides repeatable training experience and engine truth for evaluation. The live pipeline reconstructs visible state from pixels, so the same policy can be inspected under the uncertainty of actual footage.

| Mode | Source | What the policy does |
| --- | --- | --- |
| Real Game Observation | Selected Windows game window or a saved recording | Displays video, detections, hand, elixir, timer and shadow decisions, with a coach call-out naming the card, the lane and whether elixir allows it. The official client is read-only; the human places every card. |
| Local GUI execution | ELIXIRMIND GUI TEST SURFACE, the repository's Tk adapter for the C++ simulator | Selects a hand slot and clicks an arena tile through Windows. A deployment counts after Tk receives both clicks and the engine accepts the card. |
| Live Simulator | C++ engine with a browser-rendered spectator view | Runs the same trained policy directly against the local opponent. |
| Dry run | C++ engine and calibrated coordinate preview | Simulates the selected action with zero OS clicks or confirmed GUI deployments. |

## Architecture

```mermaid
flowchart LR
    Game["Official game window or recording"] --> Wgc["WGC or frame reader"]
    Wgc --> Latest["Latest frame"]
    Latest --> Video["Independent MJPEG encoder"]
    Latest --> Vision["PBatch ONNX and HUD readers"]
    Vision --> Recon["Reconstructed visible state"]
    Recon --> Obs["13,977 observation values"]
    Engine["Local C++ simulator"] --> Obs
    Obs --> Policy["CNN and scalar encoder → 256-unit LSTM"]
    Policy --> Heads["PPO-trained card, placement and value heads"]
    Heads --> Shadow["Read-only shadow analysis"]
    Heads --> Gate["Local legality, freshness and target checks"]
    Gate --> Tk["Windows clicks on local Tk surface"]
    Tk --> Confirm["Two click receipts and verified engine deployment"]
    Confirm --> Engine
    Video --> Dashboard["ELIXIRMIND LIVE"]
    Shadow --> Dashboard
    Engine --> Dashboard
```

The dashboard server owns viewing mode, capture, perception, inference, execution target and match lifecycle. Connecting observation stops the local match and closes its surface. Starting a local GUI match validates its prerequisites, stops the previous capture, and opens the surface only when physical input is requested. A completed GUI match stops issuing input, closes Tk and retains the final dashboard result.

## Trained policy

[MicroRoyaleNet](python_ai/models/net.py) has **1,899,992 trainable parameters**. The checkpoint uses the shipped 2.6 Hog Cycle deck: Hog Rider, Musketeer, Cannon, Ice Golem, Skeletons, Ice Spirit, The Log and Fireball.

| Component | Implementation |
| --- | --- |
| Spatial input | 21 channels on the engine's 34 × 18 grid, totaling 12,852 values. Observations use the acting team's orientation. |
| Scalar input | 1,125 values for elixir, hand costs and identities, battle features and opponent-card history. The perception encoder preserves the engine feature order and uses defaults for unavailable fields. |
| CNN | Two convolution and pooling stages plus a dilated context block encode entity positions and board structure. A scalar encoder processes economy, hand and opponent history alongside that spatial representation. |
| LSTM | A 256-unit LSTMCell carries its hidden and cell state across decisions. Both reset at each match boundary. |
| Policy head | Selects one of four hand slots or Wait. The chosen card conditions a spatial placement head with a full-resolution residual. The decoder masks unaffordable slots and disallowed tiles. |
| Value head | Estimates expected return from the same recurrent features. Auxiliary heads train opponent-card prediction and history representation. |

The action is a slot and an engine tile. The arena runs from x=0–17 and y=0–33, with the friendly baseline at y=0. A decision normally advances ten engine ticks. The existing legality checks apply card-specific rules for spells and troops before GUI dispatch. [Engine observation and stepping](include/core/ClashEnv.h) · [Policy decoder](python_ai/search/search.py) · [Perception encoder](python_ai/models/perception_encoder.py)

### Training and evaluation

The training pipeline initializes gameplay weights randomly, warms the network with behavior cloning from the rules-based UtilityTeacher, and collects recurrent PPO rollouts in parallel simulator environments. PPO clips the policy update, learns a critic against rollout returns, and uses generalized advantage estimates and entropy regularization. The hackathon evaluator reports terminal simulator rewards of +1 for a win, 0 for a draw and −1 for a loss. See the training runner and shared PPO implementation for rollout and loss configuration. [Training runner](python_ai/train_hackathon.py) · [Training evidence](submission/README_SUBMISSION.md)

| Checkpoint and protocol | Result |
| --- | --- |
| Epoch 250, original fixed-seed sampled evaluation, built-in mirror heuristic | 50/50 wins |
| Epoch 250, greedy paired openings against the same mirror protocol | 49/50 wins |
| Epoch 250, greedy stage-3 UtilityTeacher across 16 decks | 4/48 wins |
| Epoch 259, generalization-run validation seed 880001 | 20/20 mirror wins and 4/15 wins against three held-out stage-4 decks |

Epoch 250 is the released default. It was selected for checkpoint compatibility, repeatable simulator evaluation and end-to-end Windows verification. The later generalization run reached epoch 266. Epoch 259 is a local candidate whose validation score does not establish a paired held-out improvement over the released build. [Baseline protocols](submission/evidence/baseline_summary.json) · [Evaluation guide](EVALUATION_GUIDE.md)

## Perception and execution

Windows Graphics Capture binds to the selected window handle. Capture publishes one latest frame for MJPEG encoding and perception, so slow inference does not build a queue of obsolete boards. PBatch's pretrained RGB uint8 ONNX model produces tile class and ownership scores with foot offsets. Postprocessing decodes supported unit and building classes into arena coordinates. Template and embedding readers cover the hand and HUD. Timer OCR anchors the clock to the visible digits, with marked estimates during unreadable intervals. Opponent tracking estimates deployments from sequences of visible units. [Vision benchmark](VISION_UPGRADE_REPORT.md) · [Live integration](LIVE_INTEGRATION_REPORT.md)

The card reader preserves unknown and cycling slots and flags cards outside the policy's training deck. Shadow inference uses reconstructed observations and exposes validation issues. In the local GUI path, exact simulator observations drive the policy. Before a click, the controller checks card, elixir, placement, observation age, window ownership, focus and calibrated coordinates. The Tk click receipts carry the current match and decision identifiers. Every physical deployment is also confirmed by the operator first: the test surface shows a yes/no prompt with the card and target tile, and a decline skips that play without stopping the match. The simulator's recorded card play confirms deployment and supplies the next observation. Esc or Emergency stop ends the input session.

Watch Live shows the selected video or arena, AI Analytics shows the current policy and counters, Vision Lab displays read-only detections and HUD inputs, Match Replays opens saved runs, and Settings changes sources and rates. The spectator canvas renders the same local match the Tk surface displays, and browser recording can export the view as WebM.

## Measured results

| Verification | Result |
| --- | --- |
| Full local Tk match, epoch 250, mirror, seed 7 | **Blue wins at tick 1,800**. 180 decisions, 137 waits, 72 OS clicks received by Tk, 36 confirmed deployments and 7 preflight rejections. The surface closed after the match. |
| Local Tk match timing | 17.31 ms median policy inference and 211.08 ms median GUI dispatch and receipt processing. |
| Historical paired perception benchmark, 4 labelled boards / 10 units | Original detector 28.6% precision, 40% recall, 33.3% F1, 1,137.4 ms median. PBatch 85.7% precision, 60% recall, 70.6% F1, 452.8 ms median and approximately 2 tiles mean error among matched units. |
| Final recorded-battle verification | 265.51 ms median ONNX inference, 351.5 ms full detector stage, 419.37 ms observation age and 18.26 ms policy inference. This sample did not reach the 150 ms vision target. |
| Windows runtime | The verified dashboard used CPU PyTorch and CPU ONNX Runtime. Training and dashboard environments are separate. |

The small annotated set measures a narrow deployment and arena sample. See the current submission evidence for capture, encoding and inference measurements under each workload. [Submission status](SUBMISSION_STATUS.md)

## Demonstration media

| Read-only official-game recording | Vision Lab |
| --- | --- |
| ![Recorded Clash Royale pixels with detections and shadow policy; account area obscured](docs/assets/elixirmind-observation-video.png) | ![Vision Lab with sampled unit detections from a recorded battle](docs/assets/elixirmind-vision-lab.png) |

| Policy analytics | Completed local match |
| --- | --- |
| ![Neural policy analytics](docs/assets/elixirmind-analytics.png) | ![Finished local simulator match](docs/assets/elixirmind-match-result.png) |

[Local simulator preview GIF](docs/assets/elixirmind-preview.gif)

[Active local GUI execution with OS click and deployment counters](docs/assets/elixirmind-autonomous-execution.png)

## Install and run on Windows

Use Windows 11, Git, 64-bit Python 3.11 with Tcl/Tk, and Visual Studio 2022 with the Desktop development with C++ workload. The setup script creates separate training and perception environments and builds the simulator's Python binding.

```powershell
git clone --branch submission-main https://github.com/Dhaksith-S/clash-royale-rl-agent.git
Set-Location .\clash-royale-rl-agent
powershell -ExecutionPolicy Bypass -File .\tools\setup_dev_env.ps1 -SkipTests
```

The shipped [epoch 250 checkpoint](submission/checkpoints/epoch_250.pt) is available in the clone. Its SHA-256 is `770da7b081ba60344f85bcd07456ef05da4b76e3159473b531a1ef0a6541489a`. To enable the faster perception backend and extended hand coverage, follow the pinned download and checksum commands for the three model files in the [external weights guide](perception/models/external/README.md). Automatic detector selection uses the bundled Build-A-Bot detector when PBatch is unavailable.

```powershell
powershell -ExecutionPolicy Bypass -File .\play.ps1
```

Open [the local dashboard](http://127.0.0.1:8770/). It starts idle.

1. **Read-only observation.** Open the game on the same Windows desktop. In Watch Live, use Refresh Sources, select the window, and click Connect Real Game. The portrait feed can be viewed fullscreen. Use Disconnect to end capture.
2. **Physical local execution.** In AI Control, clear Dry run, leave the Windows desktop unlocked, and click Start autonomous AI. Let the Tk test surface retain foreground focus. Look for OS clicks sent, confirmed deployments and the match result. The physical target is the repository's Tk window.
3. **Direct simulator.** In Live Simulator, click Start AI. This is the browser-rendered version and does not open Tk.
4. **Recorded analysis.** Choose a saved battle in Settings or Match Replays. The viewer displays the recorded source label. Use `record_battle.ps1` to produce a local recording.

If an isolated coding-agent desktop cannot see the game, run the same launcher command from regular Windows PowerShell. If the dashboard is already running, stop the old launcher with Ctrl+C before restarting it.

Windows Graphics Capture runs in a separate worker. If capture fails, use Connect Real Game to start a new capture. The dashboard and local autonomous mode remain available.

### Train, evaluate and test

```powershell
# Bounded training example with a separate output directory
.\python_ai\venv\Scripts\python.exe python_ai\train_hackathon.py --device cpu --updates 5 --checkpoints runs\new-training\checkpoints --log runs\new-training\progress.jsonl

# Reproduce the fixed-seed sampled evaluation
.\python_ai\venv\Scripts\python.exe python_ai\train_hackathon.py --device cpu --evaluate submission\checkpoints\epoch_250.pt

# Fine-tune in a new directory after verifying the starting checkpoint
.\python_ai\venv\Scripts\python.exe python_ai\train_generalization.py --init submission\checkpoints\epoch_250.pt --updates 25 --checkpoints runs\new-generalization\checkpoints --log runs\new-generalization\progress.jsonl

# Record game frames in read-only mode
powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 180 -Detector auto

# Regression tests
.\perception\.venv\Scripts\python.exe -m pytest perception/tests -q
.\python_ai\venv\Scripts\python.exe -m pytest python_ai/tests/test_demo_tools.py python_ai/tests/test_checkpoint_paths.py python_ai/tests/test_opponent_cycle_observation.py -q
```

## Project map and technology

| Path | Purpose |
| --- | --- |
| [include/core/](include/core/) and [src/](src/) | C++17 simulator, event logging and pybind11 bindings |
| [python_ai/](python_ai/) | PyTorch CNN–LSTM policy, PPO trainers and evaluation tools |
| [perception/](perception/) | WGC, OpenCV/Pillow preprocessing, ONNX Runtime, tracking and input controller |
| [web/](web/) | HTML, Canvas, MJPEG client and replay tools |
| [docs/](docs/) and [submission/](submission/) | Setup and architecture notes, screenshots, evidence and released checkpoints |

## Limitations and credits

Observation quality depends on the arena, HUD scale, capture freshness and detector coverage. Hidden enemy hand and exact enemy elixir are unavailable from the screen. Full-match real-game spell event validation and expanded deck coverage remain open. Physical GUI execution uses a local simulator on an unlocked Windows desktop. The captured official client is read-only.

The project builds on [itzik123/ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) and vendors components from [ClashRoyaleBuildABot](perception/clashroyalebuildabot/LICENSE.md). The vision pipeline optionally downloads the third-party [PBatch ONNX models](perception/models/external/README.md) under their stated MIT terms. These weights are separate from the gameplay policy trained in this repository. The [project license](LICENSE) covers this repository's code. Clash Royale game imagery appears in attributed demonstration captures. The repository's submission notes describe evaluation and model provenance, with current official hackathon rules requiring independent confirmation.
