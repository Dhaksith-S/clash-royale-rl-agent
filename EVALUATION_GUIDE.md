# Evaluation guide

The PS-AI-02 submission uses a **1,899,992-parameter CNN + LSTM**, recurrent PPO, a **13,977-float observation** and deterministic C++ simulation. The released gameplay policy was initialized randomly, and the optional pretrained perception weights have separate provenance. [Submission results](submission/README_SUBMISSION.md) · [Model files and licenses](perception/models/external/README.md)

| Requirement | Implementation | Evidence or regression |
| --- | --- | --- |
| Train from random weights and run local inference | [Hackathon runner](python_ai/train_hackathon.py), [model](python_ai/models/net.py), [C++ bindings](src/bindings.cpp) | [Epoch 250 checkpoint](submission/checkpoints/epoch_250.pt), [250 original evaluations](submission/evidence/dashboard_data.json) |
| Evaluate honestly across opponents | [Multi-opponent training](python_ai/train_generalization.py), [checkpoint shortlist](python_ai/tools/compare_checkpoints.py), [paired evaluator](python_ai/tools/evaluate_final.py) | [Baseline protocols](submission/evidence/baseline_summary.json), [evaluator smoke](submission/evidence/evaluator_smoke_seed20261204.json), [outcome tests](python_ai/tests/test_match_outcome_is_the_only_scorer.py) |
| Capture and reconstruct visible game information | [WGC capture](perception/capture/window.py), [state adapter](perception/live/adapter.py), [deployment detector](perception/detect/placements.py), [tracker](perception/track/unit_tracks.py) | [Deployment unit tests](perception/tests/test_opponent_deployments.py), [integration fixture](perception/tests/test_opponent_perception_chain.py) |
| Inject evidence into the policy observation | [Opponent estimation](perception/live/opponent_state.py), [cycle history](perception/live/opponent_cycle.py), [encoder](python_ai/models/perception_encoder.py) | [Cycle-to-engine tests](perception/tests/test_opponent_cycle_observation.py), [network-output probe](perception/tools/check_opponent_observation.py) |
| Demonstrate neural decisions and publish reproducible artifacts | [Simulator driver](python_ai/tools/demo_match.py), [viewer](web/viewer.html), [dashboard](dashboard.html), [launcher](demo.ps1) | [Replay](submission/evidence/simulator_epoch250_seed7.json), [demo regressions](python_ai/tests/test_demo_tools.py), [test report](submission/evidence/TEST_REPORT.md) |
| Record official gameplay read-only | [Recorder launcher](record_battle.ps1), [PNG capture](perception/tools/record_match.py), [offline loop](perception/live/mvp_loop.py) | [Annotated fixture](submission/screenshots/perception_fixture.jpg), [capture and regression report](submission/evidence/TEST_REPORT.md) |

## Windows setup

On a fresh checkout, use Windows 11, Python 3.11, Git, and Visual Studio 2022 with **Desktop development with C++**. The setup script creates the separate training and perception environments and builds the Python extension. Use CPU for the demo.

```powershell
git clone https://github.com/Dhaksith-S/clash-royale-rl-agent.git
Set-Location .\clash-royale-rl-agent
git checkout submission-main
powershell -ExecutionPolicy Bypass -File .\tools\setup_dev_env.ps1 -SkipTests
```

## Demo commands

Run these from the repository root.

```powershell
powershell -ExecutionPolicy Bypass -File .\play.ps1
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original -Live
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 5
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 3
powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 420
```

`play.ps1` launches the **ELIXIRMIND LIVE** dashboard at `http://127.0.0.1:8770/` (Live Simulator, synchronized local GUI Test Surface, Recorded Battle Analysis, and Read-Only Real Game Observation). Mode 7 generates a complete simulator replay and opens it. Add `-Live` to see the simulator advance and save a replay of the same match. Mode 5 opens the training evidence dashboard (`:8765`). Mode 3 analyzes a short temporal fixture using the checkpoint. For the recorder, open Google Play Games and keep the game window restored at a fixed size. When the frame size prints, play one practice battle manually and leave the window visible through the result. For a saved recording with `manifest.json`, use `.\demo.ps1 -Mode 3 -Frames <raw-directory>`. To label one recording, open [Battle annotation](perception/tools/annotate_match.html) locally and choose its raw frame directory. If the presentation port is occupied, use `-Port 8766`. The screenshots and replay can be inspected without a Python build.

On the training workstation, use the commands below for candidate selection and the evaluator smoke. Mode 8 reads the local training outputs. The published snapshot contains the completed stage 4 validation summaries.

```powershell
.\demo.ps1 -Mode 8
.\demo.ps1 -Mode 7 -Model generalization -OppDeck royal_hogs_furnace -Seed 21
.\demo.ps1 -Mode 9 -Smoke
```

After fine-tuning finishes, use `.\demo.ps1 -Mode 9 -Checkpoint <validation-shortlisted-checkpoint> -Seed 20261206`. The earlier evaluator smoke used 20261205 for its built-in mirror match. The paired run uses greedy actions, UtilityTeacher stage 4, eight matches per deck across all 16 opponents and 50 additional built-in mirror matches per model. It pairs simulator and teacher seeds between checkpoints.

## Tests

```powershell
.\perception\.venv\Scripts\python.exe -m pytest perception/tests -q
.\python_ai\venv\Scripts\python.exe -m pytest python_ai/tests/test_demo_tools.py python_ai/tests/test_checkpoint_paths.py python_ai/tests/test_opponent_cycle_observation.py -q
```

In the dashboard, clear **Dry run** and use **Start autonomous AI** for the local Tk verification. Keep the surface in the foreground. Record the terminal result, OS click count, confirmed deployments and rejections. The official game and recorded footage are read-only. [Current verification](SUBMISSION_STATUS.md)
