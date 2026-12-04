# PS-AI-02 · Clash Royale RL Agent

The challenge is to train an autonomous Clash Royale policy under 10 million parameters from random weights and demonstrate it with reproducible local results. The recommended policy is [epoch 250](checkpoints/epoch_250.pt). It controls a regular 2.6 Hog Cycle deck in a deterministic C++ simulator. The optional vision pipeline records and analyzes gameplay while the account owner plays manually.

## Policy and training

MicroRoyaleNet has **1,899,992 trainable parameters**. It takes a **13,977-float observation** of the arena, hand, elixir, towers and observed opponent card history. A CNN encodes spatial features. A 256-unit LSTM carries match history. A masked card head chooses a card or wait, a placement head scores legal tiles for that card, and a value head estimates the position. The team initialized the gameplay policy randomly, warmed it up with behavior cloning from a rules-based simulator teacher and trained it with recurrent PPO. Gameplay inference runs locally. The separate vision module reuses pretrained ONNX detectors from Build-A-Bot. [Model](../python_ai/models/net.py) · [Training runner](../python_ai/train_hackathon.py)

The original run finished **250 epochs, 1,250 PPO updates and 7,994 training episodes** in approximately **4 hours** (14,414.5 seconds).

| Epoch 250 evaluation | Matches | Win rate |
| --- | ---: | ---: |
| Training evaluation against the built-in 1.0× heuristic with mirror decks and sampled actions | 50 | 50/50, 100% |
| Separately executed greedy mirror evaluation against the 1.0× heuristic | 50 | 49/50, 98% |
| Greedy mirror against the stronger 1.35× elixir heuristic | 32 | 22/32, 68.8% |
| UtilityTeacher stage 3 across 16 decks | 48, 3 per deck | 4/48, 8.3% |

The first two protocols reuse the original evaluation seed base. The results describe simulator matchups, and the 16-deck screen shows how strongly the policy specializes in the mirror. [Training summary and placement counts](evidence/dashboard_data.json) · [Baseline protocols](evidence/baseline_summary.json) · [Stage 3 results by deck](evidence/baseline_stage3_seed555001.json)

## Multi-opponent fine-tuning

The fine-tuning run continues from epoch 250 with eight parallel environments. Three use the built-in mirror opponent and five use UtilityTeacher with PFSP-weighted deck sampling. The training pool excludes Royal Hogs Furnace, Graveyard Control and Mega Knight Ram. Validation uses seed 880001, 20 built-in mirror games and five stage 4 games per held-out deck. Scores award one point for a win and half a point for a draw. At the latest completed validation in this snapshot (epoch 255), the mirror score was **1.000 over 20 games** and the held-out score reached **0.200 over 15 games**, including 0.600 over five Graveyard Control games. The training process remained active when this snapshot was prepared. The evidence file records the completed validations available at export. [Fine-tuning runner](../python_ai/train_generalization.py) · [Validation records](evidence/dashboard_data.json)

Epoch 250 remains the recommended demo model. The paired stage 4 comparison across all 16 decks and the separate 50-game heuristic mirror evaluation await the end of training. The final evaluator passed a two-match smoke on a separate seed. [Evaluator](../python_ai/tools/evaluate_final.py) · [Smoke output](evidence/evaluator_smoke_seed20261204.json)

## Perception evidence

Windows Graphics Capture has delivered lobby frames from Google Play Games. The perception pipeline classifies friendly cards and elixir, detects friendly and enemy units, maps their positions to tiles, tracks appearances across frames, suppresses duplicate deployments, and estimates opponent elixir from observed play. It filters low-confidence or conflicting deployment evidence. Confirmed events fill the trained observation's opponent-cycle features. In a controlled epoch 250 test, adding Giant and Princess plays changed four observation features, moved the card logits by up to 2.00 and changed the chosen slot from 0 to 2 with the legal mask unchanged. [Perception path](../perception/live/mvp_loop.py) · [Cycle probe](../perception/tools/check_opponent_observation.py)

Earlier CPU measurements reported **3.6 ms median policy inference** and approximately **264 ms per recorded decision iteration** with training inactive. In the current six-board fixture under active training, the median detector time was about **1,052 ms** and checkpoint decision time was **17 ms** across five calls. These timings depend on load. The temporal fixture produces one confirmed Giant appearance. A fully labelled manual battle, real-match precision and recall, and validated Fireball and The Log detection remain open. The release recorder uses read-only window capture and offline inference. [Latency data](evidence/dashboard_data.json) · [Annotated fixture](screenshots/perception_fixture.jpg)

## Demo and artifacts

- [Epoch 250 trained checkpoint](checkpoints/epoch_250.pt), 22.9 MB. SHA-256 is `770da7b081ba60344f85bcd07456ef05da4b76e3159473b531a1ef0a6541489a`.
- [Simulator replay](evidence/simulator_epoch250_seed7.json). Drop the 2.2 MB JSON onto [the viewer](../web/viewer.html). With seed 7, the original checkpoint made 180 neural decisions, attempted 43 card plays, completed 36 placements and won as blue against the built-in mirror.
- [Simulator screenshot](screenshots/judge_simulator.png) · [Training dashboard screenshot](screenshots/judge_dashboard.png) · [Annotated perception fixture](screenshots/perception_fixture.jpg).
- [Evaluation guide and exact setup, demo and test commands](../EVALUATION_GUIDE.md) · [Regression report](evidence/TEST_REPORT.md).

## Contributions and attribution

The team added the from-scratch hackathon training runner, seeded evaluation and logging, the multi-opponent fine-tuning experiment, opponent deployment and cycle reconstruction, the read-only recorder and offline inference workflow, the replay and launcher integrations, and the training dashboard with placement heatmaps.

The deterministic simulator, core model and PPO components, rules-based teacher and original viewer derive from **itzik123/ClashRoyaleAi**. The detector and recognition assets derive from **Pbatch/ClashRoyaleBuildABot**. Both MIT notices are preserved. [Simulator upstream](https://github.com/itzik123/ClashRoyaleAi) · [MIT license](../LICENSE) · [Vision upstream](https://github.com/Pbatch/ClashRoyaleBuildABot) · [Vendored MIT notice](../perception/clashroyalebuildabot/LICENSE.md)
