# Vision upgrade report

The paired detector comparison below is historical. The current dashboard reuses the selected ONNX session, runs capture and MJPEG independently of perception, and skips arena detection outside battle. PBatch can be paired with the optional card embedder. Timer OCR and stage timings are exposed through the live dashboard API. [Current configuration and measurements](SUBMISSION_STATUS.md)

**Selected backend: PBatch tile ONNX on CPU.** It improved troop precision and recall on the four labelled boards and ran through epoch 250 without changes to the policy, legal action masks or 13,977-value observation format. The original detector remains available. The launcher defaults to `auto`, which prefers the checksum-verified PBatch model and falls back to the original if the external model cannot start.

## Models, license and compatibility

| Model | Status |
| --- | --- |
| Vendored `units_M_480x352.onnx` and `side.onnx` | Existing two-model box and side pipeline retained. Their SHA-256 values are `4cf422370650b1d18647cffc05e02bf75fdc2fbdb1f8ef983f4b8d6f8ea908b3` and `686bc75eae2ddc872b556534aeac8b4f5c6e891df76eef12e9fc91d406ab2583`. |
| PBatch `units_tiles.onnx` | Obtained and verified against the published SHA-256. A distinct model with a `[1,480,352,3]` RGB uint8 input, 110 paired ally/enemy classes and half-tile foot offsets. CPU ONNX Runtime loads pinned bytes without pickle. |
| PBatch `card_embedder.onnx`, `card_embeddings.npz` | Optional checksum-verified hand reader in the live dashboard. The deck-template reader is the fallback. |
| PBatch `tower_hp_digits.onnx`, `timer_digits.onnx`, `elixir_digits.onnx` | Archived benchmark candidates. The dashboard uses its existing HUD readers and local clock templates. |
| SudhishNeel V8/V9 | Inspected revision `5cebaf527242a6a848c79ba697d5568d3f403276`. The model card lists license `other`, the revision has no explicit reuse terms located, and both weights are `.pt`. No weights downloaded or loaded. |
| KataCR | Evaluation deferred after the permitted PBatch model improved the measured result. |

[Model URLs, Git revisions and SHA-256 values](perception/models/external/README.md) · [PBatch MIT model card](https://huggingface.co/PBatch23888/clashroyale) · [SudhishNeel model card](https://huggingface.co/SudhishNeel/clash-royale-detector)

## Same-board CPU benchmark

Frames 21, 25, 37 and 41 from the same 48-frame recording. Ten manually labelled units. A true positive requires the correct class and side within two engine tiles. Both detectors receive the same 368×652 RGB screenshot before their native crops. The original uses its 0.30 box threshold. PBatch uses its 0.40 cell threshold, paired class/side channels and 0.60-tile foot merging. Timing uses two CPU threads, one warm-up per backend, 12 timed calls per backend and alternating backend order.

| Measurement | Original | PBatch |
| --- | ---: | ---: |
| True positives / false positives / false negatives | 4 / 10 / 6 | 6 / 1 / 4 |
| Precision | 28.6% | **85.7%** |
| Recall | 40.0% | **60.0%** |
| F1 | 33.3% | **70.6%** |
| Correct side among class- and position-matched units | 4/5 | **6/6** |
| Mean position error among those matched units | 0.0 tiles, n=5 | 2.0 tiles, n=6 |
| Unit inference and decoding median / p95 | 1,137.4 / 1,228.7 ms | **452.8 / 525.7 ms** |
| Full detector stage median across the same 12 replay boards, including existing HUD readers | 1,099.4 ms | **423.0 ms** |

PBatch cut median time by 60% in the paired detector benchmark. Coordinates are a trade-off. PBatch's six accepted matches sat two tiles from the approximate labels, and the detected X-Bow at frame 21 fell just outside the two-tile tolerance. Ownership comes from the model's paired output channels. The model has no bounding boxes, so the existing troop-HP reader has no box to measure and the encoder receives its usual unmeasured HP fallback. Tower HP, hand, elixir and timer paths stay in use. The four boards are too few to establish performance across arenas and decks, and recall did not reach 80%.

[Benchmark metrics and predictions](runs/vision-upgrade/benchmark/benchmark.json) · [Frame 21](runs/vision-upgrade/benchmark/comparison_00021.png) · [Frame 25](runs/vision-upgrade/benchmark/comparison_00025.png) · [Frame 37](runs/vision-upgrade/benchmark/comparison_00037.png) · [Frame 41](runs/vision-upgrade/benchmark/comparison_00041.png)

## Application verification

- Same recorded clip through epoch 250. Both backends analyzed 12 boards and wrote five decisions. PBatch recorded five waits. The original recorded one Fireball intent and four waits. The clip has no confirmed deployment from either backend. These are offline model outputs and no game input was sent.
- Controlled Bowler reveal, built from a frame of the recorded clip. PBatch emitted one opponent deployment (card ID 22), with no duplicate. The 13,977-value observation sent to the actual checkpoint gained the card's seen and recency features. [Trace](runs/vision-upgrade/bowler-cycle/debug.jsonl)
- Additional real recording. The launcher consumed the 1,173-frame source through lobby, battle, result and back to lobby. It analyzed 262 boards, wrote 104 annotated images and captured 103 neural decisions, including 23 placement intents. The tracker accepted one Giant Skeleton event, and six later observations contained a nonzero opponent seen-card feature. The median full detector stage was 439.9 ms over 208 battle-classified boards. No input was sent. This recording has no complete ground-truth labels, so the event and action counts are pipeline evidence. [Run trace](runs/judge-demo/analysis_20261205_000955_534/debug.jsonl)
- Read-only Windows transaction. A three-second capture saved 24 lossless frames. The upgraded analyzer recorded six lobby boards and made zero decisions or input calls.
- Focused regression suite. **61 passed** including hash rejection, tile decoding, the real CPU ONNX graph, the shared adapter and opponent-cycle encoding. The original and optional PBatch/auto launcher modes were exercised on CPU.
- Generalization training was active during verification. Its code, environment and checkpoints were untouched. CPU-only runs used separate output folders. GPU acceleration remains unbenchmarked.

## Spell recognition

The pinned PBatch graph has no Fireball or The Log class. It emitted a Giant Snowball candidate during the earlier Fireball clip. That candidate remains in the unsupported diagnostics. No spell was added to the confirmed deployment history.

## Run the upgraded app

From the repository root, replay the available saved recording with epoch 250. The launcher writes annotations, detected troops and ownership scores, deployment history, observations, decisions, and timings under `runs/judge-demo/`.

```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 3 -Detector pbatch -Frames .\integration\battle_validation\battle_20261204_235352_049\raw
```

For a new recording, use the following command. Play the match manually. The launcher stores lossless source frames before running offline analysis.

```powershell
powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 420 -Detector pbatch
```

Choose `-Detector original` for the vendored backend or `-Detector auto` for verified PBatch with fallback. The V8/V9 selections explain the current licensing and export blocker. For a fresh clone, the [external models README](perception/models/external/README.md) links the pinned ONNX download and its checksum.

## Files changed in this upgrade

- Model backend and provenance. `perception/live/pbatch_tiles.py`, `perception/models/external/README.md`, `.gitignore`.
- Application integration. `perception/clashroyalebuildabot/detectors/detector.py`, `perception/clashroyalebuildabot/namespaces/units.py`, `perception/live/adapter.py`, `perception/live/debug_view.py`, `perception/live/mvp_loop.py`.
- Launchers, benchmark and regression. `demo.ps1`, `record_battle.ps1`, `perception/tools/benchmark_unit_backends.py`, `perception/tests/test_pbatch_tiles.py`, `VISION_UPGRADE_REPORT.md`.

Remaining work includes labelled decks and arenas, coordinate calibration, live hand recognition on the intended deck and spell examples with verified ownership. Raw captures and external weights are local. The report and changes are uncommitted.
