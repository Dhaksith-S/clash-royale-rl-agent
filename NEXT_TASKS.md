# Remaining work

- Run the full paired stage-4 evaluation on epoch 250 and the validation-shortlisted epoch 259. The original mirror protocol and the stage-3 multi-deck baseline used different opponents and seeds. The matched final protocol is the basis for a checkpoint change.
- Label complete read-only battles across decks, arenas and HUD sizes. Quantify card, unit, tower, timer and spell accuracy on disjoint matches, including Fireball and The Log. Current detector comparison covers four boards.
- Recheck latency on a current in-battle live feed while separately measuring capture, encoding, PBatch, HUD readers and policy inference. The released dashboard uses CPU ONNX Runtime.
- Expand visual support for off-deck and low-confidence cards. Match history and shadow inference expose uncertainty, and physical execution remains scoped to the local GUI environment.

[Evaluation commands](EVALUATION_GUIDE.md) · [Current verification](SUBMISSION_STATUS.md) · [Historical detector results](VISION_UPGRADE_REPORT.md)
