# Submission status

This snapshot interrupts the demonstration preparation to publish the verified baseline and tooling. Epoch 250 is the demo checkpoint. The separate CUDA fine-tuning process was active at submission preparation. Its original command, dependencies, simulator binary and checkpoints were left untouched.

## Completed when paused

- Epoch 250 integrity, network loading and simulator replay generation were verified on CPU. The dashboard snapshot includes the original 250 evaluation rows, completed fine-tuning validation summaries and measured fixture latency.
- The CPU fixture emits one confirmed Giant event. The offline policy uses the opponent-cycle features from the same board, skips stale or repeat boards and records board, decision and observation telemetry. Read-only runs instantiate no input backend.
- The recorder collects lossless timestamped PNGs before offline analysis. A fresh full battle remains necessary to verify the complete workflow, transitions and real-game recognition accuracy.
- The paired evaluator was exercised by a separate-seed two-match smoke. It validates checkpoint tensor shapes, seeds both environments, and writes match-level outcomes, sample sizes and Wilson intervals. Seed 20261205 remains reserved for the full comparison.
- The launcher and viewer were exercised with the original policy and a validation-selected fine-tuned policy. The fine-tuned replay is a preview. The baseline remains selected.

## Resume from here

1. Read this file and the local handoff notes, then inspect the training process and completed evaluation files read-only. Continue from the current branch and worktree. Keep the protected training files in place until the process exits.
2. From the repository root, run `powershell -ExecutionPolicy Bypass -File .\record_battle.ps1 -Seconds 420`. When the frame size prints, play one practice battle manually and leave the restored window visible through the result. Preserve the raw manifest and exact frame times. Annotate representative frames and deployments before scoring. Account identifiers and raw recordings stay local.
3. Check live lobby, battle start and end, connection loss, invalid frames, stale observations, window resize, calibration and low-confidence behavior against recorded evidence. Finish a Fireball and The Log annotation workflow using whole-match splits. Collect enough labelled footage before integrating spell inference.
4. When training exits, run `.\demo.ps1 -Mode 8`. Pick a small validation shortlist before using seed 20261205. Run `.\demo.ps1 -Mode 9 -Checkpoint <shortlisted-checkpoint> -Seed 20261205`. Keep epoch 250 unless comparable results demonstrate improvement and sufficient mirror retention. Reserve an independent test seed if the final panel is used to select a winner.
5. Re-run the latency fixture under controlled CPU load, check available ONNX providers, update the evidence snapshot and complete `FINAL_PROJECT_REPORT.md`. Full independent evaluation, actual in-battle accuracy, a spell label workflow, and the final project report were pending at the pause.
