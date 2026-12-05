# ElixirMind engineering handoff

The released policy is `submission/checkpoints/epoch_250.pt`. Its SHA-256 is `770da7b081ba60344f85bcd07456ef05da4b76e3159473b531a1ef0a6541489a`. The independent CUDA generalization run finished at epoch 266. The epoch 259 candidate leads its validation shortlist, and the paired held-out comparison is the promotion gate.

Run `powershell -ExecutionPolicy Bypass -File .\play.ps1` from the regular Windows desktop. `python_ai/tools/live_dashboard.py` serializes mode transitions. `perception/live/vision_stream.py` owns WGC capture, latest frames, HUD detection and shadow policy. `perception/live/gui_sim.py` owns the local execution match and launches the single Tk surface. `perception/live/execution.py` verifies target identity, eligibility and freshness and dispatches Windows input.

The browser receives the authoritative mode and match state from `/api/state`. The local Tk surface reads the GUI match from `/api/gui_surface/state` and reports click locations tied to a match and decision. The engine verifies the resulting play before the dashboard increments confirmed deployments. Direct simulation and dry run have their own counters. Official-game capture is read-only.

Local reproduction assets and logs belong under `runs/`. The curated checkpoint, baseline results and replay data are under `submission/`. Keep the original checkpoint unchanged when testing candidates.

[Installation and architecture](README.md) · [Verification status](SUBMISSION_STATUS.md) · [Evaluation protocol](EVALUATION_GUIDE.md)
