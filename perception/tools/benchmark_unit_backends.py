"""Compare the original and PBatch CPU unit backends on the same labelled boards."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capture.frames import RecordingSource
from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH
from clashroyalebuildabot.detectors.detector import Detector
from clashroyalebuildabot.namespaces import State
from live.adapter import build_game_state
from live.debug_view import annotate
from live.mvp_loop import DECK
from live.pbatch_tiles import PBatchTileDetector
from perception.tools.battle_labels import TEAMS, load_labels, metrics, normalize, paired


def distance(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def summarize(labels, predictions, latency):
    tp = num_predictions = num_labels = ownership_hits = ownership_n = 0
    errors = []
    for label in labels:
        truth, actual = label["units"], predictions[label["frame"]]

        def compatible(a, b):
            return normalize(a["name"]) == normalize(b["name"]) and distance(a, b) <= 2

        strict = paired(truth, actual, lambda a, b: compatible(a, b) and TEAMS[a["team"]] == b["team"])
        tp += len(strict)
        num_predictions += len(actual)
        num_labels += len(truth)
        identity = paired(truth, actual, compatible)
        ownership_hits += sum(TEAMS[truth[i]["team"]] == actual[j]["team"] for i, j in identity)
        ownership_n += len(identity)
        errors.extend(distance(truth[i], actual[j]) for i, j in identity)
    result = metrics(tp, num_predictions - tp, num_labels - tp)
    denominator = num_predictions + num_labels
    result.update(f1=2 * tp / denominator if denominator else None,
                  ownership_correct=ownership_hits, ownership_n=ownership_n,
                  position_mean_tiles=statistics.mean(errors) if errors else None,
                  position_n=len(errors), inference_median_ms=statistics.median(latency),
                  inference_p95_ms=float(np.percentile(latency, 95)),
                  inference_calls=len(latency))
    return result


def comparison(images, frame_id, output):
    width, height = images[0][1].size
    # Crop the player header only in presentation evidence, never model inputs.
    top = round(height * 0.10)
    sheet = Image.new("RGB", (2 * width, height - top + 25), "#182823")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(images):
        sheet.paste(image.crop((0, top, width, height)), (i * width, 25))
        draw.text((i * width + 8, 5), f"Frame {frame_id} · {label}", fill="white")
    sheet.save(output / f"comparison_{frame_id:05d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    labels = load_labels(args.labels)
    fingerprint = hashlib.sha256((args.recording / "manifest.json").read_bytes()).hexdigest()
    if fingerprint != labels["recording"]:
        parser.error("labels belong to a different recording")
    labelled = [row for row in labels["frames"] if "units" in row
                and all(unit["team"] != "unknown" for unit in row["units"])]
    wanted = {row["frame"] for row in labelled}
    if not wanted:
        parser.error("no fully labelled boards")
    originals = {}
    views = {}
    source = RecordingSource(args.recording)
    for frame in source:
        if frame.index in wanted:
            originals[frame.index] = np.ascontiguousarray(frame.image[:, :, ::-1])
            views[frame.index] = Image.fromarray(originals[frame.index]).resize(
                (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.Resampling.LANCZOS)
        if views.keys() == wanted:
            break
    if views.keys() != wanted:
        parser.error("the recording is missing one or more labelled boards")

    original = Detector(DECK, onnx_cpu_threads=2)
    backends = {"original": original.unit_detector, "pbatch": PBatchTileDetector(threads=2)}
    latencies = {name: [] for name in backends}
    predictions = {name: {} for name in backends}
    images = {index: [] for index in views}
    for backend in backends.values():
        backend.run(next(iter(views.values())))

    for repeat in range(args.repeats):
        for position, (index, image) in enumerate(views.items()):
            order = list(backends) if (repeat + position) % 2 == 0 else list(reversed(backends))
            for name in order:
                started = time.perf_counter()
                allies, enemies = backends[name].run(image)
                latencies[name].append(1000 * (time.perf_counter() - started))
                if repeat != 0:
                    continue
                state = State(allies, enemies, original.number_detector.run(image), [], [],
                              original.screen_detector.run(image))
                gs, _ = build_game_state(state, originals[index], np.asarray(image))
                predictions[name][index] = [{"name": u.unit_name, "team": u.team, "x": u.tile_x,
                                               "y": u.tile_y, "confidence": u.confidence}
                                              for u in gs.units]
                images[index].append((name, Image.fromarray(annotate(originals[index], state))))

    args.out.mkdir(parents=True, exist_ok=True)
    for index, outputs in images.items():
        comparison(sorted(outputs), index, args.out)
    results = {name: summarize(labelled, predictions[name], latencies[name]) for name in backends}
    payload = {"frames": sorted(wanted), "recording_sha256": fingerprint,
               "thresholds": {"original": original.unit_detector.MIN_CONF,
                              "pbatch": backends["pbatch"].confidence},
               "results": results, "predictions": predictions}
    with (args.out / "benchmark.json").open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
