"""Score manually labelled battle frames or index recordings for spell development."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

SCREENS = {"lobby", "in_game", "end_of_game", "unknown", "invalid", "connection_loss"}
TEAMS = {"friendly": 0, "enemy": 1, "unknown": None}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(name):
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def load_labels(path):
    labels = read_json(path)
    if labels.get("version") != 1 or not re.fullmatch(r"[0-9a-f]{64}", labels.get("recording", "")):
        raise ValueError(f"{path.name}: expected version 1 and a recording manifest hash")
    seen = set()
    for entry in labels["frames"]:
        index = entry["frame"]
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError(f"invalid or repeated labelled frame {index}")
        seen.add(index)
        if entry.get("screen") is not None and entry["screen"] not in SCREENS:
            raise ValueError(f"invalid screen at frame {index}")
        if "hand" in entry and (len(entry["hand"]) != 4 or not all(
                card is None or type(card) is int and card >= -1 for card in entry["hand"])):
            raise ValueError(f"hand must have four card IDs or nulls at frame {index}")
        for key, ceiling in (("elixir", 10), ("timer_remaining_s", 180)):
            if key in entry and not (type(entry[key]) in (int, float) and 0 <= entry[key] <= ceiling):
                raise ValueError(f"invalid {key} at frame {index}")
        for unit in entry.get("units", []):
            if (not normalize(unit["name"]) or unit["team"] not in TEAMS
                    or not (0 <= unit["x"] < 18 and 0 <= unit["y"] < 34)):
                raise ValueError(f"invalid unit at frame {index}")
    keys = set()
    for event in labels["events"]:
        key = (event["kind"], normalize(event["name"]), event["owner"], event["first"], event["last"])
        if not key[1] or key[0] not in {"deployment", "spell"} or key[2] not in TEAMS:
            raise ValueError("invalid labelled event")
        if key[0] == "spell" and key[1] not in {"fireball", "thelog"}:
            raise ValueError("spell labels support Fireball and The Log")
        if any(type(frame) is not int for frame in key[3:]) or not 0 <= key[3] <= key[4]:
            raise ValueError("invalid event frame bounds")
        if key in keys or not event["evidence"].strip():
            raise ValueError("duplicate event or missing visual evidence")
        keys.add(key)
    for span in labels["deployment_review"]:
        if any(type(span[key]) is not int for key in ("first", "last")) or not 0 <= span["first"] <= span["last"]:
            raise ValueError("invalid deployment review range")
    return labels


def paired(truth, predicted, compatible):
    """Maximum one-to-one matching. Duplicates remain false positives."""
    assigned = {}

    def assign(i, seen):
        for j, prediction in enumerate(predicted):
            if j in seen or not compatible(truth[i], prediction):
                continue
            seen.add(j)
            if j not in assigned or assign(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in range(len(truth)):
        assign(i, set())
    return [(i, j) for j, i in assigned.items()]


def metrics(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def mean(values):
    return sum(values) / len(values) if values else None


def read_boards(path):
    boards = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "board":
                continue
            if row["frame"] in boards:
                raise ValueError(f"duplicate analysis board {row['frame']}")
            boards[row["frame"]] = row
    return boards


def score(labels, stamps, boards, radius, event_ms):
    spans = [(stamps[r["first"]], stamps[r["last"]]) for r in labels["deployment_review"]]
    frames = labels["frames"]
    tp = fp = fn = 0
    hand_correct = hand_total = 0
    screen_correct = screen_total = 0
    elixir_errors, time_errors, distances, missing = [], [], [], []
    confusion = Counter()
    reviewed_unit_frames, excluded_frames = 0, 0
    for label in frames:
        stamp = stamps[label["frame"]]
        board = boards.get(label["frame"])
        if board is None:
            missing.append(label["frame"])
            continue
        if abs(board["wall_time_ms"] - stamp) > 0.1:
            raise ValueError(f"analysis timestamp disagrees with recording at frame {label['frame']}")
        if label.get("screen"):
            screen_total += 1
            screen = "end_of_game" if board["screen"] == "bypass_end_of_game" else board["screen"]
            screen_correct += screen == label["screen"]
        for i, card in enumerate(label.get("hand", [])):
            if card is not None:
                hand_total += 1
                hand_correct += i < len(board["hand"]) and board["hand"][i] == card
        if "elixir" in label and board.get("elixir") is not None:
            elixir_errors.append(abs(label["elixir"] - board["elixir"]))
        if "timer_remaining_s" in label and board.get("clock_source") and board["seconds_elapsed"] < 180:
            time_errors.append(abs(label["timer_remaining_s"] - (180 - board["seconds_elapsed"])))
        if "units" not in label:
            continue
        if any(unit["team"] == "unknown" for unit in label["units"]):
            excluded_frames += 1
            continue
        reviewed_unit_frames += 1
        truth, predictions = label["units"], board.get("units", [])
        def distance(actual, predicted):
            return math.hypot(actual["x"] - predicted["x"], actual["y"] - predicted["y"])
        matches = paired(truth, predictions, lambda a, b: TEAMS[a["team"]] == b["team"]
                         and normalize(a["name"]) == normalize(b["name"]) and distance(a, b) <= radius)
        tp += len(matches)
        fp += len(predictions) - len(matches)
        fn += len(truth) - len(matches)
        distances.extend(distance(truth[i], predictions[j]) for i, j in matches)
        left = [a for i, a in enumerate(truth) if i not in {m[0] for m in matches}]
        right = [b for j, b in enumerate(predictions) if j not in {m[1] for m in matches}]
        for i, j in paired(left, right, lambda a, b: distance(a, b) <= radius):
            a, b = left[i], right[j]
            confusion[(a["team"], a["name"], b["team"], b["name"])] += 1

    def reviewed(stamp):
        return any(first <= stamp <= last for first, last in spans)

    eligible, ambiguous = [], []
    for event in labels["events"]:
        first, last = stamps[event["first"]], stamps[event["last"]]
        if event["kind"] != "deployment" or not reviewed(first):
            continue
        if event["owner"] == "enemy":
            eligible.append((event["name"], first))
        elif event["owner"] == "unknown":
            ambiguous.append(first)

    detected = [(event["card"], event["wall_time_ms"])
                for board in boards.values() for event in board.get("opponent", {}).get("new", [])]
    detected = [(name, stamp) for name, stamp in detected if reviewed(stamp)]
    matches = paired(eligible, detected, lambda a, b: normalize(a[0]) == normalize(b[0])
                     and abs(a[1] - b[1]) <= event_ms)
    matched = {j for _, j in matches}
    ignored = sum(j not in matched and any(abs(stamp - unknown) <= event_ms for unknown in ambiguous)
                  for j, (_, stamp) in enumerate(detected))
    return {
        "labelled_frames": len(frames), "missing_analysis_frames": missing,
        "screen": {"correct": screen_correct, "n": screen_total},
        "hand": {"correct_slots": hand_correct, "n": hand_total},
        "elixir": {"mae": mean(elixir_errors), "n": len(elixir_errors)},
        "regular_timer": {"mae_seconds": mean(time_errors), "n": len(time_errors)},
        "units": dict(metrics(tp, fp, fn), frames=reviewed_unit_frames, excluded_frames=excluded_frames,
                      tolerance_tiles=radius, matched_position_mae_tiles=mean(distances),
                      possible_confusions=[{"truth": [a, b], "prediction": [c, d], "n": n}
                                            for (a, b, c, d), n in confusion.most_common()]),
        "enemy_deployments": dict(metrics(len(matches), len(detected) - len(matches) - ignored,
                                          len(eligible) - len(matches)),
                                  review_ranges=len(spans), tolerance_ms=event_ms,
                                  unscored_near_unknown_owner=ignored),
        "spell_labels": sum(event["kind"] == "spell" for event in labels["events"]),
    }


def build_split(train, evaluation, destination):
    split, seen = {}, set()
    for name, paths in (("train", train), ("evaluation", evaluation)):
        split[name] = []
        for path in paths:
            labels = load_labels(path)
            key = labels["recording"]
            if key in seen:
                raise ValueError("a recording occurs more than once; split by complete recordings")
            seen.add(key)
            counts = Counter(f"{normalize(e['name'])}/{e['owner']}" for e in labels["events"]
                             if e["kind"] == "spell")
            split[name].append({"recording": key, "labels": os.path.relpath(path, destination),
                                "spell_events": dict(counts)})
    return split


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("score", help="evaluate a recording against ground truth")
    evaluate.add_argument("--recording", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--analysis", type=Path, required=True, help="debug.jsonl")
    evaluate.add_argument("--unit-radius", type=float, default=2.0, help="match radius in engine tiles")
    evaluate.add_argument("--event-ms", type=float, default=1000.0, help="event timestamp tolerance")
    evaluate.add_argument("--out", type=Path, required=True)
    split = commands.add_parser("split", help="index explicit whole-recording spell splits")
    split.add_argument("--train", type=Path, nargs="+", required=True)
    split.add_argument("--evaluation", type=Path, nargs="+", required=True)
    split.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        if args.command == "split":
            result = build_split(args.train, args.evaluation, args.out.parent)
        else:
            if not all(math.isfinite(v) and v >= 0 for v in (args.unit_radius, args.event_ms)):
                raise ValueError("tolerances must be finite and nonnegative")
            labels = load_labels(args.labels)
            manifest = (args.recording / "manifest.json").read_bytes()
            if hashlib.sha256(manifest).hexdigest() != labels["recording"]:
                raise ValueError("labels reference a different capture")
            stamps = {r["index"]: r["wall_time_ms"] for r in json.loads(manifest)["frames"]}
            result = score(labels, stamps, read_boards(args.analysis), args.unit_radius, args.event_ms)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(f"Wrote {args.out}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
