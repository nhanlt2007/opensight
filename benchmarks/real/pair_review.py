"""Rank repeated direct observations in a guard log before a supplied event time."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path


def supported_pair(observations):
    """Return the stronger report of the best supported pair, or abstain.

    Input rows are (time, evidence, image IDs, optional extra fields, bridged IDs).
    Never combine generations. The caller supplies one event window and generation.
    """
    grouped = defaultdict(list)
    for record in observations:
        t, score, ids = record[:3]
        if (
            not isfinite(t)
            or not isfinite(score)
            or len(ids) != 2
            or ids[0] == ids[1]
            or record[-1]
        ):
            continue
        grouped[tuple(sorted(ids))].append(record)
    choices = []
    for samples in grouped.values():
        # Rank by the weaker of two distinct, direct measurements. The larger
        # margin determines the representative time and point, never the rank.
        samples.sort(key=lambda a: a[0])
        best = None
        for i, a in enumerate(samples):
            for j in range(i + 1, len(samples)):
                b = samples[j]
                dt = b[0] - a[0]
                if dt > 0.4 + 1e-9:
                    break
                if dt < 0.075 - 1e-9:
                    continue
                value = min(a[1], b[1])
                if best is None or value > best[0]:
                    best = (value, max((a, b), key=lambda r: r[1]))
        if best:
            choices.append(best)
    choices.sort(key=lambda item: -item[0])
    if not choices or len(choices) > 1 and choices[0][0] - choices[1][0] < 0.2:
        return None
    return choices[0][1]


def review(lines, onset):
    if not isfinite(onset) or onset <= 0:
        raise ValueError("Expected a positive event time in seconds")
    previous = None
    history = []
    generation = None
    for line in lines:
        row = json.loads(line)
        t = row["time_s"]
        if not isfinite(t) or previous is not None and t <= previous:
            raise ValueError("Use one chronological guard log")
        if t >= onset:
            break
        if generation != row["generation"] or (previous is not None and t - previous > 0.35):
            history.clear()
        previous = t
        generation = row["generation"]
        if t < onset - 1.5:
            continue
        for event in row["alerts"]:
            if event["kind"] == "imminent_collision" and event.get("image_ids"):
                history.append(
                    (t, event["evidence"], event["image_ids"], event.get("bridged_ids", []))
                )
    if previous is None or onset - previous > 0.35:
        return None
    match = supported_pair(history)
    if not match:
        return None
    return {
        "generation": generation,
        "image_ids": sorted(match[2]),
        "time_s": match[0],
        "lead_s": onset - match[0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--onset", required=True, type=float, help="Event time in seconds on the guard clock"
    )
    args = parser.parse_args()
    with args.log.open(encoding="utf8") as stream:
        print(json.dumps(review(stream, args.onset), allow_nan=False))
