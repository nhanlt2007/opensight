"""Fixed training sources and a fresh, source-disjoint replication group."""

import csv
import random

from .accident_data import TYPES, selection


def cohorts(root):
    original = [r for r in selection(root) if r["split_in_distribution"] == "test"]
    seen = {r["path"].rsplit("_", 1)[0] for r in original}
    with (root / "metadata-real.csv").open() as f:
        rows = list(csv.DictReader(f))
    random.Random(501).shuffle(rows)

    def sample(split, n, seconds):
        group = []
        for typ in TYPES:
            count = 0
            for r in rows:
                source = r["path"].rsplit("_", 1)[0]
                if (
                    source in seen
                    or r["type"] != typ
                    or float(r["accident_time"]) < seconds
                    or r["split_in_distribution"] != split
                ):
                    continue
                seen.add(source)
                group.append(r)
                count += 1
                if count == n:
                    break
        return group

    transfer = sample("test", 16, 6)
    training = sample("train", 80, 2)
    random.Random(5).shuffle(training)
    return training, original, transfer
