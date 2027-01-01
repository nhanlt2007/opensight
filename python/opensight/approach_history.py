"""Shared causal motion features for fitting and scoring vehicle pairs."""

from math import dist, isfinite


def incoming(ts, previous, pair, v):
    """Return projection changes relative to the same pair's last direct measurement."""
    ids = tuple(sorted(pair["image_ids"]))
    hidden = pair["bridged_ids"]
    point = pair["point"]
    if (
        len(ids) != 2
        or ids[0] == ids[1]
        or len(hidden) > 1
        or not set(hidden).issubset(ids)
        or len(point) != 2
        or not all(map(isfinite, point))
        or not all(map(isfinite, v))
    ):
        return None
    prior = previous.get(ids)
    if prior and (not 0 < ts - prior[0] <= 0.25 or dist(point, prior[1]) >= 0.12):
        prior = None
    return ids, prior


def features(ts, v, prior):
    """Compare closing, miss distance, overlap and heading without differencing IDs."""
    if prior is None:
        return [*v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    t, point, _, gap, old = prior
    dt = ts - t
    return [
        *v,
        dt,
        (gap - v[0]) / dt,
        v[1] - old[1],
        v[3] - old[3],
        v[4] - old[4],
        v[20] - old[20],
        dist(point, v[39:41]),
        old[2] - dt - v[2],
    ]
