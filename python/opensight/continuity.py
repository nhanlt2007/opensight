"""Conservative image identity support for short, partial occlusions."""

from math import hypot, isfinite

from .participants import _overlap, _velocity


def hidden_box(ts, q, blockers):
    """Extrapolate a directly observed track only while another box covers its path."""
    if len(q) < 4 or not all(isfinite(v) for sample in q for v in sample):
        return None
    t, x, y, w, h = q[-1]
    dt = ts - t
    if not 0 < dt <= 0.24 or t - q[0][0] < 0.18 or min(w, h) <= 0:
        return None
    vx, vy = _velocity(q)
    # Require a smooth incoming path and stable size before loss of visibility.
    for old, u, v, a, b in reversed(list(q)[-5:-1]):
        if t - old > 0.35:
            break
        residual = hypot((x - u - vx * (t - old)) / w, (y - v - vy * (t - old)) / h)
        if residual > 0.18 or max(abs(a / w - 1), abs(b / h - 1)) > 0.4:
            return None
    u, v = x + vx * dt, y + vy * dt
    if hypot((u - x) / w, (v - y) / h) > 0.75:
        return None
    box = (u - w / 2, v - h / 2, u + w / 2, v + h / 2)
    if min(box) < 0 or max(box) > 1:
        return None
    overlap = max((_overlap(box, b) for b in blockers), default=0)
    return box if 0.18 <= overlap <= 0.80 else None


def retain(ts, tracker, visible, rows, projected, last):
    """Run after measured flow and weak detections. Never append to track history."""
    from .visibility import _duplicate

    blockers = [rows[j][2:] for i, j in visible.items() if i not in projected]
    if not blockers:
        return []
    kept = []
    for i, q in tracker.history.items():
        if i in visible or i not in last or last[i][1] < 0.15:
            continue
        box = hidden_box(ts, q, blockers)
        if box is None or any(_duplicate(box, r[2:]) for r in rows):
            continue
        if any(_duplicate(box, other["box"]) for other in kept):
            continue
        kept.append(
            {
                "id": i,
                "box": box,
                "metric_id": None,
                "focused": False,
                "bridged": True,
                "extrapolated": True,
                "reacquired": False,
            }
        )
    return kept


def maneuver_margin(v, hidden):
    """Soften the straight-line miss when the incoming course is changing."""
    gap, _, _, miss, cosine, ratio = v[:6]
    braking = (
        not hidden
        and v[21] >= 2
        and gap < 1.65
        and cosine > 0.85
        and ratio > 0.65
        and miss < 0.8
        and v[53] > 0.2
        and v[14] > 0.2
    )
    # Capped speed loss and transverse velocity in box diagonals per second.
    bend = min(0.6, max(0.0, v[14])) + min(0.6, max(0.0, v[16]))
    alignment = min(1.0, max(0.0, v[28]))
    incoming_miss = v[42] if v[41] > 0 else miss
    return (
        2 * braking
        + 2 * bend
        + 0.5 * alignment
        + 0.25 * (ratio - min(miss, incoming_miss))
        - 5 * v[36]
        - 0.2
    )


def pair_priority(score, v):
    """Rank admissible pairs by proximity, scale agreement and direct history.

    Motion salience by itself can promote a distant turning bystander. Soften
    inverse-square proximity inside half a box and discount the projected miss.
    """
    return (1 + score) * v[5] ** 0.5 * (1 + 0.25 * v[21]) / ((0.5 + v[0]) ** 2 * (1 + v[3]))
