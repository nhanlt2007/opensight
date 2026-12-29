"""Perspective-free, tilted ground view with exact projected distance contours."""

from math import cos, hypot, pi, sin

import cv2
import numpy as np

INK = (23, 16, 9)
WHITE = (252, 248, 233)
GRAY = (174, 154, 127)
ICE = (246, 212, 63)
GREEN = (170, 250, 70)
HOT = (93, 52, 248)
GOLD = (47, 190, 251)
LINE = cv2.LINE_AA
WIDTH, HEIGHT = 1440, 720
LEFT = 864


def label(a, s, x, y, color=WHITE, size=0.52, bold=1):
    cv2.putText(a, s, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, color, bold, LINE)


def point(x, z, h=0):
    return (round(288 + 14 * x + 1.55 * (z - 18)), round(555 - 10 * z - 9 * h))


def polygon(a, points, color):
    cv2.fillConvexPoly(a, np.asarray(points, np.int32), color, LINE)


def grid():
    a = np.empty((620, 576, 3), np.uint8)
    a[:] = np.linspace([23, 16, 11], [42, 30, 15], 620)[:, None, :]
    for x in range(-40, 41, 2):
        cv2.line(
            a, point(x, 0), point(x, 57), (55, 43, 27) if x % 10 == 0 else (42, 32, 21), 1, LINE
        )
    for z in range(0, 57, 2):
        cv2.line(
            a, point(-32, z), point(32, z), (55, 43, 27) if z % 10 == 0 else (42, 32, 21), 1, LINE
        )
    for x in (-1, 1):
        cv2.line(a, point(0, 0), point(31 * x, 45), (89, 70, 32), 1, LINE)
    for radius in (10, 20, 30, 40, 50):
        pts = np.array(
            [point(radius * sin(t), radius * cos(t)) for t in np.linspace(-pi / 2, pi / 2, 120)],
            np.int32,
        )
        cv2.polylines(a, [pts], False, (110, 86, 46), 1, LINE)
        for offset in [-0.5, 0, 0.5]:
            x, y = point(radius * sin(offset), radius * cos(offset))
            cv2.circle(a, (x, y), 2, (143, 113, 65), -1, LINE)
        x, y = point(-min(15, radius * 0.7), (radius**2 - min(15, radius * 0.7) ** 2) ** 0.5)
        cv2.rectangle(a, (x - 25, y - 12), (x + 25, y + 11), INK, -1)
        label(a, f"{radius} m", x - 20, y + 5, (196, 163, 107), 0.43)
    for z in range(1, 55, 3):
        cv2.line(a, point(0, z), point(0, z + 1), (120, 89, 49), 1, LINE)
    ox, oy = point(0, 0)
    polygon(a, [(ox, oy - 12), (ox - 11, oy + 9), (ox, oy + 5), (ox + 11, oy + 9)], WHITE)
    label(a, "CAM", ox - 17, oy + 29, GRAY, 0.43)
    return a


def cuboid(a, item, color):
    x, z = item["x_m"], item["z_m"]
    vx, vz = item["vx_mps"], item["vz_mps"]
    speed = hypot(vx, vz)
    u, v = (vx / speed, vz / speed) if speed > 0.7 else (0, 1)
    large = item["label"] in ("truck", "bus")
    small = item["label"] in ("motorcycle", "bicycle", "pedestrian")
    w, l, h = (0.8, 1.9, 1.25) if large else (0.33, 0.6, 0.9) if small else (0.63, 1.32, 0.82)
    corners = [
        (x + sx * w * v + sz * l * u, z - sx * w * u + sz * l * v)
        for sx, sz in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    low = [point(*c) for c in corners]
    high = [point(*c, h) for c in corners]
    for j in range(4):
        k = (j + 1) % 4
        polygon(a, [low[j], low[k], high[k], high[j]], tuple(int(c * 0.36) for c in color))
    polygon(a, high, tuple(int(c * 0.78) for c in color))
    cv2.polylines(a, [np.array(high)], True, color, 1, LINE)
    cv2.line(a, high[2], high[3], WHITE, 2, LINE)
    return point(x, z, h)


class Radar:
    def __init__(self):
        self.base = grid()

    def draw(self, bgr, report, f, live, tubes, fps):
        board = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        board[:] = INK
        board[79:699, LEFT:] = self.base
        radar = board[79:699, LEFT:]
        view = board[80:566, :LEFT]
        h, w = bgr.shape[:2]
        s = min(LEFT / w, 486 / h)
        tw, th = round(w * s), round(h * s)
        dx, dy = (LEFT - tw) // 2, (486 - th) // 2
        view[dy : dy + th, dx : dx + tw] = cv2.resize(bgr, (tw, th))
        tracks = report["tracks"]
        paths = {state[0]: path for state, path in zip(f.tracks, tubes)}
        events = report["alerts"]
        conflict = next((a for a in events if a["kind"] == "imminent_collision"), None)
        imminent = next((a for a in events if "ttc" in a), None)
        hot = {k for event in events for k in event["ids"]}
        visible = sorted(
            [t for t in tracks if 1 < t["z_m"] < 54 and abs(t["x_m"]) < 19], key=lambda t: -t["z_m"]
        )
        selected = min(
            visible,
            key=lambda t: (t["id"] not in hot, t["age"] < 7, abs(t["z_m"] - 16)),
            default=None,
        )
        if selected:
            path = paths[selected["id"]]
            tint = HOT if selected["id"] in hot else ICE
            veil = np.zeros((310, 288), np.uint8)
            # Render the union of sampled discs with one common affine projection.
            for x, z, r in path:
                if r is None:
                    break
                cx, cy = point(x, z)
                axes = (round(r * 7.085), round(r * 4.94))
                cv2.ellipse(veil, (cx // 2, cy // 2), axes, -8.6, 0, 360, 255, -1)
            mask = cv2.resize(veil, (576, 620), interpolation=cv2.INTER_NEAREST)
            cv2.add(radar, tuple(int(channel * 0.062) for channel in tint), dst=radar, mask=mask)
            for fraction in [0.25, 0.5, 1]:
                x, z, r = path[max(0, round(len(path) * fraction) - 1)]
                if r is None:
                    break
                ring = np.array(
                    [point(x + r * cos(a), z + r * sin(a)) for a in np.linspace(0, 2 * pi, 80)],
                    np.int32,
                )
                cv2.polylines(radar, [ring], True, tuple(int(c * 0.45) for c in tint), 1, LINE)
        glow = radar.copy()
        vectors = []
        for t in visible:
            k = t["id"]
            if t["age"] < 5:
                continue
            color = HOT if k in hot else GREEN if t["vz_mps"] < 0 else ICE
            path = [point(t["x_m"], t["z_m"])] + [point(x, z) for x, z, _ in paths[k]]
            curve = np.asarray(path, np.int32)
            cv2.polylines(glow, [curve], False, color, 10, LINE)
            vectors.append((curve, color))
        cv2.addWeighted(glow, 0.21, radar, 0.79, 0, radar)
        for curve, c in vectors:
            cv2.polylines(radar, [curve], False, c, 2, LINE)
            for p in curve[:: max(1, len(curve) // 4)]:
                cv2.circle(radar, p, 3, c, -1, LINE)
            cv2.arrowedLine(
                radar, curve[0], curve[min(8, len(curve) - 1)], c, 2, LINE, tipLength=0.23
            )
        if imminent:
            coords = [
                paths[k][min(len(paths[k]) - 1, round(len(paths[k]) * imminent["ttc"] / 2))][:2]
                for k in imminent["ids"]
            ]
            location = point(*np.mean(coords, axis=0))
            for layer in range(3):
                radius = 10 + layer * 12 + report["frame"] % 10
                cv2.circle(radar, location, radius, HOT, 2, LINE)
            cv2.drawMarker(radar, location, WHITE, cv2.MARKER_CROSS, 16, 2, LINE)
        occupied = []
        for t in visible:
            k = t["id"]
            c = HOT if k in hot else GREEN if t["vz_mps"] < 0 else ICE
            x, y = cuboid(radar, t, c)
            if t["age"] < 5:
                continue
            v = round(3.6 * hypot(t["vx_mps"], t["vz_mps"]))
            tx = x + 15 if x > 270 else x - 103
            if (
                not 2 < tx < 485
                or not 44 < y < 542
                or any(abs(tx - u) < 87 and abs(y - vv) < 23 for u, vv in occupied)
            ):
                continue
            occupied.append((tx, y))
            cv2.rectangle(radar, (tx, y - 16), (tx + 86, y + 5), INK, -1)
            label(radar, f"#{k}  {v}", tx + 4, y, c, 0.46)
        for t in tracks:
            k = t["id"]
            c = HOT if k in hot else GREEN if t["vz_mps"] < 0 else ICE
            x, y, r, b = t["box"]
            l, y, r, b = round(dx + x * s), round(dy + y * s), round(dx + r * s), round(dy + b * s)
            cv2.rectangle(view, (l, y), (r, b), c, 2 if k in hot else 1, LINE)
            for i, j, p, q in [(l, y, 1, 1), (r, y, -1, 1), (l, b, 1, -1), (r, b, -1, -1)]:
                u = min(11, (r - l) // 3)
                cv2.line(view, (i, j), (i + p * u, j), c, 2, LINE)
                cv2.line(view, (i, j), (i, j + q * u), c, 2, LINE)
            txt = f"#{k}  {t['label'].upper()[:8]}" if r - l > 64 else f"#{k}"
            ww = cv2.getTextSize(txt, 0, 0.43, 1)[0][0] + 10
            yy = max(y, 19)
            cv2.rectangle(view, (l, yy - 18), (l + ww, yy), c, -1)
            label(view, txt, l + 4, yy - 4, INK, 0.41)
        from .participants import draw_pair

        for e in events:
            draw_pair(view, e, dx, dy, tw, th)
            if "point" in e:
                u, v = e["point"]
                at = round(dx + tw * u), round(dy + th * v)
                cv2.circle(view, at, 24, HOT, 2, LINE)
                cv2.drawMarker(view, at, WHITE, cv2.MARKER_CROSS, 20, 2)
        for i in range(3):
            x = 26 + i * 10
            polygon(board, [(x, 53), (x + 6, 53), (x + 16, 27), (x + 10, 27)], GREEN)
        label(board, "OPENSIGHT", 78, 53, WHITE, 0.94, 2)
        label(board, "/  11.0", 262, 51, GRAY, 0.63)
        policy = (
            "CONTEXT" if report.get("context_verification") else report["collision_policy"].upper()
        )
        label(
            board, f"{policy}   /   IMM + ACI", 375, 50, GOLD if policy == "REVIEW" else GRAY, 0.55
        )
        cv2.rectangle(board, (674, 19), (836, 58), (42, 47, 18), -1)
        label(board, f"{fps:5.1f} FPS" if fps else "STARTING", 690, 46, GREEN, 0.67, 2)
        label(board, "GROUND RADAR", 888, 50, WHITE, 0.73, 2)
        label(board, "ID  /  km/h      + 2.0 s", 1180, 49, ICE, 0.56)
        cv2.line(board, (LEFT, 80), (LEFT, 699), (86, 67, 35), 1)
        label(board, "LIVE TRACKS", 25, 606, GRAY, 0.49)
        label(board, f"{len(tracks):02}", 25, 661, WHITE, 1.32, 2)
        label(board, "DEPTH", 190, 606, GRAY, 0.49)
        label(board, "EST. 3D" if report["plane_support"] else "NO FIT", 190, 655, ICE, 0.75, 2)
        label(board, "CLIP TIME", 341, 606, GRAY, 0.49)
        label(board, f"{report['time_s']:05.2f} s", 341, 655, WHITE, 0.75, 2)
        stripe = HOT if conflict else GOLD if events else GREEN
        cv2.rectangle(board, (497, 584), (840, 671), tuple(int(c * 0.20) for c in stripe), -1)
        cv2.rectangle(board, (497, 584), (501, 671), stripe, -1)
        caption = (
            "REVIEW CANDIDATE"
            if policy == "REVIEW" and conflict
            else "REAR CONFLICT"
            if imminent and imminent.get("source") == "motion+rear"
            else "PROJECTED CONFLICT"
            if imminent
            else "MOTION CONFLICT"
            if conflict
            else events[0]["kind"].upper().replace("_", " ")
            if events
            else "MOTION FORECAST"
            if tracks
            else "NO GROUND FIT"
        )
        label(board, caption, 519, 614, stripe, 0.58, 1)
        detail = (
            f"TTC {imminent['ttc']:.2f} s"
            if imminent
            else f"{conflict.get('horizon_s', 1.1):.1f} s window"
            if conflict
            else "CHECK TRACKS"
            if events
            else "2 s horizon"
            if tracks
            else "3D paused"
        )
        label(board, detail, 519, 653, WHITE, 0.87, 2)
        label(
            board, "ON-DEVICE   /   ESTIMATES ONLY     +     RESEARCH PREVIEW", 24, 700, GRAY, 0.45
        )
        cv2.rectangle(board, (LEFT, 666), (WIDTH - 1, 719), INK, -1)
        if selected and selected["end_radius_m"] is not None:
            label(
                board,
                f"ACI   #{selected['id']}     /     2 s radius  {selected['end_radius_m']:.1f} m",
                891,
                691,
                ICE,
                0.50,
            )
        elif not tracks:
            label(board, "No projected tracks", 891, 691, GRAY, 0.5)
        return board
