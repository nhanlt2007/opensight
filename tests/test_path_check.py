"""Tests for the optional path check in the circulating branch."""

import pytest
from opensight.foresight import Foresight, path_margin


def following():
    v = [0.0] * 55
    v[:6] = [1.4, 0.65, 0.7, 0.5, 0.95, 0.75]
    v[14] = 0.3
    v[21:25] = [3, 0.25, 0.75, 0.03]
    v[28] = 0.8
    v[39:41] = [0.4, 0.5]
    v[53] = 0.4
    return {"image_ids": (2, 4), "bridged_ids": (), "point": (0.4, 0.5)}, v


def test_path_contact_boundary_and_camera_motion():
    _, v = following()
    v[3] = 1
    value = path_margin(v, ())
    v[36] = 0.10
    assert path_margin(v, ()) == pytest.approx(value - 0.8)
    v[3] = 1.0001
    assert path_margin(v, ()) is None


@pytest.mark.parametrize("index,bound", [(14, 0.2), (21, 1), (53, 0.2), (4, 0.85)])
def test_braking_support_requires_visible_closing_pair(index, bound):
    _, v = following()
    assert path_margin(v, ()) - path_margin(v, (2,)) == pytest.approx(2)
    v[index] = bound
    assert path_margin(v, ()) == path_margin(v, (2,))


class FixedScore:
    def score(self, row):
        return 1.0


def test_reject_wide_miss_before_ranking_and_preserve_original_mode():
    p, v = following()
    other = dict(p, image_ids=(2, 7))
    wide = list(v)
    wide[3] = 1.2
    # Braking support belongs only to the directly observed close pair.
    old, checked = Foresight(), Foresight(check_paths=True)
    for policy in (old, checked):
        policy.model = policy.arc = policy.forecast = FixedScore()
        policy.active = True
    assert old.candidates(1, {}, [(other, wide)], 0)[0]
    assert not checked.candidates(1, {}, [(other, wide)], 0)[0]
    best, _ = checked.candidates(1.1, {}, [(other, wide), (p, v)], 0)
    assert best[1]["image_ids"] == (2, 4)
    assert best[1]["projected_miss"] == 0.5
    assert best[1]["path_adjustment"] == pytest.approx(path_margin(v, ()))
    assert "path_adjustment" not in p
    assert not checked.candidates(1.2, {}, [(p, v)], 10)[0]


def test_braking_bonus_does_not_override_ordinary_motion_gate():
    guard = Foresight(check_paths=True)
    guard.model = guard.arc = guard.forecast = FixedScore()
    guard.active = True
    p, v = following()
    v[1] = 0.01
    assert not guard.candidates(0, {}, [(p, v)], 0)[0]


def test_check_paths_requires_foresight():
    pytest.importorskip("cv2")
    from opensight.guard import main
    from opensight.metric import MetricSession

    with pytest.raises(ValueError, match="require foresight"):
        MetricSession(25, check_paths=True)
    with pytest.raises(SystemExit) as exc:
        main(["guard", "--source", "unused", "--check-paths"])
    assert exc.value.code == 2
