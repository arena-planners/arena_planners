"""PeopleTracker gives map points stable ids and a velocity (synthetic people at 10 scans per second)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("trackers")

from arena_planners.people_tracker import PeopleTracker

CLOCK = itertools.count()
JITTER = [(0.0, 0.0), (0.12, 0.06), (-0.05, 0.1), (0.08, -0.07), (-0.1, -0.02), (0.04, 0.09)]


def _scan(tracker: PeopleTracker, points: list[tuple[float, float]], score: float = 0.9):
    return tracker.update(np.array(points, dtype=float).reshape(-1, 2), np.full(len(points), score), next(CLOCK) * 0.1)


def test_a_walker_keeps_one_id_and_gets_its_velocity():
    tracker = PeopleTracker()

    for k in range(15):
        people = _scan(tracker, [(1.0 + 0.12 * k, 2.0)])  # 1.2 m/s along x

    assert len(people) == 1
    assert people[0].vx == pytest.approx(1.2, abs=0.2)
    assert people[0].vy == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("rate", [5.0, 25.0, 40.0])
def test_the_velocity_does_not_depend_on_the_scan_rate(rate):
    tracker = PeopleTracker()

    for k in range(int(3 * rate)):
        people = tracker.update(np.array([[1.0 + 1.2 * k / rate, 2.0]]), np.array([0.9]), k / rate)

    assert people[0].vx == pytest.approx(1.2, abs=0.1)


def test_a_jittery_standing_person_stays_near_zero_velocity():
    tracker = PeopleTracker()

    for k in range(30):
        dx, dy = JITTER[k % len(JITTER)]
        people = _scan(tracker, [(3.0 + dx, 1.0 + dy)])

    assert len(people) == 1
    assert abs(people[0].vx) < 0.5 and abs(people[0].vy) < 0.5


def test_a_point_seen_in_one_scan_only_is_never_published():
    tracker = PeopleTracker()

    assert _scan(tracker, [(3.0, 3.0)]) == []
    assert _scan(tracker, []) == []


def test_a_missed_person_is_predicted_until_the_time_is_up():
    tracker = PeopleTracker(predict_for=0.3)
    for k in range(15):
        before = _scan(tracker, [(1.0 + 0.12 * k, 2.0)])

    missed = [_scan(tracker, []) for _ in range(4)]

    assert [[p.id for p in people] for people in missed] == [[before[0].id]] * 3 + [[]]
    assert missed[2][0].x == pytest.approx(before[0].x + 0.36, abs=0.06)


def test_a_young_jittery_track_missed_briefly_comes_back_with_the_same_id():
    tracker = PeopleTracker()
    _scan(tracker, [(1.0, 0.0)])
    before = _scan(tracker, [(1.12, 0.06)])  # confirmed after 2 scans, with a 0.13 m wiggle
    for _ in range(4):
        _scan(tracker, [])  # hidden for 0.4 s

    after = _scan(tracker, [(0.95, 0.1)])

    assert len(before) == 1
    assert [p.id for p in after] == [before[0].id]


def test_two_people_walking_side_by_side_keep_different_ids():
    tracker = PeopleTracker()

    ids = set()
    for k in range(10):
        people = _scan(tracker, [(0.1 * k, 0.0), (0.1 * k, 1.0)])
        ids.update(p.id for p in people)

    assert len(people) == 2
    assert len(ids) == 2


def test_a_weak_detection_cannot_start_a_track():
    tracker = PeopleTracker()

    for _ in range(5):
        people = _scan(tracker, [(2.0, 2.0)], score=0.3)

    assert people == []


def test_weak_detections_keep_an_existing_person_tracked():
    tracker = PeopleTracker()
    for k in range(3):
        before = _scan(tracker, [(1.0 + 0.1 * k, 0.0)], score=0.9)

    after = [_scan(tracker, [(1.3 + 0.1 * k, 0.0)], score=0.55) for k in range(3)]

    assert all([p.id for p in people] == [before[0].id] for people in after)
