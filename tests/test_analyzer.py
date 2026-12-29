from __future__ import annotations

import pytest

from posturebuddy.analyzer import PostureAnalyzer
from posturebuddy.models import AnalyzerConfig, Event, Observation


def obs(t: float, **overrides) -> Observation:
    values = dict(
        timestamp=t,
        tv_on=True,
        distance_ratio=1.0,
        face_visible=True,
        head_yaw_deg=0.0,
        head_roll_deg=0.0,
        torso_roll_deg=0.0,
        torso_yaw_deg=0.0,
    )
    values.update(overrides)
    return Observation(**values)


def run(analyzer: PostureAnalyzer, start: float, end: float, dt: float = 0.25, **overrides):
    results = []
    t = start
    while t <= end + 1e-9:
        results.append(analyzer.update(obs(t, **overrides)))
        t += dt
    return results


def test_too_close_requires_full_duration_and_clears_with_hysteresis():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    # 65% is below the default 70% enter threshold; needs 2.0 seconds.
    results = run(analyzer, 0.0, 1.75, distance_ratio=0.65)
    assert all(not result.statuses[Event.TOO_CLOSE].active for result in results)

    result = analyzer.update(obs(2.0, distance_ratio=0.65))
    assert result.statuses[Event.TOO_CLOSE].active
    assert Event.TOO_CLOSE in result.newly_active

    # 75% is between enter (70%) and exit (80%): hysteresis keeps it active.
    assert analyzer.update(obs(2.25, distance_ratio=0.75)).statuses[Event.TOO_CLOSE].active

    # 85% is beyond exit; it needs 1.0 second to clear.
    for t in (2.5, 2.75, 3.0):
        assert analyzer.update(obs(t, distance_ratio=0.85)).statuses[Event.TOO_CLOSE].active
    cleared = analyzer.update(obs(3.25, distance_ratio=0.85))
    assert not cleared.statuses[Event.TOO_CLOSE].active
    assert Event.TOO_CLOSE in cleared.cleared


def test_distance_between_thresholds_does_not_start_an_event():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    # 75% is not close enough to trigger when the latch is off.
    results = run(analyzer, 0.0, 4.0, distance_ratio=0.75)
    assert all(not result.statuses[Event.TOO_CLOSE].active for result in results)

    # 70% is exactly the enter threshold and should trigger after 2.0 seconds.
    analyzer.reset()
    results = run(analyzer, 5.0, 7.0, distance_ratio=0.70)
    assert results[-1].statuses[Event.TOO_CLOSE].active


def test_brief_too_close_does_not_trigger():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(analyzer, 0.0, 1.0, distance_ratio=0.50)
    results += run(analyzer, 1.25, 5.0, distance_ratio=1.0)
    assert all(not result.statuses[Event.TOO_CLOSE].active for result in results)


def test_missing_distance_does_not_trigger_and_holds_active_briefly():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(analyzer, 0.0, 2.0, distance_ratio=0.60)
    assert results[-1].statuses[Event.TOO_CLOSE].active

    # Unknown distance holds the active state briefly, then clears it.
    held = analyzer.update(obs(2.25, distance_ratio=None))
    assert held.statuses[Event.TOO_CLOSE].active
    dropped = analyzer.update(obs(3.5, distance_ratio=None))
    assert not dropped.statuses[Event.TOO_CLOSE].active

    # Unknown data pauses entry accumulation and discards it after the tolerance.
    paused = PostureAnalyzer(AnalyzerConfig())
    results = run(paused, 0.0, 1.0, distance_ratio=0.60)
    for t in (1.25, 2.0, 2.25):
        assert not paused.update(obs(t, distance_ratio=None)).statuses[Event.TOO_CLOSE].active
    results = run(paused, 2.5, 4.0, distance_ratio=0.60)
    assert all(not result.statuses[Event.TOO_CLOSE].active for result in results)
    assert paused.update(obs(4.25, distance_ratio=0.60)).statuses[Event.TOO_CLOSE].active


def test_side_view_hysteresis_and_exit():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    assert all(
        not result.statuses[Event.SIDE_VIEW].active
        for result in run(analyzer, 0.0, 2.25, head_yaw_deg=40.0)
    )
    active = analyzer.update(obs(2.5, head_yaw_deg=40.0))
    assert active.statuses[Event.SIDE_VIEW].active
    assert Event.SIDE_VIEW in active.newly_active

    # 26 degrees is below enter (32) but above exit (22): remains active.
    mid = analyzer.update(obs(3.0, head_yaw_deg=26.0))
    assert mid.statuses[Event.SIDE_VIEW].active

    # 10 degrees is below exit; needs 0.6s to clear.
    assert analyzer.update(obs(3.25, head_yaw_deg=10.0)).statuses[Event.SIDE_VIEW].active
    assert analyzer.update(obs(3.5, head_yaw_deg=10.0)).statuses[Event.SIDE_VIEW].active
    cleared = analyzer.update(obs(4.0, head_yaw_deg=10.0))
    assert not cleared.statuses[Event.SIDE_VIEW].active
    assert Event.SIDE_VIEW in cleared.cleared


def test_gaze_at_tv_false_skips_posture_but_still_checks_too_close():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(
        analyzer,
        0.0,
        3.0,
        head_yaw_deg=40.0,
        gaze_at_tv=False,
    )
    assert all(not result.statuses[Event.SIDE_VIEW].active for result in results)

    results = run(
        analyzer,
        3.25,
        5.25,
        distance_ratio=0.6,
        gaze_at_tv=False,
    )
    assert results[-1].statuses[Event.TOO_CLOSE].active


def test_head_tilt_is_relative_to_torso():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(
        analyzer,
        0.0,
        4.0,
        head_roll_deg=30.0,
        torso_roll_deg=15.0,
    )
    assert all(not result.statuses[Event.HEAD_TILT].active for result in results)

    # Same 35-degree head roll with a 15-degree torso roll is only 20 relative.
    tilted = PostureAnalyzer(AnalyzerConfig())
    results = run(tilted, 0.0, 3.0, head_roll_deg=35.0, torso_roll_deg=15.0)
    assert results[-1].statuses[Event.HEAD_TILT].active

    # Same head roll with an upright torso is 35 degrees -> tilt.
    upright = PostureAnalyzer(AnalyzerConfig())
    results = run(upright, 0.0, 3.0, head_roll_deg=25.0, torso_roll_deg=0.0)
    assert results[-1].statuses[Event.HEAD_TILT].active


def test_head_tilt_uses_absolute_roll_without_torso():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(
        analyzer,
        0.0,
        3.0,
        head_roll_deg=25.0,
        torso_roll_deg=None,
    )
    assert results[-1].statuses[Event.HEAD_TILT].active


def test_absence_clears_posture_cues_and_unknown_data_pauses():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(analyzer, 0.0, 3.0, head_yaw_deg=40.0)
    assert results[-1].statuses[Event.SIDE_VIEW].active

    # Face disappears: measurement is unknown, so it is held briefly and then cleared.
    held = analyzer.update(obs(3.25, face_visible=False, head_yaw_deg=None))
    assert held.statuses[Event.SIDE_VIEW].active
    dropped = analyzer.update(obs(4.5, face_visible=False, head_yaw_deg=None))
    assert not dropped.statuses[Event.SIDE_VIEW].active

    # Unknown slots during entry pause evidence; once fresh data resumes, evidence restarts.
    paused = PostureAnalyzer(AnalyzerConfig())
    results = run(paused, 0.0, 1.0, head_yaw_deg=40.0)
    for t in (1.25, 2.0, 2.25):
        result = paused.update(obs(t, face_visible=False, head_yaw_deg=None))
        assert not result.statuses[Event.SIDE_VIEW].active
    results = run(paused, 2.5, 4.5, head_yaw_deg=40.0)
    assert all(not result.statuses[Event.SIDE_VIEW].active for result in results)
    assert paused.update(obs(4.75, head_yaw_deg=40.0)).statuses[Event.SIDE_VIEW].active


def test_tv_off_resets_everything():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    results = run(analyzer, 0.0, 2.25, distance_ratio=0.5)
    assert results[-1].statuses[Event.TOO_CLOSE].active
    off = analyzer.update(obs(2.5, tv_on=False, distance_ratio=0.5))
    assert off.active_events == ()
    assert Event.TOO_CLOSE in off.cleared
    # Turning TV back on requires the full entry debounce again.
    assert not analyzer.update(obs(2.75, distance_ratio=0.5)).statuses[Event.TOO_CLOSE].active


def test_timestamps_must_be_non_decreasing():
    analyzer = PostureAnalyzer(AnalyzerConfig())
    analyzer.update(obs(1.0))
    with pytest.raises(ValueError):
        analyzer.update(obs(0.5))
    with pytest.raises(ValueError):
        analyzer.update(obs(float("nan")))
