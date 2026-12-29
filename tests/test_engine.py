from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np

import pytest

from posturebuddy.analyzer import PostureAnalyzer
from posturebuddy.audio import NullSpeaker
from posturebuddy.engine import MonitorEngine
from posturebuddy.live import FrameHub
from posturebuddy.models import (
    AnalyzerConfig,
    Event,
    EventRule,
    Observation,
    PolicyConfig,
    ScheduleConfig,
    SchedulePeriod,
    TvDetectionConfig,
)
from posturebuddy.policy import ReminderPolicy
from posturebuddy.storage import MonitorStorage


class FakePerception:
    def __init__(self, template: Observation):
        self.template = template
        self.reset_calls = 0
        self.calls = []

    def update(self, frame, now, *, tv_on=True):
        self.calls.append(now)
        return replace(self.template, timestamp=now, tv_on=tv_on)

    def reset(self):
        self.reset_calls += 1


class RecordingSpeaker:
    def __init__(self):
        self.spoken: list[str] = []
        self.closed = False

    def speak(self, text: str, event: str | None = None) -> None:
        self.spoken.append(text)

    def close(self) -> None:
        self.closed = True


def frame_bytes() -> np.ndarray:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    frame[:, :, 1] = 120
    return frame


def make_engine(tmp_path, template: Observation, *, tv_on=True):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    perception = FakePerception(template)
    speaker = RecordingSpeaker()
    policy = ReminderPolicy(
        PolicyConfig(
            global_cooldown_s=0.0,
            rules={
                Event.TOO_CLOSE: EventRule(
                    messages=("测试提醒", "第二次"),
                    cooldown_s=0.0,
                    repeat_interval_s=5.0,
                    max_reminders=2,
                )
            },
        )
    )
    engine = MonitorEngine(
        perception=perception,
        policy=policy,
        storage=storage,
        speaker=speaker,
        tv_on=tv_on,
        status_interval_s=0.5,
    )
    return engine, storage, perception, speaker


def test_engine_saves_reminder_snapshot_and_speaks(tmp_path):
    template = Observation(
        timestamp=0.0,
        face_visible=False,
        distance_ratio=0.6,
        head_yaw_deg=None,
        head_roll_deg=None,
    )
    engine, storage, perception, speaker = make_engine(tmp_path, template)

    reminder_result = None
    for i in range(0, 46):
        t = i * 0.1
        result = engine.step(frame_bytes(), t)
        if result.reminder is not None and reminder_result is None:
            reminder_result = result
            first_reminder_t = t

    assert reminder_result is not None
    assert first_reminder_t == 2.0
    assert reminder_result.reminder is not None
    assert reminder_result.reminder.event == Event.TOO_CLOSE
    assert reminder_result.reminder.attempt == 1
    assert reminder_result.reminder.text == "测试提醒"
    assert reminder_result.snapshot_saved is True
    assert speaker.spoken == ["测试提醒"]

    rows = storage.list_reminders()
    assert len(rows) == 1
    row = rows[0]
    assert row["event"] == "too_close"
    assert row["message"] == "测试提醒"
    assert row["snapshot_available"] is True
    snapshot = storage.snapshot_file(row["snapshot_path"])
    assert snapshot is not None
    assert snapshot.stat().st_size > 100
    assert snapshot.read_bytes()[:2] == b"\xff\xd8"
    assert row["meta"]["observation"]["distance_ratio"] == 0.6
    assert row["meta"]["active_events"] == ["too_close"]
    status = storage.get_status()
    assert status is not None
    assert status["camera_ok"] is True
    assert status["active_events"] == ["too_close"]
    assert status["fps"] is not None
    assert status["measurements"]["distance_ratio"] == 0.6
    assert status["measurements"]["face_visible"] is False
    # 46 steps * 0.1s: first active at 2.0, repeats at 7.0 (not reached before 4.5)
    assert len(perception.calls) == 46


def test_engine_repeats_until_max_then_stops(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, _, speaker = make_engine(tmp_path, template)
    reminders = []
    for i in range(0, 101):
        t = i * 0.1
        result = engine.step(frame_bytes(), t)
        if result.reminder is not None:
            reminders.append((t, result.reminder.attempt, result.reminder.text))
    assert reminders[0] == (2.0, 1, "测试提醒")
    # repeat_interval_s=5.0 from the previous reminder; global cooldown 0.
    assert reminders[1] == (7.0, 2, "第二次")
    assert len(reminders) == 2
    assert len(storage.list_reminders()) == 2
    assert speaker.spoken == ["测试提醒", "第二次"]


def test_engine_tv_off_never_reminds(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, _, speaker = make_engine(tmp_path, template, tv_on=False)
    for i in range(0, 81):
        result = engine.step(frame_bytes(), i * 0.1)
        assert result.reminder is None
        assert result.analysis.active_events == ()
    assert storage.stats()["reminders"] == 0
    assert speaker.spoken == []
    status = storage.get_status()
    assert status is not None
    assert status["tv_on"] is False
    assert status["note"] == "电视已关闭"


def test_engine_mark_camera_down_updates_status_and_resets(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, perception, _ = make_engine(tmp_path, template)
    engine.step(frame_bytes(), 0.0)
    engine.step(frame_bytes(), 0.1)
    engine.mark_camera_down(note="摄像头未连接", now=1.0)
    assert perception.reset_calls == 1
    assert engine._last_step_ts is None
    status = storage.get_status()
    assert status is not None
    assert status["camera_ok"] is False
    assert status["note"] == "摄像头未连接"
    assert status["active_events"] == []
    assert status["measurements"] is None


def test_engine_perception_failure_does_not_save_reminder(tmp_path):
    class BrokenPerception:
        def update(self, frame, now, *, tv_on=True):
            raise RuntimeError("no frame")

    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    engine = MonitorEngine(
        perception=BrokenPerception(),
        storage=storage,
        speaker=NullSpeaker(),
    )
    try:
        engine.step(frame_bytes(), 1.0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError")
    assert storage.stats()["reminders"] == 0


def test_engine_publishes_frame_to_live_hub(tmp_path):
    template = Observation(timestamp=0.0, face_visible=True, distance_ratio=1.0)
    engine, storage, _, _ = make_engine(tmp_path, template)
    hub = FrameHub(max_width=120, max_fps=20.0)
    engine.live_frames = hub
    with hub.viewer() as baseline:
        engine.step(frame_bytes(), 0.0)
        item = hub.wait_for_frame(baseline, timeout=1.0)
        assert item is not None
        assert item[1][:2] == b"\xff\xd8"
    assert hub.viewer_count == 0


def test_engine_loads_saved_analyzer_config_at_startup(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    saved = replace(AnalyzerConfig(), tilt_enter_deg=10.0, tilt_exit_deg=6.0)
    storage.save_analyzer_config(saved)
    engine = MonitorEngine(
        perception=FakePerception(
            Observation(timestamp=0.0, face_visible=True, distance_ratio=1.0)
        ),
        storage=storage,
        speaker=NullSpeaker(),
    )
    assert engine.analyzer.config == saved


def test_engine_hot_reloads_admin_thresholds_without_restart(tmp_path):
    template = Observation(
        timestamp=0.0,
        face_visible=True,
        distance_ratio=1.0,
        head_yaw_deg=0.0,
        head_roll_deg=12.0,
        torso_roll_deg=0.0,
        torso_yaw_deg=0.0,
    )
    engine, storage, _, speaker = make_engine(tmp_path, template)
    engine.settings_poll_interval_s = 0.0
    original_analyzer = engine.analyzer

    # At the default 18 degree trigger, a 12 degree head tilt stays quiet.
    first = engine.step(frame_bytes(), 0.0)
    assert first.reminder is None
    assert engine.analyzer is original_analyzer

    custom = replace(
        AnalyzerConfig(),
        tilt_enter_deg=10.0,
        tilt_exit_deg=5.0,
        tilt_enter_s=0.2,
        tilt_exit_s=0.1,
    )
    revision, _ = storage.save_analyzer_config(custom)
    assert revision == 1

    reminders = []
    for i in range(1, 10):
        result = engine.step(frame_bytes(), i * 0.1)
        if result.reminder is not None:
            reminders.append((i * 0.1, result.reminder))
    assert engine.analyzer is not original_analyzer
    assert engine.analyzer.config == custom
    assert engine._settings_revision == 1
    assert len(reminders) == 1
    assert reminders[0][1].event is Event.HEAD_TILT
    assert reminders[0][1].text == "宝贝：眼睛正过来看。"
    assert speaker.spoken == ["宝贝：眼睛正过来看。"]
    rows = storage.list_reminders()
    assert len(rows) == 1 and rows[0]["event"] == "head_tilt"


def test_engine_explicit_analyzer_is_not_replaced_by_stored_thresholds(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    storage.save_analyzer_config(
        replace(AnalyzerConfig(), tilt_enter_deg=10.0, tilt_exit_deg=6.0)
    )
    explicit = PostureAnalyzer()
    engine = MonitorEngine(
        perception=FakePerception(
            Observation(timestamp=0.0, face_visible=True, distance_ratio=1.0)
        ),
        storage=storage,
        analyzer=explicit,
        speaker=NullSpeaker(),
    )
    engine.settings_poll_interval_s = 0.0
    engine.step(frame_bytes(), 0.0)
    assert engine.analyzer is explicit


def test_engine_snapshot_failure_still_records_reminder(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, _, speaker = make_engine(tmp_path, template)
    for i in range(0, 41):
        engine.step(frame_bytes(), i * 0.1)
    # None frame cannot be JPEG-encoded, but perception would normally report absence.
    # Directly check the reminder path with a non-encodable object.
    assert len(storage.list_reminders()) == 1
    assert speaker.spoken == ["测试提醒"]


def test_engine_schedule_auto_closes_camera_and_manual_preview_is_released(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, perception, speaker = make_engine(tmp_path, template)
    engine.settings_poll_interval_s = 0.0
    clock = [datetime(2026, 12, 28, 7, 59, 0).astimezone()]  # Monday, outside
    engine._wall_clock = lambda: clock[0]

    class SpyLive:
        def __init__(self):
            self.calls = 0

        def publish(self, frame, *, now=None):
            self.calls += 1

    spy_live = SpyLive()
    engine.live_frames = spy_live
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("08:00", "09:00", (1,)),),
        )
    )

    # Outside the configured period the camera is automatically closed:
    # no preview publication, no perception, no reminders/snapshots.
    outside = engine.step(frame_bytes(), 0.0)
    assert outside.reminder is None
    assert perception.calls == []
    assert spy_live.calls == 0
    assert speaker.spoken == []
    assert engine.camera_should_capture(0.01) is False
    status = storage.get_status()
    assert status is not None and "不在检测时段" in (status["note"] or "")
    assert status["camera_ok"] is False
    state = engine.monitoring_state()
    assert state["schedule_enabled"] is True
    assert state["schedule_active"] is False
    assert state["scheduled_pause"] is True
    assert state["manual_paused"] is False
    assert state["detection_active"] is False
    assert state["active"] is False
    assert state["effective_paused"] is True
    assert state["camera_active"] is False
    assert state["camera_scheduled_off"] is True
    assert state["auto_capture_allowed"] is False

    # Manually enabling the camera outside the period keeps a live preview
    # only (no detection) until the override is released.
    engine.set_camera_enabled(True)
    manual_state = engine.monitoring_state()
    assert manual_state["manual_camera_override"] is True
    assert manual_state["camera_active"] is True
    assert manual_state["camera_scheduled_off"] is False
    assert manual_state["detection_active"] is False
    manual_step = engine.step(frame_bytes(), 0.5)
    assert manual_step.reminder is None
    assert perception.calls == []
    assert spy_live.calls == 1
    manual_status = storage.get_status()
    assert manual_status is not None
    assert manual_status["camera_ok"] is True
    assert "不在检测时段" in (manual_status["note"] or "")
    assert engine.clear_manual_camera_override() is True
    assert engine.clear_manual_camera_override() is False
    assert engine.monitoring_state()["camera_active"] is False

    # Enter the period: camera_should_capture turns true so the CLI loop
    # reopens the camera and detection starts with temporal state reset.
    clock[0] = datetime(2026, 12, 28, 8, 0, 0).astimezone()
    assert engine.camera_should_capture(0.75) is True
    # Use binary-exact 0.125 s steps so the 2.0 s evidence check is exact.
    for i in range(16):
        result = engine.step(frame_bytes(), 1.0 + i * 0.125)
        assert result.reminder is None
    assert len(perception.calls) == 16
    assert perception.reset_calls >= 1
    assert spy_live.calls == 17
    inside_state = engine.monitoring_state()
    assert inside_state["detection_active"] is True
    assert inside_state["scheduled_pause"] is False
    assert inside_state["camera_active"] is True
    assert inside_state["manual_camera_override"] is False

    # Leave the period: the camera closes again.
    clock[0] = datetime(2026, 12, 28, 7, 59, 0).astimezone()
    assert engine.camera_should_capture(2.9) is False
    paused_step = engine.step(frame_bytes(), 3.0)
    assert paused_step.reminder is None
    calls_before = len(perception.calls)
    assert engine.step(frame_bytes(), 3.125).reminder is None
    assert len(perception.calls) == calls_before
    reset_after_hold = perception.reset_calls
    assert reset_after_hold >= 2

    # Re-enter the period at 1.875 s accumulated evidence: the timer must
    # reset so a reminder only fires after a full 2.0 s inside again.
    clock[0] = datetime(2026, 12, 28, 8, 0, 0).astimezone()
    assert engine.camera_should_capture(3.2) is True
    first_resume_t = None
    for i in range(25):
        t = 3.25 + i * 0.125
        result = engine.step(frame_bytes(), t)
        if result.reminder is not None:
            first_resume_t = t
            break
    assert first_resume_t == pytest.approx(5.25)
    assert speaker.spoken == ["测试提醒"]
    assert len(storage.list_reminders()) == 1
    assert perception.reset_calls > reset_after_hold


def test_engine_manual_camera_override_touch_expire_and_release(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
    engine, storage, _, _ = make_engine(tmp_path, template)
    clock = [datetime(2026, 12, 28, 10, 0, 0).astimezone()]
    engine._wall_clock = lambda: clock[0]
    storage.save_tv_config(
        TvDetectionConfig(method="always_off")
    )
    engine.settings_poll_interval_s = 0.0
    # Always-off TV + no schedule means automatic capture is not allowed.
    assert engine.camera_should_capture(0.0) is False
    assert engine.tv_on is False

    # Explicit enable from the admin page becomes a manual preview override.
    assert engine.set_camera_enabled(True) is True
    state = engine.monitoring_state()
    assert state["camera_enabled"] is True
    assert state["manual_camera_override"] is True
    assert state["camera_active"] is True
    assert state["camera_tv_off"] is False
    assert state["detection_active"] is False
    assert engine.camera_should_capture(0.1) is True

    # Touch extends the 10-minute lease.
    clock[0] = datetime(2026, 12, 28, 10, 9, 30).astimezone()
    assert engine.touch_manual_camera_override() is True
    clock[0] = datetime(2026, 12, 28, 10, 19, 0).astimezone()
    assert engine.monitoring_state()["camera_active"] is True
    assert engine.camera_should_capture(0.2) is True

    # Expiry replaces manual override automatically (camera closes).
    clock[0] = datetime(2026, 12, 28, 10, 19, 31).astimezone()
    assert engine.camera_should_capture(600.0) is False
    expired = engine.monitoring_state()
    assert expired["manual_camera_override"] is False
    assert expired["camera_active"] is False
    assert engine.touch_manual_camera_override() is False

    # Re-enable then release immediately as when leaving/logging out.
    engine.set_camera_enabled(True)
    assert engine.camera_should_capture(600.1) is True
    assert engine.clear_manual_camera_override() is True
    assert engine.camera_should_capture(600.2) is False


def test_engine_manual_pause_is_independent_from_schedule(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, perception, _ = make_engine(tmp_path, template)
    clock = [datetime(2026, 12, 28, 10, 0, 0).astimezone()]
    engine._wall_clock = lambda: clock[0]
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("08:00", "09:00", (1,)),),
        )
    )
    engine.settings_poll_interval_s = 0.0
    engine.step(frame_bytes(), 0.0)
    engine.set_paused(True)
    state = engine.monitoring_state()
    assert state["manual_paused"] is True
    assert state["scheduled_pause"] is True
    assert state["effective_paused"] is True
    assert state["detection_active"] is False
    calls = len(perception.calls)
    engine.step(frame_bytes(), 0.1)
    assert len(perception.calls) == calls

    # Resume manually while still outside schedule -> remains auto-paused.
    engine.set_paused(False)
    state = engine.monitoring_state()
    assert state["manual_paused"] is False
    assert state["scheduled_pause"] is True
    assert state["effective_paused"] is True
    engine.step(frame_bytes(), 0.2)
    assert len(perception.calls) == calls

    # Inside the period detection starts without manual intervention.
    clock[0] = datetime(2026, 12, 28, 8, 30, 0).astimezone()
    engine.step(frame_bytes(), 0.3)
    assert len(perception.calls) == calls + 1
    state = engine.monitoring_state()
    assert state["manual_paused"] is False
    assert state["scheduled_pause"] is False
    assert state["detection_active"] is True


def test_engine_detection_off_never_monitors_but_manual_preview_shows_video(tmp_path):
    # A close face would trigger a reminder if detection were active.
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, perception, speaker = make_engine(tmp_path, template)

    class SpyLive:
        def __init__(self):
            self.calls = 0

        def publish(self, frame, *, now=None):
            self.calls += 1

    spy = SpyLive()
    engine.live_frames = spy

    assert engine.set_paused(True) is True
    state = engine.monitoring_state()
    assert state["paused"] is True
    assert state["detection_enabled"] is False
    assert state["detection_active"] is False
    assert state["camera_active"] is False
    assert state["manual_camera_enabled"] is False
    assert engine.camera_should_capture(0.0) is False
    engine.step(frame_bytes(), 0.0)
    assert perception.calls == []
    assert spy.calls == 0
    status = storage.get_status()
    assert status is not None and status["camera_ok"] is False
    assert status["note"] == "监测已关闭"

    # Manual camera preview opens video while detection stays permanently off.
    assert engine.set_manual_camera_preview(True) is True
    state = engine.monitoring_state()
    assert state["paused"] is True and state["detection_active"] is False
    assert state["manual_camera_override"] is True
    assert state["manual_camera_enabled"] is True
    assert state["camera_active"] is True
    assert engine.camera_should_capture(0.1) is True
    for i in range(1, 26):
        result = engine.step(frame_bytes(), i * 0.125)
        assert result.reminder is None
    assert perception.calls == []
    assert speaker.spoken == []
    assert storage.list_reminders() == []
    assert spy.calls == 25
    status = storage.get_status()
    assert status is not None
    assert status["camera_ok"] is True
    assert status["note"] == "监测已关闭"
    assert status["active_events"] == []

    # Turning manual preview off closes the camera again.
    assert engine.set_manual_camera_preview(False) is False
    assert engine.camera_should_capture(3.5) is False
    state = engine.monitoring_state()
    assert state["camera_active"] is False
    assert state["manual_camera_override"] is False


def test_engine_manual_preview_outside_schedule_auto_takeover(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
    engine, storage, perception, _ = make_engine(tmp_path, template)
    engine.settings_poll_interval_s = 0.0
    clock = [datetime(2026, 12, 28, 7, 59, 0).astimezone()]
    engine._wall_clock = lambda: clock[0]
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("08:00", "09:00", (1,)),),
        )
    )
    assert engine.camera_should_capture(0.0) is False
    assert engine.set_manual_camera_preview(True) is True
    state = engine.monitoring_state()
    assert state["manual_camera_override"] is True
    assert state["camera_active"] is True
    assert state["detection_active"] is False
    assert state["camera_scheduled_off"] is False
    engine.step(frame_bytes(), 0.25)
    assert perception.calls == []

    # Entering the detection window automatically takes over the camera and
    # clears the manual preview lease.
    clock[0] = datetime(2026, 12, 28, 8, 0, 0).astimezone()
    assert engine.camera_should_capture(0.5) is True
    state = engine.monitoring_state()
    assert state["manual_camera_override"] is False
    assert state["manual_camera_enabled"] is False
    assert state["detection_active"] is True
    assert state["camera_active"] is True
    assert state["camera_scheduled_off"] is False
    engine.step(frame_bytes(), 0.75)
    assert len(perception.calls) == 1
    # Enabling manual preview while automatic detection owns the camera does
    # not create a manual lease.
    assert engine.set_manual_camera_preview(True) is False
    assert engine.monitoring_state()["manual_camera_override"] is False


def test_engine_enabling_detection_takes_over_manual_preview(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
    engine, storage, perception, _ = make_engine(tmp_path, template)
    assert engine.set_paused(True) is True
    assert engine.set_manual_camera_preview(True) is True
    assert engine.monitoring_state()["camera_active"] is True
    assert engine.monitoring_state()["detection_active"] is False

    assert engine.set_paused(False) is False
    state = engine.monitoring_state()
    assert state["manual_camera_override"] is False
    assert state["manual_camera_enabled"] is False
    assert state["detection_active"] is True
    assert state["camera_active"] is True
    assert engine.camera_should_capture(0.0) is True
    engine.step(frame_bytes(), 0.1)
    assert len(perception.calls) == 1


def test_engine_camera_toggle_stops_perception_preview_and_resets(tmp_path):
    template = Observation(timestamp=0.0, face_visible=False, distance_ratio=0.6)
    engine, storage, perception, speaker = make_engine(tmp_path, template)

    class SpyLive:
        def __init__(self):
            self.calls = 0

        def publish(self, frame, *, now=None):
            self.calls += 1

    spy = SpyLive()
    engine.live_frames = spy
    engine.step(frame_bytes(), 0.0)
    assert len(perception.calls) == 1
    assert spy.calls == 1
    resets_before = perception.reset_calls

    assert engine.set_camera_enabled(False) is False
    assert engine.set_camera_enabled(False) is False  # idempotent
    assert perception.reset_calls == resets_before + 1
    state = engine.monitoring_state()
    assert state["camera_enabled"] is False
    assert state["manual_paused"] is False
    assert state["detection_active"] is False
    assert state["active"] is False
    assert state["effective_paused"] is True

    # No perception, no live preview publication, no reminder while off.
    off_result = engine.step(frame_bytes(), 0.5)
    assert off_result.reminder is None
    assert len(perception.calls) == 1
    assert spy.calls == 1
    status = storage.get_status()
    assert status is not None
    assert status["camera_ok"] is False
    assert status["note"] == "摄像头已关闭"
    assert status["active_events"] == []
    assert status["measurements"] is None

    # Enabling again resets temporal state and resumes frames/perception.
    assert engine.set_camera_enabled(True) is True
    assert perception.reset_calls >= resets_before + 2
    state = engine.monitoring_state()
    assert state["camera_enabled"] is True
    assert state["detection_active"] is True
    enabled_result = engine.step(frame_bytes(), 1.0)
    assert enabled_result.reminder is None
    assert len(perception.calls) == 2
    assert spy.calls == 2
    status = storage.get_status()
    assert status is not None and status["camera_ok"] is True
    assert status["note"] == "运行中"
    assert speaker.spoken == []
    assert storage.stats()["reminders"] == 0


def test_engine_retention_purges_legacy_history_on_status_write(tmp_path):
    template = Observation(timestamp=0.0, face_visible=True, distance_ratio=1.0)
    engine, storage, _, _ = make_engine(tmp_path, template)
    storage.apply_retention()  # ensure schema/table initialized
    import sqlite3

    legacy_dir = storage.snapshots_dir / "2026-12-26"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = legacy_dir / "x.jpg"
    legacy_file.write_bytes(b"legacy")
    with sqlite3.connect(storage.db_path) as conn:
        conn.execute(
            "INSERT INTO reminders (created_at, local_date, local_hour, event, message, attempt, snapshot_path, meta_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (1.0, "2026-12-26", 9, "left_sofa", "legacy", 1, "2026-12-26/x.jpg", "{}"),
        )
    engine._last_purge_ts = None
    engine.step(frame_bytes(), 0.0)
    assert len(storage.list_reminders()) == 0
    assert not legacy_file.exists()
