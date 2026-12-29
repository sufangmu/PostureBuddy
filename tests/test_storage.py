from __future__ import annotations

import sqlite3
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from posturebuddy.models import (
    AnalyzerConfig,
    Event,
    PromptConfig,
    RetentionConfig,
    ScheduleConfig,
    SchedulePeriod,
)
from posturebuddy.policy import Reminder
from posturebuddy.storage import MonitorStorage


def make_storage(tmp_path) -> MonitorStorage:
    return MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")


def test_add_list_filter_and_snapshot(tmp_path):
    storage = make_storage(tmp_path)
    when = datetime(2026, 12, 26, 10, 30, 15, 123000).astimezone()
    reminder = Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="太近了", attempt=1)
    reminder_id = storage.add_reminder(
        reminder, b"\xff\xd8fakejpeg\xff\xd9", meta={"fps": 8.0}, created_at=when
    )
    assert reminder_id == 1

    row = storage.get_reminder(reminder_id)
    assert row is not None
    assert row["event"] == "too_close"
    assert row["message"] == "太近了"
    assert row["attempt"] == 1
    assert row["local_date"] == when.date().isoformat()
    assert row["local_hour"] == 10
    assert row["meta"] == {"fps": 8.0}
    assert row["snapshot_available"] is True
    assert row["snapshot_path"].startswith(when.date().isoformat() + "/")
    assert row["snapshot_path"].endswith(".jpg")

    snapshot = storage.snapshot_file(row["snapshot_path"])
    assert snapshot is not None
    assert snapshot.read_bytes() == b"\xff\xd8fakejpeg\xff\xd9"

    # Second reminder with the same timestamp/event gets a distinct file name.
    second = storage.add_reminder(
        Reminder(timestamp=2.0, event=Event.TOO_CLOSE, text="太近了", attempt=2),
        b"second",
        created_at=when,
    )
    second_row = storage.get_reminder(second)
    assert second_row is not None
    assert second_row["snapshot_path"] != row["snapshot_path"]
    assert storage.get_reminder(9999) is None


def test_list_reminders_filters_and_order(tmp_path):
    storage = make_storage(tmp_path)
    early = datetime(2026, 12, 25, 9, 0).astimezone()
    late = datetime(2026, 12, 26, 9, 0).astimezone()
    storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="A", attempt=1),
        created_at=early,
    )
    storage.add_reminder(
        Reminder(timestamp=2.0, event=Event.SIDE_VIEW, text="B", attempt=1),
        created_at=late,
    )
    storage.add_reminder(
        Reminder(timestamp=3.0, event=Event.HEAD_TILT, text="C", attempt=1),
        created_at=late + timedelta(minutes=5),
    )

    assert [item["message"] for item in storage.list_reminders()] == ["C", "B", "A"]
    assert [item["message"] for item in storage.list_reminders(limit=2)] == ["C", "B"]
    assert [item["message"] for item in storage.list_reminders(event="too_close")] == ["A"]
    assert [item["message"] for item in storage.list_reminders(date_str=late.date().isoformat())] == ["C", "B"]


def test_summary_counts_trend_and_days(tmp_path):
    storage = make_storage(tmp_path)
    today = datetime(2026, 12, 26, 10, 0).astimezone()
    yesterday = datetime(2026, 12, 25, 10, 0).astimezone()
    old = datetime(2026, 12, 10, 10, 0).astimezone()

    for event, when, message in (
        (Event.TOO_CLOSE, today, "today-close-1"),
        (Event.SIDE_VIEW, today, "today-side"),
        (Event.TOO_CLOSE, yesterday, "yesterday-close"),
        (Event.HEAD_TILT, old, "old-tilt"),
    ):
        storage.add_reminder(
            Reminder(timestamp=1.0, event=event, text=message, attempt=1),
            created_at=when,
        )

    summary = storage.summary(days=7, now=datetime(2026, 12, 26, 12, 0).astimezone())
    assert summary["date"] == "2026-12-26"
    assert summary["today"]["total"] == 2
    assert summary["today"]["counts"] == {"too_close": 1, "side_view": 1, "head_tilt": 0}
    assert summary["all_time"]["total"] == 4
    assert summary["all_time"]["counts"] == {"too_close": 2, "side_view": 1, "head_tilt": 1}
    assert summary["reminder_days"] == 2
    assert len(summary["trend"]) == 7
    assert summary["trend"][0]["date"] == "2026-12-20"
    assert summary["trend"][-1]["date"] == "2026-12-26"
    by_date = {entry["date"]: entry for entry in summary["trend"]}
    assert by_date["2026-12-25"]["total"] == 1
    assert by_date["2026-12-26"]["total"] == 2
    assert by_date["2026-12-26"]["counts"]["side_view"] == 1

    one_day = storage.summary(days=1, now=datetime(2026, 12, 26, 12, 0).astimezone())
    assert len(one_day["trend"]) == 1
    assert one_day["trend"][0]["date"] == "2026-12-26"

    ranged = storage.summary(
        start_date="2026-12-24",
        end_date="2026-12-25",
        now=datetime(2026, 12, 26, 12, 0).astimezone(),
    )
    assert ranged["range"] == {
        "start_date": "2026-12-24",
        "end_date": "2026-12-25",
        "days": 2,
        "counts": {"too_close": 1, "side_view": 0, "head_tilt": 0},
        "total": 1,
    }
    assert [entry["date"] for entry in ranged["trend"]] == [
        "2026-12-24",
        "2026-12-25",
    ]
    assert ranged["reminder_days"] == 1
    assert ranged["today"]["total"] == 2
    with pytest.raises(ValueError):
        storage.summary(start_date="2026-12-26", end_date="2026-12-25")
    with pytest.raises(ValueError):
        storage.summary(start_date="2025-01-01", end_date="2026-12-26")


def test_status_roundtrip_and_staleness(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_status() is None
    stamp = datetime(2026, 12, 26, 10, 0, 0).astimezone()
    storage.set_status(
        camera_ok=True,
        tv_on=True,
        active_events=(Event.TOO_CLOSE, "side_view"),
        fps=7.5,
        note="运行中",
        measurements={
            "distance_ratio": 0.86,
            "face_visible": True,
            "head_yaw_deg": -4.2,
            "head_roll_deg": 3.1,
            "head_pitch_deg": -1.2,
            "torso_roll_deg": 0.8,
            "torso_yaw_deg": 1.5,
            "gaze_at_tv": None,
            "unexpected": 123,
        },
        updated_at=stamp,
    )
    status = storage.get_status(now=stamp + timedelta(seconds=3))
    assert status is not None
    assert status["camera_ok"] is True
    assert status["tv_on"] is True
    assert status["active_events"] == ["too_close", "side_view"]
    assert status["fps"] == 7.5
    assert status["note"] == "运行中"
    assert status["measurements"] == {
        "distance_ratio": 0.86,
        "face_visible": True,
        "head_yaw_deg": -4.2,
        "head_roll_deg": 3.1,
        "head_pitch_deg": -1.2,
        "torso_roll_deg": 0.8,
        "torso_yaw_deg": 1.5,
        "gaze_at_tv": None,
    }
    assert 2.9 <= status["age_s"] <= 3.1

    storage.set_status(camera_ok=False, tv_on=False, note="停止", updated_at=stamp)
    updated = storage.get_status(now=stamp)
    assert updated is not None
    assert updated["camera_ok"] is False
    assert updated["active_events"] == []
    assert updated["note"] == "停止"
    assert updated["measurements"] is None


def test_snapshot_path_traversal_is_rejected(tmp_path):
    storage = make_storage(tmp_path)
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"secret")
    (storage.snapshots_dir / "inside.jpg").write_bytes(b"inside")

    assert storage.snapshot_file("inside.jpg") is not None
    assert storage.snapshot_file("../secret.jpg") is None
    assert storage.snapshot_file(str(outside)) is None
    assert storage.snapshot_file(".") is None
    assert storage.snapshot_file("missing.jpg") is None


def test_purge_expired_snapshots_keeps_counts(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots", snapshot_retention_days=14)
    old = datetime(2020, 1, 1, 10, 0).astimezone()
    recent = datetime(2026, 12, 26, 10, 0).astimezone()
    old_id = storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="old", attempt=1),
        b"old-image",
        created_at=old,
    )
    recent_id = storage.add_reminder(
        Reminder(timestamp=2.0, event=Event.SIDE_VIEW, text="new", attempt=1),
        b"new-image",
        created_at=recent,
    )
    old_row = storage.get_reminder(old_id)
    recent_row = storage.get_reminder(recent_id)
    assert old_row is not None and recent_row is not None
    old_file = storage.snapshots_dir / old_row["snapshot_path"]
    recent_file = storage.snapshots_dir / recent_row["snapshot_path"]
    assert old_file.is_file() and recent_file.is_file()

    removed = storage.purge_expired_snapshots(now=recent)
    assert removed == 1
    assert not old_file.exists()
    assert recent_file.is_file()
    purged_old = storage.get_reminder(old_id)
    purged_recent = storage.get_reminder(recent_id)
    assert purged_old is not None and purged_old["snapshot_path"] is None
    assert purged_old["snapshot_available"] is False
    assert purged_old["message"] == "old"
    assert purged_recent is not None and purged_recent["snapshot_available"] is True
    assert storage.stats()["reminders"] == 2


def test_summary_boundary_dates_respect_days_window(tmp_path):
    storage = make_storage(tmp_path)
    today = datetime(2026, 12, 26, 10, 0).astimezone()
    # Exactly 7 days ago is outside a 7-day window ending today.
    outside = datetime(2026, 12, 19, 10, 0).astimezone()
    inside = datetime(2026, 12, 20, 10, 0).astimezone()
    for when in (outside, inside):
        storage.add_reminder(
            Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="x", attempt=1),
            created_at=when,
        )
    summary = storage.summary(days=7, now=today)
    assert summary["reminder_days"] == 1
    assert summary["all_time"]["total"] == 2
    assert summary["trend"][0]["date"] == "2026-12-20"
    assert summary["trend"][0]["total"] == 1


def test_analyzer_config_roundtrip_revision_and_validation(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_analyzer_config_state() == (None, 0, None)

    custom = replace(
        AnalyzerConfig(),
        tilt_enter_deg=24.0,
        tilt_exit_deg=13.0,
        tilt_enter_s=3.0,
        tilt_use_relative_to_torso=False,
    )
    revision, updated_at = storage.save_analyzer_config(custom)
    assert revision == 1 and updated_at > 0
    saved, saved_rev, saved_at = storage.get_analyzer_config_state()
    assert saved == custom
    assert saved_rev == revision
    assert saved_at == updated_at

    second = replace(custom, tilt_enter_deg=25.0)
    revision2, updated_at2 = storage.save_analyzer_config(second)
    assert revision2 == 2 and updated_at2 >= updated_at
    saved2, saved_rev2, saved_at2 = storage.get_analyzer_config_state()
    assert saved2 == second and saved_rev2 == 2 and saved_at2 == updated_at2

    with pytest.raises(ValueError):
        storage.save_analyzer_config(
            replace(AnalyzerConfig(), tilt_enter_deg=10.0, tilt_exit_deg=12.0)
        )
    assert storage.get_analyzer_config_state()[0] == second

    # A corrupt stored payload falls back to defaults but keeps the revision.
    with sqlite3.connect(storage.db_path) as conn:
        conn.execute("UPDATE analyzer_config SET config_json = 'not json' WHERE id = 1")
    assert storage.get_analyzer_config_state() == (None, 2, updated_at2)


def test_naive_and_timezone_created_at_are_accepted(tmp_path):
    storage = make_storage(tmp_path)
    naive = datetime(2026, 12, 26, 8, 0)
    aware = datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc)
    for when in (naive, aware):
        storage.add_reminder(
            Reminder(timestamp=1.0, event=Event.HEAD_TILT, text="x", attempt=1),
            created_at=when,
        )
    assert len(storage.list_reminders()) == 2


def test_legacy_left_sofa_rows_are_purged_with_snapshots(tmp_path):
    storage = make_storage(tmp_path)
    legacy_date = "2026-12-26"
    legacy_dir = storage.snapshots_dir / legacy_date
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = legacy_dir / "090000_000_left_sofa_1.jpg"
    legacy_file.write_bytes(b"legacy-jpeg")
    with sqlite3.connect(storage.db_path) as conn:
        conn.execute(
            "INSERT INTO reminders "
            "(created_at, local_date, local_hour, event, message, attempt, snapshot_path, meta_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime(2026, 12, 26, 9, 0).astimezone().timestamp(),
                legacy_date,
                9,
                "left_sofa",
                "legacy",
                1,
                f"{legacy_date}/{legacy_file.name}",
                "{}",
            ),
        )
    storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="distance", attempt=1),
        b"new-jpeg",
        created_at=datetime(2026, 12, 26, 10, 0).astimezone(),
    )

    applied = storage.apply_retention(now=datetime(2026, 12, 26, 12, 0).astimezone())
    assert applied["removed_records"] == 1
    assert applied["removed_snapshots"] == 1
    assert applied["retained_records"] == 1
    assert not legacy_file.exists()
    assert [item["message"] for item in storage.list_reminders()] == ["distance"]
    summary = storage.summary(days=7, now=datetime(2026, 12, 26, 12, 0).astimezone())
    assert summary["today"]["counts"] == {"too_close": 1, "side_view": 0, "head_tilt": 0}
    assert summary["all_time"]["total"] == 1


def test_legacy_sofa_analyzer_config_is_migrated_on_read(tmp_path):
    storage = make_storage(tmp_path)
    legacy_payload = {
        "tilt_enter_deg": 24.0,
        "tilt_exit_deg": 13.0,
        "tilt_enter_s": 2.5,
        "tilt_exit_s": 0.5,
        "tilt_use_relative_to_torso": True,
        "side_yaw_enter_deg": 32.0,
        "side_yaw_exit_deg": 22.0,
        "side_torso_yaw_enter_deg": 35.0,
        "side_torso_yaw_exit_deg": 25.0,
        "side_use_torso_yaw": True,
        "side_enter_s": 2.5,
        "side_exit_s": 0.6,
        "left_enter_s": 4.0,
        "left_exit_s": 0.8,
        "gap_tolerance_s": 0.8,
        "max_step_s": 1.5,
    }
    with sqlite3.connect(storage.db_path) as conn:
        conn.execute(
            "INSERT INTO analyzer_config (id, revision, updated_at, config_json) "
            "VALUES (1, 4, 123.0, ?)",
            (json.dumps(legacy_payload),),
        )
    config, revision, updated_at = storage.get_analyzer_config_state()
    assert config is not None
    assert revision == 4 and updated_at == 123.0
    assert config.tilt_enter_deg == 24.0
    assert config.tilt_exit_deg == 13.0
    assert config.tilt_enter_s == 2.5
    assert config.side_yaw_enter_deg == 32.0
    assert config.distance_enter_percent == 70.0
    assert config.distance_exit_percent == 80.0
    assert config.distance_enter_s == 2.0
    assert config.distance_exit_s == 1.0

    # Saving the migrated config writes the new schema and preserves history.
    storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="saved", attempt=1),
        b"saved-jpeg",
    )
    new_revision, _ = storage.save_analyzer_config(config)
    assert new_revision == 5
    saved, saved_revision, _ = storage.get_analyzer_config_state()
    assert saved == config and saved_revision == 5
    assert storage.stats()["reminders"] == 1
    kept = storage.list_reminders()
    assert len(kept) == 1 and kept[0]["snapshot_available"] is True


def test_corrupt_legacy_analyzer_config_falls_back_to_defaults(tmp_path):
    storage = make_storage(tmp_path)
    bad_payload = {"left_enter_s": 4.0}
    with sqlite3.connect(storage.db_path) as conn:
        conn.execute(
            "INSERT INTO analyzer_config (id, revision, updated_at, config_json) "
            "VALUES (1, 3, 456.0, ?)",
            (json.dumps(bad_payload),),
        )
    assert storage.get_analyzer_config_state() == (None, 3, 456.0)


def test_retention_config_roundtrip_and_default_fallback(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_retention_config_state() == (None, 0, None)
    assert storage.get_retention_config() == RetentionConfig()

    fallback = MonitorStorage(
        tmp_path / "db2.sqlite3",
        tmp_path / "snap2",
        snapshot_retention_days=14,
    )
    assert fallback.get_retention_config() == RetentionConfig(
        history_retention_days=14, max_reminder_records=2000
    )

    custom = RetentionConfig(history_retention_days=10, max_reminder_records=500)
    revision, updated_at = storage.save_retention_config(custom)
    assert revision == 1 and updated_at > 0
    saved, saved_rev, saved_at = storage.get_retention_config_state()
    assert saved == custom and saved_rev == revision and saved_at == updated_at
    assert storage.get_retention_config() == custom

    with pytest.raises(ValueError):
        storage.save_retention_config(
            RetentionConfig(history_retention_days=0, max_reminder_records=500)
        )
    assert storage.get_retention_config() == custom

    with sqlite3.connect(storage.db_path) as conn:
        conn.execute("UPDATE retention_config SET config_json = 'bad' WHERE id = 1")
    assert storage.get_retention_config_state() == (None, 1, updated_at)
    assert storage.get_retention_config() == RetentionConfig()


def test_schedule_config_roundtrip_revision_and_corruption_fallback(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_schedule_config_state() == (None, 0, None)
    assert storage.get_schedule_config() == ScheduleConfig()

    custom = ScheduleConfig(
        enabled=True,
        periods=(SchedulePeriod("22:00", "06:30", (5, 6, 7)),),
    )
    revision, updated_at = storage.save_schedule_config(custom)
    assert revision == 1 and updated_at > 0
    saved, saved_rev, saved_at = storage.get_schedule_config_state()
    assert saved == custom and saved_rev == revision and saved_at == updated_at
    assert storage.get_schedule_config() == custom

    second = ScheduleConfig(enabled=False, periods=(SchedulePeriod("08:00", "09:00", (1,)),))
    revision2, _ = storage.save_schedule_config(second)
    assert revision2 == 2 and storage.get_schedule_config() == second

    with pytest.raises(ValueError):
        storage.save_schedule_config(
            ScheduleConfig(enabled=True, periods=())
        )
    assert storage.get_schedule_config() == second

    with sqlite3.connect(storage.db_path) as conn:
        conn.execute("UPDATE monitoring_schedule SET config_json = 'bad' WHERE id = 1")
    bad_saved, bad_rev, bad_at = storage.get_schedule_config_state()
    assert bad_saved is None and bad_rev == 2 and bad_at is not None
    assert storage.get_schedule_config() == ScheduleConfig()


def test_prompt_config_roundtrip_revision_and_corruption_fallback(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_prompt_config_state() == (None, 0, None)
    assert storage.get_prompt_config() == PromptConfig()

    custom = PromptConfig(too_close="custom", posture="default")
    revision, updated_at = storage.save_prompt_config(custom)
    assert revision == 1 and updated_at > 0
    saved, saved_rev, saved_at = storage.get_prompt_config_state()
    assert saved == custom and saved_rev == revision and saved_at == updated_at
    assert storage.get_prompt_config() == custom

    with pytest.raises(ValueError):
        storage.save_prompt_config(PromptConfig(too_close="loud"))
    assert storage.get_prompt_config() == custom

    with sqlite3.connect(storage.db_path) as conn:
        conn.execute("UPDATE prompt_config SET config_json = 'bad' WHERE id = 1")
    bad_saved, bad_rev, bad_at = storage.get_prompt_config_state()
    assert bad_saved is None and bad_rev == 1 and bad_at == updated_at
    assert storage.get_prompt_config() == PromptConfig()


def test_apply_retention_prunes_by_age_and_record_limit_with_snapshots(tmp_path):
    storage = make_storage(tmp_path)
    now = datetime(2026, 12, 26, 12, 0).astimezone()
    created = [
        ("old-age", datetime(2026, 12, 10, 10, 0).astimezone()),
        ("old-trim", datetime(2026, 12, 20, 10, 0).astimezone()),
        ("keep-1", datetime(2026, 12, 24, 10, 0).astimezone()),
        ("keep-2", datetime(2026, 12, 26, 10, 0).astimezone()),
    ]
    ids: dict[str, int] = {}
    files: dict[str, bytes] = {}
    for message, when in created:
        ids[message] = storage.add_reminder(
            Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text=message, attempt=1),
            (message + "-jpeg").encode(),
            created_at=when,
        )
        row = storage.get_reminder(ids[message])
        assert row is not None and row["snapshot_path"]
        files[message] = storage.snapshots_dir / row["snapshot_path"]
        assert files[message].is_file()

    applied = storage.apply_retention(
        RetentionConfig(history_retention_days=10, max_reminder_records=100),
        now=now,
    )
    # Age window is 10 calendar days including today -> cutoff 2026-12-17.
    assert applied["removed_records"] == 1
    assert applied["removed_snapshots"] == 1
    assert applied["retained_records"] == 3
    assert not files["old-age"].exists()
    assert {item["message"] for item in storage.list_reminders()} == {
        "old-trim",
        "keep-1",
        "keep-2",
    }

    # The second pass is idempotent.
    applied2 = storage.apply_retention(
        RetentionConfig(history_retention_days=10, max_reminder_records=100),
        now=now,
    )
    assert applied2["removed_records"] == 0
    assert applied2["removed_snapshots"] == 0
    assert applied2["retained_records"] == 3


def test_apply_retention_enforces_record_limit_with_snapshot_cleanup(tmp_path):
    storage = make_storage(tmp_path)
    day = datetime(2026, 12, 26, 10, 0).astimezone()
    first_id = storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="oldest", attempt=1),
        b"oldest-jpeg",
        created_at=day,
    )
    first_row = storage.get_reminder(first_id)
    assert first_row is not None and first_row["snapshot_path"]
    first_file = storage.snapshots_dir / first_row["snapshot_path"]
    assert first_file.is_file()
    for index in range(1, 101):
        storage.add_reminder(
            Reminder(timestamp=float(index + 1), event=Event.TOO_CLOSE, text=f"m{index}", attempt=1),
            created_at=day + timedelta(seconds=index),
        )
    assert storage.stats()["reminders"] == 101

    applied = storage.apply_retention(
        RetentionConfig(history_retention_days=365, max_reminder_records=100),
        now=day + timedelta(days=1),
    )
    assert applied["removed_records"] == 1
    assert applied["removed_snapshots"] == 1
    assert applied["retained_records"] == 100
    assert not first_file.exists()
    rows = storage.list_reminders(limit=200)
    assert len(rows) == 100
    assert all(row["message"] != "oldest" for row in rows)


def test_clear_all_data_removes_rows_snapshots_and_resets_settings(tmp_path):
    storage = make_storage(tmp_path)
    day = datetime(2026, 12, 26, 10, 0).astimezone()
    storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="a", attempt=1),
        b"jpeg-a",
        created_at=day,
    )
    storage.add_reminder(
        Reminder(timestamp=2.0, event=Event.HEAD_TILT, text="b", attempt=1),
        b"jpeg-b",
        created_at=day + timedelta(seconds=1),
    )
    storage.set_status(camera_ok=True, tv_on=True, note="运行中")
    storage.save_analyzer_config(
        replace(AnalyzerConfig(), tilt_enter_deg=24.0, tilt_exit_deg=13.0)
    )
    storage.save_retention_config(
        RetentionConfig(history_retention_days=10, max_reminder_records=500)
    )
    storage.save_schedule_config(
        ScheduleConfig(enabled=True, periods=(SchedulePeriod("22:00", "06:00", (1,)),))
    )
    storage.save_prompt_config(PromptConfig(too_close="custom", posture="default"))
    camera_revision, camera_stamp = storage.save_camera_source("1")
    assert camera_revision == 1 and camera_stamp > 0
    assert storage.get_camera_source() == "1"
    assert storage.get_camera_source_state()[1:] == (1, camera_stamp)
    assert storage.stats()["reminders"] == 2
    assert any(storage.snapshots_dir.rglob("*.jpg"))

    removed = storage.clear_all_data()
    assert removed == {"removed_records": 2, "removed_snapshots": 2}
    assert storage.stats()["reminders"] == 0
    assert storage.get_status() is None
    assert storage.list_reminders() == []
    assert list(storage.snapshots_dir.iterdir()) == []
    assert storage.get_analyzer_config_state() == (None, 0, None)
    assert storage.get_retention_config_state() == (None, 0, None)
    assert storage.get_schedule_config_state() == (None, 0, None)
    assert storage.get_prompt_config_state() == (None, 0, None)
    assert storage.get_camera_source_state() == (None, 0, None)
    assert storage.get_camera_source() is None
    assert storage.get_retention_config() == RetentionConfig()
    assert storage.get_schedule_config() == ScheduleConfig()
    assert storage.get_prompt_config() == PromptConfig()
    # A second wipe is safe and reports nothing left to delete.
    assert storage.clear_all_data() == {
        "removed_records": 0,
        "removed_snapshots": 0,
    }


def test_add_reminder_enforces_saved_record_limit(tmp_path):
    storage = make_storage(tmp_path)
    storage.save_retention_config(
        RetentionConfig(history_retention_days=365, max_reminder_records=100)
    )
    # Create 101 reminders: add_reminder should trim the oldest immediately.
    day = datetime(2026, 12, 26, 10, 0).astimezone()
    for index in range(101):
        storage.add_reminder(
            Reminder(timestamp=float(index), event=Event.TOO_CLOSE, text=f"m{index}", attempt=1),
            b"jpeg",
            created_at=day + timedelta(seconds=index),
        )
    rows = storage.list_reminders(limit=200)
    assert len(rows) == 100
    assert rows[0]["message"] == "m100"
    assert rows[-1]["message"] == "m1"
    assert storage.stats()["reminders"] == 100


def test_camera_source_preference_validation_and_revision(tmp_path):
    storage = make_storage(tmp_path)
    assert storage.get_camera_source_state() == (None, 0, None)
    assert storage.save_camera_source("rtsp://127.0.0.1:8554/kids")[0] == 1
    assert storage.save_camera_source("2")[0] == 2
    assert storage.get_camera_source() == "2"
    with pytest.raises(ValueError):
        storage.save_camera_source("  ")
    with pytest.raises(ValueError):
        storage.save_camera_source("x" * 513)
