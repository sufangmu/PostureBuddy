from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from posturebuddy import tv as tv_module
from posturebuddy.audio import NullSpeaker
from posturebuddy.engine import MonitorEngine
from posturebuddy.models import (
    Observation,
    ScheduleConfig,
    SchedulePeriod,
    TvDetectionConfig,
)
from posturebuddy.storage import MonitorStorage


class FakePerception:
    def __init__(self, template: Observation):
        self.template = template
        self.calls = []

    def update(self, frame, now, *, tv_on=True):
        self.calls.append(tv_on)
        return replace(self.template, timestamp=now, tv_on=tv_on)

    def reset(self):
        pass


def frame_bytes() -> np.ndarray:
    return np.zeros((8, 8, 3), dtype=np.uint8)


def test_tv_config_payload_validation_and_probe(monkeypatch):
    assert tv_module.tv_config_defaults_payload() == {
        "method": "always_on",
        "ip_address": "192.168.0.111",
    }
    assert {item["value"] for item in tv_module.tv_method_options_payload()} == {
        "always_on",
        "always_off",
        "ip",
    }

    config = tv_module.tv_config_from_payload(
        {"method": "ip", "ip_address": " 192.168.0.111 "}
    )
    assert config == TvDetectionConfig(method="ip", ip_address="192.168.0.111")
    assert tv_module.tv_config_from_payload({"method": "always_on"}) == TvDetectionConfig()
    assert tv_module.tv_config_from_payload(
        {"method": "always_off", "ip_address": ""}
    ) == TvDetectionConfig(method="always_off", ip_address="192.168.0.111")

    for payload in (
        {"method": "bad"},
        {"method": "ip", "ip_address": "not-an-ip"},
        {"method": "ip", "ip_address": "192.168.0.111; rm -rf /"},
        {"method": "ip", "ip_address": ""},
        {"method": "ip", "ip_address": "192.168.0.111", "extra": 1},
    ):
        with pytest.raises(ValueError):
            tv_module.tv_config_from_payload(payload)

    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0 if calls[-1][0][-1] == "192.168.0.111" else 1)

    monkeypatch.setattr(tv_module.shutil, "which", lambda name: "/usr/bin/ping")
    monkeypatch.setattr(tv_module.subprocess, "run", fake_run)
    assert tv_module.probe_tv_ip("192.168.0.111") is True
    assert calls[0][0][0] == "/usr/bin/ping"
    assert calls[0][0][-1] == "192.168.0.111"
    assert calls[0][1]["timeout"] > 0
    assert tv_module.probe_tv_ip("192.168.0.222") is False

    monkeypatch.setattr(tv_module.shutil, "which", lambda name: None)
    assert tv_module.probe_tv_ip("192.168.0.111") is False


def test_tv_config_storage_roundtrip_and_clear(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    assert storage.get_tv_config_state() == (None, 0, None)
    assert storage.get_tv_config() == TvDetectionConfig()

    ip_config = TvDetectionConfig(method="ip", ip_address="192.168.0.111")
    revision, updated_at = storage.save_tv_config(ip_config)
    assert revision == 1 and updated_at > 0
    saved, saved_rev, saved_at = storage.get_tv_config_state()
    assert saved == ip_config and saved_rev == 1 and saved_at == updated_at
    assert storage.get_tv_config() == ip_config

    off_config = TvDetectionConfig(method="always_off", ip_address="192.168.0.111")
    revision2, _ = storage.save_tv_config(off_config)
    assert revision2 == 2 and storage.get_tv_config() == off_config
    with pytest.raises(ValueError):
        storage.save_tv_config(TvDetectionConfig(method="bad"))
    assert storage.get_tv_config() == off_config

    storage.clear_all_data()
    assert storage.get_tv_config_state() == (None, 0, None)
    assert storage.get_tv_config() == TvDetectionConfig()


def test_engine_tv_ip_probe_schedule_and_five_minute_interval(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    storage.save_tv_config(
        TvDetectionConfig(method="ip", ip_address="192.168.0.111")
    )
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("08:00", "10:00", (1,)),),
        )
    )
    clock = [datetime(2026, 12, 28, 9, 0, 0).astimezone()]
    results = [True, False, True, True, True]
    probe_calls = []

    def probe(ip_address):
        probe_calls.append(ip_address)
        return results[len(probe_calls) - 1] if len(probe_calls) <= len(results) else False

    perception = FakePerception(
        Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
    )
    engine = MonitorEngine(
        perception=perception,
        storage=storage,
        speaker=NullSpeaker(),
        tv_on=True,
        status_interval_s=0.1,
        wall_clock=lambda: clock[0],
        tv_probe=probe,
    )
    assert engine.tv_on is True

    first = engine.step(frame_bytes(), 0.0)
    assert probe_calls == ["192.168.0.111"]
    assert first.observation.tv_on is True
    assert engine.tv_on is True

    engine.step(frame_bytes(), 1.0)
    engine.step(frame_bytes(), 299.0)
    assert probe_calls == ["192.168.0.111"]

    second = engine.step(frame_bytes(), 300.0)
    assert probe_calls == ["192.168.0.111", "192.168.0.111"]
    assert second.observation.tv_on is False
    assert engine.tv_on is False
    status = storage.get_status()
    assert status is not None and status["tv_on"] is False
    assert status["note"] == "电视已关闭"

    # Leaving the detection window resets the probe timer and probes
    # immediately, then keeps polling every 5 minutes outside the window so
    # the home TV status stays current without opening the camera.
    clock[0] = datetime(2026, 12, 28, 11, 0, 0).astimezone()
    outside = engine.step(frame_bytes(), 301.0)
    assert probe_calls == [
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
    ]
    assert outside.observation.tv_on is True
    assert "不在检测时段" in (storage.get_status() or {}).get("note", "")
    still_outside = engine.step(frame_bytes(), 601.0)
    assert probe_calls == [
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
    ]
    assert still_outside.observation.tv_on is True
    assert engine.tv_on is True
    status = storage.get_status()
    assert status is not None and status["tv_on"] is True
    assert "不在检测时段" in status["note"]

    # Re-entering the period probes immediately even though the outside probe
    # happened just one second earlier in monotonic time.
    clock[0] = datetime(2026, 12, 28, 8, 30, 0).astimezone()
    third = engine.step(frame_bytes(), 602.0)
    assert probe_calls == [
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
    ]
    assert third.observation.tv_on is True
    assert engine.tv_on is True

    # Live setting reload: IP -> always_off stops probing and disables reminders.
    storage.save_tv_config(TvDetectionConfig(method="always_off"))
    off = engine.step(frame_bytes(), 603.0)
    assert off.observation.tv_on is False
    assert engine.tv_on is False
    assert len(probe_calls) == 5

    # always_on restores Tv-on without any probe.
    storage.save_tv_config(TvDetectionConfig(method="always_on"))
    on = engine.step(frame_bytes(), 605.0)
    assert on.observation.tv_on is True
    assert engine.tv_on is True
    assert len(probe_calls) == 5

    # --tv-off / explicit tv_on=False wins over saved settings.
    forced = MonitorEngine(
        perception=FakePerception(
            Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
        ),
        storage=storage,
        speaker=NullSpeaker(),
        tv_on=False,
        wall_clock=lambda: clock[0],
        tv_probe=lambda ip: pytest.fail("forced off must not probe"),
    )
    result = forced.step(frame_bytes(), 0.0)
    assert result.observation.tv_on is False and forced.tv_on is False


def test_tv_ip_probe_keeps_polling_while_camera_closed_and_reopens(tmp_path):
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    storage.save_tv_config(
        TvDetectionConfig(method="ip", ip_address="192.168.0.111")
    )
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("08:00", "10:00", (1,)),),
        )
    )
    clock = [datetime(2026, 12, 28, 7, 59, 0).astimezone()]
    results = [False, True, False, True, True, True]
    probe_calls = []

    def probe(ip_address):
        probe_calls.append(ip_address)
        return results[min(len(probe_calls) - 1, len(results) - 1)]

    engine = MonitorEngine(
        perception=FakePerception(
            Observation(timestamp=0.0, face_visible=False, distance_ratio=1.0)
        ),
        storage=storage,
        speaker=NullSpeaker(),
        wall_clock=lambda: clock[0],
        tv_probe=probe,
    )
    engine.settings_poll_interval_s = 0.0

    # Outside the detection period the engine probes immediately for the home
    # TV status, but never opens the camera there.
    assert engine.camera_should_capture(0.0) is False
    assert probe_calls == ["192.168.0.111"]
    assert engine.tv_on is False
    assert engine.camera_should_capture(300.0) is False
    assert probe_calls == ["192.168.0.111", "192.168.0.111"]
    assert engine.tv_on is True

    # Entering the period probes again immediately even though the last probe
    # was one second earlier; TV is off -> camera stays closed.
    clock[0] = datetime(2026, 12, 28, 8, 0, 0).astimezone()
    assert engine.camera_should_capture(301.0) is False
    assert probe_calls == [
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
    ]
    assert engine.tv_on is False

    # While closed inside the period, polling continues: next TV probe
    # succeeds and reopens the camera.
    clock[0] = datetime(2026, 12, 28, 8, 1, 0).astimezone()
    assert engine.camera_should_capture(302.0) is False
    assert len(probe_calls) == 3
    assert engine.camera_should_capture(601.0) is True
    assert len(probe_calls) == 4
    assert engine.tv_on is True

    # Leaving the period closes it again and resets the probe timer for an
    # immediate status refresh; the next period probes immediately too.
    clock[0] = datetime(2026, 12, 28, 10, 1, 0).astimezone()
    assert engine.camera_should_capture(602.0) is False
    assert len(probe_calls) == 5
    clock[0] = datetime(2027, 1, 4, 8, 30, 0).astimezone()
    assert engine.camera_should_capture(603.0) is True
    assert probe_calls == [
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
        "192.168.0.111",
    ]
