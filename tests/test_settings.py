from __future__ import annotations

from dataclasses import fields, replace
import math

import pytest

from posturebuddy.analyzer import PostureAnalyzer
from posturebuddy.models import (
    AnalyzerConfig,
    Event,
    Observation,
    RetentionConfig,
    ScheduleConfig,
    SchedulePeriod,
)
from posturebuddy.settings import (
    MAX_SCHEDULE_PERIODS,
    SETTING_SPECS,
    analyzer_config_from_payload,
    analyzer_config_to_payload,
    field_schema,
    migrate_legacy_analyzer_config_payload,
    retention_config_from_payload,
    retention_config_to_payload,
    retention_defaults_payload,
    retention_field_schema,
    schedule_config_from_payload,
    schedule_config_to_payload,
    schedule_defaults_payload,
    validate_analyzer_config,
    validate_retention_config,
    validate_schedule_config,
)


def test_specs_cover_every_analyzer_config_field_once():
    config_fields = {item.name for item in fields(AnalyzerConfig)}
    spec_names = [spec.name for spec in SETTING_SPECS]
    assert len(spec_names) == len(set(spec_names))
    assert set(spec_names) == config_fields
    schema = field_schema()
    assert [item["name"] for item in schema] == spec_names
    assert all(item["label"] and item["group"] and item["kind"] in ("number", "bool") for item in schema)


def test_default_config_roundtrip_and_schema_is_stable():
    default = AnalyzerConfig()
    validate_analyzer_config(default)
    payload = analyzer_config_to_payload(default)
    assert set(payload) == {spec.name for spec in SETTING_SPECS}
    assert payload["tilt_enter_deg"] == 18
    assert payload["tilt_exit_deg"] == 11
    assert payload["side_yaw_enter_deg"] == 32
    assert payload["tilt_use_relative_to_torso"] is True
    assert payload["distance_enter_percent"] == 70
    assert payload["distance_exit_percent"] == 80
    assert payload["distance_enter_s"] == 2
    assert payload["distance_exit_s"] == 1
    rebuilt = analyzer_config_from_payload(payload)
    assert rebuilt == default
    # Field metadata is JSON-friendly and carries the admin page labels.
    schema = field_schema()
    tilt = next(item for item in schema if item["name"] == "tilt_enter_deg")
    assert tilt["label"] == "偏头/歪头触发角度"
    assert tilt["unit"] == "°"
    distance = next(item for item in schema if item["name"] == "distance_enter_percent")
    assert distance["label"] == "太近触发距离"
    assert distance["unit"] == "%"
    assert distance["group"] == "距离摄像头"


def test_valid_custom_thresholds_roundtrip():
    payload = analyzer_config_to_payload(AnalyzerConfig())
    payload.update(
        {
            "tilt_enter_deg": 25,
            "tilt_exit_deg": 15,
            "tilt_enter_s": 3.5,
            "tilt_use_relative_to_torso": False,
            "side_yaw_enter_deg": 40,
            "side_yaw_exit_deg": 24,
            "side_use_torso_yaw": False,
            "distance_enter_percent": 65,
            "distance_exit_percent": 78,
            "distance_enter_s": 3.2,
            "distance_exit_s": 1.5,
        }
    )
    config = analyzer_config_from_payload(payload)
    assert config.tilt_enter_deg == 25.0
    assert config.tilt_exit_deg == 15.0
    assert config.tilt_use_relative_to_torso is False
    assert config.side_use_torso_yaw is False
    assert config.distance_enter_percent == 65.0
    assert config.distance_exit_percent == 78.0
    assert config.distance_enter_s == 3.2
    assert config.distance_exit_s == 1.5
    assert analyzer_config_to_payload(config) == payload


def test_every_default_value_is_reachable_by_its_slider():
    default = AnalyzerConfig()
    for spec in SETTING_SPECS:
        if spec.kind == "bool":
            assert isinstance(getattr(default, spec.name), bool)
            continue
        value = float(getattr(default, spec.name))
        assert spec.min is not None and spec.max is not None and spec.step
        assert spec.min <= value <= spec.max, spec.name
        steps = (value - spec.min) / spec.step
        assert abs(steps - round(steps)) < 1e-6, spec.name

    schema = {item["name"]: item for item in field_schema()}
    assert schema["tilt_enter_s"]["label"] == "偏头/歪头触发判定时长"
    assert schema["side_enter_s"]["label"] == "转头/侧身触发判定时长"
    assert schema["distance_enter_percent"]["label"] == "太近触发距离"
    assert schema["distance_enter_s"]["label"] == "太近提醒触发判定时长"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda p: p.pop("tilt_enter_deg"), "缺少设置项"),
        (lambda p: p.update(unknown=1), "未知设置项"),
        (lambda p: p.update(left_enter_s=4), "未知设置项"),
        (lambda p: p.update(tilt_enter_deg="20"), "必须是数字"),
        (lambda p: p.update(tilt_enter_deg=True), "必须是数字"),
        (lambda p: p.update(tilt_enter_deg=float("nan")), "有限数字"),
        (lambda p: p.update(tilt_enter_deg=float("inf")), "有限数字"),
        (lambda p: p.update(tilt_enter_deg=0), "不能小于"),
        (lambda p: p.update(tilt_enter_deg=91), "不能大于"),
        (lambda p: p.update(tilt_exit_deg=-1), "不能小于"),
        (lambda p: p.update(tilt_exit_deg=18), "解除角度必须小于触发角度"),
        (lambda p: p.update(tilt_exit_deg=25, tilt_enter_deg=20), "解除角度必须小于触发角度"),
        (lambda p: p.update(side_yaw_exit_deg=32), "转头解除角度必须小于触发角度"),
        (lambda p: p.update(side_torso_yaw_exit_deg=35, side_torso_yaw_enter_deg=35), "转身解除角度必须小于触发角度"),
        (lambda p: p.update(tilt_use_relative_to_torso=1), "必须是布尔值"),
        (lambda p: p.update(distance_enter_percent=29), "不能小于"),
        (lambda p: p.update(distance_enter_percent=91), "不能大于"),
        (lambda p: p.update(distance_exit_percent=30), "不能小于"),
        (lambda p: p.update(distance_exit_percent=131), "不能大于"),
        (lambda p: p.update(distance_exit_percent=70), "太近解除距离必须大于触发距离"),
        (lambda p: p.update(distance_enter_percent=85, distance_exit_percent=80), "太近解除距离必须大于触发距离"),
        (lambda p: p.update(distance_enter_s=0), "不能小于"),
        (lambda p: p.update(distance_exit_s=6), "不能大于"),
        (lambda p: p.update(gap_tolerance_s=-1), "不能小于"),
        (lambda p: p.update(max_step_s=31), "不能大于"),
    ],
)
def test_invalid_payloads_are_rejected(mutate, message):
    payload = analyzer_config_to_payload(AnalyzerConfig())
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        analyzer_config_from_payload(payload)


def test_payload_must_be_object_and_direct_config_is_validated():
    for bad in (None, [], "x", 1):
        with pytest.raises(ValueError, match="JSON 对象"):
            analyzer_config_from_payload(bad)

    bad_config = replace(AnalyzerConfig(), tilt_enter_deg=10.0, tilt_exit_deg=12.0)
    with pytest.raises(ValueError, match="解除角度必须小于触发角度"):
        validate_analyzer_config(bad_config)
    with pytest.raises(ValueError, match="解除角度必须小于触发角度"):
        analyzer_config_to_payload(bad_config)
    with pytest.raises(ValueError, match="解除角度必须小于触发角度"):
        PostureAnalyzer(bad_config)

    # Equal enter/exit is not valid hysteresis either.
    equal = replace(AnalyzerConfig(), side_yaw_enter_deg=30.0, side_yaw_exit_deg=30.0)
    with pytest.raises(ValueError):
        validate_analyzer_config(equal)

    distance_bad = replace(
        AnalyzerConfig(), distance_enter_percent=80.0, distance_exit_percent=80.0
    )
    with pytest.raises(ValueError, match="太近解除距离必须大于触发距离"):
        validate_analyzer_config(distance_bad)

    # Non-finite values must never reach the analyzer.
    nan_config = replace(AnalyzerConfig(), tilt_enter_s=math.nan)
    with pytest.raises(ValueError, match="有限数字"):
        validate_analyzer_config(nan_config)


def test_legacy_sofa_settings_migrate_without_losing_common_thresholds():
    default_payload = analyzer_config_to_payload(AnalyzerConfig())
    legacy = {
        key: value
        for key, value in default_payload.items()
        if not key.startswith("distance_")
    }
    legacy.update({"left_enter_s": 5.5, "left_exit_s": 1.2, "tilt_enter_deg": 24})
    migrated = migrate_legacy_analyzer_config_payload(legacy)
    assert migrated.tilt_enter_deg == 24.0
    assert migrated.distance_enter_percent == 70.0
    assert migrated.distance_exit_percent == 80.0
    assert migrated.distance_enter_s == 2.0
    assert migrated.distance_exit_s == 1.0

    # The legacy payload is not accepted by the strict current API parser.
    with pytest.raises(ValueError, match="未知设置项"):
        analyzer_config_from_payload(legacy)
    # Partial or unrelated payloads are not silently migrated.
    with pytest.raises(ValueError):
        migrate_legacy_analyzer_config_payload(
            {key: value for key, value in legacy.items() if key != "left_exit_s"}
        )
    with pytest.raises(ValueError):
        migrate_legacy_analyzer_config_payload({"tilt_enter_deg": 20})
    bad_legacy = dict(legacy, left_enter_s="bad")
    with pytest.raises(ValueError, match="旧版沙发时间设置"):
        migrate_legacy_analyzer_config_payload(bad_legacy)


def test_retention_config_defaults_roundtrip_and_validation():
    default = RetentionConfig()
    assert default.history_retention_days == 30
    assert default.max_reminder_records == 2000
    assert retention_defaults_payload() == {
        "history_retention_days": 30,
        "max_reminder_records": 2000,
    }
    assert len(retention_field_schema()) == 2
    schema = {item["name"]: item for item in retention_field_schema()}
    assert schema["history_retention_days"]["min"] == 1
    assert schema["history_retention_days"]["max"] == 365
    assert schema["max_reminder_records"]["min"] == 100
    assert schema["max_reminder_records"]["max"] == 10000

    custom = RetentionConfig(history_retention_days=14, max_reminder_records=500)
    payload = retention_config_to_payload(custom)
    assert payload == {"history_retention_days": 14, "max_reminder_records": 500}
    assert retention_config_from_payload(payload) == custom
    validate_retention_config(custom)

    for bad in (
        {"history_retention_days": 1},
        {"history_retention_days": 1, "max_reminder_records": 2000, "extra": 1},
        {"history_retention_days": 0, "max_reminder_records": 2000},
        {"history_retention_days": 366, "max_reminder_records": 2000},
        {"history_retention_days": 30, "max_reminder_records": 99},
        {"history_retention_days": 30, "max_reminder_records": 10001},
        {"history_retention_days": 30.5, "max_reminder_records": 2000},
        {"history_retention_days": True, "max_reminder_records": 2000},
        {"history_retention_days": 30, "max_reminder_records": "2000"},
        None,
        [],
    ):
        with pytest.raises(ValueError):
            retention_config_from_payload(bad)
    with pytest.raises(ValueError):
        validate_retention_config({"history_retention_days": 30})


def test_schedule_config_roundtrip_defaults_and_validation():
    default = ScheduleConfig()
    assert default.enabled is False
    assert len(default.periods) == 1
    assert default.periods[0] == SchedulePeriod("08:00", "21:00", (1, 2, 3, 4, 5, 6, 7))
    defaults = schedule_defaults_payload()
    assert defaults["enabled"] is False
    assert defaults["periods"] == [
        {
            "start": "08:00",
            "end": "21:00",
            "days": [1, 2, 3, 4, 5, 6, 7],
            "enabled": True,
        }
    ]
    assert schedule_config_from_payload(defaults) == default
    assert schedule_config_to_payload(default) == defaults

    custom = ScheduleConfig(
        enabled=True,
        periods=(
            SchedulePeriod("07:30", "08:30", (1, 2, 3, 4, 5)),
            SchedulePeriod("22:00", "06:00", (5, 6, 7), enabled=False),
        ),
    )
    payload = schedule_config_to_payload(custom)
    assert payload["enabled"] is True
    assert payload["periods"][1] == {
        "start": "22:00",
        "end": "06:00",
        "days": [5, 6, 7],
        "enabled": False,
    }
    assert schedule_config_from_payload(payload) == custom
    validate_schedule_config(custom)
    # Older payloads without per-period "enabled" stay enabled by default.
    legacy_payload = {
        "enabled": True,
        "periods": [{"start": "08:00", "end": "09:00", "days": [1]}],
    }
    assert schedule_config_from_payload(legacy_payload).periods[0].enabled is True

    valid_period = {"start": "08:00", "end": "09:00", "days": [1]}

    def check(payload, match=None):
        with pytest.raises(ValueError, match=match):
            schedule_config_from_payload(payload)

    check({"enabled": True})
    check({"enabled": False, "periods": [], "extra": 1}, "未知")
    check({"enabled": 1, "periods": []}, "布尔")
    check({"enabled": False, "periods": {}}, "数组")
    check(
        {"enabled": True, "periods": []},
        "至少需要配置一个时间段",
    )
    check(
        {
            "enabled": True,
            "periods": [
                {"start": "08:00", "end": "09:00", "days": [1], "enabled": False}
            ],
        },
        "至少需要开启一个时间段",
    )
    check(
        {
            "enabled": False,
            "periods": [
                {"start": "08:00", "end": "09:00", "days": [1], "enabled": "yes"}
            ],
        },
        "开关必须是布尔值",
    )
    check(
        {"enabled": False, "periods": [valid_period] * (MAX_SCHEDULE_PERIODS + 1)},
        "最多配置",
    )
    check(
        {"enabled": False, "periods": [{"start": "8:00", "end": "09:00", "days": [1]}]},
        "HH:MM",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "08:00", "days": [1]}]},
        "不能相同",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": []}]},
        "至少需要选择一天",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [1, 1]}]},
        "不能重复",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [8]}]},
        "1（周一）到 7",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [True]}]},
        "整数",
    )
    check(
        {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [1], "x": 1}]},
        "未知字段",
    )
    with pytest.raises(ValueError):
        validate_schedule_config({"enabled": False})


def test_box_validation_rejects_angle_and_distance_direction_inversions():
    # Trigger angle must sit on the abnormal side (> exit angle) so the
    # hysteresis band is between exit and enter; distance is reversed because
    # a smaller percentage means closer.
    angle_bad = replace(AnalyzerConfig(), tilt_enter_deg=10.0, tilt_exit_deg=12.0)
    with pytest.raises(ValueError, match="解除角度必须小于触发角度"):
        validate_analyzer_config(angle_bad)
    distance_bad = replace(
        AnalyzerConfig(), distance_enter_percent=85.0, distance_exit_percent=80.0
    )
    with pytest.raises(ValueError, match="太近解除距离必须大于触发距离"):
        validate_analyzer_config(distance_bad)


def test_analyzer_accepts_valid_custom_tilt_angle_and_triggers():
    config = replace(
        AnalyzerConfig(),
        tilt_enter_deg=10.0,
        tilt_exit_deg=5.0,
        tilt_enter_s=0.2,
        tilt_exit_s=0.1,
    )
    analyzer = PostureAnalyzer(config)
    base = Observation(timestamp=0.0, face_visible=True, distance_ratio=1.0)
    result = None
    t = 0.0
    while t <= 0.5:
        result = analyzer.update(
            replace(
                base,
                timestamp=t,
                head_yaw_deg=0.0,
                head_roll_deg=12.0,
                torso_roll_deg=0.0,
                torso_yaw_deg=0.0,
            )
        )
        t += 0.1
    assert result is not None
    assert result.statuses[Event.HEAD_TILT].active
