"""Validated analyzer threshold settings editable from the admin page.

The defaults live in :class:`posturebuddy.models.AnalyzerConfig`; the admin
page stores an override in SQLite. Keeping the schema and validation here lets
the web API, storage layer and monitor engine agree on every field.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from .models import (
    AnalyzerConfig,
    RetentionConfig,
    ScheduleConfig,
    SchedulePeriod,
)


@dataclass(frozen=True, slots=True)
class SettingSpec:
    """One editable analyzer setting exposed by the admin page."""

    name: str
    label: str
    group: str
    kind: str  # "number" or "bool"
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = ""
    help: str = ""


SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "tilt_enter_deg",
        "偏头/歪头触发角度",
        "偏头/歪头",
        "number",
        min=1,
        max=60,
        step=1,
        unit="°",
        help="头部相对躯干（或绝对）侧倾达到此角度，并持续到下方触发时长后提醒",
    ),
    SettingSpec(
        "tilt_exit_deg",
        "偏头/歪头解除角度",
        "偏头/歪头",
        "number",
        min=0,
        max=59,
        step=1,
        unit="°",
        help="倾斜小于该角度并稳定后解除；必须小于触发角度",
    ),
    SettingSpec(
        "tilt_enter_s",
        "偏头/歪头触发判定时长",
        "偏头/歪头",
        "number",
        min=0.2,
        max=10,
        step=0.1,
        unit="秒",
        help="连续达到触发角度并保持该时长后触发提醒，避免瞬间晃动误报",
    ),
    SettingSpec(
        "tilt_exit_s",
        "偏头/歪头解除判定时长",
        "偏头/歪头",
        "number",
        min=0.1,
        max=5,
        step=0.1,
        unit="秒",
        help="低于解除角度并保持该时长后判定为已坐正",
    ),
    SettingSpec(
        "tilt_use_relative_to_torso",
        "按相对躯干角度判断偏头/歪头",
        "偏头/歪头",
        "bool",
        help="开启时使用“头部侧倾 − 躯干侧倾”；关闭后使用头部绝对侧倾角",
    ),
    SettingSpec(
        "side_yaw_enter_deg",
        "转头触发角度（头部）",
        "转头/侧身",
        "number",
        min=1,
        max=60,
        step=1,
        unit="°",
        help="头部水平转角（yaw）达到此角度并持续到触发时长后提醒",
    ),
    SettingSpec(
        "side_yaw_exit_deg",
        "转头解除角度（头部）",
        "转头/侧身",
        "number",
        min=0,
        max=59,
        step=1,
        unit="°",
        help="头部水平转角低于该角度并稳定后解除；必须小于触发角度",
    ),
    SettingSpec(
        "side_torso_yaw_enter_deg",
        "转身触发角度（躯干）",
        "转头/侧身",
        "number",
        min=1,
        max=60,
        step=1,
        unit="°",
        help="同时检查躯干转角时，躯干水平转角达到此角度也会触发",
    ),
    SettingSpec(
        "side_torso_yaw_exit_deg",
        "转身解除角度（躯干）",
        "转头/侧身",
        "number",
        min=0,
        max=59,
        step=1,
        unit="°",
        help="躯干水平转角低于该角度并稳定后解除；必须小于触发角度",
    ),
    SettingSpec(
        "side_use_torso_yaw",
        "同时检查躯干转角",
        "转头/侧身",
        "bool",
        help="开启后头部或躯干任一明显侧转都会判定为转头/侧身",
    ),
    SettingSpec(
        "side_enter_s",
        "转头/侧身触发判定时长",
        "转头/侧身",
        "number",
        min=0.2,
        max=10,
        step=0.1,
        unit="秒",
        help="连续达到触发角度并保持该时长后触发提醒",
    ),
    SettingSpec(
        "side_exit_s",
        "转头/侧身解除判定时长",
        "转头/侧身",
        "number",
        min=0.1,
        max=5,
        step=0.1,
        unit="秒",
        help="回到正面并保持该时长后解除",
    ),
    SettingSpec(
        "distance_enter_percent",
        "太近触发距离",
        "距离摄像头",
        "number",
        min=30,
        max=90,
        step=1,
        unit="%",
        help="相对校准坐姿的估算距离（100% = 校准时坐姿距离，数值越小越近）；低于该百分比并持续触发时长后提醒“太近了”",
    ),
    SettingSpec(
        "distance_exit_percent",
        "太近解除距离",
        "距离摄像头",
        "number",
        min=31,
        max=130,
        step=1,
        unit="%",
        help="距离回升到该百分比并稳定解除时长后解除；必须大于太近触发距离",
    ),
    SettingSpec(
        "distance_enter_s",
        "太近提醒触发判定时长",
        "距离摄像头",
        "number",
        min=0.5,
        max=30,
        step=0.1,
        unit="秒",
        help="估算距离持续低于太近触发阈值的时长达到该值后语音提醒",
    ),
    SettingSpec(
        "distance_exit_s",
        "太近提醒解除判定时长",
        "距离摄像头",
        "number",
        min=0.1,
        max=5,
        step=0.1,
        unit="秒",
        help="距离回到解除阈值以上并保持该时长后解除",
    ),
    SettingSpec(
        "gap_tolerance_s",
        "数据中断容忍时间",
        "识别容忍",
        "number",
        min=0.1,
        max=3,
        step=0.1,
        unit="秒",
        help="人脸/姿态数据短暂缺失超过该时间后，才丢弃当前累积判断",
    ),
    SettingSpec(
        "max_step_s",
        "单步最大时间间隔",
        "识别容忍",
        "number",
        min=0.1,
        max=3,
        step=0.1,
        unit="秒",
        help="两帧间隔超过该时间时按数据缺失处理，避免卡顿后误累积",
    ),
)

_SPEC_BY_NAME = {spec.name: spec for spec in SETTING_SPECS}
_DISTANCE_FIELDS = frozenset(
    {
        "distance_enter_percent",
        "distance_exit_percent",
        "distance_enter_s",
        "distance_exit_s",
    }
)

# Neutral-pose calibration values editable from /admin. These are stored in
# calibration.json (not SQLite) so the CLI, monitor runtime and admin page all
# share one baseline.
BASELINE_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "head_yaw_offset_deg",
        "头部水平零基准（yaw）",
        "角度零基准",
        "number",
        min=-90,
        max=90,
        step=0.1,
        unit="°",
        help="校准坐姿时实测的头部水平转角；判断时用实时值减去它，使正对电视约为 0°；默认 0°",
    ),
    SettingSpec(
        "head_roll_offset_deg",
        "头部侧倾零基准（roll）",
        "角度零基准",
        "number",
        min=-60,
        max=60,
        step=0.1,
        unit="°",
        help="校准坐姿时实测的头部左右倾斜角；判断偏头/歪头前先减去它；默认 0°",
    ),
    SettingSpec(
        "head_pitch_offset_deg",
        "头部俯仰零基准（pitch）",
        "角度零基准",
        "number",
        min=-45,
        max=45,
        step=0.1,
        unit="°",
        help="校准坐姿时实测的抬头/低头角；用于记录和后续扩展，默认 0°",
    ),
    SettingSpec(
        "torso_roll_offset_deg",
        "躯干侧倾零基准（roll）",
        "角度零基准",
        "number",
        min=-60,
        max=60,
        step=0.1,
        unit="°",
        help="校准坐姿时实测的肩线倾斜角；偏头/歪头按相对躯干判断时会先扣除；默认 0°",
    ),
    SettingSpec(
        "torso_yaw_offset_deg",
        "躯干水平零基准（yaw）",
        "角度零基准",
        "number",
        min=-90,
        max=90,
        step=0.1,
        unit="°",
        help="校准坐姿时实测的躯干水平转角；判断转头/侧身时先减去它；默认 0°",
    ),
    SettingSpec(
        "face_width_ratio",
        "校准坐姿人脸宽度（占画面宽度）",
        "距离基准",
        "number",
        min=0.01,
        max=1.0,
        step=0.001,
        unit="",
        help="校准坐姿时人脸宽度 ÷ 整幅画面宽度，作为相对距离 100%；数值仅在启用距离基准时生效；默认未设置（暂停太近提醒）",
    ),
)

_BASELINE_BY_NAME = {spec.name: spec for spec in BASELINE_SPECS}
_BASELINE_NULLABLE_FIELDS = frozenset({"face_width_ratio"})
_BASELINE_DEFAULTS: dict[str, float | None] = {
    spec.name: (None if spec.name in _BASELINE_NULLABLE_FIELDS else 0.0)
    for spec in BASELINE_SPECS
}
_LEGACY_FIELD_NAMES = frozenset(
    {spec.name for spec in SETTING_SPECS if spec.name not in _DISTANCE_FIELDS}
    | {"left_enter_s", "left_exit_s"}
)


def field_schema() -> list[dict[str, Any]]:
    """JSON description of editable fields for the admin page."""

    return [
        {
            "name": spec.name,
            "label": spec.label,
            "group": spec.group,
            "kind": spec.kind,
            "unit": spec.unit,
            "min": spec.min,
            "max": spec.max,
            "step": spec.step,
            "help": spec.help,
        }
        for spec in SETTING_SPECS
    ]


def baseline_field_schema() -> list[dict[str, Any]]:
    """JSON description of neutral-pose baseline fields for /admin."""

    return [
        {
            "name": spec.name,
            "label": spec.label,
            "group": spec.group,
            "kind": spec.kind,
            "unit": spec.unit,
            "min": spec.min,
            "max": spec.max,
            "step": spec.step,
            "help": spec.help,
            "nullable": spec.name in _BASELINE_NULLABLE_FIELDS,
        }
        for spec in BASELINE_SPECS
    ]


def baseline_defaults_payload() -> dict[str, float | None]:
    """Built-in zero offsets and no distance baseline."""

    return dict(_BASELINE_DEFAULTS)


def calibration_values_to_payload(calibration: Any) -> dict[str, float | None]:
    """Extract the editable baseline fields from a Calibration-like object."""

    values: dict[str, float | None] = {}
    for spec in BASELINE_SPECS:
        raw = getattr(calibration, spec.name)
        values[spec.name] = None if raw is None else float(raw)
    return values


def baseline_values_from_payload(payload: Any) -> dict[str, float | None]:
    """Validate a baseline API payload; ``face_width_ratio`` may be null."""

    if not isinstance(payload, dict):
        raise ValueError("基准设置内容必须是 JSON 对象")
    unknown = sorted(set(payload) - set(_BASELINE_BY_NAME))
    if unknown:
        raise ValueError(f"未知基准设置项：{', '.join(unknown)}")
    missing = [spec.label for spec in BASELINE_SPECS if spec.name not in payload]
    if missing:
        raise ValueError(f"缺少基准设置项：{', '.join(missing)}")
    values: dict[str, float | None] = {}
    for spec in BASELINE_SPECS:
        raw = payload[spec.name]
        if raw is None and spec.name in _BASELINE_NULLABLE_FIELDS:
            values[spec.name] = None
            continue
        if raw is None:
            raise ValueError(f"{spec.label}必须是数字")
        values[spec.name] = float(_coerce_value(spec, raw))
    return values


SCHEDULE_WEEKDAY_LABELS: dict[int, str] = {
    1: "周一",
    2: "周二",
    3: "周三",
    4: "周四",
    5: "周五",
    6: "周六",
    7: "周日",
}
MAX_SCHEDULE_PERIODS = 12
_HHMM_RE = re.compile(r"^([01][0-9]|2[0-3]):[0-5][0-9]$")


def validate_schedule_config(config: ScheduleConfig) -> None:
    """Validate the optional automatic detection-period settings."""

    if not isinstance(config, ScheduleConfig):
        raise ValueError("检测时段配置类型无效")
    if not isinstance(config.enabled, bool):
        raise ValueError("检测时段开关必须是布尔值")
    periods = config.periods
    if not isinstance(periods, (tuple, list)):
        raise ValueError("检测时段列表格式无效")
    if len(periods) > MAX_SCHEDULE_PERIODS:
        raise ValueError(f"检测时段最多配置 {MAX_SCHEDULE_PERIODS} 个")
    if config.enabled and not periods:
        raise ValueError("启用自动检测时段时至少需要配置一个时间段")
    if config.enabled and not any(bool(period.enabled) for period in periods):
        raise ValueError("启用自动检测时段时至少需要开启一个时间段")
    for index, period in enumerate(periods, start=1):
        if not isinstance(period, SchedulePeriod):
            raise ValueError(f"第 {index} 个检测时段格式无效")
        if not isinstance(period.enabled, bool):
            raise ValueError(f"第 {index} 个检测时段的开关必须是布尔值")
        if not isinstance(period.start, str) or not _HHMM_RE.match(period.start):
            raise ValueError(f"第 {index} 个时段的开始时间格式应为 HH:MM")
        if not isinstance(period.end, str) or not _HHMM_RE.match(period.end):
            raise ValueError(f"第 {index} 个时段的结束时间格式应为 HH:MM")
        if period.start == period.end:
            raise ValueError(f"第 {index} 个时段的开始和结束时间不能相同")
        if not isinstance(period.days, (tuple, list)) or not period.days:
            raise ValueError(f"第 {index} 个时段至少需要选择一天")
        seen_days: set[int] = set()
        for day in period.days:
            if isinstance(day, bool) or not isinstance(day, int) or day < 1 or day > 7:
                raise ValueError(f"第 {index} 个时段的星期必须是 1（周一）到 7（周日）")
            if day in seen_days:
                raise ValueError(f"第 {index} 个时段的星期不能重复")
            seen_days.add(day)


def schedule_config_to_payload(config: ScheduleConfig) -> dict[str, Any]:
    validate_schedule_config(config)
    return {
        "enabled": bool(config.enabled),
        "periods": [
            {
                "start": period.start,
                "end": period.end,
                "days": [int(day) for day in period.days],
                "enabled": bool(period.enabled),
            }
            for period in config.periods
        ],
    }


def schedule_defaults_payload() -> dict[str, Any]:
    return schedule_config_to_payload(ScheduleConfig())


def schedule_config_from_payload(payload: Any) -> ScheduleConfig:
    if not isinstance(payload, dict):
        raise ValueError("检测时段设置必须是 JSON 对象")
    unknown = sorted(set(payload) - {"enabled", "periods"})
    if unknown:
        raise ValueError(f"未知检测时段设置项：{', '.join(unknown)}")
    missing = [key for key in ("enabled", "periods") if key not in payload]
    if missing:
        raise ValueError(f"缺少检测时段设置项：{', '.join(missing)}")
    enabled = payload["enabled"]
    if not isinstance(enabled, bool):
        raise ValueError("检测时段开关必须是布尔值")
    raw_periods = payload["periods"]
    if not isinstance(raw_periods, list):
        raise ValueError("检测时段列表必须是数组")
    periods: list[SchedulePeriod] = []
    for index, item in enumerate(raw_periods, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个检测时段必须是 JSON 对象")
        unknown_period = sorted(set(item) - {"start", "end", "days", "enabled"})
        if unknown_period:
            raise ValueError(
                f"第 {index} 个检测时段包含未知字段：{', '.join(unknown_period)}"
            )
        missing_period = [
            key for key in ("start", "end", "days") if key not in item
        ]
        if missing_period:
            raise ValueError(
                f"第 {index} 个检测时段缺少字段：{', '.join(missing_period)}"
            )
        start = item["start"]
        end = item["end"]
        raw_days = item["days"]
        raw_enabled = item.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise ValueError(f"第 {index} 个检测时段的开关必须是布尔值")
        if not isinstance(start, str) or not isinstance(end, str):
            raise ValueError(f"第 {index} 个时段的起止时间必须是 HH:MM 字符串")
        if not isinstance(raw_days, list):
            raise ValueError(f"第 {index} 个时段的星期必须是数组")
        days: list[int] = []
        for day in raw_days:
            if isinstance(day, bool) or not isinstance(day, int):
                raise ValueError(f"第 {index} 个时段的星期必须是整数")
            days.append(day)
        periods.append(
            SchedulePeriod(
                start=start,
                end=end,
                days=tuple(days),
                enabled=raw_enabled,
            )
        )
    config = ScheduleConfig(enabled=enabled, periods=tuple(periods))
    validate_schedule_config(config)
    return config


RETENTION_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "history_retention_days",
        "历史记录与截图保存天数",
        "数据与保留",
        "number",
        min=1,
        max=365,
        step=1,
        unit="天",
        help="超过该天数的提醒记录会连同截图一起清理；调小后保存会立即清理较旧记录",
    ),
    SettingSpec(
        "max_reminder_records",
        "提醒记录最多保留条数",
        "数据与保留",
        "number",
        min=100,
        max=10000,
        step=100,
        unit="条",
        help="记录总数超过上限时从最旧的一条开始清理（连同对应截图）；调小后保存会立即清理",
    ),
)
_RETENTION_BY_NAME = {spec.name: spec for spec in RETENTION_SPECS}


def retention_field_schema() -> list[dict[str, Any]]:
    """JSON description of data-retention fields for /admin."""

    return [
        {
            "name": spec.name,
            "label": spec.label,
            "group": spec.group,
            "kind": spec.kind,
            "unit": spec.unit,
            "min": spec.min,
            "max": spec.max,
            "step": spec.step,
            "help": spec.help,
        }
        for spec in RETENTION_SPECS
    ]


def retention_defaults_payload() -> dict[str, int]:
    default = RetentionConfig()
    return {spec.name: int(getattr(default, spec.name)) for spec in RETENTION_SPECS}


def validate_retention_config(config: RetentionConfig) -> None:
    if not isinstance(config, RetentionConfig):
        raise ValueError("数据保留配置类型无效")
    for spec in RETENTION_SPECS:
        value = getattr(config, spec.name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{spec.label}必须是整数")
        if spec.min is not None and value < spec.min:
            raise ValueError(f"{spec.label}不能小于 {spec.min:g}{spec.unit}")
        if spec.max is not None and value > spec.max:
            raise ValueError(f"{spec.label}不能大于 {spec.max:g}{spec.unit}")


def retention_config_to_payload(config: RetentionConfig) -> dict[str, int]:
    validate_retention_config(config)
    return {spec.name: int(getattr(config, spec.name)) for spec in RETENTION_SPECS}


def retention_config_from_payload(payload: Any) -> RetentionConfig:
    if not isinstance(payload, dict):
        raise ValueError("数据保留设置必须是 JSON 对象")
    unknown = sorted(set(payload) - set(_RETENTION_BY_NAME))
    if unknown:
        raise ValueError(f"未知数据保留设置项：{', '.join(unknown)}")
    missing = [spec.label for spec in RETENTION_SPECS if spec.name not in payload]
    if missing:
        raise ValueError(f"缺少数据保留设置项：{', '.join(missing)}")
    values: dict[str, int] = {}
    for spec in RETENTION_SPECS:
        raw = payload[spec.name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{spec.label}必须是整数")
        number = float(raw)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError(f"{spec.label}必须是整数")
        value = int(number)
        if spec.min is not None and value < spec.min:
            raise ValueError(f"{spec.label}不能小于 {spec.min:g}{spec.unit}")
        if spec.max is not None and value > spec.max:
            raise ValueError(f"{spec.label}不能大于 {spec.max:g}{spec.unit}")
        values[spec.name] = value
    config = RetentionConfig(**values)
    validate_retention_config(config)
    return config


def validate_analyzer_config(config: AnalyzerConfig) -> None:
    """Check numeric ranges, booleans and hysteresis pairs."""

    if not isinstance(config, AnalyzerConfig):
        raise ValueError("阈值配置类型无效")
    payload = {spec.name: getattr(config, spec.name) for spec in SETTING_SPECS}
    for spec in SETTING_SPECS:
        value = payload[spec.name]
        if spec.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{spec.label}必须是布尔值")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{spec.label}必须是数字")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{spec.label}必须是有限数字")
        if spec.min is not None and number < spec.min:
            raise ValueError(f"{spec.label}不能小于 {spec.min:g}{spec.unit}")
        if spec.max is not None and number > spec.max:
            raise ValueError(f"{spec.label}不能大于 {spec.max:g}{spec.unit}")

    if config.tilt_exit_deg >= config.tilt_enter_deg:
        raise ValueError("偏头/歪头解除角度必须小于触发角度")
    if config.side_yaw_exit_deg >= config.side_yaw_enter_deg:
        raise ValueError("转头解除角度必须小于触发角度")
    if config.side_torso_yaw_exit_deg >= config.side_torso_yaw_enter_deg:
        raise ValueError("转身解除角度必须小于触发角度")
    if config.distance_exit_percent <= config.distance_enter_percent:
        raise ValueError("太近解除距离必须大于触发距离")


def analyzer_config_to_payload(config: AnalyzerConfig) -> dict[str, Any]:
    """Convert a validated config to a plain JSON-serializable mapping."""

    validate_analyzer_config(config)
    return {spec.name: getattr(config, spec.name) for spec in SETTING_SPECS}


def _coerce_value(spec: SettingSpec, raw: Any) -> Any:
    """Validate one JSON/database field value for ``spec``."""

    if spec.kind == "bool":
        if not isinstance(raw, bool):
            raise ValueError(f"{spec.label}必须是布尔值")
        return raw
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{spec.label}必须是数字")
    number = float(raw)
    if not math.isfinite(number):
        raise ValueError(f"{spec.label}必须是有限数字")
    if spec.min is not None and number < spec.min:
        raise ValueError(f"{spec.label}不能小于 {spec.min:g}{spec.unit}")
    if spec.max is not None and number > spec.max:
        raise ValueError(f"{spec.label}不能大于 {spec.max:g}{spec.unit}")
    return number


def analyzer_config_from_payload(payload: Any) -> AnalyzerConfig:
    """Validate an API/DB mapping and build an :class:`AnalyzerConfig`."""

    if not isinstance(payload, dict):
        raise ValueError("设置内容必须是 JSON 对象")
    unknown = sorted(set(payload) - set(_SPEC_BY_NAME))
    if unknown:
        raise ValueError(f"未知设置项：{', '.join(unknown)}")
    missing = [spec.label for spec in SETTING_SPECS if spec.name not in payload]
    if missing:
        raise ValueError(f"缺少设置项：{', '.join(missing)}")

    values = {
        spec.name: _coerce_value(spec, payload[spec.name])
        for spec in SETTING_SPECS
    }
    config = AnalyzerConfig(**values)
    validate_analyzer_config(config)
    return config


def migrate_legacy_analyzer_config_payload(payload: Any) -> AnalyzerConfig:
    """Convert a pre-distance ("离开沙发") DB payload to the current schema.

    Only complete legacy payloads are accepted. Common thresholds are kept;
    the removed sofa timers are ignored and the new distance thresholds use
    their built-in defaults. A later save from the admin page writes the new
    schema and increments the revision.
    """

    if not isinstance(payload, dict):
        raise ValueError("旧版设置内容必须是 JSON 对象")
    if set(payload) != _LEGACY_FIELD_NAMES:
        raise ValueError("不是可识别的旧版坐姿阈值设置")
    values: dict[str, Any] = {}
    for spec in SETTING_SPECS:
        if spec.name in _DISTANCE_FIELDS:
            continue
        values[spec.name] = _coerce_value(spec, payload[spec.name])
    # The removed sofa timers no longer affect monitoring; ensure they were
    # at least JSON numbers rather than silently accepting corrupt rows.
    for legacy_name in ("left_enter_s", "left_exit_s"):
        raw = payload[legacy_name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("旧版沙发时间设置必须是数字")
        if not math.isfinite(float(raw)):
            raise ValueError("旧版沙发时间设置必须是有限数字")
    config = AnalyzerConfig(**values)
    validate_analyzer_config(config)
    return config
