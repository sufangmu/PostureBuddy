from __future__ import annotations

from datetime import datetime

from posturebuddy.models import ScheduleConfig, SchedulePeriod
from posturebuddy.schedule import period_is_active, schedule_is_active


def local_dt(year, month, day, hour, minute):
    return datetime(year, month, day, hour, minute).astimezone()


def test_disabled_schedule_never_restricts_detection():
    config = ScheduleConfig(
        enabled=False,
        periods=(SchedulePeriod("08:00", "09:00", (1,)),),
    )
    assert schedule_is_active(config, local_dt(2026, 12, 27, 23, 0)) is True
    assert schedule_is_active(None, local_dt(2026, 12, 27, 23, 0)) is True
    assert schedule_is_active(ScheduleConfig(), local_dt(2026, 12, 27, 23, 0)) is True


def test_weekday_period_boundaries_use_local_half_open_interval():
    period = SchedulePeriod("08:00", "21:00", (1, 3))  # Monday and Wednesday
    # 2026-12-28 is Monday, 2026-12-29 Tuesday, 2026-12-30 Wednesday.
    assert period_is_active(period, local_dt(2026, 12, 28, 7, 59)) is False
    assert period_is_active(period, local_dt(2026, 12, 28, 8, 0)) is True
    assert period_is_active(period, local_dt(2026, 12, 28, 20, 59)) is True
    assert period_is_active(period, local_dt(2026, 12, 28, 21, 0)) is False
    assert period_is_active(period, local_dt(2026, 12, 29, 12, 0)) is False
    assert period_is_active(period, local_dt(2026, 12, 30, 12, 0)) is True


def test_overnight_period_spans_into_next_day():
    # Monday 22:00 -> Tuesday 06:00.
    period = SchedulePeriod("22:00", "06:00", (1,))
    assert period_is_active(period, local_dt(2026, 12, 28, 21, 59)) is False
    assert period_is_active(period, local_dt(2026, 12, 28, 22, 0)) is True
    assert period_is_active(period, local_dt(2026, 12, 29, 0, 0)) is True
    assert period_is_active(period, local_dt(2026, 12, 29, 5, 59)) is True
    assert period_is_active(period, local_dt(2026, 12, 29, 6, 0)) is False
    assert period_is_active(period, local_dt(2026, 12, 29, 22, 0)) is False
    # Sunday night window crosses into Monday morning.
    sunday = SchedulePeriod("23:00", "01:00", (7,))
    assert period_is_active(sunday, local_dt(2026, 12, 27, 23, 30)) is True
    assert period_is_active(sunday, local_dt(2026, 12, 28, 0, 30)) is True
    assert period_is_active(sunday, local_dt(2026, 12, 28, 1, 0)) is False


def test_schedule_is_active_matches_any_configured_period():
    config = ScheduleConfig(
        enabled=True,
        periods=(
            SchedulePeriod("07:00", "08:00", (1, 2, 3, 4, 5)),
            SchedulePeriod("19:00", "21:00", (6, 7)),
        ),
    )
    assert schedule_is_active(config, local_dt(2026, 12, 28, 7, 30)) is True
    assert schedule_is_active(config, local_dt(2026, 12, 28, 19, 30)) is False
    assert schedule_is_active(config, local_dt(2026, 12, 26, 20, 0)) is True
    assert schedule_is_active(config, local_dt(2026, 12, 26, 7, 30)) is False


def test_disabled_period_switch_is_ignored():
    period = SchedulePeriod("08:00", "09:00", (1,), enabled=False)
    assert period_is_active(period, local_dt(2026, 12, 28, 8, 30)) is False
    config = ScheduleConfig(
        enabled=True,
        periods=(
            SchedulePeriod("07:00", "08:00", (1,), enabled=False),
            SchedulePeriod("12:00", "13:00", (1,), enabled=True),
        ),
    )
    assert schedule_is_active(config, local_dt(2026, 12, 28, 7, 30)) is False
    assert schedule_is_active(config, local_dt(2026, 12, 28, 12, 30)) is True
