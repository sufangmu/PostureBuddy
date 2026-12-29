"""Evaluation helpers for automatic monitoring periods."""

from __future__ import annotations

from datetime import datetime

from .models import ScheduleConfig, SchedulePeriod


def _local(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now().astimezone()
    if now.tzinfo is None:
        return now.astimezone()
    return now.astimezone()


def _minutes(hhmm: str) -> int:
    hour, minute = hhmm.split(":")
    return int(hour) * 60 + int(minute)


def period_is_active(period: SchedulePeriod, now: datetime) -> bool:
    """Whether local wall-clock ``now`` falls inside an enabled ``period``."""

    if not getattr(period, "enabled", True):
        return False
    current = _local(now)
    minute = current.hour * 60 + current.minute
    start = _minutes(period.start)
    end = _minutes(period.end)
    weekday = current.isoweekday()
    previous_day = 7 if weekday == 1 else weekday - 1
    days = set(period.days)
    if start < end:
        return weekday in days and start <= minute < end
    if start > end:
        # Overnight window: evening portion belongs to ``days`` and the
        # morning portion belongs to the previous day's window.
        return (weekday in days and minute >= start) or (
            previous_day in days and minute < end
        )
    return False


def schedule_is_active(config: ScheduleConfig | None, now: datetime | None = None) -> bool:
    """True when detection is allowed now.

    A disabled schedule never restricts monitoring (returns True). When
    enabled, at least one enabled period must contain the local time.
    """

    if config is None or not config.enabled:
        return True
    current = _local(now)
    return any(period_is_active(period, current) for period in config.periods)
