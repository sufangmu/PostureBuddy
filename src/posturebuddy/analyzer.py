"""Temporal posture state machine.

The analyzer is intentionally independent of any camera or ML library. It
turns a stream of :class:`Observation` objects into debounced posture states:

* short movements are ignored (``enter_s``),
* a state must stay healthy for a while before it clears (``exit_s``),
* brief missing data is tolerated, but missing data never creates an event,
* when the TV is off, nothing is active and all timers restart from zero.

Reminder pacing (cooldowns, repeats, message choice) lives in ``policy.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .models import (
    EVENT_PRIORITY,
    AnalyzerConfig,
    Event,
    EventStatus,
    Observation,
    AnalysisResult,
)
from .settings import validate_analyzer_config


@dataclass(slots=True)
class _Latch:
    """Hysteresis for an angle cue: turn on above ``enter``, off below ``exit``."""

    enter: float
    exit: float
    on: bool = False

    def update(self, value: float | None) -> bool | None:
        if value is None:
            return None
        magnitude = abs(value)
        if self.on:
            if magnitude <= self.exit:
                self.on = False
        elif magnitude >= self.enter:
            self.on = True
        return self.on

    def reset(self) -> None:
        self.on = False


@dataclass(slots=True)
class _NearLatch:
    """Hysteresis for distance-too-close: on below enter %, off above exit %."""

    enter_percent: float
    exit_percent: float
    on: bool = False

    def update(self, distance_ratio: float | None) -> bool | None:
        if distance_ratio is None:
            return None
        try:
            ratio = float(distance_ratio)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(ratio) or ratio <= 0:
            return None
        percent = ratio * 100.0
        if self.on:
            if percent >= self.exit_percent:
                self.on = False
        elif percent <= self.enter_percent:
            self.on = True
        return self.on

    def reset(self) -> None:
        self.on = False


@dataclass(slots=True)
class _Tracker:
    enter_s: float
    exit_s: float
    active: bool = False
    evidence_s: float = 0.0
    clear_s: float = 0.0
    unknown_s: float = 0.0
    active_since: float | None = None
    last_ts: float | None = None

    def reset(self) -> None:
        self.active = False
        self.evidence_s = 0.0
        self.clear_s = 0.0
        self.unknown_s = 0.0
        self.active_since = None
        self.last_ts = None

    def step(
        self,
        now: float,
        condition: bool | None,
        *,
        gap_tolerance_s: float,
        max_step_s: float,
    ) -> None:
        if self.last_ts is None:
            self.last_ts = now
            return

        dt = now - self.last_ts
        if dt < 0:
            raise ValueError("Observation timestamps must be non-decreasing")
        self.last_ts = now
        if dt == 0:
            return

        # A long stall means we do not know what happened during the gap.
        if dt > max_step_s:
            condition = None

        if self.active:
            if condition is True:
                self.clear_s = 0.0
                self.unknown_s = 0.0
            elif condition is False:
                self.unknown_s = 0.0
                self.clear_s += dt
                if self.clear_s >= self.exit_s:
                    self.active = False
                    self.active_since = None
                    self.evidence_s = 0.0
                    self.clear_s = 0.0
            else:
                # Unknown data holds an active state briefly, then drops it.
                self.clear_s = 0.0
                self.unknown_s += dt
                if self.unknown_s > gap_tolerance_s:
                    self.active = False
                    self.active_since = None
                    self.evidence_s = 0.0
                    self.unknown_s = 0.0
        else:
            if condition is True:
                self.unknown_s = 0.0
                self.clear_s = 0.0
                self.evidence_s += dt
                if self.evidence_s >= self.enter_s:
                    self.active = True
                    self.active_since = now
                    self.clear_s = 0.0
            elif condition is False:
                self.unknown_s = 0.0
                self.clear_s = 0.0
                self.evidence_s = 0.0
            else:
                # Unknown data pauses evidence, and discards it after a while.
                self.clear_s = 0.0
                self.unknown_s += dt
                if self.unknown_s > gap_tolerance_s:
                    self.evidence_s = 0.0
                    self.unknown_s = 0.0


class PostureAnalyzer:
    """Debounce raw observations into TOO_CLOSE / SIDE_VIEW / HEAD_TILT."""

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()
        validate_analyzer_config(self.config)
        cfg = self.config

        self._trackers: dict[Event, _Tracker] = {
            Event.TOO_CLOSE: _Tracker(cfg.distance_enter_s, cfg.distance_exit_s),
            Event.SIDE_VIEW: _Tracker(cfg.side_enter_s, cfg.side_exit_s),
            Event.HEAD_TILT: _Tracker(cfg.tilt_enter_s, cfg.tilt_exit_s),
        }
        self._close = _NearLatch(cfg.distance_enter_percent, cfg.distance_exit_percent)
        self._yaw = _Latch(cfg.side_yaw_enter_deg, cfg.side_yaw_exit_deg)
        self._torso_yaw = _Latch(
            cfg.side_torso_yaw_enter_deg, cfg.side_torso_yaw_exit_deg
        )
        self._tilt = _Latch(cfg.tilt_enter_deg, cfg.tilt_exit_deg)
        self._last_ts: float | None = None

    def reset(self) -> None:
        """Forget all state; the next observation starts a fresh timeline."""

        for tracker in self._trackers.values():
            tracker.reset()
        self._reset_latches()
        self._last_ts = None

    def _reset_latches(self) -> None:
        self._close.reset()
        self._yaw.reset()
        self._torso_yaw.reset()
        self._tilt.reset()

    def _conditions(self, obs: Observation) -> dict[Event, bool | None]:
        cfg = self.config
        too_close = self._close.update(obs.distance_ratio)

        # --- Side-view and head tilt -----------------------------------------
        # If the child is clearly not watching (gaze_at_tv is explicitly
        # False), posture cues do not count; distance-too-close still does.
        if obs.gaze_at_tv is False:
            self._yaw.reset()
            self._torso_yaw.reset()
            self._tilt.reset()
            return {
                Event.TOO_CLOSE: too_close,
                Event.SIDE_VIEW: False,
                Event.HEAD_TILT: False,
            }

        yaw_value = obs.head_yaw_deg if obs.face_visible else None
        yaw_state = self._yaw.update(yaw_value)

        if cfg.side_use_torso_yaw:
            torso_yaw_state = self._torso_yaw.update(obs.torso_yaw_deg)
        else:
            torso_yaw_state = False

        if yaw_state is True or torso_yaw_state is True:
            side: bool | None = True
        elif yaw_state is False:
            side = False
        else:
            # Face not measurable and torso not clearly turned: unknown. This
            # avoids both false "side-view" and false "not side-view" calls.
            side = None

        if not obs.face_visible or obs.head_roll_deg is None:
            tilt: bool | None = None
        else:
            if cfg.tilt_use_relative_to_torso and obs.torso_roll_deg is not None:
                effective_roll = obs.head_roll_deg - obs.torso_roll_deg
            else:
                effective_roll = obs.head_roll_deg
            tilt = self._tilt.update(effective_roll)

        return {
            Event.TOO_CLOSE: too_close,
            Event.SIDE_VIEW: side,
            Event.HEAD_TILT: tilt,
        }

    def update(self, obs: Observation) -> AnalysisResult:
        if obs.timestamp != obs.timestamp or obs.timestamp in (float("inf"), float("-inf")):
            raise ValueError("Observation timestamp must be finite")

        old_active = {event: tr.active for event, tr in self._trackers.items()}

        if not obs.tv_on:
            # TV off: no event may be active, and no time accumulates.
            for tracker in self._trackers.values():
                tracker.reset()
            self._reset_latches()
            self._last_ts = None
            return self._build_result(obs.timestamp, old_active)

        if self._last_ts is not None and obs.timestamp < self._last_ts:
            raise ValueError("Observation timestamps must be non-decreasing")

        conditions = self._conditions(obs)
        for event, tracker in self._trackers.items():
            tracker.step(
                obs.timestamp,
                conditions[event],
                gap_tolerance_s=self.config.gap_tolerance_s,
                max_step_s=self.config.max_step_s,
            )
        self._last_ts = obs.timestamp
        return self._build_result(obs.timestamp, old_active)

    def _build_result(self, timestamp: float, old_active: dict[Event, bool]) -> AnalysisResult:
        statuses: dict[Event, EventStatus] = {}
        for event in EVENT_PRIORITY:
            tracker = self._trackers[event]
            statuses[event] = EventStatus(
                event=event,
                active=tracker.active,
                evidence_s=tracker.evidence_s,
                needed_s=tracker.enter_s,
                active_since=tracker.active_since,
            )

        newly_active = tuple(
            event
            for event in EVENT_PRIORITY
            if statuses[event].active and not old_active[event]
        )
        cleared = tuple(
            event
            for event in EVENT_PRIORITY
            if old_active[event] and not statuses[event].active
        )
        return AnalysisResult(
            timestamp=timestamp,
            statuses=statuses,
            newly_active=newly_active,
            cleared=cleared,
        )
