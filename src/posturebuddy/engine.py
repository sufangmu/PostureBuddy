"""Glue between camera frames, perception, analyzer, policy and storage."""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable

from .analyzer import PostureAnalyzer
from .audio import Speaker
from .live import FrameHub
from .models import (
    EVENT_PRIORITY,
    AnalysisResult,
    AnalyzerConfig,
    Event,
    EventStatus,
    Observation,
    ScheduleConfig,
    TvDetectionConfig,
)
from .perception import Perception
from .policy import Reminder, ReminderPolicy
from .schedule import schedule_is_active
from .storage import MonitorStorage
from .tv import TV_IP_CHECK_INTERVAL_S, probe_tv_ip

log = logging.getLogger(__name__)

_OBSERVATION_MEASUREMENT_FIELDS = (
    "distance_ratio",
    "face_visible",
    "head_yaw_deg",
    "head_roll_deg",
    "head_pitch_deg",
    "torso_roll_deg",
    "torso_yaw_deg",
    "gaze_at_tv",
)


def observation_measurements(observation: Observation) -> dict[str, Any]:
    """Extract the live measurement fields shown on the admin home page."""

    return {
        field: getattr(observation, field)
        for field in _OBSERVATION_MEASUREMENT_FIELDS
    }


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: Observation
    analysis: AnalysisResult
    reminder: Reminder | None = None
    snapshot_saved: bool = False


def encode_snapshot(frame: Any, quality: int = 85) -> bytes | None:
    """Encode a BGR frame as JPEG bytes."""

    if frame is None:
        return None
    import cv2

    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        return None
    return encoded.tobytes()


class MonitorEngine:
    """Process one frame at a time and persist alerts.

    ``now`` must be a monotonic timestamp in seconds. ``perception`` only needs
    an ``update(frame, now, tv_on=...)`` method, which makes the engine easy to
    test without MediaPipe or a real camera.
    """

    def __init__(
        self,
        *,
        perception: Perception | Any,
        analyzer: PostureAnalyzer | None = None,
        policy: ReminderPolicy | None = None,
        storage: MonitorStorage,
        speaker: Speaker,
        tv_on: bool = True,
        snapshot_quality: int = 85,
        status_interval_s: float = 1.0,
        snapshot_purge_interval_s: float = 3600.0,
        live_frames: FrameHub | None = None,
        settings_poll_interval_s: float = 1.0,
        manual_camera_idle_timeout_s: float = 600.0,
        wall_clock: Callable[[], datetime] | None = None,
        tv_probe: Callable[[str], bool] | None = None,
    ) -> None:
        self.perception = perception
        self._settings_enabled = analyzer is None
        self.settings_poll_interval_s = max(0.05, float(settings_poll_interval_s))
        self._last_settings_poll_ts: float | None = None
        saved_config, revision, _ = storage.get_analyzer_config_state()
        if analyzer is None:
            self.analyzer = PostureAnalyzer(saved_config or AnalyzerConfig())
        else:
            self.analyzer = analyzer
        self._settings_revision = revision
        self.policy = policy or ReminderPolicy()
        self.storage = storage
        self.speaker = speaker
        self.live_frames = live_frames
        self._tv_forced_off = not bool(tv_on)
        self.tv_on = bool(tv_on)
        self._tv_probe = tv_probe or probe_tv_ip
        self._last_tv_config_poll_ts: float | None = None
        self._last_tv_probe_ts: float | None = None
        saved_tv, tv_revision, _ = storage.get_tv_config_state()
        self._tv_config = saved_tv or TvDetectionConfig()
        self._tv_revision = tv_revision
        self._apply_tv_config(self._tv_config)
        self.snapshot_quality = int(snapshot_quality)
        self.status_interval_s = max(0.05, float(status_interval_s))
        self.snapshot_purge_interval_s = max(60.0, float(snapshot_purge_interval_s))
        self._state_lock = threading.RLock()
        self.paused = False
        self.camera_enabled = True
        self._manual_camera_override = False
        self._manual_camera_override_until: float | None = None
        self.manual_camera_idle_timeout_s = max(
            1.0, float(manual_camera_idle_timeout_s)
        )
        self._last_control_tv_state = self.tv_on
        self._last_step_ts: float | None = None
        self._last_calibration_poll_ts: float | None = None
        self._last_schedule_poll_ts: float | None = None
        self._wall_clock = wall_clock or (lambda: datetime.now().astimezone())
        saved_schedule, schedule_revision, _ = storage.get_schedule_config_state()
        self._schedule_config = saved_schedule or ScheduleConfig()
        self._schedule_revision = schedule_revision
        self._scheduled_hold = False
        self._fps: float | None = None
        self._last_status_ts: float | None = None
        self._last_purge_ts: float | None = None

    # --------------------------------------------------------------- controls
    def _reset_tracking_state(self) -> None:
        self.analyzer.reset()
        self.policy.reset()
        reset = getattr(self.perception, "reset", None)
        if callable(reset):
            reset()
        self._last_step_ts = None
        self._fps = None
        self._last_status_ts = None

    def _reset_temporal_state(self) -> None:
        self._reset_tracking_state()
        self._last_tv_probe_ts = None

    def set_paused(self, paused: bool) -> bool:
        """Turn detection off/on. When paused, monitoring never runs.

        This switch is independent from the manual camera preview switch used
        to watch video outside detection periods.
        """

        paused = bool(paused)
        with self._state_lock:
            if paused == self.paused:
                return self.paused
            self.paused = paused
            if not paused and self._auto_capture_allowed_locked():
                # Automatic detection takes over the camera immediately.
                self._manual_camera_override = False
                self._manual_camera_override_until = None
            self._reset_temporal_state()
            log.info(
                "检测开关已关闭（永不检测）"
                if paused
                else "检测开关已开启（按检测时段与电视状态检测）"
            )
            return self.paused

    def _wall_timestamp(self) -> float:
        return float(self._wall_clock().timestamp())

    def _expire_manual_camera_override_locked(self) -> bool:
        if not self._manual_camera_override:
            return False
        deadline = self._manual_camera_override_until
        if deadline is None or self._wall_timestamp() < deadline:
            return False
        self._manual_camera_override = False
        self._manual_camera_override_until = None
        self._reset_temporal_state()
        log.info(
            "管理界面超过 %d 秒无操作，已自动关闭手动开启的摄像头",
            int(self.manual_camera_idle_timeout_s),
        )
        return True

    def _manual_override_deadline(self) -> float:
        return self._wall_timestamp() + self.manual_camera_idle_timeout_s

    def set_camera_enabled(self, enabled: bool) -> bool:
        """Turn camera capture on/off independently from manual pause.

        Explicitly enabling the camera from the admin interface is treated as
        a manual override: capture stays on outside the schedule / while the TV
        is off until the admin disables it, leaves the admin page, logs out, or
        stops interacting for 10 minutes. Automatic capture (when no manual
        override is active) is allowed only inside the detection schedule and
        while the TV is on.
        """

        enabled = bool(enabled)
        with self._state_lock:
            if enabled:
                if self.camera_enabled and self._manual_camera_override:
                    self._manual_camera_override_until = self._manual_override_deadline()
                    return True
                self.camera_enabled = True
                self._manual_camera_override = True
                self._manual_camera_override_until = self._manual_override_deadline()
                self._reset_temporal_state()
                log.info(
                    "摄像头已手动开启（退出管理界面或 %d 秒无操作后自动关闭）",
                    int(self.manual_camera_idle_timeout_s),
                )
                return True
            if not self.camera_enabled and not self._manual_camera_override:
                return False
            self.camera_enabled = False
            self._manual_camera_override = False
            self._manual_camera_override_until = None
            self._reset_temporal_state()
            log.info("摄像头已关闭（停止采集、预览与检测）")
            return False

    def set_manual_camera_preview(self, enabled: bool) -> bool:
        """Turn manual camera preview on/off for non-monitoring periods.

        Manual preview only provides live video outside automatic detection
        (or while detection is switched off). It never triggers detection or
        reminders. When automatic detection becomes active, preview is cleared
        and the camera is controlled automatically. Preview also closes when
        leaving/logging out or after the idle lease expires.
        """

        enabled = bool(enabled)
        with self._state_lock:
            if not enabled:
                if not self._manual_camera_override:
                    return False
                self._manual_camera_override = False
                self._manual_camera_override_until = None
                self._reset_temporal_state()
                log.info("手动摄像头预览已关闭（省电与隐私保护）")
                return False
            if not self.camera_enabled:
                self.camera_enabled = True
                self._reset_temporal_state()
            if self._auto_capture_allowed_locked():
                # Automatic detection already owns the camera; no manual lease.
                if self._manual_camera_override:
                    self._manual_camera_override = False
                    self._manual_camera_override_until = None
                return False
            if self._manual_camera_override:
                self._manual_camera_override_until = self._manual_override_deadline()
                return True
            self._manual_camera_override = True
            self._manual_camera_override_until = self._manual_override_deadline()
            self._reset_temporal_state()
            log.info(
                "摄像头已手动开启预览（仅实时画面，不检测；退出或 %d 秒无操作后自动关闭）",
                int(self.manual_camera_idle_timeout_s),
            )
            return True

    def touch_manual_camera_override(self) -> bool:
        """Extend the manual camera lease after user activity in the admin UI."""

        with self._state_lock:
            self._expire_manual_camera_override_locked()
            if not self._manual_camera_override:
                return False
            self._manual_camera_override_until = self._manual_override_deadline()
            return True

    def clear_manual_camera_override(self) -> bool:
        """Drop the manual camera override (leave admin / logout / idle)."""

        with self._state_lock:
            if not self._manual_camera_override:
                return False
            self._manual_camera_override = False
            self._manual_camera_override_until = None
            self._reset_temporal_state()
            log.info("已取消手动开启摄像头，恢复按时段和电视状态自动控制")
            return True

    def _schedule_allows_detection(self) -> bool:
        return schedule_is_active(self._schedule_config, self._wall_clock())

    def _auto_capture_allowed_locked(self, schedule_active: bool | None = None) -> bool:
        if self.paused or not self.camera_enabled:
            return False
        if schedule_active is None:
            schedule_active = self._schedule_allows_detection()
        return bool(schedule_active and self.tv_on)

    def _camera_capture_active_locked(self, schedule_active: bool | None = None) -> bool:
        if not self.camera_enabled:
            return False
        if self._manual_camera_override:
            return True
        return self._auto_capture_allowed_locked(schedule_active)

    def _refresh_control_state_locked(self, now: float) -> bool:
        """Refresh schedule/TV/camera state even while the camera is closed.

        Detection is allowed only when the detection switch is on, inside the
        configured schedule, and while the TV is on. Manual camera preview is
        allowed outside that automatic window; once automatic detection starts,
        it takes over the camera and clears the preview lease.
        """

        self._maybe_reload_schedule(now)
        self._maybe_reload_tv_config(now)
        schedule_active = self._schedule_allows_detection()
        scheduled_pause = bool(self._schedule_config.enabled and not schedule_active)
        # A schedule-state transition resets the probe timer, so entering the
        # detection window always probes the TV immediately.
        self._set_scheduled_hold(scheduled_pause)
        self._expire_manual_camera_override_locked()
        # Keep TV reachability fresh while the camera is closed, outside the
        # detection window, or while detection is off so the home page status
        # is accurate and camera/detection can reopen as soon as conditions allow.
        self._maybe_probe_tv(now)
        if self.tv_on != self._last_control_tv_state:
            self._last_control_tv_state = self.tv_on
            # TV transitions discard half-accumulated posture evidence without
            # clearing the IP probe interval.
            self._reset_tracking_state()
        auto_allowed = self._auto_capture_allowed_locked(schedule_active)
        if auto_allowed and self._manual_camera_override:
            self._manual_camera_override = False
            self._manual_camera_override_until = None
            self._reset_tracking_state()
            log.info("自动检测开始：摄像头转为自动控制，已结束手动预览")
        return auto_allowed

    def camera_should_capture(self, now: float) -> bool:
        """Return True when the CLI loop should have the camera open.

        This keeps polling schedule settings, TV settings and the TV IP even
        while capture is closed, so automatic capture can reopen when the
        window starts. Manual preview can also keep the camera open outside
        that window, while the detection switch is off, or while TV is off.
        """

        with self._state_lock:
            self._refresh_control_state_locked(now)
            return self._camera_capture_active_locked()

    def camera_off_note(self) -> str:
        """Human-readable reason shown while capture is intentionally closed."""

        with self._state_lock:
            if not self.camera_enabled:
                return "监测已关闭" if self.paused else "摄像头已关闭"
            if self.paused:
                return "监测已关闭"
            if self._scheduled_hold:
                return "不在检测时段（摄像头已关闭）"
            if not self.tv_on:
                return "电视已关闭"
            return "摄像头已关闭"

    def monitoring_state(self) -> dict[str, Any]:
        with self._state_lock:
            self._expire_manual_camera_override_locked()
            schedule_active = self._schedule_allows_detection()
            scheduled_pause = bool(
                self._schedule_config.enabled and not schedule_active
            )
            camera_enabled = bool(self.camera_enabled)
            manual_override = bool(self._manual_camera_override)
            auto_capture_allowed = self._auto_capture_allowed_locked(schedule_active)
            camera_active = self._camera_capture_active_locked(schedule_active)
            detection_active = auto_capture_allowed
            return {
                "paused": self.paused,
                "active": detection_active,
                "manual_paused": self.paused,
                "detection_enabled": not self.paused,
                "camera_enabled": camera_enabled,
                "camera_active": camera_active,
                "manual_camera_override": manual_override,
                "manual_camera_enabled": manual_override,
                "auto_capture_allowed": auto_capture_allowed,
                "camera_scheduled_off": bool(
                    camera_enabled
                    and not self.paused
                    and scheduled_pause
                    and not auto_capture_allowed
                    and not manual_override
                ),
                "camera_tv_off": bool(
                    camera_enabled
                    and not self.paused
                    and not self.tv_on
                    and not auto_capture_allowed
                    and not manual_override
                ),
                "tv_on": bool(self.tv_on),
                "schedule_active": schedule_active,
                "schedule_enabled": bool(self._schedule_config.enabled),
                "scheduled_pause": scheduled_pause,
                "effective_paused": not detection_active,
                "detection_active": detection_active,
                "schedule": {
                    "enabled": bool(self._schedule_config.enabled),
                    "active_now": schedule_active,
                    "revision": self._schedule_revision,
                },
            }

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        """Reset temporal state after a camera reconnect."""

        self._reset_tracking_state()
        self._last_tv_probe_ts = None

    def set_tv_on(self, tv_on: bool) -> None:
        self.tv_on = bool(tv_on)

    def _apply_tv_config(self, config: TvDetectionConfig) -> None:
        """Apply a TV detection mode to the current ``tv_on`` state."""

        if self._tv_forced_off:
            self.tv_on = False
        elif config.method == "always_on":
            self.tv_on = True
        elif config.method == "always_off":
            self.tv_on = False
        # In "ip" mode the next active detection step probes immediately.

    def _maybe_reload_tv_config(self, now: float) -> None:
        last = self._last_tv_config_poll_ts
        if (
            last is not None
            and now >= last
            and now - last < self.settings_poll_interval_s
        ):
            return
        self._last_tv_config_poll_ts = now
        try:
            config, revision, _ = self.storage.get_tv_config_state()
        except Exception:
            log.exception("读取电视检测设置失败")
            return
        if revision == self._tv_revision:
            return
        self._tv_config = config or TvDetectionConfig()
        self._tv_revision = revision
        self._apply_tv_config(self._tv_config)
        self._last_tv_probe_ts = None
        log.info(
            "已应用电视检测设置（修订 %s）：%s",
            revision,
            self._tv_config.method,
        )

    def _maybe_probe_tv(self, now: float) -> None:
        if self._tv_forced_off or self._tv_config.method != "ip":
            return
        last = self._last_tv_probe_ts
        if (
            last is not None
            and now >= last
            and now - last < TV_IP_CHECK_INTERVAL_S
        ):
            return
        self._last_tv_probe_ts = now
        ip_address = self._tv_config.ip_address
        try:
            reachable = bool(self._tv_probe(ip_address))
        except Exception:
            log.exception("检测电视 IP 失败：%s", ip_address)
            reachable = False
        changed = reachable != self.tv_on
        self.tv_on = reachable
        if changed:
            log.info(
                "电视 IP 检测：%s %s，电视判定为%s",
                ip_address,
                "可连通" if reachable else "不可达",
                "开启" if reachable else "关闭",
            )

    def _update_fps(self, now: float, fps: float | None) -> None:
        if fps is not None:
            self._fps = float(fps)
        elif self._last_step_ts is not None:
            dt = now - self._last_step_ts
            if 0 < dt < 2.0:
                instant = 1.0 / dt
                self._fps = (
                    instant if self._fps is None else 0.8 * self._fps + 0.2 * instant
                )
        self._last_step_ts = now

    def _write_status(
        self,
        *,
        now: float,
        active_events: tuple[Event, ...] | list[Event] | tuple[()] = (),
        note: str,
        camera_ok: bool = True,
        observation: Observation | None = None,
    ) -> None:
        self.storage.set_status(
            camera_ok=camera_ok,
            tv_on=self.tv_on,
            active_events=active_events,
            fps=round(self._fps, 2) if self._fps is not None else None,
            note=note,
            measurements=(
                observation_measurements(observation)
                if observation is not None
                else None
            ),
        )
        self._last_status_ts = now
        if self._last_purge_ts is None or now - self._last_purge_ts >= self.snapshot_purge_interval_s:
            try:
                self.storage.apply_retention()
            except Exception:
                log.exception("按保留设置清理历史数据失败")
            self._last_purge_ts = now

    def mark_camera_down(self, note: str = "摄像头未连接", *, now: float | None = None) -> None:
        """Record that capture is unavailable and clear temporal state."""

        self._reset_tracking_state()
        self.storage.set_status(
            camera_ok=False,
            tv_on=self.tv_on,
            active_events=(),
            fps=None,
            note=note,
        )
        if now is not None:
            self._last_status_ts = now

    def _maybe_reload_analyzer_settings(self, now: float) -> None:
        if not self._settings_enabled:
            return
        last = self._last_settings_poll_ts
        if (
            last is not None
            and now >= last
            and now - last < self.settings_poll_interval_s
        ):
            return
        self._last_settings_poll_ts = now
        try:
            config, revision, _ = self.storage.get_analyzer_config_state()
        except Exception:
            log.exception("读取管理页面的坐姿阈值失败")
            return
        if revision == self._settings_revision:
            return
        self.analyzer = PostureAnalyzer(config or AnalyzerConfig())
        self._settings_revision = revision
        log.info("已应用管理页面的坐姿阈值（修订 %s）", revision)

    def _maybe_reload_schedule(self, now: float) -> None:
        last = self._last_schedule_poll_ts
        if (
            last is not None
            and now >= last
            and now - last < self.settings_poll_interval_s
        ):
            return
        self._last_schedule_poll_ts = now
        try:
            config, revision, _ = self.storage.get_schedule_config_state()
        except Exception:
            log.exception("读取自动检测时段设置失败")
            return
        if revision == self._schedule_revision:
            return
        self._schedule_config = config or ScheduleConfig()
        self._schedule_revision = revision
        log.info("已应用自动检测时段设置（修订 %s）", revision)

    def _set_scheduled_hold(self, hold: bool) -> None:
        if hold == self._scheduled_hold:
            return
        self._scheduled_hold = bool(hold)
        self._reset_temporal_state()
        log.info(
            "当前不在自动检测时段：摄像头自动关闭并暂停姿态检测"
            if hold
            else "已进入自动检测时段：按电视状态自动开启摄像头并检测"
        )

    def _maybe_refresh_calibration(self, now: float) -> None:
        refresh = getattr(self.perception, "refresh_calibration", None)
        if not callable(refresh):
            return
        last = self._last_calibration_poll_ts
        if (
            last is not None
            and now >= last
            and now - last < self.settings_poll_interval_s
        ):
            return
        self._last_calibration_poll_ts = now
        try:
            refresh()
        except Exception:
            log.exception("热加载管理页面的坐姿基准失败")

    # --------------------------------------------------------------------- step
    def step(
        self,
        frame: Any,
        now: float,
        *,
        fps: float | None = None,
    ) -> StepResult:
        with self._state_lock:
            return self._step_locked(frame, now, fps=fps)

    def _step_locked(
        self,
        frame: Any,
        now: float,
        *,
        fps: float | None = None,
    ) -> StepResult:
        self._maybe_reload_analyzer_settings(now)
        auto_capture_allowed = self._refresh_control_state_locked(now)
        self._maybe_refresh_calibration(now)
        camera_active = self._camera_capture_active_locked()
        if camera_active and self.live_frames is not None:
            self.live_frames.publish(frame, now=now)
        if not camera_active or self.paused or not auto_capture_allowed:
            observation = Observation(timestamp=now, tv_on=self.tv_on)
            analysis = AnalysisResult(
                timestamp=now,
                statuses={
                    event: EventStatus(
                        event=event,
                        active=False,
                        evidence_s=0.0,
                        needed_s=1.0,
                        active_since=None,
                    )
                    for event in EVENT_PRIORITY
                },
            )
            if (
                self._last_status_ts is None
                or now - self._last_status_ts >= self.status_interval_s
            ):
                if self.paused:
                    note = "监测已关闭"
                elif not self.camera_enabled:
                    note = "摄像头已关闭"
                elif self._scheduled_hold:
                    note = (
                        "不在检测时段（手动预览）"
                        if self._manual_camera_override
                        else "不在检测时段（摄像头已关闭）"
                    )
                elif not self.tv_on:
                    note = "电视已关闭"
                else:
                    note = "摄像头已关闭"
                self._write_status(
                    now=now,
                    active_events=(),
                    note=note,
                    camera_ok=camera_active,
                )
            return StepResult(observation=observation, analysis=analysis)
        observation: Observation = self.perception.update(
            frame, now, tv_on=self.tv_on
        )
        analysis = self.analyzer.update(observation)
        self._update_fps(now, fps)

        reminder = self.policy.update(now, analysis.active_events)
        snapshot_saved = False

        if reminder is not None:
            jpeg: bytes | None = None
            try:
                jpeg = encode_snapshot(frame, self.snapshot_quality)
            except Exception:
                log.exception("生成提醒截图失败")
            meta = {
                "active_events": [event.value for event in analysis.active_events],
                "fps": round(self._fps, 2) if self._fps is not None else None,
                "observation": asdict(observation),
            }
            try:
                self.storage.add_reminder(reminder, jpeg, meta=meta)
                snapshot_saved = jpeg is not None
            except Exception:
                log.exception("保存提醒记录失败")
            try:
                self.speaker.speak(reminder.text, event=reminder.event.value)
            except Exception:
                log.exception("提交语音提醒失败")
            log.info(
                "语音提醒：%s（第 %s 次）：%s",
                reminder.event.value,
                reminder.attempt,
                reminder.text,
            )

        if (
            self._last_status_ts is None
            or now - self._last_status_ts >= self.status_interval_s
        ):
            self._write_status(
                now=now,
                active_events=analysis.active_events,
                note="运行中" if self.tv_on else "电视已关闭",
                observation=observation,
            )

        return StepResult(
            observation=observation,
            analysis=analysis,
            reminder=reminder,
            snapshot_saved=snapshot_saved,
        )
