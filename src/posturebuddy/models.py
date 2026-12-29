"""Data types and defaults for the TV posture monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Event(str, Enum):
    """Posture events, in descending reminder priority."""

    TOO_CLOSE = "too_close"
    SIDE_VIEW = "side_view"
    HEAD_TILT = "head_tilt"


EVENT_PRIORITY: tuple[Event, ...] = (
    Event.TOO_CLOSE,
    Event.SIDE_VIEW,
    Event.HEAD_TILT,
)


@dataclass(frozen=True, slots=True)
class Observation:
    """One sampled observation of the child and the TV.

    All angles are in degrees and are expected to be *relative to the
    calibrated neutral pose* (facing the TV, sitting upright). ``None`` means
    "not measured", which is deliberately different from ``False``.

    Sign conventions do not matter for the analyzer because it compares
    absolute values, but head and torso angles must use the same image-plane
    direction so that ``head_roll - torso_roll`` is meaningful.

    ``distance_ratio`` is the estimated distance from the camera relative to
    the calibrated neutral sitting distance: ``1.0`` means the calibrated
    sitting distance (100%), smaller values mean closer to the camera, and
    ``None`` means distance could not be measured.
    """

    timestamp: float
    tv_on: bool = True
    distance_ratio: float | None = None
    face_visible: bool = False
    head_yaw_deg: float | None = None
    head_roll_deg: float | None = None
    head_pitch_deg: float | None = None
    torso_roll_deg: float | None = None
    torso_yaw_deg: float | None = None
    gaze_at_tv: bool | None = None


@dataclass(frozen=True, slots=True)
class EventStatus:
    """Debounced state of a single posture event."""

    event: Event
    active: bool
    evidence_s: float
    needed_s: float
    active_since: float | None

    @property
    def progress(self) -> float:
        if self.active:
            return 1.0
        if self.needed_s <= 0:
            return 1.0
        return min(1.0, max(0.0, self.evidence_s / self.needed_s))


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Analyzer output for one observation."""

    timestamp: float
    statuses: dict[Event, EventStatus]
    newly_active: tuple[Event, ...] = ()
    cleared: tuple[Event, ...] = ()

    @property
    def active_events(self) -> tuple[Event, ...]:
        return tuple(
            event for event in EVENT_PRIORITY if self.statuses[event].active
        )


@dataclass(frozen=True, slots=True)
class AnalyzerConfig:
    """Thresholds for the temporal posture state machine.

    Durations are deliberately longer than a quick movement. Start with the
    defaults, then tune them against recorded, consented clips of your child.
    """

    # Side-view: head yaw (primary) or torso yaw (optional secondary cue).
    side_yaw_enter_deg: float = 32.0
    side_yaw_exit_deg: float = 22.0
    side_use_torso_yaw: bool = True
    side_torso_yaw_enter_deg: float = 35.0
    side_torso_yaw_exit_deg: float = 25.0
    side_enter_s: float = 2.5
    side_exit_s: float = 0.6

    # Head tilt: neck lateral bend (head roll minus torso roll), or absolute
    # head roll when the torso is not available.
    tilt_enter_deg: float = 18.0
    tilt_exit_deg: float = 11.0
    tilt_use_relative_to_torso: bool = True
    tilt_enter_s: float = 2.5
    tilt_exit_s: float = 0.5

    # Too close to the camera. ``distance_ratio`` 1.0 is the calibrated
    # sitting distance (100%); a distance below the enter percent and held for
    # ``distance_enter_s`` triggers the "太近了" reminder. It clears once the
    # distance rises to the exit percent for ``distance_exit_s``.
    distance_enter_percent: float = 70.0
    distance_exit_percent: float = 80.0
    distance_enter_s: float = 2.0
    distance_exit_s: float = 1.0

    # Robustness against dropped frames / occlusions.
    gap_tolerance_s: float = 0.8
    max_step_s: float = 1.5


@dataclass(frozen=True, slots=True)
class EventRule:
    """Reminder policy for one event."""

    messages: tuple[str, ...]
    cooldown_s: float = 20.0
    repeat_interval_s: float = 25.0
    max_reminders: int = 3


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """Global and per-event reminder policy."""

    global_cooldown_s: float = 12.0
    rules: dict[Event, EventRule] = field(default_factory=dict)


def default_policy_config() -> PolicyConfig:
    """Gentle, non-nagging defaults; all texts can be changed in config."""

    return PolicyConfig(
        global_cooldown_s=12.0,
        rules={
            Event.TOO_CLOSE: EventRule(
                messages=("宝贝，坐远一点看。",),
                cooldown_s=20.0,
                repeat_interval_s=25.0,
                max_reminders=3,
            ),
            Event.SIDE_VIEW: EventRule(
                messages=("宝贝：眼睛正过来看。",),
                cooldown_s=20.0,
                repeat_interval_s=25.0,
                max_reminders=3,
            ),
            Event.HEAD_TILT: EventRule(
                messages=("宝贝：眼睛正过来看。",),
                cooldown_s=20.0,
                repeat_interval_s=25.0,
                max_reminders=3,
            ),
        },
    )


@dataclass(frozen=True, slots=True)
class VideoConfig:
    """Capture and model settings for the optional MediaPipe backend."""

    camera: int | str = 0
    width: int = 1280
    height: int = 720
    camera_fps: int = 30
    process_fps: float = 6.0
    face_fps: float = 3.0
    pose_fps: float = 3.0
    model_dir: str = "models"
    face_model: str = "face_landmarker.task"
    pose_model: str = "pose_landmarker_lite.task"
    face_detection_model: str = "face_detection_yunet_2023mar.onnx"
    face_recognition_model: str = "face_recognition_sface_2021dec.onnx"
    faces_file: str = "data/faces.json"
    face_match_threshold: float = 0.40
    face_detect_score_threshold: float = 0.60
    calibration_file: str = "calibration.json"
    # Normalized [x0, y0, x1, y1] of the child's face area, used as the crop
    # sent to the face landmarker. The pose landmarker still sees the full frame.
    face_roi: tuple[float, float, float, float] = (0.10, 0.08, 0.90, 1.00)
    # The face ROI crop is resized to this width before MediaPipe FaceLandmarker
    # runs (both downscale large crops and upscale very small ones). 640 keeps
    # landmark precision while running much faster than full-resolution crops.
    face_input_width: int = 640
    pose_stale_s: float = 1.0
    face_stale_s: float = 0.6


@dataclass(frozen=True, slots=True)
class RetentionConfig:
    """How long reminder history is kept and the maximum number of rows.

    The settings are stored in SQLite and applied when saved and while the
    monitor runs. Pruning removes oldest reminder rows (and their snapshot
    files) beyond the configured age or record limit.
    """

    history_retention_days: int = 30
    max_reminder_records: int = 2000


@dataclass(frozen=True, slots=True)
class PromptConfig:
    """Selected reminder prompt source for each event category.

    Each value is either ``"default"`` (built-in pre-generated voice prompts) or
    ``"custom"`` (a locally recorded audio clip managed on the settings page).
    The two categories match the default phrases: distance-too-close prompts
    and the shared side-view/head-tilt posture prompt.
    """

    too_close: str = "default"
    posture: str = "default"


@dataclass(frozen=True, slots=True)
class SchedulePeriod:
    """One local-time detection window, optionally limited to weekdays.

    ``start`` and ``end`` are ``HH:MM`` (24-hour local time). ``days`` uses
    ISO weekday numbers: Monday=1 .. Sunday=7. If ``end < start`` the window
    spans midnight (for example 22:00–07:00 on Monday ends Tuesday morning).
    """

    start: str = "08:00"
    end: str = "21:00"
    days: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    """Optional automatic detection periods for monitoring.

    When disabled, monitoring follows the manual on/off switch only. When
    enabled, posture detection/reminders only run inside the configured local
    time periods; outside them the engine behaves like a paused monitor
    (preview stays available).
    """

    enabled: bool = False
    periods: tuple[SchedulePeriod, ...] = (SchedulePeriod(),)


@dataclass(frozen=True, slots=True)
class TvDetectionConfig:
    """How the monitor decides whether the TV is on.

    ``method`` is ``always_on`` (default), ``always_off`` (test mode) or
    ``ip``. In ``ip`` mode the monitor checks ``ip_address`` during active
    detection periods every five minutes; reachable means TV on.
    """

    method: str = "always_on"
    ip_address: str = "192.168.0.111"


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Voice reminders use bundled pre-generated clips and local playback.

    There are no runtime voice-generation options; kept as an empty settings
    holder for compatibility with application configuration.
    """


@dataclass(frozen=True, slots=True)
class AppConfig:
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    policy: PolicyConfig = field(default_factory=default_policy_config)
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
