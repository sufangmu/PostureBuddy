"""Local-first TV posture monitor for children.

The package core has no third-party dependencies so the state machine can be
tested without a camera. Install the ``vision`` extra for the MediaPipe
backend. Default voice reminders use pre-generated audio clips bundled with
the package and are played locally with mpv or ffplay.
"""

from .models import (
    EVENT_PRIORITY,
    AnalysisResult,
    AnalyzerConfig,
    AppConfig,
    AudioConfig,
    Event,
    EventRule,
    EventStatus,
    Observation,
    PolicyConfig,
    VideoConfig,
    default_policy_config,
)

__all__ = [
    "AnalysisResult",
    "AnalyzerConfig",
    "AppConfig",
    "AudioConfig",
    "EVENT_PRIORITY",
    "Event",
    "EventRule",
    "EventStatus",
    "Observation",
    "PolicyConfig",
    "VideoConfig",
    "default_policy_config",
]

__version__ = "0.1.0"
