"""MediaPipe face/pose backend and neutral-pose calibration.

The analyzer only sees :class:`~posturebuddy.models.Observation` objects. This
module hides the CV details:

* face landmarks -> head yaw / pitch / roll (from the facial transformation
  matrix, with an eye-line fallback for roll),
* pose landmarks -> torso roll (shoulder line in the image) and torso yaw
  (shoulder line in world landmarks),
* face landmark width -> an estimated distance relative to the calibrated
  sitting pose (1.0 = calibrated distance; smaller = closer),
* a calibration file stores median angle offsets and the neutral face width
  from a sitting pose so that a straight, front-facing child measures close to
  zero degrees and the calibrated distance is 100%.

Set ``no_face``/low visibility? Missing measurements are returned as ``None``
so the temporal analyzer can distinguish "not measured" from "normal".
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .faces import FaceLibrary, FaceMatchConfig, normalize_embedding, validate_face_name
from .models import Observation, VideoConfig

log = logging.getLogger(__name__)

# MediaPipe pose indices.
_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24
_BODY_POINTS = (_LEFT_SHOULDER, _RIGHT_SHOULDER, _LEFT_HIP, _RIGHT_HIP)

# MediaPipe face-mesh indices used for the fallback eye-line roll estimate.
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263
# Face-mesh cheek points used to measure apparent face width (distance cue).
_LEFT_FACE_EDGE = 234
_RIGHT_FACE_EDGE = 454

# Admin-page baseline capture bounds.
DEFAULT_CAPTURE_SECONDS = 4.0
MIN_CAPTURE_SECONDS = 1.0
MAX_CAPTURE_SECONDS = 10.0
_CAPTURE_STALL_GRACE_S = 5.0

# Admin-page face enrollment bounds.
DEFAULT_FACE_ENROLL_SECONDS = 2.0
MIN_FACE_ENROLL_SECONDS = 1.0
MAX_FACE_ENROLL_SECONDS = 5.0
MIN_FACE_ENROLL_SAMPLES = 3
_FACE_ENROLL_STALL_GRACE_S = 5.0

# Baseline angle offsets accepted for each calibration field (degrees).
_CALIBRATION_ANGLE_LIMITS: tuple[tuple[str, float, str], ...] = (
    ("head_yaw_offset_deg", 90.0, "头部水平角零基准"),
    ("head_roll_offset_deg", 60.0, "头部侧倾角零基准"),
    ("head_pitch_offset_deg", 45.0, "头部俯仰角零基准"),
    ("torso_roll_offset_deg", 60.0, "躯干侧倾角零基准"),
    ("torso_yaw_offset_deg", 90.0, "躯干水平角零基准"),
)


class CaptureInProgressError(RuntimeError):
    """A neutral-pose capture is already running or another capture is busy."""


class FaceEnrollInProgressError(RuntimeError):
    """Face enrollment is already running or another capture is busy."""


@dataclass(frozen=True, slots=True)
class RawMeasurement:
    """Uncalibrated measurement from one frame."""

    face_visible: bool = False
    head_yaw_deg: float | None = None
    head_roll_deg: float | None = None
    head_pitch_deg: float | None = None
    torso_roll_deg: float | None = None
    torso_yaw_deg: float | None = None
    face_width_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class _FaceInfo:
    visible: bool
    yaw_deg: float | None = None
    roll_deg: float | None = None
    pitch_deg: float | None = None
    width_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class _PoseInfo:
    detected: bool
    torso_roll_deg: float | None = None
    torso_yaw_deg: float | None = None


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(float(v) for v in values))


@dataclass(frozen=True, slots=True)
class Calibration:
    """Neutral-pose offsets and the sitting-distance face width baseline.

    ``face_width_ratio`` is the calibrated face width as a fraction of the
    full frame width. It lets the monitor express distance relative to the
    calibrated sitting position (1.0 = 100%). Version 1 calibration files did
    not record it, so they load with ``None`` and need to be recalibrated for
    distance reminders.
    """

    head_yaw_offset_deg: float = 0.0
    head_roll_offset_deg: float = 0.0
    head_pitch_offset_deg: float = 0.0
    torso_roll_offset_deg: float = 0.0
    torso_yaw_offset_deg: float = 0.0
    face_width_ratio: float | None = None
    created_at: float | None = None
    samples: int = 0

    def __post_init__(self) -> None:
        for name, limit, label in _CALIBRATION_ANGLE_LIMITS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{label}必须是有效数字")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{label}必须是有限数字")
            if abs(number) > limit:
                raise ValueError(f"{label}超出 ±{limit:g}° 范围")
        if self.face_width_ratio is not None:
            ratio = self.face_width_ratio
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise ValueError("距离基准无效：人脸宽度基准必须是数字")
            number = float(ratio)
            if not math.isfinite(number) or number <= 0 or number > 1:
                raise ValueError("距离基准无效：人脸宽度基准必须在 0 到 1 之间")
        if self.created_at is not None:
            created = float(self.created_at)
            if not math.isfinite(created):
                raise ValueError("校准时间无效")
        if isinstance(self.samples, bool) or int(self.samples) < 0:
            raise ValueError("校准样本数无效")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "created_at": self.created_at,
            "samples": self.samples,
            "head_yaw_offset_deg": self.head_yaw_offset_deg,
            "head_roll_offset_deg": self.head_roll_offset_deg,
            "head_pitch_offset_deg": self.head_pitch_offset_deg,
            "torso_roll_offset_deg": self.torso_roll_offset_deg,
            "torso_yaw_offset_deg": self.torso_yaw_offset_deg,
            "face_width_ratio": self.face_width_ratio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        version = int(data.get("version", 1))
        if version not in (1, 2):
            raise ValueError(f"不支持的校准文件版本：{version}")
        face_width_ratio: float | None = None
        if version >= 2 and data.get("face_width_ratio") is not None:
            face_width_ratio = data["face_width_ratio"]
        return cls(
            head_yaw_offset_deg=float(data.get("head_yaw_offset_deg", 0.0)),
            head_roll_offset_deg=float(data.get("head_roll_offset_deg", 0.0)),
            head_pitch_offset_deg=float(data.get("head_pitch_offset_deg", 0.0)),
            torso_roll_offset_deg=float(data.get("torso_roll_offset_deg", 0.0)),
            torso_yaw_offset_deg=float(data.get("torso_yaw_offset_deg", 0.0)),
            face_width_ratio=face_width_ratio,
            created_at=(
                float(data["created_at"])
                if data.get("created_at") is not None
                else None
            ),
            samples=int(data.get("samples", 0)),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Calibration | None":
        file_path = Path(path)
        if not file_path.is_file():
            return None
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("校准文件格式无效")
        return cls.from_dict(data)

    def save(self, path: str | os.PathLike[str]) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = file_path.with_name(file_path.name + ".tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, file_path)
        return file_path

    @classmethod
    def from_samples(cls, samples: Sequence[RawMeasurement]) -> "Calibration":
        if not samples:
            raise ValueError("没有可用的校准样本，请让被监控者坐正并正对摄像头后重试")

        def collect(name: str) -> list[float]:
            return [
                float(value)
                for sample in samples
                if (value := getattr(sample, name)) is not None
            ]

        yaws = collect("head_yaw_deg")
        rolls = collect("head_roll_deg")
        if len(yaws) < 3 or len(rolls) < 3:
            raise ValueError(
                "有效人脸样本不足（至少需要 3 帧清晰人脸），请正对摄像头并保证光线充足"
            )
        pitches = collect("head_pitch_deg")
        torso_rolls = collect("torso_roll_deg")
        torso_yaws = collect("torso_yaw_deg")
        widths = [
            float(value)
            for sample in samples
            if (value := getattr(sample, "face_width_ratio", None)) is not None
            and math.isfinite(float(value))
            and float(value) > 0
        ]
        if len(widths) < 3:
            raise ValueError(
                "有效人脸宽度样本不足（至少需要 3 帧完整人脸），请正对摄像头并保证脸部完整可见后重试"
            )
        if not torso_rolls or not torso_yaws:
            log.warning("校准样本中缺少躯干角度，躯干偏移将设为 0")
        return cls(
            head_yaw_offset_deg=_median(yaws),
            head_roll_offset_deg=_median(rolls),
            head_pitch_offset_deg=_median(pitches) if pitches else 0.0,
            torso_roll_offset_deg=_median(torso_rolls) if torso_rolls else 0.0,
            torso_yaw_offset_deg=_median(torso_yaws) if torso_yaws else 0.0,
            face_width_ratio=_median(widths),
            created_at=time.time(),
            samples=len(yaws),
        )


def rotation_matrix_to_euler_deg(
    matrix: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(yaw, pitch, roll)`` in degrees for a face pose matrix.

    The rotation is decomposed as ``Rz(roll) * Ry(yaw) * Rx(pitch)``, which
    matches the MediaPipe facial transformation matrix convention. The yaw
    range of interest (head turns around 30 degrees) is far from gimbal lock.
    """

    arr = np.asarray(matrix, dtype=float)
    if arr.size == 16:
        arr = arr.reshape(4, 4)[:3, :3]
    elif arr.size == 9:
        arr = arr.reshape(3, 3)
    else:
        raise ValueError(f"无法识别的姿态矩阵大小：{arr.size}")
    r = arr
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -float(r[2, 0])))))
    pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return yaw, pitch, roll


def line_roll_deg(a: Any, b: Any, width: float, height: float) -> float:
    """Angle of the line ``a -> b`` in image pixels, positive counter-clockwise.

    Normalized landmark coordinates are scaled by ``width`` and ``height`` so
    the result is a true visual angle even when the image is not square.
    ``a`` should be the left point in the image and ``b`` the right point.
    """

    dx = (float(b.x) - float(a.x)) * float(width)
    dy = (float(b.y) - float(a.y)) * float(height)
    return math.degrees(math.atan2(-dy, dx))


def torso_yaw_from_world(world_left: Any, world_right: Any) -> float | None:
    """Torso yaw from the shoulder line in MediaPipe world landmarks."""

    dx = float(world_left.x) - float(world_right.x)
    dz = float(world_left.z) - float(world_right.z)
    if math.hypot(dx, dz) < 0.05:
        return None
    return math.degrees(math.atan2(dz, dx))


def _visibility(landmark: Any) -> float:
    value = getattr(landmark, "visibility", None)
    if value is None:
        return 1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def face_width_ratio(
    landmarks: Sequence[Any],
    roi_width: float,
    roi_height: float,
    frame_width: float,
) -> float | None:
    """Apparent face width as a fraction of the full frame width.

    ``landmarks`` are MediaPipe face-mesh points normalized to the crop, so
    they are scaled back with the original crop dimensions before dividing by
    the full frame width. This makes the ratio resolution/upscale invariant.
    """

    if len(landmarks) <= max(_LEFT_FACE_EDGE, _RIGHT_FACE_EDGE):
        return None
    if roi_width <= 0 or roi_height <= 0 or frame_width <= 0:
        return None
    left = landmarks[_LEFT_FACE_EDGE]
    right = landmarks[_RIGHT_FACE_EDGE]
    try:
        dx = (float(right.x) - float(left.x)) * float(roi_width)
        dy = (float(right.y) - float(left.y)) * float(roi_height)
        pixels = math.hypot(dx, dy)
        ratio = pixels / float(frame_width)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    return ratio


def _pose_torso_roll(landmarks: Sequence[Any], width: float, height: float) -> float | None:
    if len(landmarks) <= max(_LEFT_SHOULDER, _RIGHT_SHOULDER):
        return None
    left = landmarks[_LEFT_SHOULDER]
    right = landmarks[_RIGHT_SHOULDER]
    if _visibility(left) < 0.5 or _visibility(right) < 0.5:
        return None
    if abs(float(left.x) - float(right.x)) < 0.03:
        return None
    # Left shoulder appears on the right side of a selfie frame; use the
    # image-left-to-right vector (right shoulder -> left shoulder) so the sign
    # matches the face eye-line roll estimate.
    return line_roll_deg(right, left, width, height)


class Perception:
    """Load MediaPipe models and turn BGR frames into Observations."""

    def __init__(
        self,
        config: VideoConfig | None = None,
        calibration: Calibration | None = None,
        *,
        log_calibration: bool = True,
    ) -> None:
        self.config = config or VideoConfig()
        x0, y0, x1, y1 = (float(v) for v in self.config.face_roi)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"无效的 face_roi：{self.config.face_roi}")
        self._face_roi = (x0, y0, x1, y1)
        self._calibration_path = Path(self.config.calibration_file)
        self._calibration_mtime_ns = self._file_mtime_ns(self._calibration_path)
        self._calibration_reload_enabled = calibration is None
        self._calibration_lock = threading.RLock()
        self._capture_lock = threading.RLock()
        self._capture: dict[str, Any] | None = None
        self._face_enroll: dict[str, Any] | None = None
        for label, threshold in (
            ("face_match_threshold", self.config.face_match_threshold),
            ("face_detect_score_threshold", self.config.face_detect_score_threshold),
        ):
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
                or not (0.0 < float(threshold) <= 1.0)
            ):
                raise ValueError(f"{label} 必须在 0 到 1 之间")
        if not str(self.config.faces_file).strip():
            raise ValueError("faces_file 不能为空")

        if calibration is None:
            cal_path = self._calibration_path
            loaded: Calibration | None = None
            try:
                loaded = Calibration.load(cal_path)
            except Exception as exc:
                log.warning("读取校准文件失败（%s）：%s；使用零基准", cal_path, exc)
            if loaded is None:
                if log_calibration:
                    log.warning(
                        "未找到校准文件 %s，将使用零基准；距离太近提醒在完成坐姿基准采集前不会生效",
                        cal_path,
                    )
                loaded = Calibration()
            elif loaded.face_width_ratio is None and log_calibration:
                log.warning(
                    "校准文件 %s 缺少人脸宽度基准（旧版本）；距离太近提醒在重新采集坐姿基准前不会生效",
                    cal_path,
                )
            calibration = loaded
        self.calibration = calibration

        model_dir = Path(self.config.model_dir)
        face_path = model_dir / self.config.face_model
        pose_path = model_dir / self.config.pose_model
        detect_path = model_dir / self.config.face_detection_model
        recognize_path = model_dir / self.config.face_recognition_model
        for label, path in (
            ("人脸模型文件", face_path),
            ("姿态模型文件", pose_path),
            ("人脸检测模型文件", detect_path),
            ("人脸识别模型文件", recognize_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"找不到{label}：{path}")

        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "缺少视觉依赖，请先安装：pip install -e '.[vision]'"
            ) from exc

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._mp_python = mp_python

        face_options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        pose_options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._face = vision.FaceLandmarker.create_from_options(face_options)
        try:
            self._pose = vision.PoseLandmarker.create_from_options(pose_options)
        except Exception:
            self._face.close()
            raise
        try:
            self._face_library = FaceLibrary(self.config.faces_file)
            self._face_detector = cv2.FaceDetectorYN.create(
                str(detect_path),
                "",
                (320, 320),
                float(self.config.face_detect_score_threshold),
                0.3,
                5000,
            )
            self._face_recognizer = cv2.FaceRecognizerSF.create(
                str(recognize_path), ""
            )
        except Exception:
            for component in (self._face, self._pose):
                try:
                    component.close()
                except Exception:
                    pass
            raise

        self._pose_info: _PoseInfo | None = None
        self._pose_ts: float | None = None
        self._next_pose_ts: float | None = None
        self._pose_key: Any = None
        self._face_info: _FaceInfo | None = None
        self._face_ts: float | None = None
        self._next_face_ts: float | None = None
        self._face_key: Any = None
        self._closed = False

    def __enter__(self) -> "Perception":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for component in (getattr(self, "_face", None), getattr(self, "_pose", None)):
            if component is not None:
                try:
                    component.close()
                except Exception:  # pragma: no cover - native cleanup
                    log.debug("关闭 MediaPipe 组件时出错", exc_info=True)

    def reset(self) -> None:
        """Forget cached face/pose results (e.g. after a camera reconnect)."""

        self._pose_info = None
        self._pose_ts = None
        self._next_pose_ts = None
        self._pose_key = None
        self._face_info = None
        self._face_ts = None
        self._next_face_ts = None
        self._face_key = None

    # ------------------------------------------------------- runtime baseline
    @staticmethod
    def _file_mtime_ns(path: Path) -> int | None:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def refresh_calibration(self, now: float | None = None) -> bool:
        """Hot-reload the calibration file after an admin-page edit."""

        if not getattr(self, "_calibration_reload_enabled", False):
            return False
        path = getattr(self, "_calibration_path", None)
        if path is None:
            return False
        mtime_ns = self._file_mtime_ns(path)
        if mtime_ns is None:
            # The calibration file was removed (for example by "clear all
            # data"): hot-reload the neutral defaults so the running monitor
            # does not keep using the deleted baseline.
            if getattr(self, "_calibration_mtime_ns", None) is not None:
                with self._calibration_lock:
                    self.calibration = Calibration()
                    self._calibration_mtime_ns = None
                log.info(
                    "校准文件已删除，已热加载为零角度基准且停用距离基准（%s）",
                    path,
                )
                return True
            return False
        if mtime_ns == getattr(self, "_calibration_mtime_ns", None):
            return False
        try:
            loaded = Calibration.load(path)
        except Exception as exc:
            self._calibration_mtime_ns = mtime_ns
            log.warning("重新加载校准文件失败（%s）：%s；继续使用原基准", path, exc)
            return False
        if loaded is None:
            return False
        with self._calibration_lock:
            self.calibration = loaded
            self._calibration_mtime_ns = mtime_ns
        log.info(
            "已热加载管理页面保存的坐姿基准（%s；距离基准%s）",
            path,
            f" {loaded.face_width_ratio:.4f}" if loaded.face_width_ratio is not None else "未启用",
        )
        return True

    def _capture_public_status_locked(
        self, state: dict[str, Any] | None, now: float
    ) -> dict[str, Any]:
        if state is None:
            return {
                "available": True,
                "active": False,
                "finished": False,
                "ok": None,
                "error": None,
                "duration_s": DEFAULT_CAPTURE_SECONDS,
                "elapsed_s": 0.0,
                "progress": 0.0,
                "samples": 0,
                "face_samples": 0,
                "started_at": None,
                "finished_at": None,
            }
        if state["active"] and now > state["deadline"] + _CAPTURE_STALL_GRACE_S:
            state["active"] = False
            state["finished"] = True
            state["ok"] = False
            state["error"] = "采集期间没有收到足够的摄像头画面，请检查摄像头后重试"
            state["finished_at"] = time.time()
            state["raw"] = []
        duration = float(state["duration_s"])
        elapsed = (
            duration
            if state["finished"]
            else max(0.0, min(duration, now - float(state["started"])))
        )
        progress = 1.0 if state["finished"] else max(0.0, min(1.0, elapsed / duration))
        return {
            "available": True,
            "active": bool(state["active"]),
            "finished": bool(state["finished"]),
            "ok": state["ok"],
            "error": state["error"],
            "duration_s": duration,
            "elapsed_s": round(elapsed, 2),
            "progress": round(progress, 3),
            "samples": int(state["total"]),
            "face_samples": int(state["face_samples"]),
            "started_at": state["started_at"],
            "finished_at": state["finished_at"],
        }

    def _face_enroll_public_status_locked(
        self, state: dict[str, Any] | None, now: float
    ) -> dict[str, Any]:
        if state is None:
            return {
                "available": True,
                "active": False,
                "finished": False,
                "ok": None,
                "error": None,
                "duration_s": DEFAULT_FACE_ENROLL_SECONDS,
                "elapsed_s": 0.0,
                "progress": 0.0,
                "name": "",
                "frames": 0,
                "valid_samples": 0,
                "required_samples": MIN_FACE_ENROLL_SAMPLES,
                "started_at": None,
                "finished_at": None,
            }
        if state["active"] and now > state["deadline"] + _FACE_ENROLL_STALL_GRACE_S:
            state["active"] = False
            state["finished"] = True
            state["ok"] = False
            state["error"] = "录入期间没有收到足够的摄像头画面，请检查摄像头后重试"
            state["finished_at"] = time.time()
            state["embeddings"] = []
        duration = float(state["duration_s"])
        elapsed = (
            duration
            if state["finished"]
            else max(0.0, min(duration, now - float(state["started"])))
        )
        progress = (
            1.0
            if state["finished"]
            else max(0.0, min(1.0, elapsed / duration))
        )
        return {
            "available": True,
            "active": bool(state["active"]),
            "finished": bool(state["finished"]),
            "ok": state["ok"],
            "error": state["error"],
            "duration_s": duration,
            "elapsed_s": round(elapsed, 2),
            "progress": round(progress, 3),
            "name": state["name"],
            "frames": int(state["total"]),
            "valid_samples": len(state["embeddings"]),
            "required_samples": MIN_FACE_ENROLL_SAMPLES,
            "started_at": state["started_at"],
            "finished_at": state["finished_at"],
        }

    def start_face_enroll(
        self,
        name: str,
        duration_s: float = DEFAULT_FACE_ENROLL_SECONDS,
    ) -> dict[str, Any]:
        """Start collecting one child's SFace template from following frames."""

        clean_name = validate_face_name(name)
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise ValueError("录入时长必须是数字")
        duration = float(duration_s)
        if not math.isfinite(duration):
            raise ValueError("录入时长必须是有限数字")
        if (
            duration < MIN_FACE_ENROLL_SECONDS
            or duration > MAX_FACE_ENROLL_SECONDS
        ):
            raise ValueError(
                f"录入时长需在 {MIN_FACE_ENROLL_SECONDS:g} 到 {MAX_FACE_ENROLL_SECONDS:g} 秒之间"
            )
        now = time.monotonic()
        with self._capture_lock:
            capture_status = self._capture_public_status_locked(
                self._capture, now
            )
            if capture_status["active"]:
                raise FaceEnrollInProgressError(
                    "正在进行坐姿基准采集，请等待完成后再录入人脸"
                )
            if self._face_enroll is not None:
                current = self._face_enroll_public_status_locked(
                    self._face_enroll, now
                )
                if current["active"]:
                    raise FaceEnrollInProgressError(
                        "已有人脸录入正在进行，请等待完成"
                    )
            self._face_enroll = {
                "active": True,
                "finished": False,
                "ok": None,
                "error": None,
                "duration_s": duration,
                "started": now,
                "deadline": now + duration,
                "started_at": time.time(),
                "finished_at": None,
                "name": clean_name,
                "embeddings": [],
                "total": 0,
            }
            log.info(
                "管理页面开始录入人脸：%s（%.1f 秒）", clean_name, duration
            )
            return self._face_enroll_public_status_locked(
                self._face_enroll, now
            )

    def face_enroll_status(self) -> dict[str, Any]:
        now = time.monotonic()
        lock = getattr(self, "_capture_lock", None)
        if lock is None:
            return self._face_enroll_public_status_locked(None, now)
        with lock:
            return self._face_enroll_public_status_locked(
                getattr(self, "_face_enroll", None), now
            )

    def _record_face_enroll(self, frame_bgr: np.ndarray, now: float) -> None:
        lock = getattr(self, "_capture_lock", None)
        if lock is None:
            return
        with lock:
            state = getattr(self, "_face_enroll", None)
            if state is None or not state["active"]:
                return
            try:
                faces = self._detect_all_faces(frame_bgr)
            except Exception:
                log.exception("人脸录入检测失败")
                state.update(
                    active=False,
                    finished=True,
                    ok=False,
                    error="人脸录入处理失败，请重试",
                    finished_at=time.time(),
                )
                state["embeddings"] = []
                return
            if len(faces) > 1:
                state.update(
                    active=False,
                    finished=True,
                    ok=False,
                    error="画面中出现多张人脸，仅孩子一人在画面中时才能录入",
                    finished_at=time.time(),
                )
                state["embeddings"] = []
                log.warning("人脸录入中止：画面中出现多张人脸")
                return
            if len(faces) == 1:
                try:
                    embedding = self._face_embedding(frame_bgr, faces[0])
                    state["embeddings"].append(embedding)
                    state["total"] += 1
                except Exception:
                    log.exception("提取人脸特征失败，跳过本帧")
            if now < state["deadline"]:
                return
            embeddings = list(state["embeddings"])
            state["active"] = False
            state["finished"] = True
            state["finished_at"] = time.time()
            state["embeddings"] = []
            if len(embeddings) < MIN_FACE_ENROLL_SAMPLES:
                state["ok"] = False
                state["error"] = (
                    f"有效人脸样本不足（至少需要 {MIN_FACE_ENROLL_SAMPLES} 帧清晰人脸），"
                    "请正对摄像头并保证光线充足"
                )
                log.warning("人脸录入失败：%s", state["error"])
                return
            try:
                mean_embedding = np.mean(
                    np.stack(embeddings, axis=0), axis=0
                ).astype(np.float32)
                person, replaced = self._face_library.enroll(
                    state["name"], mean_embedding
                )
                state["ok"] = True
                state["error"] = None
                log.info(
                    "人脸录入完成：%s（%s 帧有效样本，%s，筛选已开启）",
                    person.name,
                    len(embeddings),
                    "已更新同名模板" if replaced else "已新增",
                )
            except Exception as exc:
                state["ok"] = False
                state["error"] = str(exc) or "保存人脸模板失败"
                log.warning("保存人脸模板失败：%s", exc)

    def start_capture(self, duration_s: float = DEFAULT_CAPTURE_SECONDS) -> dict[str, Any]:
        """Start collecting neutral-pose samples from subsequent update() calls."""

        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise ValueError("采集时长必须是数字")
        duration = float(duration_s)
        if not math.isfinite(duration):
            raise ValueError("采集时长必须是有限数字")
        if duration < MIN_CAPTURE_SECONDS or duration > MAX_CAPTURE_SECONDS:
            raise ValueError(
                f"采集时长需在 {MIN_CAPTURE_SECONDS:g} 到 {MAX_CAPTURE_SECONDS:g} 秒之间"
            )
        now = time.monotonic()
        with self._capture_lock:
            face_status = self._face_enroll_public_status_locked(
                self._face_enroll, now
            )
            if face_status["active"]:
                raise CaptureInProgressError(
                    "正在进行人脸录入，请等待完成后再采集坐姿基准"
                )
            if self._capture is not None:
                current = self._capture_public_status_locked(self._capture, now)
                if current["active"]:
                    raise CaptureInProgressError("已有基准采集正在进行，请等待完成")
            self._capture = {
                "active": True,
                "finished": False,
                "ok": None,
                "error": None,
                "duration_s": duration,
                "started": now,
                "deadline": now + duration,
                "started_at": time.time(),
                "finished_at": None,
                "raw": [],
                "total": 0,
                "face_samples": 0,
            }
            log.info("管理页面开始采集坐姿基准：%.1f 秒", duration)
            return self._capture_public_status_locked(self._capture, now)

    def capture_status(self) -> dict[str, Any]:
        now = time.monotonic()
        lock = getattr(self, "_capture_lock", None)
        if lock is None:
            return self._capture_public_status_locked(None, now)
        with lock:
            return self._capture_public_status_locked(
                getattr(self, "_capture", None), now
            )

    def _record_capture(self, raw: RawMeasurement, now: float) -> None:
        lock = getattr(self, "_capture_lock", None)
        if lock is None:
            return
        with lock:
            state = getattr(self, "_capture", None)
            if state is None or not state["active"]:
                return
            state["raw"].append(raw)
            state["total"] += 1
            if raw.face_visible:
                state["face_samples"] += 1
            if now < state["deadline"]:
                return
            state["active"] = False
            samples = list(state["raw"])
            state["raw"] = []
            try:
                calibration = Calibration.from_samples(samples)
                path = getattr(self, "_calibration_path", None)
                if path is None:
                    raise RuntimeError("校准文件路径不可用")
                calibration.save(path)
                with self._calibration_lock:
                    self.calibration = calibration
                    self._calibration_mtime_ns = self._file_mtime_ns(path)
                state.update(finished=True, ok=True, error=None, finished_at=time.time())
                log.info(
                    "管理页面基准采集完成：%s 帧人脸样本，距离基准 %s",
                    calibration.samples,
                    (
                        f"{calibration.face_width_ratio:.4f}"
                        if calibration.face_width_ratio is not None
                        else "未启用"
                    ),
                )
            except Exception as exc:
                state.update(
                    finished=True,
                    ok=False,
                    error=str(exc) or "基准采集失败",
                    finished_at=time.time(),
                )
                log.warning("管理页面基准采集失败：%s", exc)

    # ------------------------------------------------------------------ helpers
    def _roi_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self._face_roi
        left = max(0, min(width - 1, int(round(x0 * width))))
        top = max(0, min(height - 1, int(round(y0 * height))))
        right = max(left + 1, min(width, int(round(x1 * width))))
        bottom = max(top + 1, min(height, int(round(y1 * height))))
        return left, top, right, bottom

    def _make_image(self, rgb: np.ndarray) -> Any:
        return self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )

    def _detect_all_faces(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        """Run YuNet on the full frame and return detections above threshold."""

        if frame_bgr is None:
            return []
        height, width = frame_bgr.shape[:2]
        if height <= 0 or width <= 0:
            return []
        self._face_detector.setInputSize((int(width), int(height)))
        _, faces = self._face_detector.detect(frame_bgr)
        if faces is None:
            return []
        array = np.asarray(faces, dtype=np.float32)
        if array.size == 0:
            return []
        if array.ndim == 1:
            array = array.reshape(1, -1)
        threshold = float(self.config.face_detect_score_threshold)
        return [row for row in array if float(row[-1]) >= threshold]

    def _face_embedding(self, frame_bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self._face_recognizer.alignCrop(
            frame_bgr, np.asarray(face, dtype=np.float32)
        )
        feature = self._face_recognizer.feature(aligned)
        return normalize_embedding(feature)

    def _face_center_in_roi(
        self, face: np.ndarray, width: int, height: int
    ) -> bool:
        if face.size < 4 or width <= 0 or height <= 0:
            return False
        x, y, w, h = (float(v) for v in face[:4])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            return False
        x0, y0, x1, y1 = self._face_roi
        cx = (x + w / 2.0) / float(width)
        cy = (y + h / 2.0) / float(height)
        return x0 <= cx <= x1 and y0 <= cy <= y1

    def _match_crop_bounds(
        self, face: np.ndarray, width: int, height: int
    ) -> tuple[int, int, int, int]:
        """Expanded upper-body crop around a matched child's face box."""

        x, y, w, h = (float(v) for v in face[:4])
        cx = x + w / 2.0
        half_width = max(w * 1.15, float(width) * 0.12)
        left = max(0, min(width - 1, int(math.floor(cx - half_width))))
        right = max(left + 1, min(width, int(math.ceil(cx + half_width))))
        top = max(0, min(height - 1, int(math.floor(y - h * 0.35))))
        bottom = max(top + 1, min(height, int(math.ceil(y + h * 2.30))))
        return left, top, right, bottom

    def _detect_face(
        self,
        frame_bgr: np.ndarray,
        crop_bounds: tuple[int, int, int, int] | None = None,
    ) -> _FaceInfo:
        height, width = frame_bgr.shape[:2]
        if crop_bounds is None:
            left, top, right, bottom = self._roi_bounds(width, height)
        else:
            left, top, right, bottom = crop_bounds
            left = max(0, min(width - 1, int(left)))
            top = max(0, min(height - 1, int(top)))
            right = max(left + 1, min(width, int(right)))
            bottom = max(top + 1, min(height, int(bottom)))
        crop = frame_bgr[top:bottom, left:right]
        if crop.size == 0:
            return _FaceInfo(False)
        orig_crop_h, orig_crop_w = crop.shape[:2]

        crop_h, crop_w = crop.shape[:2]
        target_width = max(64, int(self.config.face_input_width))
        if crop_w != target_width:
            scale = float(target_width) / float(crop_w)
            new_size = (
                target_width,
                max(1, int(round(crop_h * scale))),
            )
            interpolation = (
                self._cv2.INTER_AREA
                if target_width < crop_w
                else self._cv2.INTER_LINEAR
            )
            crop = self._cv2.resize(crop, new_size, interpolation=interpolation)
            crop_h, crop_w = crop.shape[:2]

        rgb = self._cv2.cvtColor(crop, self._cv2.COLOR_BGR2RGB)
        result = self._face.detect(self._make_image(rgb))
        faces = getattr(result, "face_landmarks", None)
        if not faces:
            return _FaceInfo(False)

        landmarks = faces[0]
        yaw: float | None = None
        pitch: float | None = None
        roll: float | None = None
        matrices = getattr(result, "facial_transformation_matrixes", None)
        if matrices:
            try:
                yaw, pitch, roll = rotation_matrix_to_euler_deg(matrices[0])
            except Exception:
                log.debug("解析人脸姿态矩阵失败", exc_info=True)
        if roll is None and len(landmarks) > _RIGHT_EYE_OUTER:
            roll = line_roll_deg(
                landmarks[_LEFT_EYE_OUTER],
                landmarks[_RIGHT_EYE_OUTER],
                crop_w,
                crop_h,
            )
        width_ratio = face_width_ratio(
            landmarks, orig_crop_w, orig_crop_h, width
        )
        return _FaceInfo(True, yaw, roll, pitch, width_ratio)

    def _detect_pose(
        self,
        frame_bgr: np.ndarray,
        crop_bounds: tuple[int, int, int, int] | None = None,
    ) -> _PoseInfo:
        if crop_bounds is not None:
            height, width = frame_bgr.shape[:2]
            left, top, right, bottom = crop_bounds
            left = max(0, min(width - 1, int(left)))
            top = max(0, min(height - 1, int(top)))
            right = max(left + 1, min(width, int(right)))
            bottom = max(top + 1, min(height, int(bottom)))
            source = frame_bgr[top:bottom, left:right]
            if source.size == 0:
                return _PoseInfo(False)
        else:
            source = frame_bgr
        height, width = source.shape[:2]
        # Running pose on a downscaled copy keeps CPU usage low and does not
        # change normalized landmark coordinates (torso angles are scale-free).
        max_width = 640
        pose_img = source
        if width > max_width:
            scale = max_width / float(width)
            pose_img = self._cv2.resize(
                source,
                (max_width, max(1, int(round(height * scale)))),
                interpolation=self._cv2.INTER_AREA,
            )
        rgb = self._cv2.cvtColor(pose_img, self._cv2.COLOR_BGR2RGB)
        result = self._pose.detect(self._make_image(rgb))
        poses = getattr(result, "pose_landmarks", None)
        if not poses:
            return _PoseInfo(False)

        landmarks = poses[0]
        world_list = getattr(result, "pose_world_landmarks", None) or []
        world = world_list[0] if world_list else None
        pose_h, pose_w = pose_img.shape[:2]
        torso_roll = _pose_torso_roll(landmarks, float(pose_w), float(pose_h))
        torso_yaw: float | None = None
        if world is not None and len(world) > max(_LEFT_SHOULDER, _RIGHT_SHOULDER):
            if (
                _visibility(world[_LEFT_SHOULDER]) >= 0.5
                and _visibility(world[_RIGHT_SHOULDER]) >= 0.5
            ):
                torso_yaw = torso_yaw_from_world(
                    world[_LEFT_SHOULDER], world[_RIGHT_SHOULDER]
                )
        return _PoseInfo(True, torso_roll, torso_yaw)

    def _crop_key(
        self,
        crop_bounds: tuple[int, int, int, int] | None,
        width: int,
        height: int,
    ) -> Any:
        if crop_bounds is None or width <= 0 or height <= 0:
            return None
        left, top, right, bottom = crop_bounds
        return (
            round(left / float(width) * 10),
            round(top / float(height) * 10),
            round(right / float(width) * 10),
            round(bottom / float(height) * 10),
        )

    def _face_for(
        self,
        frame_bgr: np.ndarray,
        now: float,
        crop_bounds: tuple[int, int, int, int] | None,
    ) -> _FaceInfo:
        height, width = frame_bgr.shape[:2]
        key = self._crop_key(crop_bounds, width, height)
        max_interval = 1.0 / max(0.1, float(getattr(self.config, "face_fps", 3.0)))
        same_key = getattr(self, "_face_key", None) == key
        face_ts = getattr(self, "_face_ts", None)
        next_face_ts = getattr(self, "_next_face_ts", None)
        if (
            not same_key
            or next_face_ts is None
            or now >= next_face_ts
            or (face_ts is not None and now < face_ts)
        ):
            face = self._detect_face(frame_bgr, crop_bounds=crop_bounds)
            self._face_info = face
            self._face_ts = now
            self._next_face_ts = now + max_interval
            self._face_key = key
            return face
        face = getattr(self, "_face_info", None) or _FaceInfo(False)
        if (
            face_ts is not None
            and now - face_ts > float(getattr(self.config, "face_stale_s", 0.6))
        ):
            return _FaceInfo(False)
        return face

    def _pose_for(
        self,
        frame_bgr: np.ndarray,
        now: float,
        crop_bounds: tuple[int, int, int, int] | None,
    ) -> _PoseInfo | None:
        height, width = frame_bgr.shape[:2]
        key = self._crop_key(crop_bounds, width, height)
        max_interval = 1.0 / max(0.1, float(self.config.pose_fps))
        same_key = getattr(self, "_pose_key", None) == key
        if (
            not same_key
            or self._next_pose_ts is None
            or now >= self._next_pose_ts
            or (self._pose_ts is not None and now < self._pose_ts)
        ):
            pose = self._detect_pose(frame_bgr, crop_bounds=crop_bounds)
            self._pose_info = pose
            self._pose_ts = now
            self._next_pose_ts = now + max_interval
            self._pose_key = key
        else:
            pose = self._pose_info
            if (
                pose is not None
                and self._pose_ts is not None
                and now - self._pose_ts > float(self.config.pose_stale_s)
            ):
                pose = None
        return pose

    # ------------------------------------------------------------------- public
    def measure_raw(self, frame_bgr: np.ndarray, now: float) -> RawMeasurement:
        if frame_bgr is None:
            return RawMeasurement(face_visible=False)

        height, width = frame_bgr.shape[:2]
        library = getattr(self, "_face_library", None)
        filter_enabled = False
        match_config: FaceMatchConfig | None = None
        matched_face: np.ndarray | None = None
        if library is not None:
            match_config = library.load_for_match()
            if match_config.load_error:
                # Fail closed: if the local library cannot be read we do not
                # know whether filtering was enabled, so never fall back to
                # unfiltered measurement of arbitrary people.
                return RawMeasurement(face_visible=False)
            filter_enabled = bool(match_config.filter_enabled)
            if filter_enabled:
                if not match_config.has_people:
                    # Safe default: with filtering on but no usable enrolled
                    # templates, do not measure anybody.
                    return RawMeasurement(face_visible=False)
                try:
                    candidates = self._detect_all_faces(frame_bgr)
                except Exception:
                    log.exception("人脸筛选检测失败，本帧不测量")
                    return RawMeasurement(face_visible=False)
                in_roi = [
                    face
                    for face in candidates
                    if self._face_center_in_roi(face, width, height)
                ]
                best: tuple[float, np.ndarray] | None = None
                for candidate in in_roi:
                    try:
                        embedding = self._face_embedding(frame_bgr, candidate)
                    except Exception:
                        log.exception("计算人脸特征失败，跳过该人脸")
                        continue
                    match = library.best_match(
                        embedding,
                        threshold=float(self.config.face_match_threshold),
                        config=match_config,
                    )
                    if match is None:
                        continue
                    score = float(match[1])
                    if best is None or score > best[0]:
                        best = (score, candidate)
                if best is None:
                    return RawMeasurement(face_visible=False)
                matched_face = best[1]

        if matched_face is not None:
            matched_bounds = self._match_crop_bounds(matched_face, width, height)
            face = self._face_for(frame_bgr, now, matched_bounds)
            pose = self._pose_for(frame_bgr, now, matched_bounds)
        elif filter_enabled:
            # Unreachable because the filter branch returns above, kept as a
            # defensive guard so no unmatched face is measured.
            return RawMeasurement(face_visible=False)
        else:
            face = self._face_for(frame_bgr, now, None)
            pose = self._pose_for(frame_bgr, now, None)

        return RawMeasurement(
            face_visible=face.visible,
            head_yaw_deg=face.yaw_deg if face.visible else None,
            head_roll_deg=face.roll_deg if face.visible else None,
            head_pitch_deg=face.pitch_deg if face.visible else None,
            torso_roll_deg=(
                pose.torso_roll_deg if pose is not None and pose.detected else None
            ),
            torso_yaw_deg=(
                pose.torso_yaw_deg if pose is not None and pose.detected else None
            ),
            face_width_ratio=face.width_ratio if face.visible else None,
        )

    def update(self, frame_bgr: np.ndarray, now: float, *, tv_on: bool = True) -> Observation:
        raw = self.measure_raw(frame_bgr, now)
        self._record_capture(raw, now)
        if frame_bgr is not None:
            self._record_face_enroll(frame_bgr, now)
        cal = self.calibration

        def relative(value: float | None, offset: float) -> float | None:
            return None if value is None else float(value - offset)

        distance_ratio: float | None = None
        if (
            raw.face_width_ratio is not None
            and raw.face_width_ratio > 0
            and cal.face_width_ratio is not None
            and cal.face_width_ratio > 0
        ):
            candidate = float(cal.face_width_ratio) / float(raw.face_width_ratio)
            if math.isfinite(candidate) and candidate > 0:
                distance_ratio = candidate

        return Observation(
            timestamp=now,
            tv_on=bool(tv_on),
            distance_ratio=distance_ratio,
            face_visible=raw.face_visible,
            head_yaw_deg=relative(raw.head_yaw_deg, cal.head_yaw_offset_deg),
            head_roll_deg=relative(raw.head_roll_deg, cal.head_roll_offset_deg),
            head_pitch_deg=relative(raw.head_pitch_deg, cal.head_pitch_offset_deg),
            torso_roll_deg=relative(raw.torso_roll_deg, cal.torso_roll_offset_deg),
            torso_yaw_deg=relative(raw.torso_yaw_deg, cal.torso_yaw_offset_deg),
            gaze_at_tv=None,
        )
