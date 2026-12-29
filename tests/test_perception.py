from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from posturebuddy.models import Observation, VideoConfig
from posturebuddy.perception import (
    Calibration,
    Perception,
    RawMeasurement,
    face_width_ratio,
    line_roll_deg,
    rotation_matrix_to_euler_deg,
    torso_yaw_from_world,
)


def rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def ry(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def euler_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return rz(roll) @ ry(yaw) @ rx(pitch)


def test_rotation_matrix_to_euler_identity_and_angles():
    assert rotation_matrix_to_euler_deg(np.eye(4).flatten()) == pytest.approx((0, 0, 0), abs=1e-6)

    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(35, 0, 0).flatten())
    assert (yaw, pitch, roll) == pytest.approx((35, 0, 0), abs=1e-6)

    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(0, -20, 0).flatten())
    assert (yaw, pitch, roll) == pytest.approx((0, -20, 0), abs=1e-6)

    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(0, 0, 18).flatten())
    assert (yaw, pitch, roll) == pytest.approx((0, 0, 18), abs=1e-6)

    # 3x3 as well as flattened 4x4 / 9 values.
    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(-32, 5, -12))
    assert (yaw, pitch, roll) == pytest.approx((-32, 5, -12), abs=1e-6)
    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(0, 0, 0).flatten()[:9])
    assert (yaw, pitch, roll) == pytest.approx((0, 0, 0), abs=1e-6)

    with pytest.raises(ValueError):
        rotation_matrix_to_euler_deg([1, 2, 3])


def test_rotation_matrix_yaw_pitch_roll_extraction_near_thresholds():
    # Yaw of 32 degrees is near the side-view threshold; make sure sign and
    # magnitude survive a decomposition roundtrip with pitch/roll mixed in.
    yaw, pitch, roll = rotation_matrix_to_euler_deg(euler_matrix(32, 8, -15).flatten())
    assert yaw == pytest.approx(32, abs=1e-6)
    assert pitch == pytest.approx(8, abs=1e-6)
    assert roll == pytest.approx(-15, abs=1e-6)


def test_line_roll_uses_pixel_aspect_ratio():
    a = SimpleNamespace(x=0.2, y=0.6)
    b = SimpleNamespace(x=0.8, y=0.6)
    assert line_roll_deg(a, b, 100, 100) == pytest.approx(0.0, abs=1e-6)

    # Right endpoint higher in the image -> positive counter-clockwise angle.
    c = SimpleNamespace(x=0.8, y=0.4)
    expected = math.degrees(math.atan2(20.0, 60.0))
    assert line_roll_deg(a, c, 100, 100) == pytest.approx(expected)

    # Non-square image: x and y are scaled independently.
    expected_rect = math.degrees(math.atan2(-(0.4 - 0.6) * 200.0, (0.8 - 0.2) * 100.0))
    assert line_roll_deg(a, c, 100, 200) == pytest.approx(expected_rect)


def test_torso_yaw_from_world():
    left = SimpleNamespace(x=0.15, z=-0.1)
    right = SimpleNamespace(x=-0.15, z=0.0)
    assert torso_yaw_from_world(left, right) == pytest.approx(
        math.degrees(math.atan2(-0.1, 0.3))
    )

    # Degenerate shoulder line in world coordinates -> cannot measure.
    same = SimpleNamespace(x=0.0, z=0.0)
    assert torso_yaw_from_world(same, same) is None


def make_face_landmarks(width_ratio: float = 0.1):
    landmarks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9) for _ in range(468)]
    # Crop is 1024x720 and full frame width is 1280: 0.1 * 1280 = 128 px.
    landmarks[234] = SimpleNamespace(x=0.3, y=0.5, visibility=0.9)
    landmarks[454] = SimpleNamespace(x=0.3 + width_ratio * 1280 / 1024, y=0.5, visibility=0.9)
    return landmarks


def test_face_width_ratio_is_normalized_to_full_frame_and_rotation_invariant():
    landmarks = make_face_landmarks(0.1)
    assert face_width_ratio(landmarks, 1024, 720, 1280) == pytest.approx(0.1)

    # Vertical offset participates in Euclidean width (face roll).
    tilted = make_face_landmarks(0.1)
    tilted[454] = SimpleNamespace(
        x=tilted[454].x,
        y=0.5 + 0.1 * 1280 * (3 / 4) / 720,
        visibility=0.9,
    )
    assert face_width_ratio(tilted, 1024, 720, 1280) == pytest.approx(0.125)

    assert face_width_ratio(landmarks[:400], 1024, 720, 1280) is None
    assert face_width_ratio(landmarks, 0, 720, 1280) is None
    assert face_width_ratio(landmarks, 1024, 720, 0) is None


def test_calibration_from_samples_uses_medians_and_validation(tmp_path):
    samples = [
        RawMeasurement(True, 1.0, 2.0, 3.0, 4.0, 5.0, 0.090),
        RawMeasurement(True, 2.0, 4.0, 6.0, 8.0, 10.0, 0.100),
        RawMeasurement(True, 3.0, 6.0, 9.0, 12.0, 15.0, 0.120),
        RawMeasurement(True, 4.0, 100.0, None, 100.0, 20.0, 1.000),
    ]
    calibration = Calibration.from_samples(samples)
    assert calibration.head_yaw_offset_deg == pytest.approx(2.5)
    assert calibration.head_roll_offset_deg == pytest.approx(5.0)
    assert calibration.head_pitch_offset_deg == pytest.approx(6.0)
    assert calibration.torso_roll_offset_deg == pytest.approx(10.0)
    assert calibration.torso_yaw_offset_deg == pytest.approx(12.5)
    assert calibration.face_width_ratio == pytest.approx(0.110)
    assert calibration.samples == 4
    assert calibration.created_at is not None

    with pytest.raises(ValueError):
        Calibration.from_samples([])
    with pytest.raises(ValueError):
        Calibration.from_samples(
            [
                RawMeasurement(True, 1.0, 2.0, face_width_ratio=0.1),
                RawMeasurement(True, 1.0, 2.0, face_width_ratio=0.1),
            ]
        )
    # Missing face-width baseline cannot support distance reminders.
    with pytest.raises(ValueError, match="人脸宽度"):
        Calibration.from_samples(
            [
                RawMeasurement(True, 1.0, 2.0),
                RawMeasurement(True, 2.0, 3.0),
                RawMeasurement(True, 3.0, 4.0),
            ]
        )

    # Torso samples missing: offsets default to zero with a warning.
    face_only = Calibration.from_samples(
        [
            RawMeasurement(True, 1.0, 2.0, 3.0, face_width_ratio=0.08),
            RawMeasurement(True, 2.0, 3.0, 4.0, face_width_ratio=0.09),
            RawMeasurement(True, 3.0, 4.0, 5.0, face_width_ratio=0.10),
        ]
    )
    assert face_only.torso_roll_offset_deg == 0.0
    assert face_only.torso_yaw_offset_deg == 0.0
    assert face_only.face_width_ratio == pytest.approx(0.09)

    path = calibration.save(tmp_path / "cal.json")
    loaded = Calibration.load(path)
    assert loaded is not None
    assert loaded.head_yaw_offset_deg == calibration.head_yaw_offset_deg
    assert loaded.face_width_ratio == pytest.approx(0.110)
    assert loaded.samples == calibration.samples
    assert loaded.created_at == calibration.created_at
    assert Calibration.load(tmp_path / "missing.json") is None

    # Version 1 files remain readable but have no distance baseline.
    legacy = Calibration.from_dict({"version": 1, "head_yaw_offset_deg": 3.0})
    assert legacy.head_yaw_offset_deg == 3.0
    assert legacy.face_width_ratio is None
    with pytest.raises(ValueError, match="不支持"):
        Calibration.from_dict({"version": 3})
    with pytest.raises(ValueError, match="距离基准无效"):
        Calibration.from_dict({"version": 2, "face_width_ratio": 0})
    with pytest.raises(ValueError, match="距离基准无效"):
        Calibration.from_dict({"version": 2, "face_width_ratio": float("nan")})


def test_perception_update_subtracts_calibration_and_estimates_distance():
    perception = Perception.__new__(Perception)
    perception.calibration = Calibration(
        head_yaw_offset_deg=10.0,
        head_roll_offset_deg=5.0,
        head_pitch_offset_deg=-2.0,
        torso_roll_offset_deg=3.0,
        torso_yaw_offset_deg=4.0,
        face_width_ratio=0.10,
    )
    raw = RawMeasurement(
        face_visible=True,
        head_yaw_deg=40.0,
        head_roll_deg=20.0,
        head_pitch_deg=10.0,
        torso_roll_deg=8.0,
        torso_yaw_deg=12.0,
        face_width_ratio=0.20,
    )
    perception.measure_raw = lambda frame, now: raw  # type: ignore[method-assign]
    obs = perception.update(None, 12.5, tv_on=True)
    assert isinstance(obs, Observation)
    assert obs.timestamp == 12.5
    assert obs.tv_on is True
    assert obs.face_visible is True
    assert obs.distance_ratio == pytest.approx(0.5)
    assert obs.head_yaw_deg == pytest.approx(30.0)
    assert obs.head_roll_deg == pytest.approx(15.0)
    assert obs.head_pitch_deg == pytest.approx(12.0)
    assert obs.torso_roll_deg == pytest.approx(5.0)
    assert obs.torso_yaw_deg == pytest.approx(8.0)

    raw_far = RawMeasurement(face_visible=True, face_width_ratio=0.05)
    perception.measure_raw = lambda frame, now: raw_far  # type: ignore[method-assign]
    assert perception.update(None, 12.6).distance_ratio == pytest.approx(2.0)

    raw_none = RawMeasurement(face_visible=False)
    perception.measure_raw = lambda frame, now: raw_none  # type: ignore[method-assign]
    obs2 = perception.update(None, 13.0, tv_on=False)
    assert obs2.head_yaw_deg is None and obs2.torso_roll_deg is None
    assert obs2.face_visible is False and obs2.tv_on is False
    assert obs2.distance_ratio is None

    # Without a calibration face width, distance is deliberately unmeasured.
    perception.calibration = Calibration(face_width_ratio=None)
    raw_with_face = RawMeasurement(face_visible=True, face_width_ratio=0.2)
    perception.measure_raw = lambda frame, now: raw_with_face  # type: ignore[method-assign]
    assert perception.update(None, 13.5).distance_ratio is None


def test_invalid_face_roi_rejected_before_model_loading():
    with pytest.raises(ValueError):
        Perception(VideoConfig(face_roi=(0.8, 0.1, 0.2, 0.9)))
    with pytest.raises(ValueError):
        Perception(VideoConfig(face_roi=(-0.1, 0.1, 0.9, 0.9)))


def test_roi_bounds_clamped():
    perception = Perception.__new__(Perception)
    perception._face_roi = (0.1, 0.08, 0.9, 1.0)
    assert perception._roi_bounds(1280, 720) == (128, 58, 1152, 720)
    assert perception._roi_bounds(0, 0) == (0, 0, 1, 1)
