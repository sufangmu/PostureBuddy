from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest

from posturebuddy.faces import FaceLibrary
from posturebuddy.models import VideoConfig
from posturebuddy.perception import (
    Calibration,
    CaptureInProgressError,
    FaceEnrollInProgressError,
    Perception,
    RawMeasurement,
    _FaceInfo,
    _PoseInfo,
)


def make_bare_perception(library: FaceLibrary) -> Perception:
    p = object.__new__(Perception)
    p.config = VideoConfig(faces_file=str(library.path))
    p._face_roi = (0.10, 0.08, 0.90, 1.00)
    p._capture_lock = threading.RLock()
    p._capture = None
    p._face_enroll = None
    p._face_library = library
    return p


def test_face_library_persists_templates_hides_embeddings_and_auto_filter(tmp_path):
    path = tmp_path / "faces.json"
    library = FaceLibrary(path)
    state = library.state()
    assert state == {
        "exists": False,
        "filter_enabled": False,
        "people": [],
        "count": 0,
        "load_error": None,
    }
    assert library.load_for_match().filter_enabled is False
    assert library.load_for_match().has_people is False

    person, replaced = library.enroll(" 宝贝 ", [3.0, 4.0])
    assert replaced is False and person.name == "宝贝"
    assert path.is_file()
    assert path.stat().st_mode & 0o777 == 0o600
    state = library.state()
    assert state["count"] == 1 and state["filter_enabled"] is True
    assert state["people"][0]["name"] == "宝贝"
    assert "embedding" not in json.dumps(state)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["filter_enabled"] is True
    assert stored["people"][0]["embedding"] == pytest.approx([0.6, 0.8])

    config = library.load_for_match()
    assert config.filter_enabled is True and config.has_people is True
    assert config.names == ("宝贝",)
    assert library.best_match([0.6, 0.8], config=config) == ("宝贝", pytest.approx(1.0))
    assert library.best_match([-0.6, -0.8], config=config) is None
    assert library.best_match([1.0, 0.0, 0.0], config=config) is None

    # Same name updates in place; removing the last face disables filtering.
    _, replaced = library.enroll("宝贝", [2.0, 0.0])
    assert replaced is True and library.state()["count"] == 1
    assert library.remove("宝贝") is True
    state = library.state()
    assert state["count"] == 0 and state["filter_enabled"] is False
    assert library.remove("宝贝") is False

    library.enroll("甲", [1.0, 0.0])
    library.enroll("乙", [0.0, 1.0])
    assert library.state()["count"] == 2
    assert library.clear() == 2
    state = library.state()
    assert state["count"] == 0 and state["filter_enabled"] is False


def test_face_library_corrupt_file_reports_error_and_fails_closed(tmp_path):
    path = tmp_path / "faces.json"
    path.write_text("{not-json", encoding="utf-8")
    library = FaceLibrary(path)
    state = library.state()
    assert state["load_error"]
    assert state["count"] == 0 and state["filter_enabled"] is False
    config = library.load_for_match()
    assert config.load_error
    assert config.has_people is False
    assert library.best_match([1.0, 0.0], config=config) is None

    p = make_bare_perception(library)
    called = []
    p._detect_face = lambda frame, crop_bounds=None: called.append(crop_bounds) or _FaceInfo(True)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    raw = p.measure_raw(frame, 1.0)
    assert raw.face_visible is False
    assert called == []


def test_perception_measure_raw_filter_modes(tmp_path):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    library = FaceLibrary(tmp_path / "faces.json")
    p = make_bare_perception(library)
    calls = []

    def fake_detect_face(frame_bgr, crop_bounds=None):
        calls.append(crop_bounds)
        return _FaceInfo(
            True,
            yaw_deg=4.0,
            roll_deg=7.0,
            pitch_deg=1.0,
            width_ratio=0.2,
        )

    p._detect_face = fake_detect_face
    p._pose_for = lambda frame_bgr, now, crop_bounds: _PoseInfo(
        True, torso_roll_deg=2.0, torso_yaw_deg=3.0
    )

    # Filter disabled: ROI primary face is measured regardless of enrollment.
    raw = p.measure_raw(frame, 1.0)
    assert raw.face_visible is True
    assert raw.head_yaw_deg == 4.0 and raw.face_width_ratio == 0.2
    assert raw.torso_roll_deg == 2.0
    assert calls == [None]

    # Filter enabled with no templates: nobody is measured (safe default).
    library.set_filter_enabled(True)
    calls.clear()
    raw = p.measure_raw(frame, 1.1)
    assert raw.face_visible is False
    assert calls == []

    # Filter enabled with a template: only the best matching face inside ROI
    # is cropped and measured; other people in frame are ignored.
    library.enroll("宝贝", [1.0, 0.0])
    calls.clear()
    detected_faces = [
        np.array([30.0, 70.0, 70.0, 80.0, 0.99, 0, 0, 0], dtype=np.float32),   # matching
        np.array([210.0, 70.0, 70.0, 80.0, 0.99, 0, 0, 0], dtype=np.float32),  # other person
    ]
    p._detect_all_faces = lambda frame_bgr: detected_faces

    def embedding(frame_bgr, face):
        return np.array([1.0, 0.0]) if float(face[0]) < 100 else np.array([0.0, 1.0])

    p._face_embedding = embedding
    pose_calls = []

    def fake_pose(frame_bgr, now, crop_bounds):
        pose_calls.append(crop_bounds)
        return _PoseInfo(True, torso_roll_deg=2.0, torso_yaw_deg=3.0)

    p._pose_for = fake_pose
    raw = p.measure_raw(frame, 1.2)
    assert raw.face_visible is True
    assert len(calls) == 1 and calls[0] is not None
    assert pose_calls == calls
    left, top, right, bottom = calls[0]
    assert left <= 30 and right >= 100 and top <= 70 and bottom > 150

    # A matching face outside the ROI is ignored; unmatched faces in the ROI
    # do not fall back to unfiltered measurement.
    p._detect_all_faces = lambda frame_bgr: [
        np.array([0.0, 70.0, 20.0, 40.0, 0.99, 0, 0, 0], dtype=np.float32),
        np.array([210.0, 70.0, 70.0, 80.0, 0.99, 0, 0, 0], dtype=np.float32),
    ]
    calls.clear()
    raw = p.measure_raw(frame, 1.3)
    assert raw.face_visible is False
    assert calls == []


def test_perception_refresh_calibration_resets_when_file_is_deleted(tmp_path):
    path = tmp_path / "calibration.json"
    Calibration(face_width_ratio=0.2, samples=5, created_at=1.0).save(path)
    loaded = Calibration.load(path)
    assert loaded is not None and loaded.face_width_ratio == 0.2
    p = object.__new__(Perception)
    p._calibration_reload_enabled = True
    p._calibration_path = path
    p._calibration_lock = threading.RLock()
    p.calibration = loaded
    p._calibration_mtime_ns = path.stat().st_mtime_ns

    path.unlink()
    assert p.refresh_calibration() is True
    assert p.calibration == Calibration()
    assert p._calibration_mtime_ns is None
    # No file and no cached baseline: nothing further to reload.
    assert p.refresh_calibration() is False


def test_perception_caches_face_landmarks_between_face_fps_intervals(tmp_path):
    library = FaceLibrary(tmp_path / "faces.json")
    p = make_bare_perception(library)
    p.config = VideoConfig(faces_file=str(library.path), face_fps=3.0, face_stale_s=0.6)
    calls = []

    def fake_detect_face(frame_bgr, crop_bounds=None):
        calls.append(1)
        return _FaceInfo(True, yaw_deg=float(len(calls)), width_ratio=0.2)

    p._detect_face = fake_detect_face
    p._pose_for = lambda frame_bgr, now, crop_bounds: _PoseInfo(True)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    first = p.measure_raw(frame, 0.0)
    cached = p.measure_raw(frame, 0.1)
    refreshed = p.measure_raw(frame, 0.4)
    assert len(calls) == 2
    assert first.face_visible is True
    assert first.head_yaw_deg == cached.head_yaw_deg == 1.0
    assert refreshed.head_yaw_deg == 2.0

    # If the configured detection interval is longer than face_stale_s, a
    # cached result older than face_stale_s is treated as not visible.
    p.config = VideoConfig(faces_file=str(library.path), face_fps=0.5, face_stale_s=0.3)
    p.reset()
    calls.clear()
    fresh = p.measure_raw(frame, 1.0)
    stale = p.measure_raw(frame, 1.4)
    assert len(calls) == 1
    assert fresh.face_visible is True
    assert stale.face_visible is False


def test_perception_face_enroll_validation_multi_face_failure_and_success(tmp_path):
    library = FaceLibrary(tmp_path / "faces.json")
    p = make_bare_perception(library)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    status = p.face_enroll_status()
    assert status["available"] is True and status["active"] is False
    for name, duration in (("", 2.0), ("宝贝", 0.5), ("宝贝", 6.0), ("宝贝", True)):
        with pytest.raises(ValueError):
            p.start_face_enroll(name, duration)

    started = p.start_face_enroll(" 宝贝 ", 2.0)
    assert started["active"] is True and started["name"] == "宝贝"
    with pytest.raises(FaceEnrollInProgressError):
        p.start_face_enroll("宝贝", 2.0)
    with pytest.raises(CaptureInProgressError):
        p.start_capture(4.0)

    # Multiple faces abort immediately with a clear message and no template.
    p._detect_all_faces = lambda frame_bgr: [
        np.array([10, 10, 30, 30, 0.99]),
        np.array([100, 10, 30, 30, 0.99]),
    ]
    p._record_face_enroll(frame, time.monotonic())
    status = p.face_enroll_status()
    assert status["active"] is False and status["finished"] is True
    assert status["ok"] is False
    assert "多张人脸" in status["error"]
    assert library.state()["count"] == 0

    # Too few valid frames fails after the enrollment deadline.
    p.start_face_enroll("宝贝", 1.0)
    p._detect_all_faces = lambda frame_bgr: []
    p._record_face_enroll(frame, time.monotonic() + 5.0)
    status = p.face_enroll_status()
    assert status["ok"] is False and "有效人脸样本不足" in status["error"]

    # Four single-face frames produce a template, enable filter and save.
    p.start_face_enroll("宝贝", 2.0)
    p._detect_all_faces = lambda frame_bgr: [np.array([20, 20, 60, 60, 0.99])]
    p._face_embedding = lambda frame_bgr, face: np.array([1.0, 0.0])
    now = time.monotonic()
    for _ in range(3):
        p._record_face_enroll(frame, now)
    p._record_face_enroll(frame, now + 5.0)
    status = p.face_enroll_status()
    assert status["active"] is False and status["finished"] is True
    assert status["ok"] is True
    assert status["name"] == "宝贝"
    state = library.state()
    assert state["count"] == 1 and state["filter_enabled"] is True
    assert state["people"][0]["name"] == "宝贝"
