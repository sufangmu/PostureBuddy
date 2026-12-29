from __future__ import annotations

from posturebuddy.camera import OpenCVCameraSource, parse_camera_source


def test_parse_camera_source():
    assert parse_camera_source("0") == 0
    assert parse_camera_source(" 2 ") == 2
    assert parse_camera_source(3) == 3
    assert parse_camera_source("/dev/video0") == 0
    assert parse_camera_source("/dev/video12") == 12
    assert parse_camera_source(" /dev/video1 ") == 1
    assert parse_camera_source("rtsp://127.0.0.1:8554/kids") == "rtsp://127.0.0.1:8554/kids"
    assert parse_camera_source("/dev/video") == "/dev/video"
    assert parse_camera_source("") == ""


def test_camera_source_defaults_and_closed_state():
    source = OpenCVCameraSource(0)
    assert source.source == 0
    assert source.width == 1280
    assert source.height == 720
    assert source.fps == 30
    assert source.fourcc == "MJPG"
    assert source.is_opened is False
    assert source.description == "0"
    assert source.frame_size is None
    ok, frame = source.read()
    assert ok is False and frame is None
    source.close()
    source.close()
    # Closing an unopened source is safe; a failed open returns False cleanly.
    source.source = 999
    try:
        assert source.open() is False
    finally:
        source.close()


import threading
import time

import pytest

from posturebuddy import camera as camera_module
from posturebuddy.camera import CameraController, list_camera_devices


class FakeCameraSource:
    def __init__(self, value, width, height, fps):
        self.value = value
        self.width = width
        self.height = height
        self.fps = fps
        self.opened = False
        self.closed = False
        self.frame_size = None

    @property
    def is_opened(self):
        return self.opened

    @property
    def description(self):
        return str(self.value)

    def open(self):
        self.opened = True
        self.frame_size = (640, 480)
        return True

    def read(self):
        return False, None

    def close(self):
        self.closed = True
        self.opened = False


def test_list_camera_devices_filters_metadata_and_keeps_configured_source(
    tmp_path, monkeypatch
):
    dev_dir = tmp_path / "dev"
    sys_dir = tmp_path / "sys"
    dev_dir.mkdir()
    for index in (0, 1):
        (dev_dir / f"video{index}").write_bytes(b"")
        (sys_dir / f"video{index}").mkdir(parents=True)
        (sys_dir / f"video{index}" / "name").write_text(
            f"USB Camera {index}", encoding="utf-8"
        )
    monkeypatch.setattr(
        camera_module,
        "_v4l2_is_capture_device",
        lambda path: not path.endswith("video1"),
    )
    devices = list_camera_devices(
        "rtsp://127.0.0.1:8554/kids",
        dev_dir=dev_dir,
        sys_dir=sys_dir,
    )
    assert [item["id"] for item in devices] == ["0", "configured"]
    assert devices[0]["source"] == "0"
    assert devices[0]["name"] == "USB Camera 0"
    assert devices[0]["path"] == str(dev_dir / "video0")
    assert devices[0]["present"] is True
    assert devices[1]["source"] == "rtsp://127.0.0.1:8554/kids"
    assert devices[1]["path"] is None

    fallback = list_camera_devices(3, dev_dir=dev_dir, sys_dir=sys_dir)
    assert [item["id"] for item in fallback] == ["0", "3"]
    assert fallback[1]["present"] is False


def test_camera_controller_hot_swaps_and_reports_state(monkeypatch):
    created: list[FakeCameraSource] = []

    def factory(value, width, height, fps):
        source = FakeCameraSource(value, width, height, fps)
        created.append(source)
        return source

    devices = [
        {
            "id": "0",
            "source": "0",
            "path": "/dev/video0",
            "name": "Camera A",
            "label": "Camera A（/dev/video0）",
            "present": True,
        },
        {
            "id": "1",
            "source": "1",
            "path": "/dev/video1",
            "name": "Camera B",
            "label": "Camera B（/dev/video1）",
            "present": True,
        },
    ]
    monkeypatch.setattr(
        camera_module,
        "list_camera_devices",
        lambda extra_source=None, **kwargs: [dict(item) for item in devices],
    )
    controller = CameraController(
        0, width=1280, height=720, fps=30, source_factory=factory
    )
    assert controller.apply_pending() is False
    payload = controller.camera_payload()
    assert payload["available"] is True
    assert payload["current"]["id"] == "0"
    assert payload["current"]["is_open"] is False
    assert [item["is_current"] for item in payload["devices"]] == [True, False]

    result = {}
    errors = []

    def switch():
        try:
            result["payload"] = controller.switch_camera("1", timeout=2.0)
        except Exception as exc:  # pragma: no cover - assertion reports it
            errors.append(exc)

    thread = threading.Thread(target=switch)
    thread.start()
    deadline = time.time() + 1.0
    while controller._pending is None and time.time() < deadline:
        time.sleep(0.005)
    assert controller._pending == 1
    assert controller.apply_pending() is True
    thread.join(2.0)
    assert not thread.is_alive()
    assert errors == []
    assert controller.source_value == 1
    assert controller.source_key == "1"
    assert created[0].closed is True
    assert created[1] is controller.source
    assert result["payload"]["current"]["id"] == "1"
    assert result["payload"]["current"]["name"] == "Camera B"
    assert result["payload"]["current"]["source"] == "1"
    assert [item["is_current"] for item in result["payload"]["devices"]] == [False, True]
    assert controller.is_opened is False
    assert controller.open() is True
    assert controller.camera_payload()["current"]["frame_size"] == [640, 480]
    controller.close()


def test_camera_controller_timeout_keeps_current_source(monkeypatch):
    def factory(value, width, height, fps):
        return FakeCameraSource(value, width, height, fps)

    with pytest.raises(TimeoutError):
        controller = CameraController(0, source_factory=factory)
        controller.switch_camera("1", timeout=0.05)
    # The timed-out request is cancelled cleanly and the old source remains.
    assert controller._pending is None
    assert controller.source_value == 0


def test_camera_controller_same_source_returns_immediately_without_swap():
    created = []

    def factory(value, width, height, fps):
        source = FakeCameraSource(value, width, height, fps)
        created.append(source)
        return source

    controller = CameraController(0, source_factory=factory)
    payload = controller.switch_camera("/dev/video0")
    assert payload["current"]["source"] == "0"
    assert len(created) == 1
    assert controller.apply_pending() is False
