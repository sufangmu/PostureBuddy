"""Camera capture abstraction used by the monitor.

The rest of the application only depends on :class:`CameraSource`. The current
implementation uses OpenCV, so the same class handles the laptop webcam
(index or ``/dev/videoN``) and network streams supported by OpenCV.
"""

from __future__ import annotations

import logging
import os
import platform
import struct
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class CameraSource(ABC):
    """Minimal interface for a frame source."""

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Whether the source is currently open."""

    @abstractmethod
    def open(self) -> bool:
        """Open the source. Return ``True`` on success."""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return ``(ok, frame_bgr)`` for the next available frame."""

    @abstractmethod
    def close(self) -> None:
        """Release the source. Safe to call more than once."""

    @property
    def description(self) -> str:
        return "camera"

    @property
    def frame_size(self) -> tuple[int, int] | None:
        """Actual ``(width, height)`` of captured frames, if known."""

        return None


class OpenCVCameraSource(CameraSource):
    """OpenCV-backed camera source for USB/V4L2 or RTSP/network streams."""

    def __init__(
        self,
        source: int | str,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        fourcc: str | None = "MJPG",
    ) -> None:
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self._cap = None
        self._frame_size: tuple[int, int] | None = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    @property
    def description(self) -> str:
        return str(self.source)

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self._frame_size

    def open(self) -> bool:
        if self.is_opened:
            return True

        self.close()
        import cv2

        src = self.source
        if isinstance(src, int):
            backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
            cap = cv2.VideoCapture(src, backend)
            if not cap.isOpened() and backend != cv2.CAP_ANY:
                cap.release()
                cap = cv2.VideoCapture(src)
        else:
            text = str(src)
            if text.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")):
                backend = cv2.CAP_FFMPEG
            else:
                backend = cv2.CAP_ANY
            cap = cv2.VideoCapture(text, backend)

        if not cap.isOpened():
            cap.release()
            log.warning("无法打开摄像头：%s", self.description)
            return False

        # For USB/V4L2 devices prefer MJPG at the requested resolution. Many
        # laptop webcams otherwise silently fall back to 10 fps YUYV.
        if isinstance(src, int):
            if self.fourcc:
                try:
                    cap.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*self.fourcc[:4]),
                    )
                except Exception:  # pragma: no cover - backend specific
                    pass
            for prop, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, self.width),
                (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                (cv2.CAP_PROP_FPS, self.fps),
            ):
                try:
                    cap.set(prop, value)
                except Exception:  # pragma: no cover - backend specific
                    pass
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # pragma: no cover - backend specific
            pass

        actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        self._frame_size = (actual_w, actual_h) if actual_w > 0 and actual_h > 0 else None
        self._cap = cap
        actual_fps = cap.get(cv2.CAP_PROP_FPS) or 0
        log.info(
            "摄像头已打开：%s，实际分辨率 %s，标称帧率 %.1f",
            self.description,
            f"{actual_w}x{actual_h}" if self._frame_size else "未知",
            actual_fps,
        )
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        cap = self._cap
        if cap is None or not cap.isOpened():
            return False, None
        ok, frame = cap.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return False, None
        return True, frame

    def close(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # pragma: no cover - backend specific
                log.debug("释放摄像头时出错", exc_info=True)


def _source_key(source: int | str) -> str:
    """Stable string key used in device lists, APIs and preferences."""

    parsed = parse_camera_source(source)
    if isinstance(parsed, int):
        return str(parsed)
    return str(parsed)


def _v4l2_is_capture_device(path: str) -> bool | None:
    """Best-effort Linux V4L2 capability check to hide metadata nodes.

    Returns ``None`` when ioctl is unavailable so callers keep the device.
    """

    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX platform
        return None
    fd = None
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        buf = bytearray(104)  # struct v4l2_capability
        fcntl.ioctl(fd, 0x80685600, buf, True)  # VIDIOC_QUERYCAP
        _version, capabilities, device_caps = struct.unpack_from("<III", buf, 80)
        caps = device_caps if (capabilities & 0x80000000) and device_caps else capabilities
        return bool(caps & (0x00000001 | 0x00001000))
    except OSError:
        return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _video_device_name(index: int, sys_dir: str | Path = "/sys/class/video4linux") -> str:
    path = Path(sys_dir) / f"video{index}" / "name"
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def list_camera_devices(
    extra_source: int | str | None = None,
    *,
    dev_dir: str | Path = "/dev",
    sys_dir: str | Path = "/sys/class/video4linux",
) -> list[dict]:
    """List local capture cameras plus an optional configured non-local source."""

    devices: list[dict] = []
    seen: set[str] = set()
    dev_dir = Path(dev_dir)
    try:
        candidates = sorted(
            (p for p in dev_dir.glob("video*") if p.name[5:].isdigit()),
            key=lambda p: int(p.name[5:]),
        )
    except OSError:
        candidates = []
    for path in candidates:
        index = int(path.name[5:])
        key = str(index)
        if key in seen:
            continue
        supported = _v4l2_is_capture_device(str(path))
        if supported is False:
            continue
        name = _video_device_name(index, sys_dir) or f"摄像头 {index}"
        devices.append(
            {
                "id": key,
                "source": key,
                "path": str(path),
                "name": name,
                "label": f"{name}（{path}）",
                "present": True,
            }
        )
        seen.add(key)

    if extra_source is not None:
        parsed = parse_camera_source(extra_source)
        if isinstance(parsed, int):
            key = str(parsed)
            if key not in seen:
                path = dev_dir / f"video{key}"
                name = _video_device_name(parsed, sys_dir) or f"摄像头 {key}"
                devices.append(
                    {
                        "id": key,
                        "source": key,
                        "path": str(path),
                        "name": name,
                        "label": f"{name}（{path}，当前未检测到）",
                        "present": path.exists(),
                    }
                )
                seen.add(key)
        elif str(parsed):
            devices.append(
                {
                    "id": "configured",
                    "source": str(parsed),
                    "path": None,
                    "name": "网络/自定义摄像头",
                    "label": "网络/自定义摄像头（命令行配置）",
                    "present": True,
                }
            )
    return devices


class CameraController:
    """Thread-safe camera holder allowing the web UI to switch devices live.

    The monitor loop owns frame reading and calls :meth:`apply_pending` at the
    top of every iteration. Web requests only queue a pending source and wait
    briefly for the monitor loop to hot-swap it, so OpenCV capture stays single
    threaded while switching remains responsive.
    """

    def __init__(
        self,
        source: int | str,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        fourcc: str | None = "MJPG",
        source_factory=None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self._source_factory = source_factory
        self._initial_source = parse_camera_source(source)
        self._source = self._make_source(self._initial_source)
        self._source_value = self._initial_source
        self._pending: int | str | None = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._switch_lock = threading.Lock()
        self._generation = 0
        self._last_switch_at: float | None = None

    def _make_source(self, value: int | str) -> CameraSource:
        if self._source_factory is not None:
            return self._source_factory(
                value, self.width, self.height, self.fps
            )
        return OpenCVCameraSource(
            value,
            width=self.width,
            height=self.height,
            fps=self.fps,
            fourcc=self.fourcc,
        )

    @property
    def source(self) -> CameraSource:
        return self._source

    @property
    def source_value(self) -> int | str:
        return self._source_value

    @property
    def source_key(self) -> str:
        return _source_key(self._source_value)

    @property
    def description(self) -> str:
        return self._source.description

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self._source.frame_size

    @property
    def is_opened(self) -> bool:
        return bool(self._source.is_opened)

    def open(self) -> bool:
        return self._source.open()

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._source.read()

    def close(self) -> None:
        self._source.close()

    def apply_pending(self) -> bool:
        """Swap to a queued camera. Called only from the monitor loop."""

        with self._cond:
            if self._pending is None:
                return False
            target = self._pending
            old = self._source
            created = self._make_source(target)
            self._source = created
            self._source_value = target
            self._pending = None
            self._generation += 1
            self._last_switch_at = time.time()
            self._cond.notify_all()
        try:
            old.close()
        except Exception:  # pragma: no cover - backend specific
            log.exception("关闭旧摄像头失败")
        return True

    def switch_camera(
        self, source: int | str, *, timeout: float = 4.0
    ) -> dict:
        target = parse_camera_source(source)
        key = _source_key(target)
        with self._switch_lock:
            with self._cond:
                if not (
                    self._pending is None and _source_key(self._source_value) == key
                ):
                    self._pending = target
                    switched = self._cond.wait_for(
                        lambda: self._pending is None
                        and _source_key(self._source_value) == key,
                        timeout=timeout,
                    )
                    if not switched:
                        # Cancel only if our queued target is still pending.
                        if self._pending is not None and _source_key(self._pending) == key:
                            self._pending = None
                        raise TimeoutError(
                            "切换摄像头超时，请确认监控进程正在运行并重试"
                        )
        return self.camera_payload()

    def camera_payload(self, devices: list[dict] | None = None) -> dict:
        with self._lock:
            source = self._source
            value = self._source_value
            key = _source_key(value)
            pending = self._pending is not None
            generation = self._generation
            last_switch_at = self._last_switch_at
        if devices is None:
            devices = list_camera_devices(extra_source=self._initial_source)
        try:
            is_open = bool(source.is_opened)
        except Exception:
            is_open = False
        try:
            frame_size = source.frame_size
        except Exception:
            frame_size = None
        current_match = next(
            (
                item
                for item in devices
                if _source_key(item.get("source", "")) == key
                or item.get("id") == key
            ),
            None,
        )
        current = {
            "id": current_match["id"] if current_match else key,
            "source": key,
            "path": current_match.get("path") if current_match else None,
            "name": current_match["name"] if current_match else f"摄像头 {key}",
            "label": current_match["label"] if current_match else f"摄像头 {key}",
            "is_open": is_open,
            "frame_size": (
                [int(frame_size[0]), int(frame_size[1])]
                if frame_size and frame_size[0] > 0 and frame_size[1] > 0
                else None
            ),
            "requested_width": self.width,
            "requested_height": self.height,
            "requested_fps": self.fps,
        }
        device_payload = []
        for item in devices:
            copy = dict(item)
            copy["is_current"] = (
                _source_key(item.get("source", "")) == key
                or item.get("id") == current["id"]
            )
            device_payload.append(copy)
        return {
            "available": True,
            "current": current,
            "devices": device_payload,
            "switching": pending,
            "generation": generation,
            "last_switch_at": last_switch_at,
        }


def parse_camera_source(value: str | int) -> int | str:
    """Convert a CLI value into an OpenCV source.

    ``"0"`` -> ``0``; ``"/dev/video0"`` -> ``0``; anything else (for example
    ``rtsp://127.0.0.1:8554/kids``) is kept as a string.
    """

    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    if text.startswith("/dev/video") and text[10:].isdigit():
        return int(text[10:])
    return text
