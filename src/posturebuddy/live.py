"""Thread-safe latest-frame hub for the authenticated MJPEG preview.

The monitor loop publishes camera frames into this hub; the dashboard's live
view registers as a viewer and receives small JPEG previews. Encoding happens
only while at least one live view is connected, so the normal reminder path
pays no JPEG cost when nobody is watching.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

log = logging.getLogger(__name__)


class FrameHub:
    """Keep the latest preview JPEG and wake MJPEG viewers on each new frame."""

    def __init__(
        self,
        *,
        max_width: int = 640,
        jpeg_quality: int = 75,
        max_fps: float = 4.0,
        initial_timeout_s: float = 2.0,
    ) -> None:
        self.max_width = max(160, int(max_width))
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.max_fps = max(0.5, float(max_fps))
        self.initial_timeout_s = max(0.1, float(initial_timeout_s))
        self._min_interval_s = 1.0 / self.max_fps
        self._cond = threading.Condition()
        self._viewers = 0
        self._seq = 0
        self._jpeg: bytes | None = None
        self._last_published_ts: float | None = None
        self._last_encode_ts = float("-inf")

    @property
    def last_seq(self) -> int:
        with self._cond:
            return self._seq

    @property
    def viewer_count(self) -> int:
        with self._cond:
            return self._viewers

    @contextmanager
    def viewer(self) -> Iterator[int]:
        """Register a viewer and yield the current sequence number.

        The yield value is the baseline sequence: the first frame returned by
        :meth:`wait_for_frame` will be newer than it.
        """

        with self._cond:
            self._viewers += 1
            baseline = self._seq
        try:
            yield baseline
        finally:
            with self._cond:
                self._viewers = max(0, self._viewers - 1)
                if self._viewers == 0:
                    # Do not keep a child's camera image in memory when nobody
                    # is actively viewing the live feed.
                    self._jpeg = None
                    self._last_published_ts = None

    def publish(self, frame: Any, *, now: float | None = None) -> None:
        """Offer a BGR frame. Cheap no-op when no viewer is connected."""

        if frame is None:
            return
        stamp = time.monotonic() if now is None else float(now)
        with self._cond:
            if self._viewers <= 0:
                return
            if stamp - self._last_encode_ts < self._min_interval_s:
                return
            self._last_encode_ts = stamp

        try:
            import cv2

            image = frame
            shape = getattr(frame, "shape", None)
            if shape is not None and len(shape) >= 2:
                height, width = int(shape[0]), int(shape[1])
                if width > self.max_width:
                    new_height = max(1, int(round(height * self.max_width / float(width))))
                    image = cv2.resize(
                        frame,
                        (self.max_width, new_height),
                        interpolation=cv2.INTER_AREA,
                    )
            ok, encoded = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
            )
            if not ok:
                return
            jpeg = encoded.tobytes()
        except Exception:
            log.exception("生成实时预览帧失败")
            return

        with self._cond:
            if self._viewers <= 0:
                return
            self._seq += 1
            self._jpeg = jpeg
            self._last_published_ts = stamp
            self._cond.notify_all()

    def wait_for_frame(
        self, after_seq: int, *, timeout: float = 3.0
    ) -> tuple[int, bytes] | None:
        """Wait for a frame newer than ``after_seq``; return ``None`` on timeout."""

        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                if self._seq > after_seq and self._jpeg is not None:
                    return self._seq, self._jpeg
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
