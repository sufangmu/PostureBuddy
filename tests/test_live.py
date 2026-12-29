from __future__ import annotations

import time

import numpy as np

from posturebuddy.live import FrameHub


def test_no_viewers_means_no_preview_encoding():
    hub = FrameHub()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    hub.publish(frame, now=1.0)
    assert hub.last_seq == 0
    assert hub.wait_for_frame(0, timeout=0.05) is None


def test_viewer_receives_jpeg_preview_and_memory_cleared_after_leave():
    hub = FrameHub(max_width=160, jpeg_quality=70, max_fps=10.0)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :, 1] = 180
    with hub.viewer() as baseline:
        assert hub.viewer_count == 1
        hub.publish(frame, now=1.0)
        item = hub.wait_for_frame(baseline, timeout=1.0)
        assert item is not None
        seq, jpeg = item
        assert seq == 1
        assert jpeg[:2] == b"\xff\xd8"
        assert jpeg[-2:] == b"\xff\xd9"
        assert len(jpeg) > 50
        assert hub.last_seq == 1

        # Throttling: a second publish 0.01s later is skipped.
        hub.publish(frame, now=1.01)
        assert hub.last_seq == 1

        # Next frame after the configured interval gets a new sequence.
        hub.publish(frame, now=1.2)
        item2 = hub.wait_for_frame(seq, timeout=1.0)
        assert item2 is not None and item2[0] == 2

    assert hub.viewer_count == 0
    # Leaving clears the cached JPEG; a new viewer starts fresh.
    with hub.viewer() as baseline2:
        assert baseline2 == 2
        hub.publish(frame, now=1.21)
        assert hub.wait_for_frame(baseline2, timeout=0.05) is None  # throttled
        hub.publish(frame, now=2.0)
        item3 = hub.wait_for_frame(baseline2, timeout=1.0)
        assert item3 is not None and item3[0] == 3


def test_wait_for_frame_timeout_and_invalid_frame_ignored():
    hub = FrameHub()
    with hub.viewer() as baseline:
        assert hub.wait_for_frame(baseline, timeout=0.05) is None
        hub.publish(None, now=1.0)
        assert hub.wait_for_frame(baseline, timeout=0.05) is None


def test_multiple_viewers_share_sequence():
    hub = FrameHub(max_width=80, max_fps=20.0)
    frame = np.zeros((120, 320, 3), dtype=np.uint8)
    with hub.viewer() as a, hub.viewer() as b:
        assert hub.viewer_count == 2
        hub.publish(frame, now=time.monotonic())
        first = hub.wait_for_frame(a, timeout=1.0)
        second = hub.wait_for_frame(b, timeout=1.0)
        assert first is not None and second is not None
        assert first == second
    assert hub.viewer_count == 0
