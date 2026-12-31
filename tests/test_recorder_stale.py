from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from core.capture.recorder import GameRecorder


def test_is_frame_stale_detects_motion_and_freeze() -> None:
    rec = GameRecorder()
    rec._stale_timeout_sec = 5.0

    f_dark = np.zeros((180, 320, 3), dtype=np.uint8)
    f_bright = np.full((180, 320, 3), 200, dtype=np.uint8)

    assert rec._is_frame_stale(f_dark, now=10.0) is False  # counter=1 (init)
    # Next check triggers at counter=8 (6 skipped + 1 checked)
    for _ in range(6):
        assert rec._is_frame_stale(f_dark, now=13.0) is False
    assert rec._is_frame_stale(f_dark, now=13.0) is False  # counter=8

    # Motion resets timer at counter=16
    for _ in range(7):
        rec._is_frame_stale(f_bright, now=14.0)
    assert rec._is_frame_stale(f_bright, now=14.0) is False  # counter=16

    # Frozen >= 5s since t=14.0 -> stale at counter=24 (t=19.5)
    for _ in range(7):
        rec._is_frame_stale(f_bright, now=19.5)
    assert rec._is_frame_stale(f_bright, now=19.5) is True  # counter=24


def test_recorder_auto_stops_on_frozen_frames(monkeypatch, tmp_path: Path) -> None:
    rec = GameRecorder()
    static_frame = np.full((180, 320, 3), 77, dtype=np.uint8)

    monkeypatch.setattr("core.capture.recorder._find_ffmpeg", lambda: None)
    monkeypatch.setattr(rec, "_grab_frame_bgr", lambda *a, **kw: static_frame)

    stopped_events: list[tuple[Path | None, str]] = []
    out_path, _ = rec.start(
        (0, 0, 320, 180),
        tmp_path,
        fps=30,
        hwnd=None,
        stale_timeout_sec=0.35,
        on_auto_stop=lambda p, r: stopped_events.append((p, r)),
    )

    deadline = time.monotonic() + 3.0
    while rec.is_recording and time.monotonic() < deadline:
        time.sleep(0.05)

    assert rec.is_recording is False
    assert len(stopped_events) == 1
    assert stopped_events[0][0] == out_path
    assert "đứng yên" in stopped_events[0][1]
    assert out_path.exists()
