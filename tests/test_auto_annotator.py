from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.auto_annotator import (
    annotate_video_clip,
    generate_auto_annotations,
    render_annotated_frame,
)


def test_generate_auto_annotations_and_render() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rng = np.random.default_rng(55)
    frame[560:685, 420:495] = rng.integers(30, 230, (125, 75, 3), dtype=np.uint8)
    frame[300:308, 200:260] = (20, 30, 230)  # enemy HP bar

    ann = generate_auto_annotations(frame, boxes=[((40, 40, 160, 70), "Round: 2/20", 0.95)])
    assert ann.phase == "combat"
    assert any(b.kind == "card" for b in ann.boxes)
    assert any(b.kind == "enemy" for b in ann.boxes)
    assert len(ann.arrows) >= 1

    vis = render_annotated_frame(frame, ann)
    assert vis.shape == (720, 1280, 3)
    d = ann.to_dict()
    assert len(d["boxes"]) == len(ann.boxes)


def test_annotate_video_clip(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    out = tmp_path / "out_ann.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    frame = np.full((360, 640, 3), 60, dtype=np.uint8)
    for _ in range(4):
        w.write(frame)
    w.release()

    n = annotate_video_clip(src, out, ocr_engine=None, sample_every_n=2)
    assert n == 4
    assert out.exists() and out.stat().st_size > 0
