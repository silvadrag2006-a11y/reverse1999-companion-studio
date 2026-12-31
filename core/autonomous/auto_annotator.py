"""AI Auto-Annotator: generates BBoxes, action arrows, YOLO labels & annotated frames/clips."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .auto_player import AutoPlayConfig, classify_screen_and_decide, sense_bloodtithe_state
from .card_vision import detect_hand_cards_with_xy
from .decision_core import detect_battlefield_targets
from .roi_crop_matcher import extract_salient_crops
from .tactical_evaluator import sense_unit_auras


@dataclass
class BBoxItem:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    kind: str = "card"  # card | enemy | ally | salient | custom


@dataclass
class ArrowItem:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str = ""
    kind: str = "ai"  # ai | custom


@dataclass
class FrameAnnotation:
    phase: str
    reason: str
    boxes: list[BBoxItem] = field(default_factory=list)
    arrows: list[ArrowItem] = field(default_factory=list)

    def to_dict(self, width: int = 1280, height: int = 720) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "reason": self.reason,
            "width": width,
            "height": height,
            "boxes": [
                {
                    "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
                    "label": b.label, "kind": b.kind,
                    "yolo": [
                        round(((b.x1 + b.x2) / 2.0) / width, 5),
                        round(((b.y1 + b.y2) / 2.0) / height, 5),
                        round((b.x2 - b.x1) / width, 5),
                        round((b.y2 - b.y1) / height, 5),
                    ],
                }
                for b in self.boxes
            ],
            "arrows": [
                {"x1": a.x1, "y1": a.y1, "x2": a.x2, "y2": a.y2, "label": a.label, "kind": a.kind}
                for a in self.arrows
            ],
        }


def generate_auto_annotations(
    norm_bgr: np.ndarray,
    boxes: list[tuple[Any, str, float]] | None = None,
) -> FrameAnnotation:
    """Run AI perception + decision to auto-populate BBoxes and recommended action arrow."""
    ocr_boxes = boxes or []
    bt = sense_bloodtithe_state(ocr_boxes)
    cfg = AutoPlayConfig(mode="bloodtithe")
    dec = classify_screen_and_decide(ocr_boxes, cfg, runs_done=0, norm_bgr=norm_bgr, bloodtithe_state=bt)

    ann = FrameAnnotation(phase=dec.screen_state, reason=dec.reason)
    h, w = norm_bgr.shape[:2]

    # 1. Hand card BBoxes
    cards, dyn_xy = detect_hand_cards_with_xy(norm_bgr, ocr_boxes=ocr_boxes)
    for c in cards:
        cx, cy = dyn_xy.get(c.slot_index, (460 + c.slot_index * 80, 620))
        x1, y1 = max(0, cx - 38), max(0, cy - 66)
        x2, y2 = min(w - 1, cx + 38), min(h - 1, cy + 66)
        tag = "ULT" if c.is_ultimate else f"{c.star_rank}*"
        ann.boxes.append(BBoxItem(x1, y1, x2, y2, f"#{c.slot_index + 1}:{c.character} {tag}", kind="card"))

    # 2. Battlefield enemy & ally BBoxes
    enemies, allies = detect_battlefield_targets(norm_bgr)
    auras = sense_unit_auras(norm_bgr, enemies, allies)
    for au in auras:
        cx, cy = au.xy
        x1, y1 = max(0, cx - 38), max(0, cy - 52)
        x2, y2 = min(w - 1, cx + 38), min(h - 1, cy + 36)
        lbl = f"{au.side}:{au.afflatus}(B{au.buff_count}/D{au.debuff_count})"
        ann.boxes.append(BBoxItem(x1, y1, x2, y2, lbl, kind=au.side))

    # 3. Salient QTE / UI crops when not in normal card select
    if dec.screen_state in ("battling_anim", "unknown", "probe_salient"):
        for _crop, (sx, sy) in extract_salient_crops(norm_bgr, max_crops=2):
            ann.boxes.append(BBoxItem(max(0, sx - 44), max(0, sy - 44), min(w - 1, sx + 44), min(h - 1, sy + 44), "salient_ui", kind="salient"))

    # 4. Recommended action arrow
    if dec.action == "drag" and dec.target_xy and dec.drag_to_xy:
        ann.arrows.append(ArrowItem(*dec.target_xy, *dec.drag_to_xy, label=dec.label or "DRAG", kind="ai"))
    elif dec.action == "click" and dec.target_xy:
        tx, ty = dec.target_xy
        if dec.label.startswith("CardSlot-"):
            dest_xy = (allies[0] if (dec.target_hint == "ally" and allies) else (enemies[0] if enemies else (tx, max(60, ty - 140))))
            ann.arrows.append(ArrowItem(tx, ty, dest_xy[0], dest_xy[1], label=dec.label, kind="ai"))
        else:
            ann.arrows.append(ArrowItem(max(20, tx - 70), max(20, ty - 70), tx, ty, label=dec.label or "CLICK", kind="ai"))

    return ann


_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "card": (70, 220, 110),     # green
    "enemy": (60, 70, 240),     # red
    "ally": (240, 180, 60),     # cyan-blue
    "salient": (230, 80, 220),  # magenta
    "custom": (80, 220, 255),   # gold
}


def render_annotated_frame(frame_bgr: np.ndarray, ann: FrameAnnotation) -> np.ndarray:
    """Draw BBoxes, arrows, and phase banner on a copy of frame_bgr."""
    vis = frame_bgr.copy()
    for b in ann.boxes:
        col = _KIND_COLORS.get(b.kind, (80, 220, 255))
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), col, 2)
        cv2.putText(vis, b.label[:28], (b.x1, max(16, b.y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    for a in ann.arrows:
        col = (0, 215, 255) if a.kind == "ai" else (255, 160, 50)
        cv2.arrowedLine(vis, (a.x1, a.y1), (a.x2, a.y2), col, 3, tipLength=0.18)
        if a.label:
            mx, my = (a.x1 + a.x2) // 2, (a.y1 + a.y2) // 2
            cv2.putText(vis, a.label[:24], (mx + 6, max(20, my - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    banner = f"[{ann.phase.upper()}] {ann.reason[:75]}"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 920), 36), (18, 20, 26), -1)
    cv2.putText(vis, banner, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 210, 120), 1, cv2.LINE_AA)
    return vis


def annotate_video_clip(
    src_mp4: Path,
    dest_annotated_mp4: Path,
    ocr_engine: Any | None = None,
    sample_every_n: int = 10,
) -> int:
    """Create an AI-annotated copy of an .mp4 clip (reusing AI annotations across N-frame steps)."""
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    writer = cv2.VideoWriter(str(dest_annotated_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    last_ann: FrameAnnotation | None = None
    idx = 0
    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                break
            norm = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
            if idx % max(1, sample_every_n) == 0 or last_ann is None:
                boxes = ocr_engine.read_boxes(norm) if ocr_engine is not None else []
                last_ann = generate_auto_annotations(norm, boxes)
            writer.write(render_annotated_frame(norm, last_ann))
            idx += 1
    finally:
        cap.release()
        writer.release()
    return idx
