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


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    try:
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml.is_file():
            clf = cv2.CascadeClassifier(str(xml))
            if not clf.empty():
                return clf
    except Exception:
        pass
    return None


_FACE_CASCADE: cv2.CascadeClassifier | None = _get_face_cascade()


def is_clean_gameplay_frame(norm_bgr: np.ndarray) -> tuple[bool, str]:
    """Reject black/letterbox frames and streamer facecam overlays in corner quadrants."""
    if norm_bgr is None or norm_bgr.size == 0:
        return False, "empty_frame"
    if float(np.std(norm_bgr)) < 14.0:
        return False, "flat_screen"

    h, w = norm_bgr.shape[:2]
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)

    # Reject thick letterbox / vertical-short black bars (>18% dark border strips)
    top_dark = float(np.mean(gray[: int(h * 0.08), :] < 12))
    bot_dark = float(np.mean(gray[int(h * 0.92) :, :] < 12))
    left_dark = float(np.mean(gray[:, : int(w * 0.08)] < 12))
    right_dark = float(np.mean(gray[:, int(w * 0.92) :] < 12))
    if (top_dark > 0.85 and bot_dark > 0.85) or (left_dark > 0.85 and right_dark > 0.85):
        return False, "letterbox_bars"

    # Reject streamer facecams in the 4 corner quadrants
    if _FACE_CASCADE is not None:
        cw, ch = int(w * 0.34), int(h * 0.42)
        corners = (
            gray[0:ch, 0:cw],
            gray[0:ch, w - cw : w],
            gray[h - ch : h, 0:cw],
            gray[h - ch : h, w - cw : w],
        )
        for roi in corners:
            faces = _FACE_CASCADE.detectMultiScale(roi, scaleFactor=1.15, minNeighbors=5, minSize=(42, 42))
            if len(faces) > 0:
                return False, "streamer_facecam"

    return True, "clean"


def _tighten_unit_body_box(norm_bgr: np.ndarray, cx: int, hp_y: int) -> tuple[int, int, int, int]:
    """Project and tighten a unit body box BELOW the HP bar instead of centered on the sky."""
    h, w = norm_bgr.shape[:2]
    rx1, rx2 = max(0, cx - 56), min(w - 1, cx + 56)
    ry1, ry2 = min(h - 2, hp_y + 8), min(h - 145, hp_y + 150)
    if ry2 <= ry1 + 20 or rx2 <= rx1 + 16:
        return max(0, cx - 36), max(0, hp_y + 6), min(w - 1, cx + 36), min(h - 1, hp_y + 110)

    roi = norm_bgr[ry1:ry2, rx1:rx2]
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 45, 130)
    pts = cv2.findNonZero(edges)
    if pts is not None and len(pts) >= 25:
        bx, by, bw, bh = cv2.boundingRect(pts)
        if bw >= 20 and bh >= 24:
            return rx1 + bx, ry1 + by, rx1 + bx + bw, ry1 + by + bh
    return max(0, cx - 36), ry1, min(w - 1, cx + 36), ry2


def _ocr_box_to_xyxy(raw_box: Any) -> tuple[int, int, int, int] | None:
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        if all(isinstance(v, (int, float)) for v in raw_box):
            x1, y1, x2, y2 = [int(v) for v in raw_box]
            return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        try:
            xs = [int(p[0]) for p in raw_box]
            ys = [int(p[1]) for p in raw_box]
            return min(xs), min(ys), max(xs), max(ys)
        except Exception:
            return None
    return None


def generate_auto_annotations(
    norm_bgr: np.ndarray,
    boxes: list[tuple[Any, str, float]] | None = None,
) -> FrameAnnotation:
    """Run AI perception + decision to auto-populate tight BBoxes and recommended action arrow."""
    ocr_boxes = boxes or []
    bt = sense_bloodtithe_state(ocr_boxes)
    cfg = AutoPlayConfig(mode="bloodtithe")
    dec = classify_screen_and_decide(ocr_boxes, cfg, runs_done=0, norm_bgr=norm_bgr, bloodtithe_state=bt)

    ann = FrameAnnotation(phase=dec.screen_state, reason=dec.reason)
    h, w = norm_bgr.shape[:2]

    # 1. Hand card BBoxes with adaptive width from adjacent slot spacing (no overlap on 9..12 cards)
    cards, dyn_xy = detect_hand_cards_with_xy(norm_bgr, ocr_boxes=ocr_boxes)
    xs_sorted = sorted(xy[0] for xy in dyn_xy.values())
    if len(xs_sorted) >= 2:
        gaps = [xs_sorted[i + 1] - xs_sorted[i] for i in range(len(xs_sorted) - 1) if xs_sorted[i + 1] > xs_sorted[i]]
        half_w = max(22, min(40, int(min(gaps) * 0.46))) if gaps else 36
    else:
        half_w = 36
    for c in cards:
        cx, cy = dyn_xy.get(c.slot_index, (460 + c.slot_index * 80, 620))
        x1, y1 = max(0, cx - half_w), max(0, cy - 66)
        x2, y2 = min(w - 1, cx + half_w), min(h - 1, cy + 66)
        tag = "ULT" if c.is_ultimate else f"{c.star_rank}*"
        ann.boxes.append(BBoxItem(x1, y1, x2, y2, f"#{c.slot_index + 1}:{c.character} {tag}", kind="card"))

    # 2. Battlefield HP bars + unit bodies projected BELOW HP bars
    enemies, allies = detect_battlefield_targets(norm_bgr)
    auras = sense_unit_auras(norm_bgr, enemies, allies)
    for au in auras:
        cx, cy = au.xy
        ann.boxes.append(BBoxItem(max(0, cx - 34), max(0, cy - 8), min(w - 1, cx + 34), min(h - 1, cy + 8), f"{au.side}_hp", kind="hp_bar"))
        bx1, by1, bx2, by2 = _tighten_unit_body_box(norm_bgr, cx, cy)
        lbl = f"{au.side}:{au.afflatus}(B{au.buff_count}/D{au.debuff_count})"
        ann.boxes.append(BBoxItem(bx1, by1, bx2, by2, lbl, kind=au.side))

    # 3. Exact OCR boxes for actionable UI buttons
    _UI_KEYS = ("start", "replay", "adaptive", "confirm", "battle intel", "enemy actions", "victory", "defeat", "auto", "skip")
    for raw_b, txt, conf in ocr_boxes:
        if not txt or conf < 0.45:
            continue
        low = txt.strip().lower()
        if any(k in low for k in _UI_KEYS):
            xyxy = _ocr_box_to_xyxy(raw_b)
            if xyxy is not None:
                x1, y1, x2, y2 = xyxy
                ann.boxes.append(BBoxItem(max(0, x1 - 6), max(0, y1 - 4), min(w - 1, x2 + 6), min(h - 1, y2 + 4), f"ui:{txt.strip()[:20]}", kind="ui_button"))

    # 4. Target-selection 4 portrait squares OR salient QTE crops
    if dec.screen_state == "combat_target":
        mid_strip = norm_bgr[int(h * 0.36) : int(h * 0.65), int(w * 0.12) : int(w * 0.88)]
        if mid_strip.size > 0:
            hsv = cv2.cvtColor(mid_strip, cv2.COLOR_BGR2HSV)
            mask = (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 55)
            cnts, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ox, oy = int(w * 0.12), int(h * 0.36)
            for idx_p, cnt in enumerate(sorted(cnts, key=cv2.contourArea, reverse=True)[:4]):
                x, y, cw, ch = cv2.boundingRect(cnt)
                if 65 <= cw <= 180 and 65 <= ch <= 180:
                    ann.boxes.append(BBoxItem(ox + x, oy + y, ox + x + cw, oy + y + ch, f"portrait_{idx_p + 1}", kind="portrait_target"))
    elif dec.screen_state in ("battling_anim", "unknown", "probe_salient"):
        for _crop, (sx, sy) in extract_salient_crops(norm_bgr, max_crops=2):
            ann.boxes.append(BBoxItem(max(0, sx - 44), max(0, sy - 44), min(w - 1, sx + 44), min(h - 1, sy + 44), "salient_ui", kind="salient"))

    # 5. Recommended action arrow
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
    "card": (70, 220, 110),           # green
    "hp_bar": (255, 220, 80),         # light yellow
    "enemy": (60, 70, 240),           # red
    "ally": (240, 180, 60),           # cyan-blue
    "ui_button": (255, 160, 60),      # blue-orange
    "portrait_target": (180, 110, 255),
    "salient": (230, 80, 220),        # magenta
    "custom": (80, 220, 255),         # gold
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


def batch_clean_and_annotate_frames(
    src_dir: Path,
    out_root: Path,
    ocr_engine: Any | None = None,
    max_images: int = 500,
    write_annotated_preview: bool = False,
) -> dict[str, Any]:
    """Filter streamer/letterbox images from src_dir, classify into screens/<phase>/, and export tight YOLO JSON."""
    src_dir = Path(src_dir)
    out_root = Path(out_root)
    if not src_dir.is_dir():
        return {"kept": 0, "rejected": 0, "reasons": {}, "phases": {}}

    if ocr_engine is None:
        try:
            from core.ocr.ocr_engine import OcrEngine

            ocr_engine = OcrEngine()
        except Exception:
            ocr_engine = None

    imgs = sorted(
        [p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )[:max_images]

    kept = 0
    rejected = 0
    reasons: dict[str, int] = {}
    phases: dict[str, int] = {}

    for img_p in imgs:
        raw = cv2.imread(str(img_p))
        if raw is None:
            rejected += 1
            reasons["unreadable"] = reasons.get("unreadable", 0) + 1
            continue
        norm = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
        ok_clean, reason = is_clean_gameplay_frame(norm)
        if not ok_clean:
            rejected += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            continue

        boxes = ocr_engine.read_boxes(norm) if ocr_engine is not None else []
        ann = generate_auto_annotations(norm, boxes)
        phase = ann.phase or "unknown"
        phase_dir = out_root / "screens" / phase
        phase_dir.mkdir(parents=True, exist_ok=True)

        dest_img = phase_dir / img_p.name
        cv2.imwrite(str(dest_img), norm, [cv2.IMWRITE_JPEG_QUALITY, 90])
        dest_json = dest_img.with_suffix(".json")
        dest_json.write_text(json.dumps(ann.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        if write_annotated_preview:
            cv2.imwrite(str(dest_img.with_name(f"{dest_img.stem}_annotated.png")), render_annotated_frame(norm, ann))

        kept += 1
        phases[phase] = phases.get(phase, 0) + 1

    return {"kept": kept, "rejected": rejected, "reasons": reasons, "phases": phases}
