"""Smart context-aware screenshot capture + GitHub archive push & local cleanup."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW") else 0
_GIT_LOCK = threading.Lock()

import cv2
import numpy as np

from .auto_player import AutoPlayConfig, classify_screen_and_decide, sense_bloodtithe_state
from .card_vision import detect_hand_cards_with_xy


@dataclass(frozen=True)
class SnapshotResult:
    ok: bool
    phase: str
    local_path: Path | None
    pushed_to_git: bool
    cleaned_local: bool
    message: str


def build_smart_snapshot_name(
    frame_bgr: np.ndarray,
    boxes: list[tuple[Any, str, float]],
) -> tuple[str, str]:
    """Analyze frame context (phase, round, Bloodtithe, card count) -> (phase, filename)."""
    cfg = AutoPlayConfig(mode="bloodtithe")
    bt = sense_bloodtithe_state(boxes)
    dec = classify_screen_and_decide(boxes, cfg, runs_done=0, norm_bgr=frame_bgr, bloodtithe_state=bt)
    phase = re.sub(r"[^a-z0-9_]+", "_", dec.screen_state.lower()).strip("_") or "unknown"

    tags: list[str] = [phase]
    if bt.round_num > 1 or phase in ("combat", "battling_anim"):
        tags.append(f"r{bt.round_num}")
    if bt.bloodtithe_points > 0:
        tags.append(f"bt{bt.bloodtithe_points}_{bt.max_bloodtithe}")

    cards, _ = detect_hand_cards_with_xy(frame_bgr, ocr_boxes=boxes)
    if cards:
        tags.append(f"c{len(cards)}")
        ults = sum(1 for c in cards if c.is_ultimate)
        if ults:
            tags.append(f"ult{ults}")

    joined = " ".join(t.lower() for _, t, _ in boxes if t)
    if "select a skill target" in joined:
        tags.append("select_target")
    elif "gates of horn" in joined or "adaptive" in joined:
        tags.append("gates_adaptive")

    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = "_".join(tags)
    return phase, f"{ts}_{stem}.png"


def _run_git(args: list[str], cwd: Path, timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
    if timeout_s is None:
        timeout_s = 300 if (args and args[0] == "push") else 60
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            args,
            124,
            stdout="",
            stderr=f"Git lệnh '{' '.join(args[:2])}' quá thời gian ({timeout_s}s).",
        )


def _diagnose_git_auth_error(stderr: str, repo_dir: Path) -> str:
    low = (stderr or "").lower()
    remote_res = _run_git(["remote", "get-url", "origin"], cwd=repo_dir)
    remote_url = (remote_res.stdout or "").strip() or "(không rõ origin)"
    user_res = _run_git(["config", "user.name"], cwd=repo_dir)
    git_user = (user_res.stdout or "").strip() or "(chưa cấu hình user.name)"

    if any(k in low for k in ("403", "authentication", "permission denied", "could not read username", "denied to")):
        return (
            f"Lỗi xác thực GitHub khi push lên '{remote_url}' (git user='{git_user}'). "
            f"Hãy kiểm tra Credential Manager hoặc chạy `gh auth login` / `gh auth setup-git`. "
            f"Chi tiết: {stderr.strip()}"
        )
    return f"Git push thất bại ({remote_url}): {stderr.strip()}"


def _save_replay_digest_before_cleanup(
    repo_dir: Path,
    source_name: str,
    phase: str,
    samples: list[dict[str, Any]],
) -> None:
    """Persist lightweight (~2KB) feature transitions to models/idle_brain/replay_cache before deleting heavy files."""
    if not samples:
        return
    try:
        import json

        cache_dir = repo_dir / "models" / "idle_brain" / "replay_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = cache_dir / f"{Path(source_name).stem}.json"
        out.write_text(
            json.dumps({"source": source_name, "phase": phase, "samples": samples}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _extract_clip_digest(mp4_path: Path, max_samples: int = 16) -> list[dict[str, Any]]:
    from .idle_trainer import extract_hud_state_features

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(10, total // max(1, max_samples)) if total > 0 else 15
    prev_gray: np.ndarray | None = None
    out: list[dict[str, Any]] = []
    idx = 0
    try:
        while len(out) < max_samples:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                norm = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                small = cv2.resize(norm, (64, 36), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    delta = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                    vec = extract_hud_state_features(norm, delta=delta)
                    out.append({"x": vec, "y": 1.0 if delta >= 8.0 else 0.0})
                prev_gray = gray
            idx += 1
    finally:
        cap.release()
    return out


def push_snapshot_to_github(
    file_paths: Path | list[Path],
    repo_dir: Path,
    phase: str,
    cleanup_local: bool = True,
) -> tuple[bool, bool, str]:
    """Stage, commit, and push snapshot/annotations to origin; delete local files ONLY after push succeeds."""
    paths = [file_paths] if isinstance(file_paths, Path) else list(file_paths)
    rels = [p.relative_to(repo_dir).as_posix() for p in paths if p.exists()]
    if not rels:
        return False, False, "Không có file để push."
    with _GIT_LOCK:
        add_res = _run_git(["add", *rels], cwd=repo_dir)
        if add_res.returncode != 0:
            return False, False, f"git add lỗi: {add_res.stderr.strip()}"

        cm_res = _run_git(["commit", "-m", f"data(snapshot): archive {phase} ({paths[0].name})"], cwd=repo_dir)
        if cm_res.returncode != 0:
            return False, False, f"git commit lỗi: {(cm_res.stderr or cm_res.stdout).strip()}"

        push_res = _run_git(["push", "origin", "HEAD"], cwd=repo_dir)
        if push_res.returncode != 0:
            gh_fix = subprocess.run(
                ["gh", "auth", "setup-git"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                creationflags=_NO_WINDOW,
            )
            if gh_fix.returncode == 0:
                push_res = _run_git(["push", "origin", "HEAD"], cwd=repo_dir)

        if push_res.returncode != 0:
            return False, False, _diagnose_git_auth_error(push_res.stderr, repo_dir)

        cleaned = False
        if cleanup_local:
            existing_rels = [rel for rel, p in zip(rels, paths) if p.exists()]
            if existing_rels:
                _run_git(["update-index", "--skip-worktree", *existing_rels], cwd=repo_dir)
            for p in paths:
                if p.exists():
                    p.unlink(missing_ok=True)
            cleaned = True

    return True, cleaned, f"Đã lưu & push {len(rels)} file ('{rels[0]}') lên GitHub" + (" (đã dọn local)" if cleaned else "")


def capture_and_archive_snapshot(
    frame_bgr: np.ndarray,
    repo_dir: Path,
    ocr_engine: Any | None = None,
    push_git: bool = True,
    cleanup_local: bool = True,
    annotation: Any | None = None,
) -> SnapshotResult:
    """Analyze a 1280x720 frame, save clean + AI-annotated PNG + JSON, push to GitHub, and clean local."""
    import json
    from .auto_annotator import generate_auto_annotations, render_annotated_frame

    if frame_bgr is None or frame_bgr.size == 0:
        return SnapshotResult(False, "unknown", None, False, False, "Frame rỗng, không thể chụp.")

    if ocr_engine is None and annotation is None:
        from core.ocr.ocr_engine import OcrEngine

        ocr_engine = OcrEngine()

    norm = cv2.resize(frame_bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    boxes = ocr_engine.read_boxes(norm) if ocr_engine is not None else []
    phase, fname = build_smart_snapshot_name(norm, boxes)
    dest = repo_dir / "datasets" / "cv_classifier" / "archive" / phase / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), norm)

    ann = annotation if annotation is not None else generate_auto_annotations(norm, boxes)
    ann_png = dest.with_name(f"{dest.stem}_annotated.png")
    ann_json = dest.with_suffix(".json")
    cv2.imwrite(str(ann_png), render_annotated_frame(norm, ann))
    ann_json.write_text(json.dumps(ann.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    files = [dest, ann_png, ann_json]
    if not push_git:
        return SnapshotResult(True, phase, dest, False, False, f"Đã lưu ảnh + chú thích '{dest.name}' (chỉ local).")

    pushed, cleaned, msg = push_snapshot_to_github(files, repo_dir, phase, cleanup_local=cleanup_local)
    if pushed and cleaned:
        from .idle_trainer import extract_hud_state_features

        vec = extract_hud_state_features(norm, delta=12.0 if (ann.boxes or ann.arrows) else 0.0)
        _save_replay_digest_before_cleanup(
            repo_dir,
            dest.name,
            phase,
            [{"x": vec, "y": 1.0 if (ann.boxes or ann.arrows) else 0.0}],
        )
    return SnapshotResult(pushed, phase, None if cleaned else dest, pushed, cleaned, msg)


def _split_video_to_chunks(
    src: Path,
    out_dir: Path,
    max_chunk_mb: float = 35.0,
    progress_cb: Any | None = None,
) -> list[Path]:
    """Split a large MP4 into sequential part_NNN.mp4 chunks each <= max_chunk_mb."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0:
        fps = 15.0
    stride = 2 if fps >= 20.0 else 1
    out_fps = fps / stride
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Path] = []
    part_idx = 1
    part_path = out_dir / f"part_{part_idx:03d}.mp4"
    writer = cv2.VideoWriter(str(part_path), fourcc, out_fps, (w, h))
    frames_read = 0
    frames_in_part = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_read += 1
            if (frames_read - 1) % stride != 0:
                continue
            writer.write(frame)
            frames_in_part += 1
            if frames_in_part % 20 == 0 and part_path.exists():
                cur_mb = part_path.stat().st_size / (1024 * 1024)
                if cur_mb >= max_chunk_mb:
                    writer.release()
                    chunks.append(part_path)
                    if progress_cb:
                        progress_cb(f"✂️ Đã cắt xong phần {part_idx} ({cur_mb:.1f} MB)...")
                    part_idx += 1
                    part_path = out_dir / f"part_{part_idx:03d}.mp4"
                    writer = cv2.VideoWriter(str(part_path), fourcc, out_fps, (w, h))
                    frames_in_part = 0
    finally:
        writer.release()
        cap.release()

    if frames_in_part > 0 and part_path.exists() and part_path.stat().st_size > 0:
        chunks.append(part_path)
    elif part_path.exists() and frames_in_part == 0:
        part_path.unlink(missing_ok=True)
    return chunks


def archive_clip_to_github(
    clip_path: Path,
    repo_dir: Path,
    ocr_engine: Any | None = None,
    push_git: bool = True,
    cleanup_local: bool = True,
    max_mb: float = 90.0,
    progress_cb: Any | None = None,
) -> SnapshotResult:
    """Analyze a recorded .mp4 clip, auto-split into a subfolder if > max_mb, push to GitHub, and delete local."""
    import shutil

    src = Path(clip_path)
    if not src.exists() or not src.is_file():
        return SnapshotResult(False, "unknown", None, False, False, f"Không tìm thấy clip: {src}")

    # Sample middle frame to name clip by its combat/modal context
    phase = "clip"
    clip_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{src.stem}.mp4"
    cap = cv2.VideoCapture(str(src))
    if cap.isOpened():
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ok, raw = cap.read()
        cap.release()
        if ok and raw is not None:
            if ocr_engine is None:
                from core.ocr.ocr_engine import OcrEngine

                ocr_engine = OcrEngine()
            norm = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
            boxes = ocr_engine.read_boxes(norm)
            phase, snap_name = build_smart_snapshot_name(norm, boxes)
            clip_name = snap_name.replace(".png", ".mp4")

    repo_dir = Path(repo_dir)
    base_dir = repo_dir / "datasets" / "cv_classifier" / "archive_clips" / phase
    size_mb = src.stat().st_size / (1024 * 1024)

    if size_mb <= max_mb:
        dest = base_dir / clip_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

        files_to_push = [dest]
        try:
            from .auto_annotator import annotate_video_clip

            ann_mp4 = dest.with_name(f"{dest.stem}_annotated.mp4")
            if annotate_video_clip(dest, ann_mp4, ocr_engine=None, sample_every_n=12) > 0:
                if (dest.stat().st_size + ann_mp4.stat().st_size) / (1024 * 1024) <= max_mb:
                    files_to_push.append(ann_mp4)
                else:
                    ann_mp4.unlink(missing_ok=True)
        except Exception:
            pass

        if not push_git:
            return SnapshotResult(True, phase, dest, False, False, f"Đã lưu clip '{dest.name}' (chỉ local).")

        pushed, cleaned, msg = push_snapshot_to_github(files_to_push, repo_dir, f"clip:{phase}", cleanup_local=cleanup_local)
        if pushed and cleanup_local:
            _save_replay_digest_before_cleanup(repo_dir, dest.name, phase, _extract_clip_digest(src))
            src.unlink(missing_ok=True)
        return SnapshotResult(pushed, phase, None if cleaned else dest, pushed, cleaned, msg)

    # Large clip (> max_mb): split into smaller chunks inside a dedicated subfolder
    clip_folder = base_dir / Path(clip_name).stem
    chunk_limit = min(35.0, max_mb * 0.45)
    if progress_cb:
        progress_cb(f"✂️ Clip '{src.name}' nặng {size_mb:.1f} MB — đang cắt nhỏ vào '{clip_folder.name}/'...")
    chunks = _split_video_to_chunks(src, clip_folder, max_chunk_mb=chunk_limit, progress_cb=progress_cb)
    if not chunks:
        return SnapshotResult(False, phase, src, False, False, f"Không thể cắt nhỏ clip '{src.name}' ({size_mb:.1f} MB).")

    if not push_git:
        return SnapshotResult(
            True,
            phase,
            clip_folder,
            False,
            False,
            f"Đã cắt '{src.name}' ({size_mb:.1f} MB) thành {len(chunks)} phần trong '{clip_folder.name}/' (chỉ local).",
        )

    all_cleaned = True
    for idx, chunk in enumerate(chunks, start=1):
        if progress_cb:
            progress_cb(f"☁️ Đang đẩy phần {idx}/{len(chunks)} ({chunk.name}) lên GitHub...")
        pushed, cleaned, msg = push_snapshot_to_github(
            [chunk],
            repo_dir,
            f"clip:{phase} ({idx}/{len(chunks)})",
            cleanup_local=cleanup_local,
        )
        all_cleaned = all_cleaned and cleaned
        if not pushed:
            return SnapshotResult(
                False,
                phase,
                clip_folder,
                False,
                False,
                f"Lỗi khi đẩy phần {idx}/{len(chunks)} của '{src.name}': {msg}",
            )

    if cleanup_local and all_cleaned:
        _save_replay_digest_before_cleanup(repo_dir, Path(clip_name).name, phase, _extract_clip_digest(src))
        src.unlink(missing_ok=True)
        try:
            if clip_folder.exists() and not any(clip_folder.iterdir()):
                clip_folder.rmdir()
        except Exception:
            pass

    return SnapshotResult(
        True,
        phase,
        None if all_cleaned else clip_folder,
        True,
        all_cleaned,
        f"Đã cắt '{src.name}' ({size_mb:.1f} MB) thành {len(chunks)} phần trong '{clip_folder.name}/', push GitHub & dọn local thành công.",
    )
