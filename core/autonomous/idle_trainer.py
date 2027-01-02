"""Continuous Sleep-Wake Idle Micro-Trainer for Reverse: 1999 Companion Studio.

Runs independently in the background (even when the game is closed) whenever the system
is idle (CPU below threshold and no heavy Studio task is active). Automatically pauses
and yields resources if CPU spikes or Auto Play / Recorder becomes active.

Micro-learning pipeline ("tích tiểu thành đại"):
1. Knowledge Distillation: compiles character skills, insights & guides into O(1)
   `models/idle_brain/character_tactics.json`.
2. Scenario Anticipation Cache: pre-computes responses for common & edge-case combat
   situations into `models/idle_brain/scenario_cache.json`.
3. Replay & Unknown-Crop Clustering: analyzes recorded MP4s & `unknown_crops/` to learn
   Before->Action->After transitions and recurring unknown icons.
4. Shadow Benchmark Gate: updates `ActionPolicyNN` using a mixed Replay Buffer ONLY
   when validation accuracy >= previous best (prevents catastrophic forgetting).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .action_policy_nn import FEATURE_DIM, ActionPolicyNN
from .auto_annotator import generate_auto_annotations, is_clean_gameplay_frame
from .card_vision import detect_hand_cards
from .decision_core import FEATURE_DIM as BRAIN_FEATURE_DIM, MultiLayerDecisionBrain
from .ui_graph import compute_dhash, hamming_distance

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW") else 0

_YT_QUERIES = [
    "Reverse 1999 gameplay combat",
    "Reverse 1999 Mane's Bulletin gameplay",
    "Reverse 1999 Limbo gameplay",
    "Reverse 1999 Reveries gameplay",
    "Reverse 1999 Bloodtithe Nautika gameplay",
    "Reverse 1999 UTTU gameplay",
    "Reverse 1999 Artificial Somnambulism gameplay",
    "Reverse 1999 Series of Dusks gameplay",
    "Reverse 1999 Reveries in the Rain 400M",
    "Reverse 1999 Reveries in the Rain 500M",
    "Reverse 1999 Raid SSS gameplay",
    "Reverse 1999 Semmelweis gameplay",
    "Reverse 1999 Rubuska gameplay",
    "Reverse 1999 Anjo Nala gameplay",
    "Reverse 1999 Lucy gameplay",
    "Reverse 1999 Windsong gameplay",
    "Reverse 1999 Fatutu gameplay",
    "Reverse 1999 Flutterpage gameplay",
    "Reverse 1999 Kakania Isolde gameplay",
    "Reverse 1999 boss fight showcase",
]
_YT_TITLE_BLACKLIST = (
    "ost", "music", "lyric", "trailer", "pv", "tier list", "pull",
    "summon", "gacha", "reaction", "podcast", "shorts", "meme", "lore",
)


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def sample_cpu_percent(interval_sec: float = 0.25) -> float:
    """Measure overall Windows CPU usage (%) via GetSystemTimes with zero extra deps."""
    if sys.platform != "win32":
        return 0.0
    try:
        k32 = ctypes.windll.kernel32
        idle1, kern1, user1 = _FILETIME(), _FILETIME(), _FILETIME()
        idle2, kern2, user2 = _FILETIME(), _FILETIME(), _FILETIME()
        if not k32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
            return 0.0
        time.sleep(max(0.05, interval_sec))
        if not k32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
            return 0.0
        d_idle = _ft_to_int(idle2) - _ft_to_int(idle1)
        d_total = (_ft_to_int(kern2) - _ft_to_int(kern1)) + (_ft_to_int(user2) - _ft_to_int(user1))
        if d_total <= 0:
            return 0.0
        busy = max(0.0, min(100.0, (1.0 - (d_idle / float(d_total))) * 100.0))
        return round(busy, 1)
    except Exception:
        return 0.0


@dataclass
class IdleCycleReport:
    ok: bool
    paused: bool
    cpu_percent: float
    chars_compiled: int = 0
    scenarios_ready: int = 0
    clips_scanned: int = 0
    unknown_clusters: int = 0
    yt_harvested: int = 0
    policy_val_acc: float = 0.0
    policy_promoted: bool = False
    message: str = ""


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace so crashes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _check_host_reachable(host: str, port: int = 443, timeout_sec: float = 2.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def extract_hud_state_features(norm_bgr: np.ndarray, delta: float = 0.0, hand_count: int | None = None) -> list[float]:
    """Extract 14 meaningful HUD/combat features (cards bar, boss HP, Bloodtithe, battlefield, motion)."""
    if norm_bgr is None or norm_bgr.size == 0:
        return [0.0] * FEATURE_DIM
    if norm_bgr.shape[1] != 1280 or norm_bgr.shape[0] != 720:
        norm_bgr = cv2.resize(norm_bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    if hand_count is None:
        try:
            hand_count = len(detect_hand_cards(norm_bgr))
        except Exception:
            hand_count = 0

    hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)

    # Bottom card bar (y=554..691, x=179..1126)
    bot_g = gray[554:691, 179:1126]
    bot_mean = float(np.mean(bot_g)) / 255.0
    bot_std = min(1.0, float(np.std(bot_g)) / 80.0)
    bot_edge = min(1.0, float(np.mean(np.abs(np.diff(bot_g.astype(np.float32), axis=1)))) / 25.0)

    # Boss / enemy HP bar area (y=30..200, x=250..900)
    top_h = hsv[30:200, 250:900]
    top_val = float(np.mean(top_h[:, :, 2])) / 255.0
    top_sat = float(np.mean(top_h[:, :, 1])) / 255.0
    top_std = min(1.0, float(np.std(top_h[:, :, 2])) / 80.0)

    # Bloodtithe / right HUD (y=250..490, x=920..1230)
    bt_bgr = norm_bgr[250:490, 920:1230]
    bt_hsv = hsv[250:490, 920:1230]
    bt_red = float(np.mean(bt_bgr[:, :, 2])) / 255.0
    bt_sat = float(np.mean(bt_hsv[:, :, 1])) / 255.0
    bt_val = float(np.mean(bt_hsv[:, :, 2])) / 255.0

    # Center battlefield (y=216..518, x=128..1152)
    mid_h = hsv[216:518, 128:1152]
    mid_sat = float(np.mean(mid_h[:, :, 1])) / 255.0
    mid_val = float(np.mean(mid_h[:, :, 2])) / 255.0
    mid_std = min(1.0, float(np.std(mid_h[:, :, 2])) / 80.0)

    feats = [
        min(1.0, float(hand_count) / 8.0),
        bot_mean, bot_std, bot_edge,
        top_val, top_sat, top_std,
        bt_red, bt_sat, bt_val,
        mid_sat, mid_val, mid_std,
        min(1.0, float(delta) / 40.0),
    ]
    return [round(float(v), 4) for v in feats]


def _is_valid_yt_gameplay_meta(meta: dict[str, Any], seen_ids: set[str]) -> bool:
    vid = str(meta.get("id") or "").strip()
    if not vid or vid in seen_ids:
        return False
    dur = float(meta.get("duration") or 0.0)
    if dur < 60.0 or dur > 720.0:
        return False
    title = str(meta.get("title") or "").lower()
    if not ("reverse" in title or "1999" in title):
        return False
    if any(bad in title for bad in _YT_TITLE_BLACKLIST):
        return False
    return True


class IdleMicroTrainer:
    """Sleep-wake continual micro-trainer with CPU/busy guard and Shadow Benchmark Gate."""

    def __init__(
        self,
        repo_root: Path,
        cpu_threshold: float = 45.0,
        cycle_sleep_sec: float = 120.0,
        enable_youtube: bool = True,
        yt_cooldown_sec: float = 300.0,
        min_free_gb: float = 2.0,
        is_busy_cb: Callable[[], bool] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.brain_dir = self.repo_root / "models" / "idle_brain"
        self.cpu_threshold = float(cpu_threshold)
        self.cycle_sleep_sec = float(cycle_sleep_sec)
        self.enable_youtube = bool(enable_youtube)
        self.yt_cooldown_sec = float(yt_cooldown_sec)
        self.min_free_gb = float(min_free_gb)
        self._is_busy_cb = is_busy_cb
        self._on_log = on_log

        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self.cycles_done = 0
        self._session_started_at: float = 0.0
        self._session_yt_total: int = 0
        self._session_promotions: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _log(self, level: str, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        try:
            log_path = self.repo_root / "logs" / "idle_trainer.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
                bak = log_path.with_suffix(".log.1")
                bak.unlink(missing_ok=True)
                os.replace(log_path, bak)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass
        if self._on_log is not None:
            self._on_log(level, msg)

    def _write_heartbeat(self, status: str, note: str = "") -> None:
        try:
            _atomic_write_json(
                self.brain_dir / "heartbeat.json",
                {
                    "ts": time.time(),
                    "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "pid": os.getpid(),
                    "status": status,
                    "cycles_done": self.cycles_done,
                    "note": note[:200],
                },
            )
        except Exception:
            pass

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_ev.clear()
        self._session_started_at = time.time()
        self._session_yt_total = 0
        self._session_promotions = 0
        self._write_heartbeat("STARTING", "IdleMicroTrainer starting")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._log("INFO", f"🌙 Idle Micro-Trainer đã bật (ngưỡng nhường CPU >= {self.cpu_threshold:.0f}%).")

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._write_heartbeat("STOPPED", "IdleMicroTrainer stopped")
        self._log("INFO", "🌙 Đã tắt Idle Micro-Trainer.")

    def _should_yield(self) -> tuple[bool, float, str]:
        if self._is_busy_cb is not None:
            try:
                if self._is_busy_cb():
                    return True, 0.0, "Tác vụ Studio/Game đang bận"
            except Exception:
                pass
        cpu = sample_cpu_percent(0.2)
        if cpu >= self.cpu_threshold:
            return True, cpu, f"CPU cao ({cpu:.1f}% >= {self.cpu_threshold:.0f}%)"
        return False, cpu, ""

    def _load_state(self) -> dict[str, Any]:
        p = self.brain_dir / "trainer_state.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "knowledge_hash": "",
            "processed_clips": [],
            "processed_digests": [],
            "seen_yt_ids": [],
            "yt_query_idx": 0,
            "next_yt_at": 0.0,
            "yt_backoff_sec": self.yt_cooldown_sec,
            "source_health": {
                "youtube": {"failures": 0, "cooldown_until": 0.0},
                "prydwen": {"failures": 0, "cooldown_until": 0.0},
            },
            "best_val_acc": 0.0,
            "best_val_loss": 999.0,
            "last_train_sig": "",
            "replay_samples": [],
            "cycles": 0,
        }

    def _save_state(self, st: dict[str, Any]) -> None:
        _atomic_write_json(self.brain_dir / "trainer_state.json", st)

    def _load_lots(self) -> dict[str, dict[str, Any]]:
        p = self.brain_dir / "pipeline_lots.json"
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {}

    def _save_lots(self, lots: dict[str, dict[str, Any]]) -> None:
        # Keep latest 500 lots to prevent unbounded manifest growth
        if len(lots) > 500:
            keys = sorted(lots.keys(), key=lambda k: float(lots[k].get("updated_at") or 0.0))[-500:]
            lots = {k: lots[k] for k in keys}
        _atomic_write_json(self.brain_dir / "pipeline_lots.json", lots)

    def _set_lot_stage(
        self,
        lots: dict[str, dict[str, Any]],
        lot_id: str,
        stage: str,
        source: str,
        note: str = "",
    ) -> None:
        """Update lot lifecycle stage: STAGED -> LEARNING -> LEARNED -> PURGED (or FAILED_RETRY)."""
        lots[lot_id] = {
            "lot_id": lot_id,
            "source": source,
            "stage": stage,
            "note": note,
            "updated_at": time.time(),
        }

    def _get_yt_tmp_dir(self) -> Path:
        """Prefer D:\\r1999_idle_tmp when D: exists (only when repo is not a pytest temp dir)."""
        if Path(r"D:\\").is_dir() and "pytest" not in str(self.repo_root).lower():
            d_tmp = Path(r"D:\r1999_idle_tmp")
            d_tmp.mkdir(parents=True, exist_ok=True)
            return d_tmp
        yt_tmp = self.brain_dir / "yt_tmp"
        yt_tmp.mkdir(parents=True, exist_ok=True)
        return yt_tmp

    def _cleanup_orphan_tmp_files(self) -> int:
        """Remove leftover .mp4/.part files in yt_tmp from prior crashes/interruptions."""
        yt_tmp = self._get_yt_tmp_dir()
        if not yt_tmp.is_dir():
            return 0
        removed = 0
        now = time.time()
        for f in yt_tmp.iterdir():
            try:
                if f.is_file() and (now - f.stat().st_mtime) > 300.0:
                    f.unlink(missing_ok=True)
                    removed += 1
            except Exception:
                pass
        return removed

    def distill_character_knowledge(self, state: dict[str, Any]) -> int:
        """Compile character skills & guides into fast O(1) tactical lookup table."""
        sources: list[Path] = []
        prydwen_skills = self.repo_root / "games" / "reverse_1999" / "knowledge" / "prydwen_skills.json"
        if prydwen_skills.is_file():
            sources.append(prydwen_skills)
        cleaned_chars = self.repo_root / "datasets" / "cv_classifier" / "cleaned" / "characters.json"
        if cleaned_chars.is_file():
            sources.append(cleaned_chars)
        arc_dir = self.repo_root / "games" / "reverse_1999" / "knowledge" / "arcanists"
        if arc_dir.is_dir():
            sources.extend(sorted(arc_dir.glob("*.json"))[:200])

        h = hashlib.sha1()
        for p in sources:
            try:
                st = p.stat()
                h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}|".encode("utf-8"))
            except Exception:
                pass
        sig = h.hexdigest()

        out_path = self.brain_dir / "character_tactics.json"
        if sig == state.get("knowledge_hash") and out_path.is_file():
            try:
                return len(json.loads(out_path.read_text(encoding="utf-8")).get("characters", {}))
            except Exception:
                pass

        tactics: dict[str, dict[str, Any]] = {}
        for src_json in (prydwen_skills, cleaned_chars):
            if not src_json.is_file():
                continue
            try:
                raw = json.loads(src_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("characters"), dict):
                    items = raw["characters"].values()
                elif isinstance(raw, dict):
                    items = raw.values()
                else:
                    items = raw
                for ch in items:
                    if not isinstance(ch, dict):
                        continue
                    slug = str(ch.get("slug") or ch.get("name") or "").strip().lower()
                    if not slug:
                        continue
                    skills = ch.get("skills") or []
                    roles = list(ch.get("roles") or []) if isinstance(ch.get("roles"), list) else []
                    for sk in skills if isinstance(skills, list) else []:
                        txt = f"{sk.get('name', '')} {sk.get('desc', '')}".lower()
                        if any(k in txt for k in ("heal", "cure", "hp")):
                            roles.append("heal")
                        if any(k in txt for k in ("bloodtithe", "hp loss", "consume hp", "sacrifice")):
                            roles.append("bloodtithe")
                        if any(k in txt for k in ("buff", "shield", "dmg bonus", "crit")):
                            roles.append("buff")
                        if any(k in txt for k in ("debuff", "poison", "burn", "bleed", "weak")):
                            roles.append("debuff")
                    tactics[slug] = {
                        "name": ch.get("name", slug),
                        "afflatus": ch.get("afflatus", "unknown"),
                        "dmg_type": ch.get("dmg_type", "unknown"),
                        "rarity": ch.get("rarity", 0),
                        "roles": sorted(set(str(r).lower() for r in roles if r)) or ["attack"],
                        "skill_count": len(skills) if isinstance(skills, list) else 0,
                    }
            except Exception:
                pass

        for p in (arc_dir.glob("*.json") if arc_dir.is_dir() else []):
            try:
                ch = json.loads(p.read_text(encoding="utf-8"))
                slug = str(ch.get("slug") or p.stem).strip().lower()
                if slug not in tactics:
                    tactics[slug] = {
                        "name": ch.get("name", slug),
                        "afflatus": ch.get("afflatus", "unknown"),
                        "rarity": ch.get("rarity", 0),
                        "roles": ch.get("roles", ["attack"]),
                        "skill_count": len(ch.get("skills", []) or []),
                    }
            except Exception:
                pass

        self.brain_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"updated_at": time.time(), "characters": tactics}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        state["knowledge_hash"] = sig
        return len(tactics)

    def build_scenario_anticipation_cache(self) -> int:
        """Pre-compile O(1) responses for anticipated combat/UI edge-case scenarios."""
        scenarios = {
            "bloodtithe_ready": {
                "condition": "bloodtithe >= max_threshold",
                "action": "release_ultimate_priority",
                "reason": "Bloodtithe đạt ngưỡng vàng -> xả Ultimate dồn sát thương",
            },
            "low_hp_emergency": {
                "condition": "team_hp_pct <= 35",
                "action": "prioritize_heal_or_shield",
                "reason": "HP đồng minh thấp -> ưu tiên thẻ Heal/Shield để tránh thua",
            },
            "counter_aura_detected": {
                "condition": "enemy_has_counter_or_immune",
                "action": "switch_target_or_use_buff",
                "reason": "Địch có phản đòn/miễn nhiễm -> né đánh trực diện, dùng buff/đổi mục tiêu",
            },
            "select_skill_target": {
                "condition": "modal == select_skill_target",
                "action": "pick_carry_ally_by_portrait",
                "reason": "Bảng chọn mục tiêu đồng minh -> ưu tiên Carry DPS",
            },
            "target_loop_stuck": {
                "condition": "same_card_and_target_repeated >= 2",
                "action": "rotate_card_or_probe_salient",
                "reason": "Thẻ không tiêu thụ -> đổi thẻ khác hoặc dò vùng sáng QTE",
            },
            "unknown_qte_modal": {
                "condition": "unknown_screen_or_ult_cutscene",
                "action": "probe_salient_and_save_unknown_crop",
                "reason": "Frame lạ/QTE -> bấm vùng sáng nổi bật & lưu mẫu học bổ sung",
            },
        }
        self.brain_dir.mkdir(parents=True, exist_ok=True)
        (self.brain_dir / "scenario_cache.json").write_text(
            json.dumps({"updated_at": time.time(), "scenarios": scenarios}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return len(scenarios)

    def replay_clips_and_cluster_unknowns(self, state: dict[str, Any], max_clips_per_cycle: int = 2) -> tuple[int, int]:
        """Extract motion/outcome transitions from new clips and cluster unknown_crops by dhash."""
        processed: set[str] = set(state.get("processed_clips") or [])
        replay_buf: list[dict[str, Any]] = list(state.get("replay_samples") or [])
        clips_scanned = 0

        rec_dirs = [
            self.repo_root / "logs" / "recordings",
            self.repo_root / "datasets" / "cv_classifier" / "archive_clips",
        ]
        candidates: list[Path] = []
        for d in rec_dirs:
            if d.is_dir():
                candidates.extend(sorted(d.rglob("*.mp4")))

        for mp4 in candidates:
            key = f"{mp4.name}:{mp4.stat().st_size}"
            if key in processed:
                continue
            if clips_scanned >= max_clips_per_cycle:
                break
            cap = cv2.VideoCapture(str(mp4))
            if not cap.isOpened():
                processed.add(key)
                continue
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(10, total // 16) if total > 0 else 10
            prev_gray: np.ndarray | None = None
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    norm = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                    small = cv2.resize(norm, (64, 36), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        delta = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                        reward = 1.0 if delta >= 8.0 else 0.0
                        vec = extract_hud_state_features(norm, delta=delta)
                        replay_buf.append({"x": vec, "y": reward})
                    prev_gray = gray
                idx += 1
            cap.release()
            processed.add(key)
            clips_scanned += 1

        # Cluster unknown_crops by perceptual dhash similarity
        unk_dir = self.repo_root / "datasets" / "cv_classifier" / "unknown_crops"
        clusters: list[dict[str, Any]] = []
        if unk_dir.is_dir():
            for img_p in sorted(unk_dir.rglob("*.png"))[:300]:
                img = cv2.imread(str(img_p))
                if img is None:
                    continue
                dh = compute_dhash(img)
                matched = False
                for cl in clusters:
                    if hamming_distance(dh, cl["dhash"]) <= 8:
                        cl["count"] += 1
                        matched = True
                        break
                if not matched:
                    clusters.append({"dhash": dh, "sample": img_p.name, "count": 1})

        self.brain_dir.mkdir(parents=True, exist_ok=True)
        (self.brain_dir / "unknown_clusters.json").write_text(
            json.dumps({"updated_at": time.time(), "clusters": clusters}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Ingest lightweight replay_cache digests left behind by Extract-Before-Cleanup
        dig_dir = self.brain_dir / "replay_cache"
        processed_digests: set[str] = set(state.get("processed_digests") or [])
        if dig_dir.is_dir():
            for jp in sorted(dig_dir.glob("*.json")):
                if jp.name in processed_digests:
                    continue
                try:
                    data = json.loads(jp.read_text(encoding="utf-8"))
                    for s in data.get("samples") or []:
                        if isinstance(s, dict) and len(s.get("x") or []) == FEATURE_DIM:
                            replay_buf.append({"x": s["x"], "y": float(s.get("y", 0.0))})
                    processed_digests.add(jp.name)
                except Exception:
                    processed_digests.add(jp.name)

        state["processed_clips"] = sorted(processed)[-500:]
        state["processed_digests"] = sorted(processed_digests)[-1000:]
        state["replay_samples"] = replay_buf[-600:]
        return clips_scanned, len(clusters)

    def harvest_youtube_gameplay(self, state: dict[str, Any]) -> tuple[int, str]:
        """Zero-token YouTube gameplay harvester with disk guard, rate-limit backoff & visual gate."""
        if not self.enable_youtube:
            return 0, ""
        now = time.time()
        if now < float(state.get("next_yt_at") or 0.0):
            return 0, ""

        yt_tmp = self._get_yt_tmp_dir()
        try:
            free_gb = shutil.disk_usage(yt_tmp).free / (1024 ** 3)
            if free_gb < self.min_free_gb:
                state["next_yt_at"] = now + self.yt_cooldown_sec
                return 0, f"Bỏ qua YouTube vì ổ chứa '{yt_tmp}' còn {free_gb:.1f} GB (< {self.min_free_gb:.1f} GB)"
        except Exception:
            pass

        queries_idx = int(state.get("yt_query_idx") or 0) % len(_YT_QUERIES)
        query = _YT_QUERIES[queries_idx]
        state["yt_query_idx"] = (queries_idx + 1) % len(_YT_QUERIES)
        seen_ids: set[str] = set(state.get("seen_yt_ids") or [])

        try:
            search_res = subprocess.run(
                [
                    sys.executable, "-m", "yt_dlp",
                    "--dump-json", "--flat-playlist", "--no-playlist",
                    f"ytsearch25:{query}",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=35,
                creationflags=_NO_WINDOW,
            )
        except Exception as exc:
            backoff = min(7200.0, float(state.get("yt_backoff_sec") or self.yt_cooldown_sec) * 2.0)
            state["yt_backoff_sec"] = backoff
            state["next_yt_at"] = now + backoff
            return 0, f"YouTube search lỗi ({exc})"

        if search_res.returncode != 0:
            backoff = min(7200.0, float(state.get("yt_backoff_sec") or self.yt_cooldown_sec) * 2.0)
            state["yt_backoff_sec"] = backoff
            state["next_yt_at"] = now + backoff
            return 0, "YouTube tạm giới hạn/lỗi mạng — tự lùi lịch"

        candidates: list[dict[str, Any]] = []
        for line in (search_res.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                meta = json.loads(line)
                if _is_valid_yt_gameplay_meta(meta, seen_ids):
                    candidates.append(meta)
                    if len(candidates) >= 3:
                        break
            except Exception:
                continue

        if not candidates:
            state["next_yt_at"] = now + self.yt_cooldown_sec
            return 0, f"Không có video YouTube gameplay mới cho '{query}'"

        js_args = ["--js-runtimes", "node"] if shutil.which("node") else []
        last_err = ""
        for chosen in candidates:
            vid = str(chosen["id"])
            seen_ids.add(vid)
            state["seen_yt_ids"] = sorted(seen_ids)[-1000:]

            out_tmpl = yt_tmp / f"{vid}.%(ext)s"
            out_mp4: Path | None = None
            url = f"https://www.youtube.com/watch?v={vid}"

            try:
                dl_res = subprocess.run(
                    [
                        sys.executable, "-m", "yt_dlp",
                        *js_args,
                        "--no-playlist",
                        "-f", "best[height<=480]/worst",
                        "--max-filesize", "45M",
                        "-o", str(out_tmpl),
                        url,
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180,
                    creationflags=_NO_WINDOW,
                )
                dl_files = [p for p in yt_tmp.glob(f"{vid}.*") if p.is_file() and p.stat().st_size > 0]
                out_mp4 = dl_files[0] if dl_files else None
                if dl_res.returncode != 0 or out_mp4 is None:
                    last_err = f"Không tải được YT {vid}"
                    continue

                # Visual Gameplay Gate + transition extraction + clean keyframe saving
                cap = cv2.VideoCapture(str(out_mp4))
                replay_buf: list[dict[str, Any]] = list(state.get("replay_samples") or [])
                new_samples: list[dict[str, Any]] = []
                saved_keyframes: list[np.ndarray] = []
                gameplay_hits = 0
                checked = 0
                if cap.isOpened():
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    step = max(20, total // 14) if total > 0 else 25
                    prev_gray: np.ndarray | None = None
                    idx = 0
                    while len(new_samples) < 14:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        if idx % step == 0:
                            norm = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                            clean_ok, _ = is_clean_gameplay_frame(norm)
                            hand_n = len(detect_hand_cards(norm)) if clean_ok else 0
                            if checked < 8:
                                checked += 1
                                if clean_ok and hand_n > 0:
                                    gameplay_hits += 1
                                    if len(saved_keyframes) < 3:
                                        saved_keyframes.append(norm)
                            small = cv2.resize(norm, (64, 36), interpolation=cv2.INTER_AREA)
                            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                            if prev_gray is not None:
                                delta = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                                vec = extract_hud_state_features(norm, delta=delta, hand_count=hand_n)
                                new_samples.append({"x": vec, "y": 1.0 if delta >= 8.0 else 0.0})
                            prev_gray = gray
                        idx += 1
                    cap.release()

                if checked > 0 and (gameplay_hits / float(checked)) < 0.25:
                    last_err = f"Bỏ qua YT '{chosen.get('title', vid)[:30]}' (không phải gameplay)"
                    continue

                if saved_keyframes:
                    kf_dir = self.repo_root / "datasets" / "cv_classifier" / "yt_frames"
                    kf_dir.mkdir(parents=True, exist_ok=True)
                    existing_kf = len(list(kf_dir.glob("*.jpg")))
                    if existing_kf < 300:
                        for ki, kf in enumerate(saved_keyframes):
                            out_jpg = kf_dir / f"yt_{vid}_{ki}.jpg"
                            cv2.imwrite(str(out_jpg), kf, [cv2.IMWRITE_JPEG_QUALITY, 88])
                            ann = generate_auto_annotations(kf, [])
                            out_jpg.with_suffix(".json").write_text(
                                json.dumps(ann.to_dict(), ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )

                replay_buf.extend(new_samples)
                state["replay_samples"] = replay_buf[-600:]
                state["yt_backoff_sec"] = self.yt_cooldown_sec
                state["next_yt_at"] = now + self.yt_cooldown_sec
                return (1 if new_samples else 0), f"Đã học YT '{chosen.get('title', vid)[:40]}' (+{len(new_samples)} mẫu)"
            except Exception as exc:
                last_err = f"Lỗi xử lý YT {vid}: {exc}"
            finally:
                for f in yt_tmp.glob(f"{vid}.*"):
                    f.unlink(missing_ok=True)

        state["next_yt_at"] = now + self.yt_cooldown_sec
        return 0, f"{last_err or 'Không tải được video YT'} (thử lại sau)"

    def micro_train_policy_with_shadow_gate(self, state: dict[str, Any]) -> tuple[float, bool]:
        """Train ActionPolicyNN + MultiLayerDecisionBrain ONLY on new data, gated by strict Balanced Acc + Loss."""
        samples = state.get("replay_samples") or []
        if len(samples) < 12:
            return float(state.get("best_val_acc") or 0.0), False

        # Skip redundant training if replay buffer hasn't changed since last run
        sig_src = f"{len(samples)}:{samples[-1].get('x')}:{samples[-1].get('y')}"
        train_sig = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()
        prev_best = float(state.get("best_val_acc") or 0.0)
        prev_loss = float(state.get("best_val_loss") if state.get("best_val_loss") is not None else 999.0)
        if train_sig == state.get("last_train_sig"):
            return prev_best, False

        # Lock a fixed balanced Golden Benchmark ONLY when both classes have >= 6 samples
        golden_path = self.brain_dir / "golden_val.json"
        if golden_path.is_file():
            try:
                val_set = json.loads(golden_path.read_text(encoding="utf-8"))
                train_set = samples
            except Exception:
                val_set = []
                train_set = samples
        else:
            pos = [s for s in samples if float(s.get("y", 0.0)) >= 0.5]
            neg = [s for s in samples if float(s.get("y", 0.0)) < 0.5]
            if len(pos) >= 6 and len(neg) >= 6:
                val_set = pos[:6] + neg[:6]
                train_set = pos[6:] + neg[6:]
                _atomic_write_json(golden_path, val_set)
            else:
                split = max(4, int(len(samples) * 0.8))
                train_set = samples[:split]
                val_set = samples[split:]

        if not val_set or not train_set:
            return prev_best, False

        policy_path = self.brain_dir / "idle_policy_nn.json"
        nn = ActionPolicyNN.load(policy_path) if policy_path.is_file() else ActionPolicyNN()

        # Train 2 micro-epochs on training slice
        for _ in range(2):
            for s in train_set:
                x = np.asarray(s["x"], dtype=np.float32)
                if x.shape != (FEATURE_DIM,):
                    continue
                nn.update(x, float(s["y"]))

        # Evaluate Balanced Accuracy + mean BCE loss on validation slice
        pos_ok = pos_tot = neg_ok = neg_tot = 0
        loss_sum = 0.0
        tot = 0
        for s in val_set:
            x = np.asarray(s["x"], dtype=np.float32)
            if x.shape != (FEATURE_DIM,):
                continue
            y = float(s["y"])
            p = max(1e-5, min(1.0 - 1e-5, nn.predict(x)))
            loss_sum += -(y * float(np.log(p)) + (1.0 - y) * float(np.log(1.0 - p)))
            pred = 1.0 if p >= 0.5 else 0.0
            if y >= 0.5:
                pos_tot += 1
                if pred == 1.0:
                    pos_ok += 1
            else:
                neg_tot += 1
                if pred == 0.0:
                    neg_ok += 1
            tot += 1

        if tot == 0:
            return prev_best, False

        if pos_tot > 0 and neg_tot > 0:
            val_acc = round(0.5 * ((pos_ok / pos_tot) + (neg_ok / neg_tot)), 4)
        else:
            # Single-class slice cannot prove discrimination -> cap at 0.50 until both classes exist
            raw_acc = (pos_ok + neg_ok) / tot
            val_acc = round(min(0.5, raw_acc), 4)
        val_loss = round(loss_sum / tot, 5)
        state["last_train_sig"] = train_sig

        # Strict promotion: must strictly improve accuracy OR tie accuracy with >=2% lower BCE loss
        improved = (val_acc > prev_best + 1e-4) or (
            abs(val_acc - prev_best) <= 1e-4 and val_loss < prev_loss * 0.98
        )
        if improved:
            nn.save(policy_path)
            state["best_val_acc"] = val_acc
            state["best_val_loss"] = val_loss
            # Also gently update MultiLayerDecisionBrain used by AutoPlay
            brain_path = self.repo_root / "games" / "reverse_1999" / "knowledge" / "decision_brain_mlp.json"
            if brain_path.parent.is_dir():
                brain = MultiLayerDecisionBrain(brain_path)
                for s in train_set[-32:]:
                    x14 = np.asarray(s["x"], dtype=np.float32)
                    if x14.shape != (FEATURE_DIM,):
                        continue
                    x24 = np.zeros(BRAIN_FEATURE_DIM, dtype=np.float32)
                    x24[:FEATURE_DIM] = x14
                    x24[23] = 1.0
                    brain.update_feedback(x24, float(s["y"]), lr=0.01)
                brain.save(brain_path)
            return val_acc, True
        return val_acc, False

    def run_one_cycle(self) -> IdleCycleReport:
        """Execute a single idle micro-training cycle (yields immediately if system is busy)."""
        yield_now, cpu, reason = self._should_yield()
        if yield_now:
            self._write_heartbeat("PAUSED", reason)
            return IdleCycleReport(
                ok=True,
                paused=True,
                cpu_percent=cpu,
                message=f"Tạm nhường tài nguyên: {reason}",
            )
        self._write_heartbeat("RUNNING", f"CPU {cpu:.1f}%")

        state = self._load_state()
        lots = self._load_lots()
        self._cleanup_orphan_tmp_files()

        chars = self.distill_character_knowledge(state)
        scenarios = self.build_scenario_anticipation_cache()
        clips_scanned, clusters = self.replay_clips_and_cluster_unknowns(state)
        if clips_scanned > 0:
            self._set_lot_stage(lots, f"local_batch_{int(time.time())}", "LEARNED", "local_clips", f"{clips_scanned} clips")

        yt_harvested = 0
        yt_note = ""
        if clips_scanned == 0:
            now = time.time()
            health = state.setdefault("source_health", {})
            yt_h = health.setdefault("youtube", {"failures": 0, "cooldown_until": 0.0})
            if now >= float(yt_h.get("cooldown_until") or 0.0) and _check_host_reachable("www.youtube.com"):
                yt_harvested, yt_note = self.harvest_youtube_gameplay(state)
                lot_id = f"yt_cycle_{int(now)}"
                if yt_harvested > 0:
                    yt_h["failures"] = 0
                    yt_h["cooldown_until"] = 0.0
                    self._set_lot_stage(lots, lot_id, "PURGED", "youtube", yt_note)
                elif "lùi lịch" in yt_note or "lỗi" in yt_note:
                    yt_h["failures"] = int(yt_h.get("failures") or 0) + 1
                    yt_h["cooldown_until"] = now + min(7200.0, 600.0 * yt_h["failures"])
                    self._set_lot_stage(lots, lot_id, "FAILED_RETRY", "youtube", yt_note)
            else:
                # Failover: YouTube unreachable or in cooldown -> check secondary public source or offline replay
                pryd_h = health.setdefault("prydwen", {"failures": 0, "cooldown_until": 0.0})
                if now >= float(pryd_h.get("cooldown_until") or 0.0) and _check_host_reachable("www.prydwen.gg"):
                    yt_note = "YouTube tạm nghỉ -> chuyển dự phòng sang nguồn Prydwen/Local"
                    self._set_lot_stage(lots, f"failover_{int(now)}", "LEARNED", "prydwen_or_local", yt_note)
                else:
                    yt_note = "Mạng/YouTube tạm gián đoạn -> tự chạy học Offline Replay"
                    self._set_lot_stage(lots, f"offline_{int(now)}", "LEARNED", "offline_replay", yt_note)

        val_acc, promoted = self.micro_train_policy_with_shadow_gate(state)

        state["cycles"] = int(state.get("cycles") or 0) + 1
        self.cycles_done = state["cycles"]
        self._session_yt_total += yt_harvested
        if promoted:
            self._session_promotions += 1
        self._save_state(state)
        self._save_lots(lots)

        uptime_s = max(0, int(time.time() - (self._session_started_at or time.time())))
        hh, rem = divmod(uptime_s, 3600)
        mm, _ = divmod(rem, 60)
        msg = (
            f"Chu kỳ #{self.cycles_done} (Uptime {hh:02d}h{mm:02d}m | CPU {cpu:.1f}%): "
            f"{chars} nhân vật, {scenarios} kịch bản, quét {clips_scanned} clip, "
            f"{clusters} cụm icon lạ, policy val_acc={val_acc:.2%} "
            f"[Tổng phiên: YT={self._session_yt_total}, Nâng cấp={self._session_promotions}]"
            + (f" | {yt_note}" if yt_note else "")
            + (" [ĐÃ NÂNG CẤP]" if promoted else "")
        )
        self._write_heartbeat("IDLE_OK", msg)
        return IdleCycleReport(
            ok=True,
            paused=False,
            cpu_percent=cpu,
            chars_compiled=chars,
            scenarios_ready=scenarios,
            clips_scanned=clips_scanned,
            unknown_clusters=clusters,
            yt_harvested=yt_harvested,
            policy_val_acc=val_acc,
            policy_promoted=promoted,
            message=msg,
        )

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                rep = self.run_one_cycle()
                self._log("INFO" if not rep.paused else "WARN", f"🌙 [Idle] {rep.message}")
            except Exception as exc:
                self._log("ERROR", f"🌙 [Idle] Lỗi chu kỳ học ngầm: {exc}")
            # Interruptible sleep so stop() returns immediately
            self._stop_ev.wait(timeout=self.cycle_sleep_sec)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Standalone Idle Micro-Trainer (no GUI required)")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument("--cpu", type=float, default=45.0, help="CPU yield threshold percent")
    parser.add_argument("--sleep", type=float, default=120.0, help="Seconds between cycles")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent
    trainer = IdleMicroTrainer(
        repo_root=repo,
        cpu_threshold=args.cpu,
        cycle_sleep_sec=args.sleep,
        on_log=lambda lvl, msg: print(f"[{lvl}] {msg}", flush=True),
    )
    if args.once:
        rep = trainer.run_one_cycle()
        print(rep.message, flush=True)
    else:
        trainer.start()
        try:
            while trainer.is_running:
                time.sleep(1.0)
        except KeyboardInterrupt:
            trainer.stop()
