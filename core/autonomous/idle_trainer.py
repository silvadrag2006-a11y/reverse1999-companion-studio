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
from .ui_graph import compute_dhash, hamming_distance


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
    policy_val_acc: float = 0.0
    policy_promoted: bool = False
    message: str = ""


class IdleMicroTrainer:
    """Sleep-wake continual micro-trainer with CPU/busy guard and Shadow Benchmark Gate."""

    def __init__(
        self,
        repo_root: Path,
        cpu_threshold: float = 45.0,
        cycle_sleep_sec: float = 120.0,
        is_busy_cb: Callable[[], bool] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.brain_dir = self.repo_root / "models" / "idle_brain"
        self.cpu_threshold = float(cpu_threshold)
        self.cycle_sleep_sec = float(cycle_sleep_sec)
        self._is_busy_cb = is_busy_cb
        self._on_log = on_log

        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self.cycles_done = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _log(self, level: str, msg: str) -> None:
        if self._on_log is not None:
            self._on_log(level, msg)

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._log("INFO", f"🌙 Idle Micro-Trainer đã bật (ngưỡng nhường CPU >= {self.cpu_threshold:.0f}%).")

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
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
            "best_val_acc": 0.0,
            "replay_samples": [],
            "cycles": 0,
        }

    def _save_state(self, st: dict[str, Any]) -> None:
        self.brain_dir.mkdir(parents=True, exist_ok=True)
        (self.brain_dir / "trainer_state.json").write_text(
            json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def distill_character_knowledge(self, state: dict[str, Any]) -> int:
        """Compile character skills & guides into fast O(1) tactical lookup table."""
        sources: list[Path] = []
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
        if cleaned_chars.is_file():
            try:
                raw = json.loads(cleaned_chars.read_text(encoding="utf-8"))
                items = raw.values() if isinstance(raw, dict) else raw
                for ch in items:
                    if not isinstance(ch, dict):
                        continue
                    slug = str(ch.get("slug") or ch.get("name") or "").strip().lower()
                    if not slug:
                        continue
                    skills = ch.get("skills") or []
                    roles = []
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
                        "rarity": ch.get("rarity", 0),
                        "roles": sorted(set(roles)) or ["attack"],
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
                    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        delta = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                        reward = 1.0 if delta >= 8.0 else 0.0
                        vec = [round(float(v), 4) for v in (gray[:1, :FEATURE_DIM].flatten() / 255.0)]
                        if len(vec) == FEATURE_DIM:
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
        state["processed_clips"] = sorted(processed)[-500:]
        state["replay_samples"] = replay_buf[-600:]
        return clips_scanned, len(clusters)

    def micro_train_policy_with_shadow_gate(self, state: dict[str, Any]) -> tuple[float, bool]:
        """Train ActionPolicyNN on Replay Buffer; promote only if val_acc >= best_val_acc."""
        samples = state.get("replay_samples") or []
        if len(samples) < 12:
            return float(state.get("best_val_acc") or 0.0), False

        split = max(4, int(len(samples) * 0.8))
        train_set = samples[:split]
        val_set = samples[split:]
        if not val_set:
            return float(state.get("best_val_acc") or 0.0), False

        policy_path = self.brain_dir / "idle_policy_nn.json"
        nn = ActionPolicyNN.load(policy_path) if policy_path.is_file() else ActionPolicyNN()

        # Train 2 tiny micro-epochs on replay buffer
        for _ in range(2):
            for s in train_set:
                x = np.asarray(s["x"], dtype=np.float32)
                if x.shape != (FEATURE_DIM,):
                    continue
                nn.update(x, float(s["y"]))

        # Shadow Benchmark Gate on validation slice
        correct = 0
        total = 0
        for s in val_set:
            x = np.asarray(s["x"], dtype=np.float32)
            if x.shape != (FEATURE_DIM,):
                continue
            pred = 1.0 if nn.predict(x) >= 0.5 else 0.0
            if pred == float(s["y"]):
                correct += 1
            total += 1

        val_acc = round(correct / max(1, total), 4)
        prev_best = float(state.get("best_val_acc") or 0.0)
        if val_acc >= prev_best:
            nn.save(policy_path)
            state["best_val_acc"] = val_acc
            return val_acc, True
        return val_acc, False

    def run_one_cycle(self) -> IdleCycleReport:
        """Execute a single idle micro-training cycle (yields immediately if system is busy)."""
        yield_now, cpu, reason = self._should_yield()
        if yield_now:
            return IdleCycleReport(
                ok=True,
                paused=True,
                cpu_percent=cpu,
                message=f"Tạm nhường tài nguyên: {reason}",
            )

        state = self._load_state()
        chars = self.distill_character_knowledge(state)
        scenarios = self.build_scenario_anticipation_cache()
        clips_scanned, clusters = self.replay_clips_and_cluster_unknowns(state)
        val_acc, promoted = self.micro_train_policy_with_shadow_gate(state)

        state["cycles"] = int(state.get("cycles") or 0) + 1
        self.cycles_done = state["cycles"]
        self._save_state(state)

        msg = (
            f"Chu kỳ #{self.cycles_done} (CPU {cpu:.1f}%): "
            f"{chars} nhân vật, {scenarios} kịch bản, quét {clips_scanned} clip, "
            f"{clusters} cụm icon lạ, policy val_acc={val_acc:.2%}"
            + (" [ĐÃ NÂNG CẤP]" if promoted else "")
        )
        return IdleCycleReport(
            ok=True,
            paused=False,
            cpu_percent=cpu,
            chars_compiled=chars,
            scenarios_ready=scenarios,
            clips_scanned=clips_scanned,
            unknown_clusters=clusters,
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
