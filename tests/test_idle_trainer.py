from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.autonomous.idle_trainer import IdleMicroTrainer, _is_valid_yt_gameplay_meta


def test_idle_trainer_yields_when_busy_or_high_cpu(monkeypatch, tmp_path: Path) -> None:
    trainer = IdleMicroTrainer(
        repo_root=tmp_path,
        cpu_threshold=45.0,
        is_busy_cb=lambda: True,
    )
    rep_busy = trainer.run_one_cycle()
    assert rep_busy.ok is True
    assert rep_busy.paused is True
    assert "bận" in rep_busy.message

    trainer2 = IdleMicroTrainer(repo_root=tmp_path, cpu_threshold=45.0, is_busy_cb=lambda: False)
    monkeypatch.setattr("core.autonomous.idle_trainer.sample_cpu_percent", lambda *a, **kw: 72.5)
    rep_cpu = trainer2.run_one_cycle()
    assert rep_cpu.paused is True
    assert "CPU cao" in rep_cpu.message


def test_idle_trainer_distills_knowledge_clips_and_gates_policy(monkeypatch, tmp_path: Path) -> None:
    # Seed cleaned character knowledge
    cleaned = tmp_path / "datasets" / "cv_classifier" / "cleaned"
    cleaned.mkdir(parents=True)
    (cleaned / "characters.json").write_text(
        json.dumps([
            {"slug": "nautika", "name": "Nautika", "afflatus": "spirit", "rarity": 6, "skills": [{"name": "Blood", "desc": "consume hp bloodtithe"}]},
            {"slug": "rubuska", "name": "Rubuska", "afflatus": "mineral", "rarity": 6, "skills": [{"name": "Heal", "desc": "heal ally hp"}]},
        ]),
        encoding="utf-8",
    )

    # Seed an unknown crop
    unk = tmp_path / "datasets" / "cv_classifier" / "unknown_crops"
    unk.mkdir(parents=True)
    cv2.imwrite(str(unk / "aura_1.png"), np.full((24, 24, 3), 120, dtype=np.uint8))

    # Seed a short mp4 clip with alternating frames so replay buffer gets >= 12 samples
    rec_dir = tmp_path / "logs" / "recordings"
    rec_dir.mkdir(parents=True)
    mp4 = rec_dir / "sample.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 90))
    for i in range(240):
        val = 20 if (i // 15) % 2 == 0 else 220
        writer.write(np.full((90, 160, 3), val, dtype=np.uint8))
    writer.release()

    monkeypatch.setattr("core.autonomous.idle_trainer.sample_cpu_percent", lambda *a, **kw: 12.0)
    trainer = IdleMicroTrainer(repo_root=tmp_path, cpu_threshold=45.0, enable_youtube=False, is_busy_cb=lambda: False)
    rep = trainer.run_one_cycle()

    assert rep.ok is True
    assert rep.paused is False
    assert rep.chars_compiled == 2
    assert rep.scenarios_ready >= 6
    assert rep.clips_scanned == 1
    assert rep.unknown_clusters == 1
    assert rep.policy_promoted is True
    assert (tmp_path / "models" / "idle_brain" / "character_tactics.json").is_file()
    assert (tmp_path / "models" / "idle_brain" / "scenario_cache.json").is_file()
    assert (tmp_path / "models" / "idle_brain" / "idle_policy_nn.json").is_file()
    assert (tmp_path / "models" / "idle_brain" / "heartbeat.json").is_file()
    trainer._log("INFO", "heartbeat check")
    assert (tmp_path / "logs" / "idle_trainer.log").is_file()

    # Running again with NO new data must skip redundant training and NOT fake-promote
    rep2 = trainer.run_one_cycle()
    assert rep2.policy_promoted is False


def test_yt_meta_filter_and_harvest_guards(monkeypatch, tmp_path: Path) -> None:
    seen = {"already_seen"}
    assert _is_valid_yt_gameplay_meta({"id": "already_seen", "duration": 200, "title": "Reverse 1999 gameplay"}, seen) is False
    assert _is_valid_yt_gameplay_meta({"id": "v1", "duration": 30, "title": "Reverse 1999 gameplay"}, seen) is False
    assert _is_valid_yt_gameplay_meta({"id": "v2", "duration": 200, "title": "Reverse 1999 OST music"}, seen) is False
    assert _is_valid_yt_gameplay_meta({"id": "v3", "duration": 200, "title": "Genshin Impact gameplay"}, seen) is False
    assert _is_valid_yt_gameplay_meta({"id": "v4", "duration": 240, "title": "Reverse 1999 Limbo Gameplay"}, seen) is True

    # Low disk space guard
    trainer = IdleMicroTrainer(repo_root=tmp_path, enable_youtube=True, min_free_gb=50.0)
    monkeypatch.setattr("core.autonomous.idle_trainer.shutil.disk_usage", lambda _p: type("D", (), {"free": 2 * (1024**3)})())
    st = trainer._load_state()
    cnt, note = trainer.harvest_youtube_gameplay(st)
    assert cnt == 0
    assert "ổ chứa" in note

    # Rate-limit backoff when yt-dlp search fails
    import subprocess
    trainer_ok_disk = IdleMicroTrainer(repo_root=tmp_path, enable_youtube=True, min_free_gb=1.0, yt_cooldown_sec=100.0)
    monkeypatch.setattr("core.autonomous.idle_trainer.shutil.disk_usage", lambda _p: type("D", (), {"free": 20 * (1024**3)})())
    monkeypatch.setattr(
        "core.autonomous.idle_trainer.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess([], 1, stdout="", stderr="HTTP 429"),
    )
    st2 = trainer_ok_disk._load_state()
    cnt2, note2 = trainer_ok_disk.harvest_youtube_gameplay(st2)
    assert cnt2 == 0
    assert st2["yt_backoff_sec"] == 200.0
    assert "lùi lịch" in note2


def test_idle_trainer_lot_lifecycle_failover_and_orphan_cleanup(monkeypatch, tmp_path: Path) -> None:
    import os
    import time

    monkeypatch.setattr("core.autonomous.idle_trainer.sample_cpu_percent", lambda *a, **kw: 10.0)
    # Simulate YouTube unreachable, Prydwen reachable -> graceful failover
    monkeypatch.setattr(
        "core.autonomous.idle_trainer._check_host_reachable",
        lambda host, *a, **kw: host == "www.prydwen.gg",
    )

    yt_tmp = tmp_path / "models" / "idle_brain" / "yt_tmp"
    yt_tmp.mkdir(parents=True)
    orphan = yt_tmp / "crashed.mp4"
    orphan.write_bytes(b"123")
    old_ts = time.time() - 600.0
    os.utime(orphan, (old_ts, old_ts))

    trainer = IdleMicroTrainer(repo_root=tmp_path, cpu_threshold=45.0, is_busy_cb=lambda: False)
    rep = trainer.run_one_cycle()

    assert rep.ok is True
    assert not orphan.exists()
    assert "Prydwen" in rep.message
    lots = json.loads((tmp_path / "models" / "idle_brain" / "pipeline_lots.json").read_text(encoding="utf-8"))
    assert any(v["stage"] == "LEARNED" and v["source"] == "prydwen_or_local" for v in lots.values())
