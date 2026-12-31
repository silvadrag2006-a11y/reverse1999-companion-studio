from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.autonomous.idle_trainer import IdleMicroTrainer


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
    trainer = IdleMicroTrainer(repo_root=tmp_path, cpu_threshold=45.0, is_busy_cb=lambda: False)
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
