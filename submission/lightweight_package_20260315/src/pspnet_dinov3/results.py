from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def get_results_file_path(experiment_name: str) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    results_dir = project_root / "artifacts" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / f"{experiment_name}_test_results.jsonl"


def read_last_checkpoint(work_dir: str | Path) -> str | None:
    work_dir = Path(work_dir)
    marker_file = work_dir / "last_checkpoint"
    if marker_file.exists():
        content = marker_file.read_text(encoding="utf-8").strip()
        if content:
            return content
    return None


def append_test_result(
    *,
    experiment_name: str,
    metrics: dict[str, Any] | None,
    config_path: str,
    work_dir: str,
    checkpoint: str | None,
    stage: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    results_file = get_results_file_path(experiment_name)
    payload: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": experiment_name,
        "stage": stage,
        "config_path": config_path,
        "work_dir": work_dir,
        "checkpoint": checkpoint,
        "metrics": metrics or {},
    }
    if extra:
        payload.update(extra)

    with results_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return results_file
