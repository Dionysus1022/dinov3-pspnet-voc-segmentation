from __future__ import annotations

import sys
from pathlib import Path


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_project_paths() -> Path:
    project_root = get_project_root()
    extra_paths = [
        project_root,
        project_root / "third_party" / "mmsegmentation",
        project_root / "third_party" / "dinov3",
    ]
    for path in extra_paths:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return project_root


def resolve_project_path(path_str: str | None) -> str | None:
    if not path_str:
        return path_str
    # Keep URI-style checkpoints (for example open-mmlab://...) untouched.
    if "://" in path_str:
        return path_str
    path = Path(path_str)
    if path.is_absolute():
        return str(path)
    return str((get_project_root() / path).resolve())
