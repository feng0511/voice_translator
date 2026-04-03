from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "translation_engine" / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
