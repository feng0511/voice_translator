from __future__ import annotations

try:
    from ._bootstrap import bootstrap_path
except ImportError:
    from _bootstrap import bootstrap_path

bootstrap_path()

from translation_engine.transformer_api import app, main

__all__ = ["app", "main"]


if __name__ == "__main__":
    main()
