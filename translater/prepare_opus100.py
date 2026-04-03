from __future__ import annotations

try:
    from ._bootstrap import bootstrap_path
except ImportError:
    from _bootstrap import bootstrap_path

bootstrap_path()

from translation_engine.prepare_opus100 import main


if __name__ == "__main__":
    main()

