"""Compatibility shim re-exporting all symbols from src/utils/oof_optimizer.py."""
import sys
from pathlib import Path

_SRC_UTILS = str(Path(__file__).resolve().parent.parent / "src" / "utils")
if _SRC_UTILS not in sys.path:
    sys.path.insert(0, _SRC_UTILS)

import oof_optimizer as _oof_mod  # noqa: E402

for _name, _val in vars(_oof_mod).items():
    if not (_name.startswith("__") and _name.endswith("__")):
        globals()[_name] = _val
