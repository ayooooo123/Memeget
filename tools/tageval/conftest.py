import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent.parent
for _d in ("tageval", "atlas", "finetune"):
    _p = str(_TOOLS / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
