import importlib
import sys
import os

# Proxy: make local mlflow/ transparent so the real mlflow package is used.
_this_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_this_dir)

# Temporarily hide the repo root from sys.path to avoid self-import
_removed = []
for _p in list(sys.path):
    if os.path.abspath(_p) == _repo_root:
        _removed.append(_p)
        sys.path.remove(_p)

# Also remove ourselves from sys.modules
_cached = sys.modules.pop("mlflow", None)

try:
    _real = importlib.import_module("mlflow")
finally:
    # Restore sys.path
    for _p in _removed:
        if _p not in sys.path:
            sys.path.insert(0, _p)

# Replace local module with the real one
sys.modules["mlflow"] = _real

# Re-export everything
from mlflow import *  # noqa: F401,F403,E402
