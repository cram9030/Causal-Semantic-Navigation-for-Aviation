"""What tests in several folders share: running the scripts as modules, and heights without the GEOID18 grid."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str) -> ModuleType:
    """``scripts/<name>.py`` as a fresh module, so that its ``main`` can be called in this process."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # where a dataclass looks its own module up
    spec.loader.exec_module(module)
    return module


class ShiftConverter:
    """Stands in for `csnav.geometry.vertical.Navd88ToWgs84`, which needs a grid file: ellipsoidal = NAVD88 - 33 m."""

    target_name = "test ellipsoid"

    def __init__(self, config=None):
        self.config = config

    def ellipsoidal_height(self, lon, lat, h):
        return h - 33.0
