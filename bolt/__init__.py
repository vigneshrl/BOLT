"""BOLT: a learned feasibility layer on top of off-the-shelf locomotion controllers.

Importing this package puts every BOLT code folder on sys.path, so modules import each other by plain name
(`import feasibility_model`, `import episode_runner`). Every script in the repo starts with `import bolt` for that.
Machine-specific locations (Isaac Sim, Python environments, third-party code, assets) live in `bolt.paths`.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIRS = (
    # the method
    "bolt/model",
    "bolt/data_collection",
    "bolt/train",
    "bolt/closed_loop",
    # simulation: robots, controllers, scenes
    "bolt/sim",
    "bolt/sim/controllers",
    "bolt/sim/controllers/sonic",
    "bolt/sim/controllers/php",
    "bolt/sim/controllers/gr00t",
    "bolt/sim/controllers/urma",
    "bolt/sim/controllers/isaaclab",
    "bolt/scenes",
    "bolt/scenes/terrain",
    # earlier generations the method builds on
    "bolt/_support/model",
    "bolt/_support/data_collection",
    "bolt/_support/train",
    "bolt/_support/closed_loop",
    # comparison methods and utilities
    "baselines",
    "tools",
)
for _d in reversed(CODE_DIRS):
    _p = os.path.join(_ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bolt import paths  # noqa: E402
