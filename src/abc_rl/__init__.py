"""ABC-130K MuJoCo RL Environments, Trajectory Alignment, and Policy Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the cloned upstream `abc` repository is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ABC_REPO_ROOT = PROJECT_ROOT / "abc"
if str(ABC_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(ABC_REPO_ROOT))
