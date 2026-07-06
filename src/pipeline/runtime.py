"""Runtime capability detection for pipeline backend selection."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any


def _ultra_root() -> Path:
    return Path(__file__).resolve().parents[2] / "ultra_cost_optimized_pipeline"


def gpu_available() -> bool:
    """Return True when CUDA or Apple MPS is available, or FORCE_ULTRA_PIPELINE=1."""
    if os.getenv("FORCE_ULTRA_PIPELINE", "").lower() in {"1", "true", "yes"}:
        return True
    try:
        import torch

        if torch.cuda.is_available():
            return True
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def ultra_dependencies_present() -> bool:
    """Check whether ultra-cost pipeline source tree and core deps exist."""
    ultra_root = _ultra_root()
    if not ultra_root.exists():
        return False
    if not (ultra_root / "run.py").exists():
        return False
    try:
        import langchain  # noqa: F401
    except ImportError:
        return False
    return True


def prefer_ultra_pipeline() -> bool:
    """Use ultra-cost pipeline when GPU (or forced) and deps are available."""
    if os.getenv("BIMEXTRACT_PIPELINE_MODE", "").lower() == "skills":
        return False
    if os.getenv("BIMEXTRACT_PIPELINE_MODE", "").lower() == "ultra":
        return ultra_dependencies_present()
    return gpu_available() and ultra_dependencies_present()


def get_runtime_capabilities() -> dict[str, Any]:
    ultra_root = _ultra_root()
    return {
        "gpu_available": gpu_available(),
        "ultra_root_present": ultra_root.exists(),
        "ultra_dependencies_present": ultra_dependencies_present(),
        "prefer_ultra_pipeline": prefer_ultra_pipeline(),
        "pipeline_mode": "ultra" if prefer_ultra_pipeline() else "skills",
        "poppler_on_path": shutil.which("pdftoppm") is not None,
    }
