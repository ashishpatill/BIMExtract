"""System dependency checks for document ingestion."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any


def check_poppler_utils() -> bool:
    """Return True when poppler-utils (pdftoppm) is available on PATH."""
    if shutil.which("pdftoppm"):
        return True
    try:
        subprocess.run(
            ["pdftoppm", "-v"],
            capture_output=True,
            check=False,
            timeout=5,
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def get_system_status() -> dict[str, Any]:
    """Collect runtime dependency status for /health."""
    poppler = check_poppler_utils()
    return {
        "poppler_available": poppler,
        "ready_for_pdf": poppler,
        "warnings": [] if poppler else ["poppler-utils not installed (brew install poppler)"],
    }
