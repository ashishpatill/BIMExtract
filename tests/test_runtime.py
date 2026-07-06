"""Tests for pipeline runtime capability detection."""

from __future__ import annotations

import os
from unittest.mock import patch

from src.pipeline.runtime import get_runtime_capabilities, gpu_available, prefer_ultra_pipeline


def test_gpu_available_without_torch() -> None:
    with patch.dict(os.environ, {"FORCE_ULTRA_PIPELINE": "1"}, clear=False):
        assert gpu_available() is True


def test_prefer_ultra_respects_skills_mode() -> None:
    with patch.dict(os.environ, {"BIMEXTRACT_PIPELINE_MODE": "skills"}, clear=False):
        assert prefer_ultra_pipeline() is False


def test_runtime_capabilities_shape() -> None:
    caps = get_runtime_capabilities()
    assert "gpu_available" in caps
    assert "pipeline_mode" in caps
    assert caps["pipeline_mode"] in {"ultra", "skills"}
