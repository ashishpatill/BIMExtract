"""Tests for dynamic quantization."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quantization.dynamic import (
    apply_dynamic_quantization,
    get_model_size_mb,
    QuantizedModelWrapper,
)


def test_quantization_imports():
    assert apply_dynamic_quantization is not None
    assert get_model_size_mb is not None
    assert QuantizedModelWrapper is not None


def test_get_model_size_mb():
    import torch.nn as nn
    model = nn.Sequential(
        nn.Linear(768, 512),
        nn.Linear(512, 256),
    )
    size = get_model_size_mb(model)
    assert size > 0
    assert isinstance(size, float)


def test_quantized_wrapper_init():
    import torch.nn as nn
    model = nn.Linear(10, 5)
    wrapper = QuantizedModelWrapper(model, enabled=True)
    assert wrapper.enabled is True
    assert wrapper.full_model is model
    assert wrapper.quantized_model is None


def test_quantized_wrapper_size():
    import torch.nn as nn
    model = nn.Linear(768, 512)
    wrapper = QuantizedModelWrapper(model)
    size_before = wrapper.size_mb
    wrapper.quantize()
    size_after = wrapper.size_mb
    # Quantized should be smaller or equal
    assert size_after <= size_before
