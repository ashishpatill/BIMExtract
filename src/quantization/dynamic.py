"""Dynamic quantization for model memory optimization."""

import torch
import torch.quantization as quant
from typing import Optional


def apply_dynamic_quantization(model, dtype: torch.dtype = torch.qint8):
    """Apply dynamic quantization to a PyTorch model.
    
    Reduces memory footprint by quantizing weights to int8.
    Best for transformer-based models where weights dominate memory.
    """
    return quant.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=dtype,
    )


def get_model_size_mb(model) -> float:
    """Get model size in megabytes."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def benchmark_inference(model, sample_input, num_runs: int = 10):
    """Benchmark inference speed.
    
    Returns:
        dict with mean_latency_ms, memory_mb, and output_sample
    """
    import time
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            model(sample_input)
    
    # Timed runs
    latencies = []
    output = None
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            output = model(sample_input)
            latencies.append((time.perf_counter() - start) * 1000)
    
    return {
        "mean_latency_ms": sum(latencies) / len(latencies),
        "memory_mb": get_model_size_mb(model),
        "output_shape": list(output.shape) if hasattr(output, 'shape') else None,
    }


class QuantizedModelWrapper:
    """Wrapper that manages quantized and full-precision model versions."""
    
    def __init__(self, model, enabled: bool = True):
        self.full_model = model
        self.quantized_model = None
        self.enabled = enabled
    
    def quantize(self):
        if self.quantized_model is None:
            self.quantized_model = apply_dynamic_quantization(self.full_model)
    
    def forward(self, *args, **kwargs):
        model = self.quantized_model if self.enabled and self.quantized_model else self.full_model
        with torch.no_grad():
            return model(*args, **kwargs)
    
    @property
    def size_mb(self) -> float:
        model = self.quantized_model if self.quantized_model else self.full_model
        return get_model_size_mb(model)
