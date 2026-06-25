"""Tests for sparse attention."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.attention.sparse import SparseAttention, SparseAttentionWrapper


def test_sparse_attention_imports():
    assert SparseAttention is not None
    assert SparseAttentionWrapper is not None


def test_sparse_attention_init():
    attn = SparseAttention(hidden_size=768, num_heads=8, pattern="sliding_window", window_size=256)
    assert attn.hidden_size == 768
    assert attn.num_heads == 8
    assert attn.pattern == "sliding_window"
    assert attn.window_size == 256


def test_sparse_attention_forward():
    import torch
    attn = SparseAttention(hidden_size=64, num_heads=4, pattern="sliding_window", window_size=8)
    x = torch.randn(1, 32, 64)
    out = attn(x)
    assert out.shape == (1, 32, 64)


def test_sparse_attention_dilated():
    import torch
    attn = SparseAttention(hidden_size=64, num_heads=4, pattern="dilated", window_size=8)
    x = torch.randn(1, 32, 64)
    out = attn(x)
    assert out.shape == (1, 32, 64)


def test_sliding_window_mask():
    import torch
    attn = SparseAttention(hidden_size=64, num_heads=4, pattern="sliding_window", window_size=4)
    mask = attn._sliding_window_mask(seq_len=10, device=torch.device("cpu"))
    assert mask.shape == (10, 10)
    assert mask[0, :5].sum().item() == 5
    assert mask[0, 6:].sum().item() == 0


def test_dilated_mask():
    import torch
    attn = SparseAttention(hidden_size=64, num_heads=4, pattern="dilated", window_size=4)
    mask = attn._dilated_mask(seq_len=10, dilation=2, device=torch.device("cpu"))
    assert mask.shape == (10, 10)
    assert mask[0, 0].item() == 1
    assert mask[0, 1].item() == 0


def test_wrapper_process_chunks():
    wrapper = SparseAttentionWrapper(hidden_size=64, pattern="sliding_window", window_size=8)
    chunks = [[0.1] * 64 for _ in range(16)]
    result = wrapper.process_long_document_chunks(chunks)
    assert len(result) == 16
    assert len(result[0]) == 64


def test_wrapper_benchmark():
    wrapper = SparseAttentionWrapper(hidden_size=64, pattern="sliding_window", window_size=8)
    results = wrapper.benchmark(seq_lengths=[32, 64])
    for seq_len in [32, 64]:
        assert seq_len in results
        assert "full_attention_ms" in results[seq_len]
        assert "sparse_attention_ms" in results[seq_len]
        assert "speedup" in results[seq_len]
