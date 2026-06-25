"""Sparse attention mechanisms for efficient long-document processing."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAttention(nn.Module):
    """Sparse attention with configurable patterns."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        pattern: str = "sliding_window",
        window_size: int = 256,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.pattern = pattern
        self.window_size = window_size

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def _sliding_window_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """Create sliding window attention mask."""
        mask = torch.zeros(seq_len, seq_len, device=device)
        for i in range(seq_len):
            start = max(0, i - self.window_size)
            end = min(seq_len, i + self.window_size + 1)
            mask[i, start:end] = 1
        return mask

    def _dilated_mask(
        self,
        seq_len: int,
        dilation: int = 2,
        device: torch.device = None,
    ) -> torch.Tensor:
        """Create dilated attention mask."""
        mask = torch.zeros(seq_len, seq_len, device=device)
        for i in range(seq_len):
            for j in range(i, seq_len, dilation):
                mask[i, j] = 1
                mask[j, i] = 1
        return mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        q = (
            self.q_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = (
            torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        )

        if self.pattern == "sliding_window":
            mask = self._sliding_window_mask(seq_len, hidden_states.device)
            scores = scores.masked_fill(mask == 0, float("-inf"))
        elif self.pattern == "dilated":
            mask = self._dilated_mask(seq_len, device=hidden_states.device)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)
        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, -1)
        )

        return self.out_proj(context)


class SparseAttentionWrapper:
    """Wraps sparse attention for use in extraction pipelines."""

    def __init__(
        self,
        hidden_size: int = 768,
        pattern: str = "sliding_window",
        window_size: int = 256,
    ):
        self.attention = SparseAttention(
            hidden_size, pattern=pattern, window_size=window_size
        )

    def process_long_document_chunks(
        self, chunk_embeddings: list[list[float]]
    ) -> list[list[float]]:
        """Process long document embeddings with sparse attention."""
        import numpy as np

        tensor = torch.tensor(np.array(chunk_embeddings), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            output = self.attention(tensor)
        return output.squeeze(0).numpy().tolist()

    def benchmark(
        self,
        seq_lengths: list[int] = None,
        device: str = "cpu",
    ) -> dict:
        """Benchmark sparse vs full attention memory and speed."""
        if seq_lengths is None:
            seq_lengths = [512, 1024, 2048, 4096]
        results = {}
        for seq_len in seq_lengths:
            dummy = torch.randn(1, seq_len, self.attention.hidden_size).to(
                device
            )

            import time

            full_attn = SparseAttention(
                self.attention.hidden_size, pattern="full"
            )
            start = time.perf_counter()
            with torch.no_grad():
                _ = full_attn(dummy)
            full_time = time.perf_counter() - start

            start = time.perf_counter()
            with torch.no_grad():
                _ = self.attention(dummy)
            sparse_time = time.perf_counter() - start

            results[seq_len] = {
                "full_attention_ms": full_time * 1000,
                "sparse_attention_ms": sparse_time * 1000,
                "speedup": full_time / sparse_time if sparse_time > 0 else 0,
            }

        return results
