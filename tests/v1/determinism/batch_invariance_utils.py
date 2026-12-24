"""
Utilities for batch invariance testing.
"""

import torch
import numpy as np
from typing import Tuple, List, Dict
from dataclasses import dataclass


@dataclass
class BatchInvarianceConfig:
    """Configuration for batch invariance tests."""
    batch_sizes: List[int] = None
    seq_len: int = 512
    hidden_dim: int = 768
    num_heads: int = 12
    dtype: torch.dtype = torch.bfloat16
    atol: float = 1e-5
    rtol: float = 1e-5

    def __post_init__(self):
        if self.batch_sizes is None:
            self.batch_sizes = [1, 2, 4, 8]


def create_batch_invariant_input(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Create deterministic input for batch invariance testing."""
    torch.manual_seed(42)
    return torch.randn(batch_size, seq_len, hidden_dim, dtype=dtype, device="cuda")


def create_batch_invariant_mask(
    batch_size: int,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create attention masks for batch invariance testing."""
    # Causal mask (lower triangular)
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    causal_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1).cuda()

    # Padding mask (all valid)
    padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool).cuda()

    return causal_mask, padding_mask


def compute_batch_logprobs(
    logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute log probabilities from logits.
    Returns: logprobs, max_abs_diff per batch
    """
    logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
    return logprobs


def compare_batch_outputs(
    outputs_batch1: torch.Tensor,
    outputs_batch8: torch.Tensor,
    batch_positions: List[int],
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Tuple[bool, Dict]:
    """
    Compare outputs from batch size 1 vs batch size 8.

    Args:
        outputs_batch1: Output from batch size 1 runs
        outputs_batch8: Output from batch size 8 runs
        batch_positions: Positions of batch-1 tokens in batch-8 output
        atol: Absolute tolerance
        rtol: Relative tolerance

    Returns:
        (is_close, details_dict)
    """
    results = {
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "failed_positions": [],
        "is_batch_invariant": True,
    }

    for i, pos in enumerate(batch_positions):
        out1 = outputs_batch1[i].flatten().float()
        out8 = outputs_batch8[pos].flatten().float()

        abs_diff = torch.abs(out1 - out8)
        max_abs = abs_diff.max().item()

        rel_diff = abs_diff / (torch.abs(out8) + 1e-8)
        max_rel = rel_diff.max().item()

        results["max_abs_diff"] = max(results["max_abs_diff"], max_abs)
        results["max_rel_diff"] = max(results["max_rel_diff"], max_rel)

        # Check tolerance
        close = torch.allclose(out1, out8, atol=atol, rtol=rtol)
        if not close:
            results["failed_positions"].append(i)
            results["is_batch_invariant"] = False

    return results["is_batch_invariant"], results


def create_varying_sequence_lengths(
    batch_size: int,
    min_len: int = 64,
    max_len: int = 2048,
) -> List[int]:
    """Create varying sequence lengths for batch invariance testing."""
    torch.manual_seed(42)
    return torch.randint(min_len, max_len, (batch_size,)).tolist()


def create_prefix_cache_data(
    batch_size: int,
    prefix_len: int,
    new_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create data for prefix cache batch invariance testing.

    Returns:
        prefix_input: Pre-computed prefix
        new_query: New tokens to process
        cache_positions: Where to store new cache
    """
    torch.manual_seed(42)
    prefix = torch.randn(batch_size, prefix_len, 768, dtype=torch.bfloat16).cuda()
    new = torch.randn(batch_size, new_tokens, 768, dtype=torch.bfloat16).cuda()
    cache_pos = torch.arange(prefix_len, prefix_len + new_tokens).cuda()

    return prefix, new, cache_pos


def collect_determinism_metrics(
    outputs: List[torch.Tensor],
    num_runs: int = 3,
) -> Dict:
    """
    Collect determinism metrics from multiple runs.

    Args:
        outputs: List of outputs from multiple runs with same input
        num_runs: Expected number of runs

    Returns:
        Dictionary with metrics
    """
    if len(outputs) != num_runs:
        raise ValueError(f"Expected {num_runs} outputs, got {len(outputs)}")

    # Compare all pairwise
    max_diff = 0.0
    is_deterministic = True

    for i in range(num_runs):
        for j in range(i + 1, num_runs):
            diff = torch.abs(outputs[i] - outputs[j])
            max_diff = max(max_diff, diff.max().item())

            if not torch.allclose(outputs[i], outputs[j]):
                is_deterministic = False

    return {
        "max_difference": max_diff,
        "is_deterministic": is_deterministic,
        "num_runs": num_runs,
    }


def apply_vllm_batch_invariant_flag():
    """Set environment for batch invariant mode."""
    import os
    os.environ["VLLM_BATCH_INVARIANT"] = "1"


def disable_vllm_batch_invariant_flag():
    """Disable batch invariant mode."""
    import os
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
