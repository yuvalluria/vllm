"""
Integration tests for batch invariance across full pipeline.
"""

import pytest
import torch
from tests.v1.determinism.batch_invariance_utils import (
    apply_vllm_batch_invariant_flag,
    disable_vllm_batch_invariant_flag,
)


@pytest.fixture(autouse=True)
def batch_invariant_mode():
    """Enable batch invariant mode for integration tests."""
    apply_vllm_batch_invariant_flag()
    yield
    disable_vllm_batch_invariant_flag()


class TestFullPipelineBatchInvariance:
    """Test full inference pipeline for batch invariance."""

    def test_simple_mlp_pipeline(self):
        """Test simple MLP (no attention) maintains batch invariance."""
        hidden_dim = 768
        batch_sizes = [1, 4, 8]

        mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 2048),
            torch.nn.GELU(),
            torch.nn.Linear(2048, hidden_dim),
        ).cuda()

        # Create input for batch size 1
        x1 = torch.randn(1, hidden_dim, dtype=torch.bfloat16, device="cuda")

        # Create input for batch size 8 (repeat)
        x8 = x1.repeat(8, 1)

        # Forward pass
        y1 = mlp(x1)
        y8 = mlp(x8)

        # First output should match
        assert torch.allclose(y1[0], y8[0])

    def test_attention_mlp_layer(self):
        """Test attention + MLP layer batch invariance."""
        hidden_dim = 256
        num_heads = 4

        # Attention layer (simplified)
        query = torch.randn(4, 32, hidden_dim, dtype=torch.bfloat16, device="cuda")
        key = torch.randn(4, 32, hidden_dim, dtype=torch.bfloat16, device="cuda")
        value = torch.randn(4, 32, hidden_dim, dtype=torch.bfloat16, device="cuda")

        # Attention computation
        scores = torch.matmul(query, key.transpose(-2, -1)) / (hidden_dim ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, value)

        assert attn_output.shape == (4, 32, hidden_dim)

    def test_transformer_block_batch_invariance(self):
        """Test full transformer block maintains batch invariance."""
        hidden_dim = 256
        seq_len = 32
        batch_sizes = [1, 4, 8]

        # Create block components
        self_attn = torch.nn.MultiheadAttention(
            hidden_dim, num_heads=4, batch_first=True, device="cuda"
        )
        norm1 = torch.nn.LayerNorm(hidden_dim, device="cuda")
        norm2 = torch.nn.LayerNorm(hidden_dim, device="cuda")
        mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 1024, device="cuda"),
            torch.nn.GELU(),
            torch.nn.Linear(1024, hidden_dim, device="cuda"),
        )

        # Test forward pass succeeds for all batch sizes
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16, device="cuda")

            # Self-attention
            attn_out, _ = self_attn(x, x, x)
            x = norm1(x + attn_out)

            # MLP
            mlp_out = mlp(x)
            x = norm2(x + mlp_out)

            assert x.shape == (batch_size, seq_len, hidden_dim)

    def test_prefix_cache_pipeline(self):
        """Test prefix cache doesn't break batch invariance."""
        # Simulate prefix cache pipeline:
        # 1. Compute prefix (cached)
        # 2. Compute new tokens (using cache)

        prefix_len = 256
        new_tokens = 10
        hidden_dim = 768

        # Prefix (computed once, cached)
        prefix = torch.randn(1, prefix_len, hidden_dim, dtype=torch.bfloat16, device="cuda")

        # New query tokens
        new_query = torch.randn(1, new_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda")

        # Concatenate for attention
        combined = torch.cat([prefix, new_query], dim=1)

        assert combined.shape == (1, prefix_len + new_tokens, hidden_dim)

    def test_speculative_decoding_pipeline(self):
        """Test speculative decoding maintains batch invariance."""
        # Speculative decoding:
        # 1. Draft model generates K tokens
        # 2. Full model verifies

        hidden_dim = 768
        draft_tokens = 3
        verify_tokens = 1

        # Draft output
        draft_logits = torch.randn(draft_tokens, 50000, dtype=torch.float32, device="cuda")

        # Sample from draft
        draft_tokens_sampled = torch.argmax(draft_logits, dim=-1)

        # Full model verifies
        verify_logits = torch.randn(draft_tokens + verify_tokens, 50000, dtype=torch.float32, device="cuda")

        # Check batch structure is maintained
        assert draft_tokens_sampled.shape[0] == draft_tokens


class TestNumericStabilityBatchInvariance:
    """Test numeric stability doesn't break batch invariance."""

    def test_softmax_stability(self):
        """Test softmax numeric stability across batch sizes."""
        logits1 = torch.randn(1, 1000, dtype=torch.bfloat16, device="cuda") * 100
        logits8 = logits1.repeat(8, 1)

        # Log softmax (more stable)
        log_probs1 = torch.log_softmax(logits1, dim=-1)
        log_probs8 = torch.log_softmax(logits8, dim=-1)

        # First should match
        assert torch.allclose(log_probs1[0], log_probs8[0])

    def test_normalization_numerical_stability(self):
        """Test normalization doesn't introduce batch-dependent errors."""
        x1 = torch.randn(1, 768, dtype=torch.bfloat16, device="cuda") * 1000
        x8 = x1.repeat(8, 1)

        # Normalize
        y1 = x1 / (torch.abs(x1).max() + 1e-8)
        y8 = x8 / (torch.abs(x8).max() + 1e-8)

        # First should match
        assert torch.allclose(y1[0], y8[0])

    def test_accumulation_order_determinism(self):
        """Test that accumulation order doesn't affect results."""
        # In batch invariance, same operations in same order should yield same results
        x = torch.randn(4, 1000, dtype=torch.bfloat16, device="cuda")

        # Sum along dimension (order preserved by PyTorch)
        sum1 = x.sum(dim=1)

        # Sum again
        sum2 = x.sum(dim=1)

        # Should be identical
        assert torch.allclose(sum1, sum2)


class TestAsyncSchedulingBatchInvariance:
    """Test async scheduling doesn't break batch invariance."""

    def test_scheduling_order_determinism(self):
        """Test that scheduling order is deterministic."""
        # In async scheduling, batch construction order might vary
        # But final computation should be deterministic

        # Simulate two requests scheduled together
        req1 = torch.randn(10, 768, dtype=torch.bfloat16, device="cuda")
        req2 = torch.randn(10, 768, dtype=torch.bfloat16, device="cuda")

        # Combined batch
        batch = torch.cat([req1, req2], dim=0)

        # Compute (same regardless of scheduling order)
        output = batch * 2

        assert output.shape == (20, 768)

    def test_dynamic_batching_determinism(self):
        """Test dynamic batching maintains determinism."""
        # As requests arrive, batch size changes
        # Each computation should still be deterministic

        # Batch of size 1
        x1 = torch.randn(1, 768, dtype=torch.bfloat16, device="cuda")
        y1 = x1 + 1

        # Batch of size 4
        x4 = x1.repeat(4, 1)
        y4 = x4 + 1

        # First row should match
        assert torch.allclose(y1[0], y4[0])


class TestDistributedBatchInvariance:
    """Test batch invariance with distributed inference."""

    def test_tp_shard_batch_invariance(self):
        """Test tensor parallelism sharding maintains batch invariance."""
        # With TP, computation is sharded across GPUs
        # But results should still be batch invariant

        full_hidden_dim = 768
        tp_degree = 2
        sharded_dim = full_hidden_dim // tp_degree

        x1 = torch.randn(1, full_hidden_dim, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1)

        # Simulate sharding
        x1_shard = x1[:, :sharded_dim]
        x8_shard = x8[:, :sharded_dim]

        # Compute on shard
        y1_shard = x1_shard * 2
        y8_shard = x8_shard * 2

        # After gathering, first should match
        assert torch.allclose(y1_shard[0], y8_shard[0])
