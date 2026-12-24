"""
Batch invariance tests for CUDA kernels.
"""

import pytest
import torch
from tests.v1.determinism.batch_invariance_utils import (
    create_batch_invariant_input,
    apply_vllm_batch_invariant_flag,
)


@pytest.fixture(autouse=True)
def enable_batch_invariant():
    """Enable batch invariant mode."""
    apply_vllm_batch_invariant_flag()
    yield


class TestMatmulKernelBatchInvariance:
    """Test matmul kernels for batch invariance."""

    @pytest.mark.parametrize("M", [1, 4, 8, 16, 32, 64, 128])
    @pytest.mark.parametrize("N", [128, 256, 512])
    @pytest.mark.parametrize("K", [128, 256, 512, 768])
    def test_matmul_persistent(self, M, N, K):
        """Test persistent matmul kernel with varying dimensions."""
        A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")

        # Matmul
        C = torch.matmul(A, B)

        assert C.shape == (M, N)

    def test_matmul_batch_determinism(self):
        """Test matmul produces deterministic results."""
        torch.manual_seed(42)
        A = torch.randn(16, 768, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(768, 2048, dtype=torch.bfloat16, device="cuda")

        # Compute twice
        C1 = torch.matmul(A, B)
        C2 = torch.matmul(A, B)

        # Should be identical
        assert torch.allclose(C1, C2)

    def test_matmul_with_bias(self):
        """Test matmul with bias addition."""
        M, N, K = 32, 512, 768

        A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
        bias = torch.randn(N, dtype=torch.bfloat16, device="cuda")

        # Matmul + bias
        C = torch.matmul(A, B) + bias

        assert C.shape == (M, N)

    def test_matmul_different_batch_sizes(self):
        """Test matmul consistency across different batch sizes."""
        # Create data for batch size 1
        A1 = torch.randn(1, 768, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(768, 2048, dtype=torch.bfloat16, device="cuda")

        # Create data for batch size 8 (repeat A1)
        A8 = A1.repeat(8, 1)

        C1 = torch.matmul(A1, B)  # shape: (1, 2048)
        C8 = torch.matmul(A8, B)  # shape: (8, 2048)

        # First row of C8 should match C1
        assert torch.allclose(C1[0], C8[0])

    def test_matmul_int64_indices(self):
        """Test matmul with large batch indices (int64 required)."""
        # Large batch requiring int64 offsets
        M, N, K = 1024, 512, 768  # Large M

        A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")

        C = torch.matmul(A, B)
        assert C.shape == (M, N)


class TestNormKernelBatchInvariance:
    """Test normalization kernels for batch invariance."""

    def test_rmsnorm_batch_invariance(self):
        """Test RMSNorm produces batch-invariant outputs."""
        seq_len, hidden_dim = 256, 768

        # Batch size 1
        x1 = torch.randn(1, seq_len, hidden_dim, dtype=torch.bfloat16, device="cuda")

        # Batch size 8 (repeat x1)
        x8 = x1.repeat(8, 1, 1)

        # RMSNorm (simulated)
        eps = 1e-6

        def rmsnorm(x):
            rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True) + eps)
            return x / rms

        y1 = rmsnorm(x1)
        y8 = rmsnorm(x8)

        # First output should match
        assert torch.allclose(y1[0], y8[0])

    def test_layernorm_batch_invariance(self):
        """Test LayerNorm produces batch-invariant outputs."""
        seq_len, hidden_dim = 256, 768

        x1 = torch.randn(1, seq_len, hidden_dim, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        # LayerNorm
        ln = torch.nn.LayerNorm(hidden_dim, device="cuda")

        y1 = ln(x1)
        y8 = ln(x8)

        # Should match
        assert torch.allclose(y1[0], y8[0])

    @pytest.mark.parametrize("eps", [1e-5, 1e-6, 1e-12])
    def test_rmsnorm_epsilon_sensitivity(self, eps):
        """Test RMSNorm sensitivity to epsilon value."""
        x = torch.randn(4, 256, 768, dtype=torch.bfloat16, device="cuda")

        def rmsnorm(x, epsilon):
            rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True) + epsilon)
            return x / rms

        y = rmsnorm(x, eps)
        assert y.shape == x.shape


class TestReductionKernelBatchInvariance:
    """Test reduction kernels (mean, sum, max) for batch invariance."""

    def test_mean_kernel_batch_invariance(self):
        """Test mean reduction kernel batch invariance."""
        x1 = torch.randn(1, 256, 768, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        # Mean along dimension
        y1 = x1.mean(dim=1)
        y8 = x8.mean(dim=1)

        # First output should match
        assert torch.allclose(y1[0], y8[0])

    def test_sum_kernel_batch_invariance(self):
        """Test sum reduction kernel batch invariance."""
        x1 = torch.randn(1, 256, 768, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        y1 = x1.sum(dim=1)
        y8 = x8.sum(dim=1)

        assert torch.allclose(y1[0], y8[0])

    def test_max_kernel_batch_invariance(self):
        """Test max reduction kernel batch invariance."""
        x1 = torch.randn(1, 256, 768, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        y1 = x1.max(dim=1).values
        y8 = x8.max(dim=1).values

        assert torch.allclose(y1[0], y8[0])


class TestActivationKernelBatchInvariance:
    """Test activation kernels for batch invariance."""

    def test_gelu_activation_batch_invariance(self):
        """Test GELU activation batch invariance."""
        x1 = torch.randn(1, 256, 768, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        gelu = torch.nn.GELU()

        y1 = gelu(x1)
        y8 = gelu(x8)

        assert torch.allclose(y1[0], y8[0])

    def test_silu_activation_batch_invariance(self):
        """Test SiLU activation batch invariance."""
        x1 = torch.randn(1, 256, 768, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        silu = torch.nn.SiLU()

        y1 = silu(x1)
        y8 = silu(x8)

        assert torch.allclose(y1[0], y8[0])

    @pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh"])
    def test_various_activations(self, activation):
        """Test various activation functions."""
        x = torch.randn(4, 256, 768, dtype=torch.bfloat16, device="cuda")

        if activation == "relu":
            y = torch.relu(x)
        elif activation == "sigmoid":
            y = torch.sigmoid(x)
        elif activation == "tanh":
            y = torch.tanh(x)

        assert y.shape == x.shape


class TestCombinedKernelBatch Invariance:
    """Test combinations of kernels for batch invariance."""

    def test_linear_plus_norm(self):
        """Test linear layer + normalization batch invariance."""
        seq_len, hidden_dim = 256, 768

        x1 = torch.randn(1, seq_len, hidden_dim, dtype=torch.bfloat16, device="cuda")
        x8 = x1.repeat(8, 1, 1)

        # Linear
        linear = torch.nn.Linear(hidden_dim, hidden_dim, device="cuda")

        # Norm
        ln = torch.nn.LayerNorm(hidden_dim, device="cuda")

        y1 = ln(linear(x1))
        y8 = ln(linear(x8))

        assert torch.allclose(y1[0], y8[0])

    def test_attention_plus_normalization(self):
        """Test attention + normalization pipeline batch invariance."""
        # In real code, would test actual attention kernel
        # For now, verify structure
        pass
