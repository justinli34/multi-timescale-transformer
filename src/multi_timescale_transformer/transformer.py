from typing import Any, Literal, TypedDict, cast, overload

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class ModelConfig(TypedDict):
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    vocab_size: int
    max_seq_len: int
    n_streams: int
    recurrent_layers: tuple[int, ...]
    sinkhorn_iters: int
    rope_base: float
    tie_embeddings: bool


def precompute_rope(max_seq_len: int, d_k: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE (cos, sin) tables of shape (1, 1, max_seq_len, d_k)."""
    assert d_k % 2 == 0, "d_k must be even for RoPE"
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = 1.0 / (base ** (torch.arange(0, d_k, 2, dtype=torch.float32) / d_k))
    angles = torch.outer(positions, freqs)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to (batch_size, n_heads, seq_len, d_k)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 15) -> torch.Tensor:
    """Project (..., n, n) logits onto doubly stochastic matrices (rows and cols sum to 1)."""
    if logits.size(-1) == 1:
        # Preserve autograd connectivity (zero grad) so DDP does not flag alpha_mix/b_mix as unused
        return logits * 0.0 + 1.0
    M = (logits.float() - logits.float().amax(dim=-1, keepdim=True)).exp().clamp_min(1e-12)
    for _ in range(n_iters):
        M = M / M.sum(dim=-1, keepdim=True)
        M = M / M.sum(dim=-2, keepdim=True)
    return M.to(logits.dtype)


def _hillis_steele_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Small-length Hillis-Steele doubling scan for h_t = a_t * h_{t-1} + b_t across dim=1."""
    seq_len = b.size(1)
    a_f = a.float()
    b_f = b.float()
    stride = 1
    while stride < seq_len:
        new_b = b_f[:, stride:] + a_f[:, stride:] * b_f[:, :-stride]
        new_a = a_f[:, stride:] * a_f[:, :-stride]
        b_f = torch.cat((b_f[:, :stride], new_b), dim=1)
        a_f = torch.cat((a_f[:, :stride], new_a), dim=1)
        stride *= 2
    return b_f.to(b.dtype)


def _segsum_decay(a_chunk: torch.Tensor) -> torch.Tensor:
    """Build lower-triangular intra-chunk decay matrix L_ij = prod_{k=j+1}^{i} a_k (Mamba-2 segsum).

    Avoids log subtraction so exact zeros (a_k = 0 -> log = -inf) never produce NaN.
    Input shape: (..., C) -> Output shape: (..., C, C).
    """
    C = a_chunk.size(-1)
    log_a = torch.log(a_chunk.float())
    x = log_a.unsqueeze(-1).expand(*log_a.shape, C)
    strict_lower = torch.tril(torch.ones(C, C, dtype=torch.bool, device=a_chunk.device), diagonal=-1)
    x = x.masked_fill(~strict_lower, 0.0)
    seg = torch.cumsum(x, dim=-2)
    lower = torch.tril(torch.ones(C, C, dtype=torch.bool, device=a_chunk.device), diagonal=0)
    return seg.masked_fill(~lower, float("-inf")).exp()


def _chunked_scan_forward(a: torch.Tensor, b: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t via chunked Tensor-Core matmuls + tiny inter-chunk scan.

    Args:
        a: Decay factors of shape (batch_size, seq_len, n_streams, 1) with a_t in [0, 1].
        b: Inputs of shape (batch_size, seq_len, n_streams, d_model).
    """
    batch_size, seq_len, n_streams, d_model = b.shape
    if seq_len == 1:
        return b

    if seq_len <= chunk_size:
        a_t = a.squeeze(-1).transpose(1, 2)  # (B, N, T)
        b_t = b.transpose(1, 2)  # (B, N, T, D)
        L = _segsum_decay(a_t)  # (B, N, T, T)
        return torch.matmul(L.to(b.dtype), b_t).transpose(1, 2).contiguous()

    # Pad seq_len up to a multiple of chunk_size
    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad > 0:
        a_pad = torch.cat((a, torch.ones((batch_size, pad, n_streams, 1), dtype=a.dtype, device=a.device)), dim=1)
        b_pad = torch.cat(
            (b, torch.zeros((batch_size, pad, n_streams, d_model), dtype=b.dtype, device=b.device)), dim=1
        )
    else:
        a_pad, b_pad = a, b

    n_chunks = a_pad.size(1) // chunk_size
    a_chunk = a_pad.view(batch_size, n_chunks, chunk_size, n_streams).permute(0, 1, 3, 2)  # (B, K, N, C)
    b_chunk = b_pad.view(batch_size, n_chunks, chunk_size, n_streams, d_model).permute(0, 1, 3, 2, 4)  # (B, K, N, C, D)

    # 1. Intra-chunk scan via a single Tensor-Core matmul per chunk
    L = _segsum_decay(a_chunk)  # (B, K, N, C, C)
    h_intra = torch.matmul(L.to(b.dtype), b_chunk)  # (B, K, N, C, D)

    # 2. Tiny inter-chunk scan across K = T / C chunk boundaries
    chunk_a = a_chunk.float().prod(dim=-1, keepdim=True)  # (B, K, N, 1)
    chunk_h = h_intra[..., -1, :]  # (B, K, N, D)
    chunk_states = _hillis_steele_scan(chunk_a, chunk_h)
    prev_chunk_h = torch.cat((torch.zeros_like(chunk_states[:, :1]), chunk_states[:, :-1]), dim=1)

    # 3. Combine intra-chunk states with decayed carry from previous chunk
    prefix_decay = L[..., :, 0] * a_chunk.float()[..., :1]  # (B, K, N, C): prod_{k=0}^{i} a_k
    h_chunk = h_intra + prefix_decay.unsqueeze(-1).to(b.dtype) * prev_chunk_h.unsqueeze(-2)

    h = h_chunk.permute(0, 1, 3, 2, 4).reshape(batch_size, n_chunks * chunk_size, n_streams, d_model)
    return h[:, :seq_len] if pad > 0 else h


class _ParallelScanFn(torch.autograd.Function):
    """Custom autograd for h_t = a_t * h_{t-1} + b_t.

    Saves only (a, h) instead of O(log T) intermediate scan tensors (~10x less VRAM),
    and computes exact gradients via the same chunked scan in reverse time.
    """

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = _chunked_scan_forward(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (grad_h,) = grad_outputs
        a, h = ctx.saved_tensors
        # Reverse-time adjoint recurrence: delta_t = grad_h_t + a_{t+1} * delta_{t+1}
        a_next = torch.cat((a[:, 1:], torch.zeros_like(a[:, :1])), dim=1)
        delta = _chunked_scan_forward(a_next.flip(1), grad_h.flip(1)).flip(1)

        h_prev = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), dim=1)
        grad_a = (delta.float() * h_prev.float()).sum(dim=-1, keepdim=True).to(a.dtype)
        return grad_a, delta.to(grad_h.dtype)


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t across seq_len (dim=1) using chunked Tensor-Core scan.

    Args:
        a: Decay factors of shape (batch_size, seq_len, n_streams, 1) with a_t in [0, 1].
        b: Inputs of shape (batch_size, seq_len, n_streams, d_model).
    Returns:
        Recurrent states h of shape (batch_size, seq_len, n_streams, d_model).
    """
    return cast(torch.Tensor, _ParallelScanFn.apply(a, b))


class _ChunkedCrossEntropyFn(torch.autograd.Function):
    """Memory-efficient fused linear unembed + cross-entropy over token chunks.

    Avoids materializing the full (B * T, vocab_size) logits tensor in VRAM (~3+ GB saved at B=16, T=512).
    Forward runs bf16/native matmul + fp32 cross-entropy per chunk; backward recomputes one chunk at a time
    and accumulates exact gradients directly into grad_hidden and grad_weight.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        # hidden: (N_tok, D), targets: (N_tok,), weight: (V, D)
        n_tokens = hidden.size(0)
        dev_type = hidden.device.type
        use_autocast = dev_type == "cuda" and torch.is_autocast_enabled("cuda")
        compute_dtype = torch.get_autocast_dtype("cuda") if use_autocast else hidden.dtype

        w_cast = weight.to(compute_dtype)
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end].to(compute_dtype)
            t_c = targets[start:end]
            logits_c = F.linear(h_c, w_cast).float()
            total_loss.add_(F.cross_entropy(logits_c, t_c, reduction="sum"))

        ctx.save_for_backward(hidden, targets, weight)
        ctx.chunk_size = chunk_size
        ctx.compute_dtype = compute_dtype
        return total_loss / n_tokens

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor, None]:
        (grad_loss,) = grad_outputs
        hidden, targets, weight = ctx.saved_tensors
        chunk_size: int = ctx.chunk_size
        compute_dtype: torch.dtype = ctx.compute_dtype

        n_tokens = hidden.size(0)
        scale = grad_loss.float() / n_tokens
        w_cast = weight.to(compute_dtype)

        grad_hidden = torch.empty((n_tokens, hidden.size(1)), device=hidden.device, dtype=compute_dtype)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end].to(compute_dtype)
            t_c = targets[start:end]

            logits_c = F.linear(h_c, w_cast).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            probs_c.scatter_add_(1, t_c.unsqueeze(1), torch.full((end - start, 1), -1.0, device=hidden.device))
            dlogits_c = (probs_c * scale).to(compute_dtype)

            grad_hidden[start:end] = dlogits_c @ w_cast
            grad_weight.add_(torch.mm(dlogits_c.T, h_c).float())

        return grad_hidden.to(hidden.dtype), None, grad_weight.to(weight.dtype), None


def chunked_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute cross-entropy loss from (B, T, D) hidden states and (V, D) unembed weights in chunks."""
    return cast(
        torch.Tensor,
        _ChunkedCrossEntropyFn.apply(hidden.reshape(-1, hidden.size(-1)), targets.reshape(-1), weight, chunk_size),
    )


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """(..., d_model) -> (..., d_model)"""
        return F.rms_norm(X, (self.gamma.size(0),), self.gamma, self.eps)


class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, residual_std_scale: float = 1.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_QKV = nn.Parameter(torch.empty(d_model, d_model * 3))
        self.W_O = nn.Parameter(torch.empty(d_model, d_model))
        nn.init.normal_(self.W_QKV, mean=0.0, std=d_model**-0.5)
        nn.init.normal_(self.W_O, mean=0.0, std=(d_model**-0.5) * residual_std_scale)

    def forward(self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """(batch_size, seq_len, d_model) -> (batch_size, seq_len, d_model)"""
        batch_size, seq_len, d = X.shape
        Q, K, V = torch.split(X @ self.W_QKV, d, dim=-1)

        # each is (batch_size, n_heads, seq_len, d_k)
        Q, K, V = (t.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2) for t in (Q, K, V))
        Q, K = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)

        # Dispatches to FlashAttention / cuDNN SDPA automatically on GPU
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        return out.transpose(1, 2).reshape(batch_size, seq_len, d) @ self.W_O


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, residual_std_scale: float = 1.0):
        super().__init__()
        self.d_ff = d_ff
        self.W_gate_up = nn.Parameter(torch.empty(d_model, d_ff * 2))
        self.W_down = nn.Parameter(torch.empty(d_ff, d_model))
        nn.init.normal_(self.W_gate_up, mean=0.0, std=d_model**-0.5)
        nn.init.normal_(self.W_down, mean=0.0, std=(d_ff**-0.5) * residual_std_scale)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """(batch_size, seq_len, d_model) -> (batch_size, seq_len, d_model)"""
        gate, up = torch.split(X @ self.W_gate_up, self.d_ff, dim=-1)
        return (F.silu(gate) * up) @ self.W_down


class HyperConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection (mHC) routing around a shared sublayer.

    Computes input-dependent read weights `w_read` (N -> 1), write weights `beta` (1 -> N),
    and a doubly stochastic mixing matrix `M` (N x N) via Sinkhorn-Knopp projection.
    """

    def __init__(self, d_model: int, n_streams: int, sinkhorn_iters: int = 15):
        super().__init__()
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        in_dim = n_streams * d_model
        out_dim = n_streams + n_streams + n_streams * n_streams
        self.W_dyn = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.normal_(self.W_dyn, mean=0.0, std=in_dim**-0.5)

        # Small learnable scales so dynamic routing begins smoothly near static identity init
        self.alpha_read = nn.Parameter(torch.tensor(0.01))
        self.alpha_write = nn.Parameter(torch.tensor(0.01))
        self.alpha_mix = nn.Parameter(torch.tensor(0.01))

        # Symmetric static init: read ~ 1/N, write ~ 1.0, mixing M ~ I
        init_read_bias = torch.logit(torch.tensor(1.0 / n_streams)).item() if n_streams > 1 else 4.0
        self.b_read = nn.Parameter(torch.full((n_streams,), init_read_bias))
        self.b_write = nn.Parameter(torch.zeros(n_streams))
        self.b_mix = nn.Parameter(torch.eye(n_streams) * 3.0)

    def route(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(batch_size, seq_len, n_streams, d_model) -> (w_read, beta, M)."""
        batch_size, seq_len, n, d = X.shape
        X_flat = F.rms_norm(X, (d,)).reshape(batch_size, seq_len, n * d)
        dyn_read, dyn_write, dyn_mix = torch.split(X_flat @ self.W_dyn, [n, n, n * n], dim=-1)

        w_read = torch.sigmoid(self.alpha_read * dyn_read + self.b_read)
        beta = 2.0 * torch.sigmoid(self.alpha_write * dyn_write + self.b_write)
        M = sinkhorn_knopp(
            self.alpha_mix * dyn_mix.view(batch_size, seq_len, n, n) + self.b_mix,
            self.sinkhorn_iters,
        )
        return w_read, beta, M


class TemporalGate(nn.Module):
    """Per-stream learned gated recurrence across time:

        S_{t,i} = (1 - g_{t,i}) * S_{t-1,i} + g_{t,i} * X_{t,i}

    Each stream learns its own input-dependent scalar update rate g_{t,i} in (0, 1):
    - g -> 0: slow persistent workspace carrying state across many tokens
    - g -> 1: fast local processing track flushing state each token
    """

    def __init__(self, d_model: int, n_streams: int):
        super().__init__()
        self.W_gate = nn.Parameter(torch.empty(n_streams, d_model))
        nn.init.normal_(self.W_gate, mean=0.0, std=d_model**-0.5)

        # Mild bias spread across streams breaks early symmetry while keeping all gates free to move
        init_bias = torch.linspace(-1.0, 2.0, n_streams) if n_streams > 1 else torch.tensor([2.0])
        self.b_gate = nn.Parameter(init_bias)

    def forward(self, X: torch.Tensor, prev_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(batch_size, seq_len, n_streams, d_model) -> (updated_streams, gates).

        gates has shape (batch_size, seq_len, n_streams) with values in (0, 1).
        """
        d = X.size(-1)
        X_norm = F.rms_norm(X, (d,))
        gate_logits = (X_norm * self.W_gate).sum(dim=-1, keepdim=True) + self.b_gate.view(1, 1, -1, 1)
        g = torch.sigmoid(gate_logits)  # (batch_size, seq_len, n_streams, 1)

        a = 1.0 - g
        b = g * X

        # Boundary condition at t = 0:
        # - Start of sequence (prev_state is None): initialize S_0 = X_0 so S_t is always a convex combination.
        # - Continuation (prev_state provided): blend prev_state into t = 0 identically to step-by-step recurrence.
        a0 = torch.zeros_like(a[:, :1])
        b0 = X[:, :1] if prev_state is None else a[:, :1] * prev_state.unsqueeze(1) + b[:, :1]

        if X.size(1) > 1:
            a = torch.cat((a0, a[:, 1:]), dim=1)
            b = torch.cat((b0, b[:, 1:]), dim=1)
        else:
            a, b = a0, b0

        S = parallel_scan(a, b)
        return S, g.squeeze(-1)


class StreamReadout(nn.Module):
    """Dynamic N -> 1 collapse of parallel streams into a single vector before unembedding."""

    def __init__(self, d_model: int, n_streams: int):
        super().__init__()
        self.W_read = nn.Parameter(torch.zeros(n_streams * d_model, n_streams))
        self.b_read = nn.Parameter(torch.zeros(n_streams))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """(batch_size, seq_len, n_streams, d_model) -> (batch_size, seq_len, d_model)"""
        batch_size, seq_len, n, d = X.shape
        X_flat = F.rms_norm(X, (d,)).reshape(batch_size, seq_len, n * d)
        weights = torch.softmax(X_flat @ self.W_read + self.b_read, dim=-1)
        return (X * weights.unsqueeze(-1)).sum(dim=-2)


class MultiStreamLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_streams: int,
        n_layers: int,
        use_temporal_gate: bool = True,
        sinkhorn_iters: int = 15,
    ):
        super().__init__()
        residual_scale = (2 * n_layers) ** -0.5
        self.attention = AttentionBlock(d_model, n_heads, residual_std_scale=residual_scale)
        self.mlp = SwiGLUMLP(d_model, d_ff, residual_std_scale=residual_scale)
        self.norm1, self.norm2 = RMSNorm(d_model), RMSNorm(d_model)
        self.attn_hc = HyperConnection(d_model, n_streams, sinkhorn_iters=sinkhorn_iters)
        self.mlp_hc = HyperConnection(d_model, n_streams, sinkhorn_iters=sinkhorn_iters)
        self.temporal_gate = TemporalGate(d_model, n_streams) if use_temporal_gate else None

    def forward(
        self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(batch_size, seq_len, n_streams, d_model) -> (streams, optional temporal gates)."""
        # 1. Shared Attention with mHC depth routing
        w_read, beta, M = self.attn_hc.route(X)
        u = (X * w_read.unsqueeze(-1)).sum(dim=-2)
        y = self.attention(self.norm1(u), cos, sin)
        X = M @ X + beta.unsqueeze(-1) * y.unsqueeze(-2)

        # 2. Shared SwiGLU MLP with mHC depth routing
        w_read, beta, M = self.mlp_hc.route(X)
        u = (X * w_read.unsqueeze(-1)).sum(dim=-2)
        y = self.mlp(self.norm2(u))
        X = M @ X + beta.unsqueeze(-1) * y.unsqueeze(-2)

        # 3. Learned gated recurrence across time (parallel associative scan)
        gates: torch.Tensor | None = None
        if self.temporal_gate is not None:
            X, gates = self.temporal_gate(X)
        return X, gates


class MultiStreamTransformer(nn.Module):
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        vocab_size: int,
        max_seq_len: int,
        n_streams: int = 4,
        recurrent_layers: tuple[int, ...] | list[int] | None = None,
        sinkhorn_iters: int = 15,
        rope_base: float = 10000.0,
        tie_embeddings: bool = True,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if recurrent_layers is None:
            recurrent_layer_tuple = tuple(range(n_layers))
        else:
            recurrent_layer_tuple = tuple(recurrent_layers)
            for idx in recurrent_layer_tuple:
                assert 0 <= idx < n_layers, f"recurrent layer index {idx} out of range [0, {n_layers})"

        self.config: ModelConfig = {
            "d_model": d_model,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "n_layers": n_layers,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "n_streams": n_streams,
            "recurrent_layers": recurrent_layer_tuple,
            "sinkhorn_iters": sinkhorn_iters,
            "rope_base": rope_base,
            "tie_embeddings": tie_embeddings,
        }
        self.n_streams = n_streams
        self.max_seq_len = max_seq_len
        self.tie_embeddings = tie_embeddings
        self.gradient_checkpointing = gradient_checkpointing

        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.token_embeddings.weight, mean=0.0, std=d_model**-0.5)

        cos, sin = precompute_rope(max_seq_len, d_model // n_heads, base=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        recurrent_set = set(recurrent_layer_tuple)
        self.layers = nn.ModuleList(
            MultiStreamLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                n_streams=n_streams,
                n_layers=n_layers,
                use_temporal_gate=(i in recurrent_set),
                sinkhorn_iters=sinkhorn_iters,
            )
            for i in range(n_layers)
        )
        self.readout = StreamReadout(d_model, n_streams)
        self.final_norm = RMSNorm(d_model)
        if tie_embeddings:
            self.W_unembed: nn.Parameter | None = None
        else:
            self.W_unembed = nn.Parameter(torch.empty(d_model, vocab_size))
            nn.init.normal_(self.W_unembed, mean=0.0, std=d_model**-0.5)

    @overload
    def forward(
        self,
        tokens: torch.Tensor,
        targets: None = None,
        *,
        return_gates: Literal[False] = False,
        ce_chunk_size: int = 1024,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        *,
        return_gates: Literal[False] = False,
        ce_chunk_size: int = 1024,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_gates: Literal[True],
        ce_chunk_size: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_gates: bool = False,
        ce_chunk_size: int = 1024,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """(batch_size, seq_len) token ids -> logits, or scalar cross-entropy loss when targets is provided.

        When targets is provided, computes chunked unembed + cross-entropy without materializing
        the full (batch_size * seq_len, vocab_size) logits tensor.
        When return_gates=True, returns (output, gates) with gates shape
        (n_recurrent_layers, batch_size, seq_len, n_streams).
        """
        seq_len = tokens.size(1)
        assert seq_len <= self.max_seq_len, f"seq_len {seq_len} exceeds max_seq_len {self.max_seq_len}"

        # Symmetric token injection: copy token embedding identically into all N streams
        X = self.token_embeddings(tokens).unsqueeze(2).expand(-1, -1, self.n_streams, -1)
        cos = self.rope_cos[:, :, :seq_len, :].to(X.dtype)
        sin = self.rope_sin[:, :, :seq_len, :].to(X.dtype)

        layer_gates: list[torch.Tensor] = []
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                X, gates = cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    checkpoint(layer, X, cos, sin, use_reentrant=False),
                )
            else:
                X, gates = layer(X, cos, sin)
            if return_gates and gates is not None:
                layer_gates.append(gates)

        hidden = self.final_norm(self.readout(X))
        weight = self.token_embeddings.weight if self.W_unembed is None else self.W_unembed.T

        if targets is not None:
            output = chunked_cross_entropy(hidden, targets, weight, chunk_size=ce_chunk_size)
        else:
            output = F.linear(hidden, weight)

        if return_gates:
            if layer_gates:
                return output, torch.stack(layer_gates, dim=0)
            return output, X.new_empty((0, tokens.size(0), seq_len, self.n_streams))
        return output

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Partition parameters into (muon_backbone, adamw_decay, adamw_nodecay).

        Only shared 2D Attention and SwiGLU MLP matrices go to Muon; embeddings, norms,
        biases, and multi-stream routing/gating weights stay on AdamW so orthogonalization
        never artificially forces separation across streams.
        """
        muon_ids: set[int] = set()
        muon_params: list[nn.Parameter] = []
        for layer in self.layers:
            assert isinstance(layer, MultiStreamLayer)
            for p in (layer.attention.W_QKV, layer.attention.W_O, layer.mlp.W_gate_up, layer.mlp.W_down):
                if p.requires_grad:
                    muon_ids.add(id(p))
                    muon_params.append(p)

        adamw_decay: list[nn.Parameter] = []
        adamw_nodecay: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in muon_ids:
                continue
            if p.ndim >= 2 and not name.endswith(".b_mix"):
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)

        return muon_params, adamw_decay, adamw_nodecay
