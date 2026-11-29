from typing import Any, Literal, NotRequired, TypedDict, cast, overload

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from multi_timescale_transformer.kernels import (
    HAS_TRITON,
    diagonal_scan,
    mhc_mix_add_fused,
    sinkhorn_knopp_fused,
)

GateMode = Literal["scalar", "channel"]
ReadoutMode = Literal["softmax", "linear"]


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
    gate_mode: NotRequired[GateMode]
    gate_rank: NotRequired[int]
    learned_init_state: NotRequired[bool]
    eot_token_id: NotRequired[int | None]
    readout_mode: NotRequired[ReadoutMode]
    swa_window: NotRequired[int | None]
    swa_full_every: NotRequired[int]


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
    return sinkhorn_knopp_fused(logits, n_iters=n_iters)


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t across seq_len (dim=1).

    Supports both scalar decay a: (B, T, N, 1) and full per-channel decay a: (B, T, N, D).
    Dispatches to a single-pass fused Triton associative scan on CUDA when Triton is available.
    """
    return diagonal_scan(a, b)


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


def _sliding_window_bool_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    """Causal sliding-window boolean mask of shape (seq_len, seq_len): True where 0 <= q - k < window."""
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    return (diff >= 0) & (diff < window)


_COMPILED_FLEX_ATTENTION: Any = None


def _run_flex_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_mask: Any) -> torch.Tensor:
    """Invoke FlexAttention compiled so it always uses the fused Triton FlashAttention kernel."""
    from torch.nn.attention.flex_attention import flex_attention

    if torch.compiler.is_compiling():
        return flex_attention(Q, K, V, block_mask=block_mask)
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention)
    return cast(torch.Tensor, _COMPILED_FLEX_ATTENTION(Q, K, V, block_mask=block_mask))


def _build_swa_block_mask(seq_len: int, window: int, device: torch.device) -> Any:
    """Build a FlexAttention BlockMask for causal sliding-window attention."""
    from torch.nn.attention.flex_attention import create_block_mask

    def swa_mask(_b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

    return create_block_mask(swa_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=str(device))


class AttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        residual_std_scale: float = 1.0,
        swa_window: int | None = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.swa_window = swa_window
        self.W_QKV = nn.Parameter(torch.empty(d_model, d_model * 3))
        self.W_O = nn.Parameter(torch.empty(d_model, d_model))
        nn.init.normal_(self.W_QKV, mean=0.0, std=d_model**-0.5)
        nn.init.normal_(self.W_O, mean=0.0, std=(d_model**-0.5) * residual_std_scale)

    def forward(
        self,
        X: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_block_mask: Any = None,
    ) -> torch.Tensor:
        """(batch_size, seq_len, d_model) -> (batch_size, seq_len, d_model)"""
        batch_size, seq_len, d = X.shape
        Q, K, V = torch.split(X @ self.W_QKV, d, dim=-1)

        # each is (batch_size, n_heads, seq_len, d_k)
        Q, K, V = (t.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2) for t in (Q, K, V))
        Q, K = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)

        if self.swa_window is None or seq_len <= self.swa_window:
            # Dispatches to FlashAttention / cuDNN SDPA automatically on GPU
            out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        elif swa_block_mask is not None:
            out = _run_flex_attention(Q, K, V, swa_block_mask)
        else:
            attn_mask = _sliding_window_bool_mask(seq_len, self.swa_window, X.device)
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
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

    Supports two gate parameterizations:
    - 'scalar'  (v1): one scalar gate g_{t,i} in (0, 1) per stream.
    - 'channel' (v2): full per-channel gate g_{t,i,c} in (0, 1) via a low-rank per-stream
      bottleneck (d_model -> gate_rank -> d_model), allowing channels within the same stream
      to hold distinct timescales.

    Optional `learned_init_state` replaces the cold-start boundary S_0 = X_0 with
    S_t = (1 - g_t) * s_init + g_t * X_t at sequence starts and EOT document resets.
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int,
        *,
        gate_mode: GateMode = "scalar",
        gate_rank: int = 64,
        learned_init_state: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.gate_mode: GateMode = gate_mode
        self.gate_rank = gate_rank

        if gate_mode == "scalar":
            self.W_gate = nn.Parameter(torch.empty(n_streams, d_model))
            nn.init.normal_(self.W_gate, mean=0.0, std=d_model**-0.5)
            init_bias = torch.linspace(-1.0, 2.0, n_streams) if n_streams > 1 else torch.tensor([2.0])
            self.b_gate = nn.Parameter(init_bias)
        elif gate_mode == "channel":
            self.W_gate_down = nn.Parameter(torch.empty(n_streams, d_model, gate_rank))
            self.W_gate_up = nn.Parameter(torch.empty(n_streams, gate_rank, d_model))
            nn.init.normal_(self.W_gate_down, mean=0.0, std=d_model**-0.5)
            nn.init.normal_(self.W_gate_up, mean=0.0, std=(gate_rank**-0.5) * 0.5)
            # Chrono / log-timescale bias init:
            # - Stream 0 spans slow persistent half-lives (~1 to ~126 tokens, b in [-5.2, 0.0])
            # - Remaining streams transition smoothly from medium to fast near-bypass tracks,
            #   avoiding early-training temporal oversmoothing while keeping all channels trainable.
            if n_streams == 1:
                init_bias = torch.linspace(-4.5, 2.5, d_model).unsqueeze(0)
            elif n_streams == 2:
                init_bias = torch.stack(
                    (torch.linspace(-5.2, 0.0, d_model), torch.linspace(2.0, 3.8, d_model)),
                    dim=0,
                )
            else:
                rows = [torch.linspace(-5.2, 0.0, d_model)]
                for s in range(1, n_streams):
                    frac = (s - 1) / (n_streams - 2)
                    # Mild concave ramp so upper streams start cleanly fast (e.g. N=4 -> [-1.5,2.0], [1.0,3.2], [2.0,3.8])
                    u = frac**0.6
                    lo = -1.5 + 3.5 * u
                    hi = 2.0 + 1.8 * u
                    rows.append(torch.linspace(lo, hi, d_model))
                init_bias = torch.stack(rows, dim=0)
            self.b_gate = nn.Parameter(init_bias)
        else:
            raise ValueError(f"Unknown gate_mode {gate_mode!r}; expected 'scalar' or 'channel'")

        if learned_init_state:
            self.s_init: nn.Parameter | None = nn.Parameter(torch.zeros(n_streams, d_model))
        else:
            self.s_init = None

    def _compute_gates(self, X: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, n, d = X.shape
        X_norm = F.rms_norm(X, (d,))
        if self.gate_mode == "scalar":
            logits = (X_norm * self.W_gate).sum(dim=-1, keepdim=True) + self.b_gate.view(1, 1, n, 1)
            return torch.sigmoid(logits)

        # Low-rank per-stream projection via batched Tensor-Core matmuls: (N, B*T, D) -> (N, B*T, R) -> (N, B*T, D)
        X_n = X_norm.permute(2, 0, 1, 3).reshape(n, batch_size * seq_len, d)
        logits_n = torch.bmm(torch.bmm(X_n, self.W_gate_down), self.W_gate_up)
        logits = logits_n.view(n, batch_size, seq_len, d).permute(1, 2, 0, 3) + self.b_gate.view(1, 1, n, d)
        return torch.sigmoid(logits)

    def forward(
        self,
        X: torch.Tensor,
        prev_state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(batch_size, seq_len, n_streams, d_model) -> (updated_streams, stream_gates_mean).

        Returns `stream_gates_mean` of shape (batch_size, seq_len, n_streams) with values in (0, 1).
        """
        g = self._compute_gates(X)  # (B, T, N, 1) in scalar mode or (B, T, N, D) in channel mode
        a = 1.0 - g
        b = g * X

        if self.s_init is not None:
            init_state = self.s_init.to(X.dtype).view(1, 1, self.n_streams, self.d_model)
            reset_b = a * init_state + b
        else:
            reset_b = X

        rm = reset_mask[:, :, None, None] if reset_mask is not None else None
        if rm is not None:
            a = torch.where(rm, torch.zeros_like(a), a)
            b = torch.where(rm, reset_b, b)

        a0 = torch.zeros_like(a[:, :1])
        if prev_state is None:
            b0 = reset_b[:, :1]
        else:
            cont_b0 = (1.0 - g[:, :1]) * prev_state.unsqueeze(1) + g[:, :1] * X[:, :1]
            b0 = torch.where(rm[:, :1], reset_b[:, :1], cont_b0) if rm is not None else cont_b0

        if X.size(1) > 1:
            a = torch.cat((a0, a[:, 1:]), dim=1)
            b = torch.cat((b0, b[:, 1:]), dim=1)
        else:
            a, b = a0, b0

        S = parallel_scan(a, b)
        gates_summary = g.squeeze(-1) if self.gate_mode == "scalar" else g.mean(dim=-1)
        return S, gates_summary


class StreamReadout(nn.Module):
    """Dynamic N -> 1 collapse of parallel streams into a single vector before unembedding."""

    def __init__(self, d_model: int, n_streams: int, *, readout_mode: ReadoutMode = "softmax"):
        super().__init__()
        self.readout_mode: ReadoutMode = readout_mode
        if readout_mode == "softmax":
            self.W_read = nn.Parameter(torch.zeros(n_streams * d_model, n_streams))
            self.b_read = nn.Parameter(torch.zeros(n_streams))
        elif readout_mode == "linear":
            in_dim = n_streams * d_model
            self.W_read = nn.Parameter(torch.empty(in_dim, n_streams))
            nn.init.normal_(self.W_read, mean=0.0, std=in_dim**-0.5)
            self.alpha_read = nn.Parameter(torch.tensor(0.01))
            init_bias = torch.logit(torch.tensor(1.0 / n_streams)).item() if n_streams > 1 else 4.0
            self.b_read = nn.Parameter(torch.full((n_streams,), init_bias))
        else:
            raise ValueError(f"Unknown readout_mode {readout_mode!r}; expected 'softmax' or 'linear'")

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """(batch_size, seq_len, n_streams, d_model) -> (batch_size, seq_len, d_model)"""
        batch_size, seq_len, n, d = X.shape
        X_flat = F.rms_norm(X, (d,)).reshape(batch_size, seq_len, n * d)
        if self.readout_mode == "softmax":
            weights = torch.softmax(X_flat @ self.W_read + self.b_read, dim=-1)
        else:
            weights = torch.sigmoid(self.alpha_read * (X_flat @ self.W_read) + self.b_read)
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
        *,
        gate_mode: GateMode = "scalar",
        gate_rank: int = 64,
        learned_init_state: bool = False,
        swa_window: int | None = None,
    ):
        super().__init__()
        residual_scale = (2 * n_layers) ** -0.5
        self.attention = AttentionBlock(d_model, n_heads, residual_std_scale=residual_scale, swa_window=swa_window)
        self.mlp = SwiGLUMLP(d_model, d_ff, residual_std_scale=residual_scale)
        self.norm1, self.norm2 = RMSNorm(d_model), RMSNorm(d_model)
        self.attn_hc = HyperConnection(d_model, n_streams, sinkhorn_iters=sinkhorn_iters)
        self.mlp_hc = HyperConnection(d_model, n_streams, sinkhorn_iters=sinkhorn_iters)
        self.temporal_gate = (
            TemporalGate(
                d_model,
                n_streams,
                gate_mode=gate_mode,
                gate_rank=gate_rank,
                learned_init_state=learned_init_state,
            )
            if use_temporal_gate
            else None
        )

    def forward(
        self,
        X: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        swa_block_mask: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(batch_size, seq_len, n_streams, d_model) -> (streams, optional temporal gates)."""
        # 1. Shared Attention with mHC depth routing
        w_read, beta, M = self.attn_hc.route(X)
        u = (X * w_read.unsqueeze(-1)).sum(dim=-2)
        y = self.attention(self.norm1(u), cos, sin, swa_block_mask=swa_block_mask)
        X = mhc_mix_add_fused(X, M, beta, y)

        # 2. Shared SwiGLU MLP with mHC depth routing
        w_read, beta, M = self.mlp_hc.route(X)
        u = (X * w_read.unsqueeze(-1)).sum(dim=-2)
        y = self.mlp(self.norm2(u))
        X = mhc_mix_add_fused(X, M, beta, y)

        # 3. Learned gated recurrence across time (parallel associative scan)
        gates: torch.Tensor | None = None
        if self.temporal_gate is not None:
            X, gates = self.temporal_gate(X, reset_mask=reset_mask)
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
        *,
        gate_mode: GateMode = "scalar",
        gate_rank: int = 64,
        learned_init_state: bool = False,
        eot_token_id: int | None = None,
        readout_mode: ReadoutMode = "softmax",
        swa_window: int | None = None,
        swa_full_every: int = 0,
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
            "gate_mode": gate_mode,
            "gate_rank": gate_rank,
            "learned_init_state": learned_init_state,
            "eot_token_id": eot_token_id,
            "readout_mode": readout_mode,
            "swa_window": swa_window,
            "swa_full_every": swa_full_every,
        }
        self.n_streams = n_streams
        self.max_seq_len = max_seq_len
        self.tie_embeddings = tie_embeddings
        self.gradient_checkpointing = gradient_checkpointing
        self.eot_token_id = eot_token_id
        self.swa_window = swa_window
        self._swa_block_mask_cache: dict[tuple[int, str], Any] = {}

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
                gate_mode=gate_mode,
                gate_rank=gate_rank,
                learned_init_state=learned_init_state,
                swa_window=(
                    None
                    if (swa_window is None or (swa_full_every > 0 and (i + 1) % swa_full_every == 0))
                    else swa_window
                ),
            )
            for i in range(n_layers)
        )
        self.readout = StreamReadout(d_model, n_streams, readout_mode=readout_mode)
        self.final_norm = RMSNorm(d_model)
        if tie_embeddings:
            self.W_unembed: nn.Parameter | None = None
        else:
            self.W_unembed = nn.Parameter(torch.empty(d_model, vocab_size))
            nn.init.normal_(self.W_unembed, mean=0.0, std=d_model**-0.5)

    def _get_swa_block_mask(self, seq_len: int, device: torch.device) -> Any:
        if (
            self.swa_window is None
            or seq_len <= self.swa_window
            or not HAS_TRITON
            or device.type != "cuda"
            or torch.compiler.is_compiling()
        ):
            return None
        key = (seq_len, str(device))
        mask = self._swa_block_mask_cache.get(key)
        if mask is None:
            mask = _build_swa_block_mask(seq_len, self.swa_window, device)
            self._swa_block_mask_cache[key] = mask
        return mask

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

        # Build causal document-boundary reset mask: reset at t=0 and right after any eot_token_id
        reset_mask: torch.Tensor | None = None
        if self.eot_token_id is not None and self.config["recurrent_layers"]:
            first = torch.ones((tokens.size(0), 1), dtype=torch.bool, device=tokens.device)
            if seq_len > 1:
                reset_mask = torch.cat((first, tokens[:, :-1] == self.eot_token_id), dim=1)
            else:
                reset_mask = first

        swa_block_mask = self._get_swa_block_mask(seq_len, tokens.device)

        # Symmetric token injection: copy token embedding identically into all N streams
        X = self.token_embeddings(tokens).unsqueeze(2).expand(-1, -1, self.n_streams, -1)
        cos = self.rope_cos[:, :, :seq_len, :].to(X.dtype)
        sin = self.rope_sin[:, :, :seq_len, :].to(X.dtype)

        layer_gates: list[torch.Tensor] = []
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                X, gates = cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    checkpoint(layer, X, cos, sin, reset_mask, swa_block_mask, use_reentrant=False),
                )
            else:
                X, gates = layer(X, cos, sin, reset_mask=reset_mask, swa_block_mask=swa_block_mask)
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

        nodecay_suffixes = (".b_mix", ".b_gate", ".s_init")
        adamw_decay: list[nn.Parameter] = []
        adamw_nodecay: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in muon_ids:
                continue
            if p.ndim >= 2 and not name.endswith(nodecay_suffixes):
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)

        return muon_params, adamw_decay, adamw_nodecay
