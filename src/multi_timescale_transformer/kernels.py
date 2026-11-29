from __future__ import annotations

import importlib
import importlib.util
from typing import Any, cast

import torch

HAS_TRITON = importlib.util.find_spec("triton") is not None

if HAS_TRITON:
    triton = cast(Any, importlib.import_module("triton"))
    tl = cast(Any, importlib.import_module("triton.language"))


# ---------------------------------------------------------------------------
# Pure-PyTorch reference / fallback implementations
# ---------------------------------------------------------------------------


def sinkhorn_knopp_ref(logits: torch.Tensor, n_iters: int = 15) -> torch.Tensor:
    """Project (..., n, n) logits onto doubly stochastic matrices (rows and cols sum to 1)."""
    if logits.size(-1) == 1:
        # Preserve autograd connectivity (zero grad) so DDP does not flag alpha_mix/b_mix as unused
        return logits * 0.0 + 1.0
    M = (logits.float() - logits.float().amax(dim=-1, keepdim=True)).exp().clamp_min(1e-12)
    for _ in range(n_iters):
        M = M / M.sum(dim=-1, keepdim=True)
        M = M / M.sum(dim=-2, keepdim=True)
    return M.to(logits.dtype)


def mhc_mix_add_ref(X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute M @ X + beta[..., None] * y[..., None, :] in pure PyTorch."""
    return M @ X + beta.unsqueeze(-1) * y.unsqueeze(-2)


def _hillis_steele_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele doubling scan for h_t = a_t * h_{t-1} + b_t across dim=1."""
    seq_len = b.size(1)
    if seq_len == 1:
        return b.clone()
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
    """
    C = a_chunk.size(-1)
    log_a = torch.log(a_chunk.float())
    x = log_a.unsqueeze(-1).expand(*log_a.shape, C)
    strict_lower = torch.tril(torch.ones(C, C, dtype=torch.bool, device=a_chunk.device), diagonal=-1)
    x = x.masked_fill(~strict_lower, 0.0)
    seg = torch.cumsum(x, dim=-2)
    lower = torch.tril(torch.ones(C, C, dtype=torch.bool, device=a_chunk.device), diagonal=0)
    return seg.masked_fill(~lower, float("-inf")).exp()


def _chunked_scalar_scan_forward(a: torch.Tensor, b: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """Chunked Tensor-Core scan for scalar-gate recurrence a: (B, T, N, 1), b: (B, T, N, D)."""
    batch_size, seq_len, n_streams, d_model = b.shape
    if seq_len == 1:
        return b.clone()

    if seq_len <= chunk_size:
        a_t = a.squeeze(-1).transpose(1, 2)  # (B, N, T)
        b_t = b.transpose(1, 2)  # (B, N, T, D)
        L = _segsum_decay(a_t)  # (B, N, T, T)
        return torch.matmul(L.to(b.dtype), b_t).transpose(1, 2).contiguous()

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad > 0:
        a_pad = torch.cat((a, torch.ones((batch_size, pad, n_streams, 1), dtype=a.dtype, device=a.device)), dim=1)
        b_pad = torch.cat(
            (b, torch.zeros((batch_size, pad, n_streams, d_model), dtype=b.dtype, device=b.device)), dim=1
        )
    else:
        a_pad, b_pad = a, b

    n_chunks = a_pad.size(1) // chunk_size
    a_chunk = a_pad.view(batch_size, n_chunks, chunk_size, n_streams).permute(0, 1, 3, 2)
    b_chunk = b_pad.view(batch_size, n_chunks, chunk_size, n_streams, d_model).permute(0, 1, 3, 2, 4)

    L = _segsum_decay(a_chunk)
    h_intra = torch.matmul(L.to(b.dtype), b_chunk)

    chunk_a = a_chunk.float().prod(dim=-1, keepdim=True)
    chunk_h = h_intra[..., -1, :]
    chunk_states = _hillis_steele_scan(chunk_a, chunk_h)
    prev_chunk_h = torch.cat((torch.zeros_like(chunk_states[:, :1]), chunk_states[:, :-1]), dim=1)

    prefix_decay = L[..., :, 0] * a_chunk.float()[..., :1]
    h_chunk = h_intra + prefix_decay.unsqueeze(-1).to(b.dtype) * prev_chunk_h.unsqueeze(-2)

    h = h_chunk.permute(0, 1, 3, 2, 4).reshape(batch_size, n_chunks * chunk_size, n_streams, d_model)
    return h[:, :seq_len] if pad > 0 else h


def _diagonal_scan_forward_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference forward for h_t = a_t * h_{t-1} + b_t supporting both (B,T,N,1) and (B,T,N,D)."""
    if a.size(-1) == 1:
        return _chunked_scalar_scan_forward(a, b)
    return _hillis_steele_scan(a, b)


# ---------------------------------------------------------------------------
# Triton kernels (compiled when Triton is installed and tensors are on CUDA)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _affine_combine(a_left, b_left, a_right, b_right):
        return a_left * a_right, a_right * b_left + b_right

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 64, "BLOCK_C": 64}, num_warps=4),
            triton.Config({"BLOCK_T": 64, "BLOCK_C": 128}, num_warps=8),
            triton.Config({"BLOCK_T": 128, "BLOCK_C": 64}, num_warps=8),
            triton.Config({"BLOCK_T": 32, "BLOCK_C": 128}, num_warps=4),
        ],
        key=["C", "A_IS_SCALAR"],
    )
    @triton.jit
    def _diagonal_scan_fwd_kernel(
        a_ptr,
        b_ptr,
        h_ptr,
        T,
        N: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        A_IS_SCALAR: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        offs_tl = tl.arange(0, BLOCK_T)
        last_mask = (offs_tl == (BLOCK_T - 1))[:, None]

        if A_IS_SCALAR:
            a_col_offs = offs_c // D
            a_stride_t = N
            a_batch_base = pid_b * T * N
        else:
            a_col_offs = offs_c
            a_stride_t = C
            a_batch_base = pid_b * T * C

        b_batch_base = pid_b * T * C
        h_carry = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for chunk_start in range(0, T, BLOCK_T):
            offs_t = chunk_start + offs_tl
            t_mask = offs_t < T
            mask = t_mask[:, None] & c_mask[None, :]

            a_ptrs = a_ptr + a_batch_base + offs_t[:, None] * a_stride_t + a_col_offs[None, :]
            b_ptrs = b_ptr + b_batch_base + offs_t[:, None] * C + offs_c[None, :]
            h_ptrs = h_ptr + b_batch_base + offs_t[:, None] * C + offs_c[None, :]

            a_tile = tl.load(a_ptrs, mask=mask, other=1.0).to(tl.float32)
            b_tile = tl.load(b_ptrs, mask=mask, other=0.0).to(tl.float32)

            a_scan, b_scan = tl.associative_scan((a_tile, b_tile), axis=0, combine_fn=_affine_combine)
            h_tile = a_scan * h_carry[None, :] + b_scan
            h_carry = tl.sum(tl.where(last_mask, h_tile, 0.0), axis=0)

            tl.store(h_ptrs, h_tile.to(h_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 64, "BLOCK_C": 64}, num_warps=4),
            triton.Config({"BLOCK_T": 64, "BLOCK_C": 128}, num_warps=8),
            triton.Config({"BLOCK_T": 128, "BLOCK_C": 64}, num_warps=8),
            triton.Config({"BLOCK_T": 32, "BLOCK_C": 128}, num_warps=4),
        ],
        key=["C", "A_IS_SCALAR"],
    )
    @triton.jit
    def _diagonal_scan_bwd_kernel(
        a_ptr,
        h_ptr,
        grad_h_ptr,
        grad_a_ptr,
        grad_b_ptr,
        T,
        N: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        A_IS_SCALAR: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        offs_tl = tl.arange(0, BLOCK_T)
        last_mask = (offs_tl == (BLOCK_T - 1))[:, None]

        if A_IS_SCALAR:
            a_col_offs = offs_c // D
            a_stride_t = N
            a_batch_base = pid_b * T * N
        else:
            a_col_offs = offs_c
            a_stride_t = C
            a_batch_base = pid_b * T * C

        b_batch_base = pid_b * T * C
        delta_carry = tl.zeros((BLOCK_C,), dtype=tl.float32)

        n_chunks = (T + BLOCK_T - 1) // BLOCK_T
        for chunk_idx in range(n_chunks - 1, -1, -1):
            chunk_start = chunk_idx * BLOCK_T
            offs_t = chunk_start + (BLOCK_T - 1) - offs_tl
            t_mask = (offs_t >= 0) & (offs_t < T)
            mask = t_mask[:, None] & c_mask[None, :]

            next_t = offs_t + 1
            next_mask = (t_mask & (next_t < T))[:, None] & c_mask[None, :]
            prev_t = offs_t - 1
            prev_mask = (t_mask & (offs_t > 0))[:, None] & c_mask[None, :]

            gh_ptrs = grad_h_ptr + b_batch_base + offs_t[:, None] * C + offs_c[None, :]
            an_ptrs = a_ptr + a_batch_base + next_t[:, None] * a_stride_t + a_col_offs[None, :]
            hp_ptrs = h_ptr + b_batch_base + prev_t[:, None] * C + offs_c[None, :]

            g_rev = tl.load(gh_ptrs, mask=mask, other=0.0).to(tl.float32)
            a_next = tl.load(an_ptrs, mask=next_mask, other=0.0).to(tl.float32)

            a_scan, b_scan = tl.associative_scan((a_next, g_rev), axis=0, combine_fn=_affine_combine)
            delta_rev = a_scan * delta_carry[None, :] + b_scan
            delta_carry = tl.sum(tl.where(last_mask, delta_rev, 0.0), axis=0)

            h_prev = tl.load(hp_ptrs, mask=prev_mask, other=0.0).to(tl.float32)
            grad_a_rev = delta_rev * h_prev

            ga_ptrs = grad_a_ptr + b_batch_base + offs_t[:, None] * C + offs_c[None, :]
            gb_ptrs = grad_b_ptr + b_batch_base + offs_t[:, None] * C + offs_c[None, :]
            tl.store(ga_ptrs, grad_a_rev.to(grad_a_ptr.dtype.element_ty), mask=mask)
            tl.store(gb_ptrs, delta_rev.to(grad_b_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64}, num_warps=4),
            triton.Config({"BLOCK_M": 128}, num_warps=4),
            triton.Config({"BLOCK_M": 256}, num_warps=8),
        ],
        key=["N_ITERS"],
    )
    @triton.jit
    def _sinkhorn_4x4_fwd_kernel(
        logits_ptr,
        out_ptr,
        r_hist_ptr,
        c_hist_ptr,
        M_tok,
        N_ITERS,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M_tok
        base = offs * 16

        l00 = tl.load(logits_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        l01 = tl.load(logits_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        l02 = tl.load(logits_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        l03 = tl.load(logits_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        l10 = tl.load(logits_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        l11 = tl.load(logits_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        l12 = tl.load(logits_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        l13 = tl.load(logits_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        l20 = tl.load(logits_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        l21 = tl.load(logits_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        l22 = tl.load(logits_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        l23 = tl.load(logits_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        l30 = tl.load(logits_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        l31 = tl.load(logits_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        l32 = tl.load(logits_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        l33 = tl.load(logits_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        mx0 = tl.maximum(tl.maximum(l00, l01), tl.maximum(l02, l03))
        mx1 = tl.maximum(tl.maximum(l10, l11), tl.maximum(l12, l13))
        mx2 = tl.maximum(tl.maximum(l20, l21), tl.maximum(l22, l23))
        mx3 = tl.maximum(tl.maximum(l30, l31), tl.maximum(l32, l33))

        m00 = tl.maximum(tl.exp(l00 - mx0), 1e-12)
        m01 = tl.maximum(tl.exp(l01 - mx0), 1e-12)
        m02 = tl.maximum(tl.exp(l02 - mx0), 1e-12)
        m03 = tl.maximum(tl.exp(l03 - mx0), 1e-12)
        m10 = tl.maximum(tl.exp(l10 - mx1), 1e-12)
        m11 = tl.maximum(tl.exp(l11 - mx1), 1e-12)
        m12 = tl.maximum(tl.exp(l12 - mx1), 1e-12)
        m13 = tl.maximum(tl.exp(l13 - mx1), 1e-12)
        m20 = tl.maximum(tl.exp(l20 - mx2), 1e-12)
        m21 = tl.maximum(tl.exp(l21 - mx2), 1e-12)
        m22 = tl.maximum(tl.exp(l22 - mx2), 1e-12)
        m23 = tl.maximum(tl.exp(l23 - mx2), 1e-12)
        m30 = tl.maximum(tl.exp(l30 - mx3), 1e-12)
        m31 = tl.maximum(tl.exp(l31 - mx3), 1e-12)
        m32 = tl.maximum(tl.exp(l32 - mx3), 1e-12)
        m33 = tl.maximum(tl.exp(l33 - mx3), 1e-12)

        hist_stride = M_tok * 4
        for k in range(N_ITERS):
            r0 = m00 + m01 + m02 + m03
            r1 = m10 + m11 + m12 + m13
            r2 = m20 + m21 + m22 + m23
            r3 = m30 + m31 + m32 + m33

            hb = k * hist_stride + offs * 4
            tl.store(r_hist_ptr + hb + 0, r0, mask=mask)
            tl.store(r_hist_ptr + hb + 1, r1, mask=mask)
            tl.store(r_hist_ptr + hb + 2, r2, mask=mask)
            tl.store(r_hist_ptr + hb + 3, r3, mask=mask)

            ir0, ir1, ir2, ir3 = 1.0 / r0, 1.0 / r1, 1.0 / r2, 1.0 / r3
            m00, m01, m02, m03 = m00 * ir0, m01 * ir0, m02 * ir0, m03 * ir0
            m10, m11, m12, m13 = m10 * ir1, m11 * ir1, m12 * ir1, m13 * ir1
            m20, m21, m22, m23 = m20 * ir2, m21 * ir2, m22 * ir2, m23 * ir2
            m30, m31, m32, m33 = m30 * ir3, m31 * ir3, m32 * ir3, m33 * ir3

            c0 = m00 + m10 + m20 + m30
            c1 = m01 + m11 + m21 + m31
            c2 = m02 + m12 + m22 + m32
            c3 = m03 + m13 + m23 + m33

            tl.store(c_hist_ptr + hb + 0, c0, mask=mask)
            tl.store(c_hist_ptr + hb + 1, c1, mask=mask)
            tl.store(c_hist_ptr + hb + 2, c2, mask=mask)
            tl.store(c_hist_ptr + hb + 3, c3, mask=mask)

            ic0, ic1, ic2, ic3 = 1.0 / c0, 1.0 / c1, 1.0 / c2, 1.0 / c3
            m00, m10, m20, m30 = m00 * ic0, m10 * ic0, m20 * ic0, m30 * ic0
            m01, m11, m21, m31 = m01 * ic1, m11 * ic1, m21 * ic1, m31 * ic1
            m02, m12, m22, m32 = m02 * ic2, m12 * ic2, m22 * ic2, m32 * ic2
            m03, m13, m23, m33 = m03 * ic3, m13 * ic3, m23 * ic3, m33 * ic3

        dt = out_ptr.dtype.element_ty
        tl.store(out_ptr + base + 0, m00.to(dt), mask=mask)
        tl.store(out_ptr + base + 1, m01.to(dt), mask=mask)
        tl.store(out_ptr + base + 2, m02.to(dt), mask=mask)
        tl.store(out_ptr + base + 3, m03.to(dt), mask=mask)
        tl.store(out_ptr + base + 4, m10.to(dt), mask=mask)
        tl.store(out_ptr + base + 5, m11.to(dt), mask=mask)
        tl.store(out_ptr + base + 6, m12.to(dt), mask=mask)
        tl.store(out_ptr + base + 7, m13.to(dt), mask=mask)
        tl.store(out_ptr + base + 8, m20.to(dt), mask=mask)
        tl.store(out_ptr + base + 9, m21.to(dt), mask=mask)
        tl.store(out_ptr + base + 10, m22.to(dt), mask=mask)
        tl.store(out_ptr + base + 11, m23.to(dt), mask=mask)
        tl.store(out_ptr + base + 12, m30.to(dt), mask=mask)
        tl.store(out_ptr + base + 13, m31.to(dt), mask=mask)
        tl.store(out_ptr + base + 14, m32.to(dt), mask=mask)
        tl.store(out_ptr + base + 15, m33.to(dt), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64}, num_warps=4),
            triton.Config({"BLOCK_M": 128}, num_warps=4),
            triton.Config({"BLOCK_M": 256}, num_warps=8),
        ],
        key=["N_ITERS"],
    )
    @triton.jit
    def _sinkhorn_4x4_bwd_kernel(
        logits_ptr,
        out_ptr,
        r_hist_ptr,
        c_hist_ptr,
        grad_out_ptr,
        grad_logits_ptr,
        M_tok,
        N_ITERS,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M_tok
        base = offs * 16

        m00 = tl.load(out_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        m01 = tl.load(out_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        m02 = tl.load(out_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        m03 = tl.load(out_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        m10 = tl.load(out_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        m11 = tl.load(out_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        m12 = tl.load(out_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        m13 = tl.load(out_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        m20 = tl.load(out_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        m21 = tl.load(out_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        m22 = tl.load(out_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        m23 = tl.load(out_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        m30 = tl.load(out_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        m31 = tl.load(out_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        m32 = tl.load(out_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        m33 = tl.load(out_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        z00 = tl.load(grad_out_ptr + base + 0, mask=mask, other=0.0).to(tl.float32) * m00
        z01 = tl.load(grad_out_ptr + base + 1, mask=mask, other=0.0).to(tl.float32) * m01
        z02 = tl.load(grad_out_ptr + base + 2, mask=mask, other=0.0).to(tl.float32) * m02
        z03 = tl.load(grad_out_ptr + base + 3, mask=mask, other=0.0).to(tl.float32) * m03
        z10 = tl.load(grad_out_ptr + base + 4, mask=mask, other=0.0).to(tl.float32) * m10
        z11 = tl.load(grad_out_ptr + base + 5, mask=mask, other=0.0).to(tl.float32) * m11
        z12 = tl.load(grad_out_ptr + base + 6, mask=mask, other=0.0).to(tl.float32) * m12
        z13 = tl.load(grad_out_ptr + base + 7, mask=mask, other=0.0).to(tl.float32) * m13
        z20 = tl.load(grad_out_ptr + base + 8, mask=mask, other=0.0).to(tl.float32) * m20
        z21 = tl.load(grad_out_ptr + base + 9, mask=mask, other=0.0).to(tl.float32) * m21
        z22 = tl.load(grad_out_ptr + base + 10, mask=mask, other=0.0).to(tl.float32) * m22
        z23 = tl.load(grad_out_ptr + base + 11, mask=mask, other=0.0).to(tl.float32) * m23
        z30 = tl.load(grad_out_ptr + base + 12, mask=mask, other=0.0).to(tl.float32) * m30
        z31 = tl.load(grad_out_ptr + base + 13, mask=mask, other=0.0).to(tl.float32) * m31
        z32 = tl.load(grad_out_ptr + base + 14, mask=mask, other=0.0).to(tl.float32) * m32
        z33 = tl.load(grad_out_ptr + base + 15, mask=mask, other=0.0).to(tl.float32) * m33

        hist_stride = M_tok * 4
        for rev_k in range(N_ITERS):
            k = N_ITERS - 1 - rev_k
            hb = k * hist_stride + offs * 4

            # Backward through column normalization: Z_A = Z - M_next * colsum(Z)
            s0 = z00 + z10 + z20 + z30
            s1 = z01 + z11 + z21 + z31
            s2 = z02 + z12 + z22 + z32
            s3 = z03 + z13 + z23 + z33
            z00, z10, z20, z30 = z00 - m00 * s0, z10 - m10 * s0, z20 - m20 * s0, z30 - m30 * s0
            z01, z11, z21, z31 = z01 - m01 * s1, z11 - m11 * s1, z21 - m21 * s1, z31 - m31 * s1
            z02, z12, z22, z32 = z02 - m02 * s2, z12 - m12 * s2, z22 - m22 * s2, z32 - m32 * s2
            z03, z13, z23, z33 = z03 - m03 * s3, z13 - m13 * s3, z23 - m23 * s3, z33 - m33 * s3

            # Invert column normalization: A = M_next * c_k
            c0 = tl.load(c_hist_ptr + hb + 0, mask=mask, other=1.0)
            c1 = tl.load(c_hist_ptr + hb + 1, mask=mask, other=1.0)
            c2 = tl.load(c_hist_ptr + hb + 2, mask=mask, other=1.0)
            c3 = tl.load(c_hist_ptr + hb + 3, mask=mask, other=1.0)
            m00, m10, m20, m30 = m00 * c0, m10 * c0, m20 * c0, m30 * c0
            m01, m11, m21, m31 = m01 * c1, m11 * c1, m21 * c1, m31 * c1
            m02, m12, m22, m32 = m02 * c2, m12 * c2, m22 * c2, m32 * c2
            m03, m13, m23, m33 = m03 * c3, m13 * c3, m23 * c3, m33 * c3

            # Backward through row normalization: Z_prev = Z_A - A * rowsum(Z_A)
            t0 = z00 + z01 + z02 + z03
            t1 = z10 + z11 + z12 + z13
            t2 = z20 + z21 + z22 + z23
            t3 = z30 + z31 + z32 + z33
            z00, z01, z02, z03 = z00 - m00 * t0, z01 - m01 * t0, z02 - m02 * t0, z03 - m03 * t0
            z10, z11, z12, z13 = z10 - m10 * t1, z11 - m11 * t1, z12 - m12 * t1, z13 - m13 * t1
            z20, z21, z22, z23 = z20 - m20 * t2, z21 - m21 * t2, z22 - m22 * t2, z23 - m23 * t2
            z30, z31, z32, z33 = z30 - m30 * t3, z31 - m31 * t3, z32 - m32 * t3, z33 - m33 * t3

            # Invert row normalization: M_prev = A * r_k
            r0 = tl.load(r_hist_ptr + hb + 0, mask=mask, other=1.0)
            r1 = tl.load(r_hist_ptr + hb + 1, mask=mask, other=1.0)
            r2 = tl.load(r_hist_ptr + hb + 2, mask=mask, other=1.0)
            r3 = tl.load(r_hist_ptr + hb + 3, mask=mask, other=1.0)
            m00, m01, m02, m03 = m00 * r0, m01 * r0, m02 * r0, m03 * r0
            m10, m11, m12, m13 = m10 * r1, m11 * r1, m12 * r1, m13 * r1
            m20, m21, m22, m23 = m20 * r2, m21 * r2, m22 * r2, m23 * r2
            m30, m31, m32, m33 = m30 * r3, m31 * r3, m32 * r3, m33 * r3

        # Zero gradients on entries that hit clamp_min(1e-12) (ln(1e-12) = -27.6310211)
        l00 = tl.load(logits_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        l01 = tl.load(logits_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        l02 = tl.load(logits_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        l03 = tl.load(logits_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        l10 = tl.load(logits_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        l11 = tl.load(logits_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        l12 = tl.load(logits_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        l13 = tl.load(logits_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        l20 = tl.load(logits_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        l21 = tl.load(logits_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        l22 = tl.load(logits_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        l23 = tl.load(logits_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        l30 = tl.load(logits_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        l31 = tl.load(logits_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        l32 = tl.load(logits_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        l33 = tl.load(logits_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        mx0 = tl.maximum(tl.maximum(l00, l01), tl.maximum(l02, l03))
        mx1 = tl.maximum(tl.maximum(l10, l11), tl.maximum(l12, l13))
        mx2 = tl.maximum(tl.maximum(l20, l21), tl.maximum(l22, l23))
        mx3 = tl.maximum(tl.maximum(l30, l31), tl.maximum(l32, l33))

        thresh = -27.6310211
        z00 = tl.where((l00 - mx0) > thresh, z00, 0.0)
        z01 = tl.where((l01 - mx0) > thresh, z01, 0.0)
        z02 = tl.where((l02 - mx0) > thresh, z02, 0.0)
        z03 = tl.where((l03 - mx0) > thresh, z03, 0.0)
        z10 = tl.where((l10 - mx1) > thresh, z10, 0.0)
        z11 = tl.where((l11 - mx1) > thresh, z11, 0.0)
        z12 = tl.where((l12 - mx1) > thresh, z12, 0.0)
        z13 = tl.where((l13 - mx1) > thresh, z13, 0.0)
        z20 = tl.where((l20 - mx2) > thresh, z20, 0.0)
        z21 = tl.where((l21 - mx2) > thresh, z21, 0.0)
        z22 = tl.where((l22 - mx2) > thresh, z22, 0.0)
        z23 = tl.where((l23 - mx2) > thresh, z23, 0.0)
        z30 = tl.where((l30 - mx3) > thresh, z30, 0.0)
        z31 = tl.where((l31 - mx3) > thresh, z31, 0.0)
        z32 = tl.where((l32 - mx3) > thresh, z32, 0.0)
        z33 = tl.where((l33 - mx3) > thresh, z33, 0.0)

        dt = grad_logits_ptr.dtype.element_ty
        tl.store(grad_logits_ptr + base + 0, z00.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 1, z01.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 2, z02.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 3, z03.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 4, z10.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 5, z11.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 6, z12.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 7, z13.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 8, z20.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 9, z21.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 10, z22.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 11, z23.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 12, z30.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 13, z31.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 14, z32.to(dt), mask=mask)
        tl.store(grad_logits_ptr + base + 15, z33.to(dt), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 128}, num_warps=4),
            triton.Config({"BLOCK_D": 256}, num_warps=4),
            triton.Config({"BLOCK_D": 512}, num_warps=8),
        ],
        key=["D"],
    )
    @triton.jit
    def _mhc_mix_add_4_fwd_kernel(
        x_ptr,
        m_ptr,
        beta_ptr,
        y_ptr,
        out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        m_base = pid_m * 16
        m00 = tl.load(m_ptr + m_base + 0).to(tl.float32)
        m01 = tl.load(m_ptr + m_base + 1).to(tl.float32)
        m02 = tl.load(m_ptr + m_base + 2).to(tl.float32)
        m03 = tl.load(m_ptr + m_base + 3).to(tl.float32)
        m10 = tl.load(m_ptr + m_base + 4).to(tl.float32)
        m11 = tl.load(m_ptr + m_base + 5).to(tl.float32)
        m12 = tl.load(m_ptr + m_base + 6).to(tl.float32)
        m13 = tl.load(m_ptr + m_base + 7).to(tl.float32)
        m20 = tl.load(m_ptr + m_base + 8).to(tl.float32)
        m21 = tl.load(m_ptr + m_base + 9).to(tl.float32)
        m22 = tl.load(m_ptr + m_base + 10).to(tl.float32)
        m23 = tl.load(m_ptr + m_base + 11).to(tl.float32)
        m30 = tl.load(m_ptr + m_base + 12).to(tl.float32)
        m31 = tl.load(m_ptr + m_base + 13).to(tl.float32)
        m32 = tl.load(m_ptr + m_base + 14).to(tl.float32)
        m33 = tl.load(m_ptr + m_base + 15).to(tl.float32)

        b_base = pid_m * 4
        b0 = tl.load(beta_ptr + b_base + 0).to(tl.float32)
        b1 = tl.load(beta_ptr + b_base + 1).to(tl.float32)
        b2 = tl.load(beta_ptr + b_base + 2).to(tl.float32)
        b3 = tl.load(beta_ptr + b_base + 3).to(tl.float32)

        x_base = pid_m * 4 * D + offs_d
        x0 = tl.load(x_ptr + x_base + 0 * D, mask=d_mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + 1 * D, mask=d_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + 2 * D, mask=d_mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + 3 * D, mask=d_mask, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + pid_m * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        o0 = m00 * x0 + m01 * x1 + m02 * x2 + m03 * x3 + b0 * yv
        o1 = m10 * x0 + m11 * x1 + m12 * x2 + m13 * x3 + b1 * yv
        o2 = m20 * x0 + m21 * x1 + m22 * x2 + m23 * x3 + b2 * yv
        o3 = m30 * x0 + m31 * x1 + m32 * x2 + m33 * x3 + b3 * yv

        dt = out_ptr.dtype.element_ty
        tl.store(out_ptr + x_base + 0 * D, o0.to(dt), mask=d_mask)
        tl.store(out_ptr + x_base + 1 * D, o1.to(dt), mask=d_mask)
        tl.store(out_ptr + x_base + 2 * D, o2.to(dt), mask=d_mask)
        tl.store(out_ptr + x_base + 3 * D, o3.to(dt), mask=d_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 256}, num_warps=4),
            triton.Config({"BLOCK_D": 512}, num_warps=8),
            triton.Config({"BLOCK_D": 1024}, num_warps=8),
        ],
        key=["D"],
    )
    @triton.jit
    def _mhc_mix_add_4_bwd_kernel(
        x_ptr,
        m_ptr,
        beta_ptr,
        y_ptr,
        go_ptr,
        gx_ptr,
        gm_ptr,
        gb_ptr,
        gy_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)

        m_base = pid_m * 16
        m00 = tl.load(m_ptr + m_base + 0).to(tl.float32)
        m01 = tl.load(m_ptr + m_base + 1).to(tl.float32)
        m02 = tl.load(m_ptr + m_base + 2).to(tl.float32)
        m03 = tl.load(m_ptr + m_base + 3).to(tl.float32)
        m10 = tl.load(m_ptr + m_base + 4).to(tl.float32)
        m11 = tl.load(m_ptr + m_base + 5).to(tl.float32)
        m12 = tl.load(m_ptr + m_base + 6).to(tl.float32)
        m13 = tl.load(m_ptr + m_base + 7).to(tl.float32)
        m20 = tl.load(m_ptr + m_base + 8).to(tl.float32)
        m21 = tl.load(m_ptr + m_base + 9).to(tl.float32)
        m22 = tl.load(m_ptr + m_base + 10).to(tl.float32)
        m23 = tl.load(m_ptr + m_base + 11).to(tl.float32)
        m30 = tl.load(m_ptr + m_base + 12).to(tl.float32)
        m31 = tl.load(m_ptr + m_base + 13).to(tl.float32)
        m32 = tl.load(m_ptr + m_base + 14).to(tl.float32)
        m33 = tl.load(m_ptr + m_base + 15).to(tl.float32)

        b_base = pid_m * 4
        b0 = tl.load(beta_ptr + b_base + 0).to(tl.float32)
        b1 = tl.load(beta_ptr + b_base + 1).to(tl.float32)
        b2 = tl.load(beta_ptr + b_base + 2).to(tl.float32)
        b3 = tl.load(beta_ptr + b_base + 3).to(tl.float32)

        gm00 = tl.zeros((), dtype=tl.float32)
        gm01 = tl.zeros((), dtype=tl.float32)
        gm02 = tl.zeros((), dtype=tl.float32)
        gm03 = tl.zeros((), dtype=tl.float32)
        gm10 = tl.zeros((), dtype=tl.float32)
        gm11 = tl.zeros((), dtype=tl.float32)
        gm12 = tl.zeros((), dtype=tl.float32)
        gm13 = tl.zeros((), dtype=tl.float32)
        gm20 = tl.zeros((), dtype=tl.float32)
        gm21 = tl.zeros((), dtype=tl.float32)
        gm22 = tl.zeros((), dtype=tl.float32)
        gm23 = tl.zeros((), dtype=tl.float32)
        gm30 = tl.zeros((), dtype=tl.float32)
        gm31 = tl.zeros((), dtype=tl.float32)
        gm32 = tl.zeros((), dtype=tl.float32)
        gm33 = tl.zeros((), dtype=tl.float32)
        gb0 = tl.zeros((), dtype=tl.float32)
        gb1 = tl.zeros((), dtype=tl.float32)
        gb2 = tl.zeros((), dtype=tl.float32)
        gb3 = tl.zeros((), dtype=tl.float32)

        gx_dt = gx_ptr.dtype.element_ty
        gy_dt = gy_ptr.dtype.element_ty

        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            d_mask = offs_d < D
            x_base = pid_m * 4 * D + offs_d

            go0 = tl.load(go_ptr + x_base + 0 * D, mask=d_mask, other=0.0).to(tl.float32)
            go1 = tl.load(go_ptr + x_base + 1 * D, mask=d_mask, other=0.0).to(tl.float32)
            go2 = tl.load(go_ptr + x_base + 2 * D, mask=d_mask, other=0.0).to(tl.float32)
            go3 = tl.load(go_ptr + x_base + 3 * D, mask=d_mask, other=0.0).to(tl.float32)

            x0 = tl.load(x_ptr + x_base + 0 * D, mask=d_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1 * D, mask=d_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2 * D, mask=d_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3 * D, mask=d_mask, other=0.0).to(tl.float32)
            yv = tl.load(y_ptr + pid_m * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)

            # grad_X = M^T @ grad_out
            gx0 = m00 * go0 + m10 * go1 + m20 * go2 + m30 * go3
            gx1 = m01 * go0 + m11 * go1 + m21 * go2 + m31 * go3
            gx2 = m02 * go0 + m12 * go1 + m22 * go2 + m32 * go3
            gx3 = m03 * go0 + m13 * go1 + m23 * go2 + m33 * go3
            tl.store(gx_ptr + x_base + 0 * D, gx0.to(gx_dt), mask=d_mask)
            tl.store(gx_ptr + x_base + 1 * D, gx1.to(gx_dt), mask=d_mask)
            tl.store(gx_ptr + x_base + 2 * D, gx2.to(gx_dt), mask=d_mask)
            tl.store(gx_ptr + x_base + 3 * D, gx3.to(gx_dt), mask=d_mask)

            # grad_y = sum_i beta_i * grad_out_i
            gy = b0 * go0 + b1 * go1 + b2 * go2 + b3 * go3
            tl.store(gy_ptr + pid_m * D + offs_d, gy.to(gy_dt), mask=d_mask)

            # Accumulate grad_M and grad_beta
            gm00 += tl.sum(go0 * x0, axis=0)
            gm01 += tl.sum(go0 * x1, axis=0)
            gm02 += tl.sum(go0 * x2, axis=0)
            gm03 += tl.sum(go0 * x3, axis=0)
            gm10 += tl.sum(go1 * x0, axis=0)
            gm11 += tl.sum(go1 * x1, axis=0)
            gm12 += tl.sum(go1 * x2, axis=0)
            gm13 += tl.sum(go1 * x3, axis=0)
            gm20 += tl.sum(go2 * x0, axis=0)
            gm21 += tl.sum(go2 * x1, axis=0)
            gm22 += tl.sum(go2 * x2, axis=0)
            gm23 += tl.sum(go2 * x3, axis=0)
            gm30 += tl.sum(go3 * x0, axis=0)
            gm31 += tl.sum(go3 * x1, axis=0)
            gm32 += tl.sum(go3 * x2, axis=0)
            gm33 += tl.sum(go3 * x3, axis=0)
            gb0 += tl.sum(go0 * yv, axis=0)
            gb1 += tl.sum(go1 * yv, axis=0)
            gb2 += tl.sum(go2 * yv, axis=0)
            gb3 += tl.sum(go3 * yv, axis=0)

        gm_dt = gm_ptr.dtype.element_ty
        tl.store(gm_ptr + m_base + 0, gm00.to(gm_dt))
        tl.store(gm_ptr + m_base + 1, gm01.to(gm_dt))
        tl.store(gm_ptr + m_base + 2, gm02.to(gm_dt))
        tl.store(gm_ptr + m_base + 3, gm03.to(gm_dt))
        tl.store(gm_ptr + m_base + 4, gm10.to(gm_dt))
        tl.store(gm_ptr + m_base + 5, gm11.to(gm_dt))
        tl.store(gm_ptr + m_base + 6, gm12.to(gm_dt))
        tl.store(gm_ptr + m_base + 7, gm13.to(gm_dt))
        tl.store(gm_ptr + m_base + 8, gm20.to(gm_dt))
        tl.store(gm_ptr + m_base + 9, gm21.to(gm_dt))
        tl.store(gm_ptr + m_base + 10, gm22.to(gm_dt))
        tl.store(gm_ptr + m_base + 11, gm23.to(gm_dt))
        tl.store(gm_ptr + m_base + 12, gm30.to(gm_dt))
        tl.store(gm_ptr + m_base + 13, gm31.to(gm_dt))
        tl.store(gm_ptr + m_base + 14, gm32.to(gm_dt))
        tl.store(gm_ptr + m_base + 15, gm33.to(gm_dt))

        gb_dt = gb_ptr.dtype.element_ty
        tl.store(gb_ptr + b_base + 0, gb0.to(gb_dt))
        tl.store(gb_ptr + b_base + 1, gb1.to(gb_dt))
        tl.store(gb_ptr + b_base + 2, gb2.to(gb_dt))
        tl.store(gb_ptr + b_base + 3, gb3.to(gb_dt))


# ---------------------------------------------------------------------------
# torch.library custom ops (zero graph breaks under torch.compile fullgraph=True)
# ---------------------------------------------------------------------------


@torch.library.custom_op("mst::diagonal_scan_fwd", mutates_args=())
def _diagonal_scan_fwd_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and b.is_cuda:
        a_c = a.contiguous()
        b_c = b.contiguous()
        B, T, N, D = b_c.shape
        C = N * D
        a_is_scalar = a_c.size(-1) == 1
        h = torch.empty_like(b_c)
        grid = lambda meta: (B, triton.cdiv(C, meta["BLOCK_C"]))  # grid
        _diagonal_scan_fwd_kernel[grid](
            a_c,
            b_c,
            h,
            T=T,
            N=N,
            D=D,
            C=C,
            A_IS_SCALAR=a_is_scalar,
        )
        return h
    return _diagonal_scan_forward_ref(a, b)


@_diagonal_scan_fwd_op.register_fake
def _(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(b)


@torch.library.custom_op("mst::diagonal_scan_bwd", mutates_args=())
def _diagonal_scan_bwd_op(
    a: torch.Tensor, h: torch.Tensor, grad_h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if HAS_TRITON and h.is_cuda:
        a_c = a.contiguous()
        h_c = h.contiguous()
        gh_c = grad_h.contiguous()
        B, T, N, D = h_c.shape
        C = N * D
        a_is_scalar = a_c.size(-1) == 1
        grad_a_full = torch.empty_like(h_c)
        grad_b = torch.empty_like(h_c)
        grid = lambda meta: (B, triton.cdiv(C, meta["BLOCK_C"]))  # grid
        _diagonal_scan_bwd_kernel[grid](
            a_c,
            h_c,
            gh_c,
            grad_a_full,
            grad_b,
            T=T,
            N=N,
            D=D,
            C=C,
            A_IS_SCALAR=a_is_scalar,
        )
        if a_is_scalar:
            grad_a = grad_a_full.float().sum(dim=-1, keepdim=True).to(a.dtype)
        else:
            grad_a = grad_a_full.to(a.dtype)
        return grad_a, grad_b.to(grad_h.dtype)

    # Pure-PyTorch reverse-time adjoint recurrence
    a_next = torch.cat((a[:, 1:], torch.zeros_like(a[:, :1])), dim=1)
    delta = _diagonal_scan_forward_ref(a_next.flip(1), grad_h.flip(1)).flip(1)
    h_prev = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), dim=1)
    prod = delta.float() * h_prev.float()
    if a.size(-1) == 1:
        grad_a = prod.sum(dim=-1, keepdim=True).to(a.dtype)
    else:
        grad_a = prod.to(a.dtype)
    return grad_a, delta.to(grad_h.dtype)


@_diagonal_scan_bwd_op.register_fake
def _(a: torch.Tensor, h: torch.Tensor, grad_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(a), torch.empty_like(grad_h)


def _diagonal_scan_setup_context(ctx: Any, inputs: tuple[torch.Tensor, torch.Tensor], output: torch.Tensor) -> None:
    a, _ = inputs
    ctx.save_for_backward(a, output)


def _diagonal_scan_backward(ctx: Any, grad_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a, h = ctx.saved_tensors
    return cast(tuple[torch.Tensor, torch.Tensor], _diagonal_scan_bwd_op(a, h, grad_h))


_diagonal_scan_fwd_op.register_autograd(_diagonal_scan_backward, setup_context=_diagonal_scan_setup_context)


def diagonal_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t across seq_len (dim=1) for scalar or per-channel decays.

    Args:
        a: Decay factors of shape (B, T, N, 1) or (B, T, N, D) with a_t in [0, 1].
        b: Inputs of shape (B, T, N, D).
    Returns:
        Recurrent states h of shape (B, T, N, D).
    """
    return cast(torch.Tensor, _diagonal_scan_fwd_op(a, b))


@torch.library.custom_op("mst::sinkhorn_4x4_fwd", mutates_args=())
def _sinkhorn_4x4_fwd_op(logits: torch.Tensor, n_iters: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = logits.shape
    l_flat = logits.contiguous().view(-1, 4, 4)
    M_tok = l_flat.size(0)
    out = torch.empty_like(l_flat)
    r_hist = torch.empty((n_iters, M_tok, 4), device=logits.device, dtype=torch.float32)
    c_hist = torch.empty((n_iters, M_tok, 4), device=logits.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(M_tok, meta["BLOCK_M"]),)  # grid
    _sinkhorn_4x4_fwd_kernel[grid](l_flat, out, r_hist, c_hist, M_tok=M_tok, N_ITERS=n_iters)
    return out.view(orig_shape), r_hist, c_hist


@_sinkhorn_4x4_fwd_op.register_fake
def _(logits: torch.Tensor, n_iters: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M_tok = logits.numel() // 16
    return (
        torch.empty_like(logits),
        logits.new_empty((n_iters, M_tok, 4), dtype=torch.float32),
        logits.new_empty((n_iters, M_tok, 4), dtype=torch.float32),
    )


@torch.library.custom_op("mst::sinkhorn_4x4_bwd", mutates_args=())
def _sinkhorn_4x4_bwd_op(
    logits: torch.Tensor,
    out: torch.Tensor,
    r_hist: torch.Tensor,
    c_hist: torch.Tensor,
    grad_out: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    orig_shape = logits.shape
    l_flat = logits.contiguous().view(-1, 4, 4)
    o_flat = out.contiguous().view(-1, 4, 4)
    go_flat = grad_out.contiguous().view(-1, 4, 4)
    M_tok = l_flat.size(0)
    grad_logits = torch.empty_like(l_flat)
    grid = lambda meta: (triton.cdiv(M_tok, meta["BLOCK_M"]),)  # grid
    _sinkhorn_4x4_bwd_kernel[grid](
        l_flat,
        o_flat,
        r_hist.contiguous(),
        c_hist.contiguous(),
        go_flat,
        grad_logits,
        M_tok=M_tok,
        N_ITERS=n_iters,
    )
    return grad_logits.view(orig_shape)


@_sinkhorn_4x4_bwd_op.register_fake
def _(
    logits: torch.Tensor,
    out: torch.Tensor,
    r_hist: torch.Tensor,
    c_hist: torch.Tensor,
    grad_out: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    return torch.empty_like(logits)


def _sinkhorn_4x4_setup_context(
    ctx: Any,
    inputs: tuple[torch.Tensor, int],
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    logits, n_iters = inputs
    out, r_hist, c_hist = output
    ctx.save_for_backward(logits, out, r_hist, c_hist)
    ctx.n_iters = n_iters


def _sinkhorn_4x4_backward(
    ctx: Any, grad_out: torch.Tensor, _grad_r: torch.Tensor, _grad_c: torch.Tensor
) -> tuple[torch.Tensor, None]:
    logits, out, r_hist, c_hist = ctx.saved_tensors
    grad_logits = _sinkhorn_4x4_bwd_op(logits, out, r_hist, c_hist, grad_out, ctx.n_iters)
    return grad_logits, None


_sinkhorn_4x4_fwd_op.register_autograd(_sinkhorn_4x4_backward, setup_context=_sinkhorn_4x4_setup_context)


def sinkhorn_knopp_fused(logits: torch.Tensor, n_iters: int = 15) -> torch.Tensor:
    """Doubly stochastic Sinkhorn-Knopp projection with fused register-resident Triton kernel for 4x4 on CUDA."""
    if HAS_TRITON and logits.is_cuda and logits.size(-1) == 4 and logits.size(-2) == 4:
        out, _, _ = _sinkhorn_4x4_fwd_op(logits, n_iters)
        return cast(torch.Tensor, out)
    return sinkhorn_knopp_ref(logits, n_iters=n_iters)


@torch.library.custom_op("mst::mhc_mix_add_4_fwd", mutates_args=())
def _mhc_mix_add_4_fwd_op(
    X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    orig_shape = X.shape
    D = X.size(-1)
    M_tok = X.numel() // (4 * D)
    X_c = X.contiguous().view(M_tok, 4, D)
    M_c = M.contiguous().view(M_tok, 4, 4)
    b_c = beta.contiguous().view(M_tok, 4)
    y_c = y.contiguous().view(M_tok, D)
    out = torch.empty_like(X_c)
    grid = lambda meta: (M_tok, triton.cdiv(D, meta["BLOCK_D"]))  # grid
    _mhc_mix_add_4_fwd_kernel[grid](X_c, M_c, b_c, y_c, out, D=D)
    return out.view(orig_shape)


@_mhc_mix_add_4_fwd_op.register_fake
def _(X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(X)


@torch.library.custom_op("mst::mhc_mix_add_4_bwd", mutates_args=())
def _mhc_mix_add_4_bwd_op(
    X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = X.size(-1)
    M_tok = X.numel() // (4 * D)
    X_c = X.contiguous().view(M_tok, 4, D)
    M_c = M.contiguous().view(M_tok, 4, 4)
    b_c = beta.contiguous().view(M_tok, 4)
    y_c = y.contiguous().view(M_tok, D)
    go_c = grad_out.contiguous().view(M_tok, 4, D)

    grad_X = torch.empty_like(X_c)
    grad_M = torch.empty_like(M_c)
    grad_beta = torch.empty_like(b_c)
    grad_y = torch.empty_like(y_c)
    _mhc_mix_add_4_bwd_kernel[(M_tok,)](X_c, M_c, b_c, y_c, go_c, grad_X, grad_M, grad_beta, grad_y, D=D)
    return (
        grad_X.view(X.shape),
        grad_M.view(M.shape),
        grad_beta.view(beta.shape),
        grad_y.view(y.shape),
    )


@_mhc_mix_add_4_bwd_op.register_fake
def _(
    X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(X),
        torch.empty_like(M),
        torch.empty_like(beta),
        torch.empty_like(y),
    )


def _mhc_mix_add_4_setup_context(
    ctx: Any,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
) -> None:
    del output
    X, M, beta, y = inputs
    ctx.save_for_backward(X, M, beta, y)


def _mhc_mix_add_4_backward(
    ctx: Any, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    X, M, beta, y = ctx.saved_tensors
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _mhc_mix_add_4_bwd_op(X, M, beta, y, grad_out),
    )


_mhc_mix_add_4_fwd_op.register_autograd(_mhc_mix_add_4_backward, setup_context=_mhc_mix_add_4_setup_context)


def mhc_mix_add_fused(X: torch.Tensor, M: torch.Tensor, beta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute M @ X + beta[..., None] * y[..., None, :] with fused Triton kernel for N=4 on CUDA."""
    if HAS_TRITON and X.is_cuda and X.size(-2) == 4:
        return cast(torch.Tensor, _mhc_mix_add_4_fwd_op(X, M, beta, y))
    return mhc_mix_add_ref(X, M, beta, y)
