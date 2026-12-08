# SPDX-License-Identifier: Apache-2.0
"""Hand-written, 0-ULP bit-exact multi-row Metal LoRA kernels for Looped Qwen4-Exp.

Every Metal kernel reproduces MLX's exact one-row ``(x[i:i+1] @ a_t) @ b_eff_t``
reduction order per row while reading weight matrices ONCE across all ``M`` rows
(``1 <= M <= 16``), collapsing 30–140 Python/MLX ops per layer into 2 Metal
launches with zero intermediate ``[M, N]`` delta allocations where fused.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple, Optional

import mlx.core as mx

LoraPair = tuple[mx.array, mx.array, float]  # (a_t, b_eff_t, scale)
# Pre-transposed row-major pair for Metal kernels: (a_row [R, K], b_row [N, R], scale)
FastLoraPair = tuple[mx.array, mx.array, mx.array, mx.array, float]  # (a_t, b_t, a_row, b_row, scale)

_METAL_MAX_ROWS = 16
_METAL_PREFILL_MAX_ROWS = 4


# ---------------------------------------------------------------------------
# Metal kernel sources (0-ULP exact match to MLX 1-row gemv / gemv_t)
# ---------------------------------------------------------------------------

_HDR = ""

# Down projection: h[m, r] = dot(x[m, :], a_row[r, :]) for K % 128 == 0.
# Matches MLX 1-row gemv_t (BM=4, SM=8, TM=4 -> stride 128, 8-lane tree + 4-way linear sum)
# to 0 ULP in both bfloat16 and float16.
_LORA_DOWN_SRC = r"""
    const int n = w_shape[0];
    const int k = w_shape[1];
    const int rows = x_shape[0];
    const int lane = int(thread_index_in_simdgroup);
    const int out_row = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
    if (out_row >= n) return;
    const device T* wrow = w + size_t(out_row) * k;
    float acc[16];
    for (int m = 0; m < rows; ++m) acc[m] = 0.0f;
    for (int bn = lane * 4; bn < k; bn += 128) {
        float w0 = float(wrow[bn + 0]);
        float w1 = float(wrow[bn + 1]);
        float w2 = float(wrow[bn + 2]);
        float w3 = float(wrow[bn + 3]);
        for (int m = 0; m < rows; ++m) {
            const device T* xr = x + size_t(m) * k + bn;
            acc[m] = fma(w0, float(xr[0]), acc[m]);
            acc[m] = fma(w1, float(xr[1]), acc[m]);
            acc[m] = fma(w2, float(xr[2]), acc[m]);
            acc[m] = fma(w3, float(xr[3]), acc[m]);
        }
    }
    for (int m = 0; m < rows; ++m) {
        float v = acc[m];
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        float v1 = simd_shuffle(v, 8);
        float v2 = simd_shuffle(v, 16);
        float v3 = simd_shuffle(v, 24);
        if (lane == 0) {
            y[m * n + out_row] = static_cast<T>(((v + v1) + v2) + v3);
        }
    }
"""

# Rank-16 dot helper matching MLX 1-row h[1, 16] @ b_t[16, N] to 0 ULP
# (4-way split of 4-element sums with FMA, then pairwise (s0+s2)+(s1+s3)).
_DOT16_HDR = r"""
METAL_FUNC float dot16_exact_tg(const threadgroup float* h, const thread float* b) {
    float s0 = h[0] * b[0] + h[1] * b[1] + h[2] * b[2] + h[3] * b[3];
    float s1 = h[4] * b[4] + h[5] * b[5] + h[6] * b[6] + h[7] * b[7];
    float s2 = h[8] * b[8] + h[9] * b[9] + h[10] * b[10] + h[11] * b[11];
    float s3 = h[12] * b[12] + h[13] * b[13] + h[14] * b[14] + h[15] * b[15];
    return (s0 + s2) + (s1 + s3);
}
"""

# Single rank-16 up projection (optional fused add onto base y) with threadgroup-cached h.
_LORA_UP16_ADD_SRC = r"""
    const int n = b_shape[0];
    const int rows = h_shape[0];
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sh[16 * 16];
    const uint h_elems = uint(rows * 16);
    for (uint i = tid; i < h_elems; i += threads_per_threadgroup.x) {
        sh[i] = float(h[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int col = int(thread_position_in_grid.x);
    if (col >= n) return;
    const device T* brow = b + size_t(col) * 16;
    float bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = float(brow[i]);
    for (int m = 0; m < rows; ++m) {
        T d = static_cast<T>(dot16_exact_tg(sh + m * 16, bv));
        if (HAS_SCALE) {
            d = static_cast<T>(float(d) * scale[0]);
        }
        const size_t idx = size_t(m) * n + col;
        out[idx] = ADD_BASE ? static_cast<T>(float(base[idx]) + float(d)) : d;
    }
"""

# Single rank-16 up projection (no base y: outputs delta directly, e.g. MoE sh_down).
_LORA_UP16_ONLY_SRC = r"""
    const int n = b_shape[0];
    const int rows = h_shape[0];
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sh[16 * 16];
    const uint h_elems = uint(rows * 16);
    for (uint i = tid; i < h_elems; i += threads_per_threadgroup.x) {
        sh[i] = float(h[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int col = int(thread_position_in_grid.x);
    if (col >= n) return;
    const device T* brow = b + size_t(col) * 16;
    float bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = float(brow[i]);
    for (int m = 0; m < rows; ++m) {
        T d = static_cast<T>(dot16_exact_tg(sh + m * 16, bv));
        if (HAS_SCALE) {
            d = static_cast<T>(float(d) * scale[0]);
        }
        out[size_t(m) * n + col] = d;
    }
"""

# Fused 4-way GDN input LoRA up + in-place add onto stacked proj [M, S4] (threadgroup-cached h).
_LORA_UP16_GDN4_ADD_SRC = r"""
    const int n = b_shape[0];
    const int rows = h_shape[0];
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sh[16 * 64];
    const uint h_elems = uint(rows * 64);
    for (uint i = tid; i < h_elems; i += threads_per_threadgroup.x) {
        sh[i] = float(h[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int col = int(thread_position_in_grid.x);
    if (col >= n) return;
    const int grp = (col < S1) ? 0 : ((col < S2) ? 1 : ((col < S3) ? 2 : 3));
    const device T* brow = b + size_t(col) * 16;
    float bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = float(brow[i]);
    for (int m = 0; m < rows; ++m) {
        T d = static_cast<T>(dot16_exact_tg(sh + m * 64 + grp * 16, bv));
        if (HAS_SCALE) {
            d = static_cast<T>(float(d) * scale[0]);
        }
        const size_t idx = size_t(m) * n + col;
        out[idx] = static_cast<T>(float(proj[idx]) + float(d));
    }
"""

# Fused 3-way MoE input LoRA up -> outputs (gate_d [M, N0], sg_d [M, N1], su_d [M, N2]).
_LORA_UP16_MOE3_SRC = r"""
    const int total = N0 + N1 + N2;
    const int rows = h_shape[0];
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sh[16 * 48];
    const uint h_elems = uint(rows * 48);
    for (uint i = tid; i < h_elems; i += threads_per_threadgroup.x) {
        sh[i] = float(h[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int col = int(thread_position_in_grid.x);
    if (col >= total) return;
    const int grp = (col < N0) ? 0 : ((col < N0 + N1) ? 1 : 2);
    const int loc = (grp == 0) ? col : ((grp == 1) ? (col - N0) : (col - N0 - N1));
    const device T* brow = b + size_t(col) * 16;
    float bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = float(brow[i]);
    for (int m = 0; m < rows; ++m) {
        T d = static_cast<T>(dot16_exact_tg(sh + m * 48 + grp * 16, bv));
        if (HAS_SCALE) {
            d = static_cast<T>(float(d) * scale[0]);
        }
        if (grp == 0) {
            out0[size_t(m) * N0 + loc] = d;
        } else if (grp == 1) {
            out1[size_t(m) * N1 + loc] = d;
        } else {
            out2[size_t(m) * N2 + loc] = d;
        }
    }
"""

# Fused 3-way QSA input LoRA up + direct add onto (q [M, N0], k [M, N1], v [M, N2]).
_LORA_UP16_QSA3_ADD_SRC = r"""
    const int total = N0 + N1 + N2;
    const int rows = h_shape[0];
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sh[16 * 48];
    const uint h_elems = uint(rows * 48);
    for (uint i = tid; i < h_elems; i += threads_per_threadgroup.x) {
        sh[i] = float(h[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int col = int(thread_position_in_grid.x);
    if (col >= total) return;
    const int grp = (col < N0) ? 0 : ((col < N0 + N1) ? 1 : 2);
    const int loc = (grp == 0) ? col : ((grp == 1) ? (col - N0) : (col - N0 - N1));
    const device T* brow = b + size_t(col) * 16;
    float bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = float(brow[i]);
    for (int m = 0; m < rows; ++m) {
        T d = static_cast<T>(dot16_exact_tg(sh + m * 48 + grp * 16, bv));
        if (HAS_SCALE) {
            d = static_cast<T>(float(d) * scale[0]);
        }
        if (grp == 0) {
            const size_t idx = size_t(m) * N0 + loc;
            out0[idx] = static_cast<T>(float(in0[idx]) + float(d));
        } else if (grp == 1) {
            const size_t idx = size_t(m) * N1 + loc;
            out1[idx] = static_cast<T>(float(in1[idx]) + float(d));
        } else {
            const size_t idx = size_t(m) * N2 + loc;
            out2[idx] = static_cast<T>(float(in2[idx]) + float(d));
        }
    }
"""


@cache
def _k_down():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_down",
        input_names=["x", "w"],
        output_names=["y"],
        header=_HDR,
        source=_LORA_DOWN_SRC,
    )


@cache
def _k_up16_add():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_up16_add",
        input_names=["h", "b", "base", "scale"],
        output_names=["out"],
        header=_DOT16_HDR,
        source=_LORA_UP16_ADD_SRC,
    )


@cache
def _k_up16_only():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_up16_only",
        input_names=["h", "b", "scale"],
        output_names=["out"],
        header=_DOT16_HDR,
        source=_LORA_UP16_ONLY_SRC,
    )


@cache
def _k_up16_gdn4_add():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_up16_gdn4_add",
        input_names=["h", "b", "proj", "scale"],
        output_names=["out"],
        header=_DOT16_HDR,
        source=_LORA_UP16_GDN4_ADD_SRC,
    )


@cache
def _k_up16_moe3():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_up16_moe3",
        input_names=["h", "b", "scale"],
        output_names=["out0", "out1", "out2"],
        header=_DOT16_HDR,
        source=_LORA_UP16_MOE3_SRC,
    )


@cache
def _k_up16_qsa3_add():
    return mx.fast.metal_kernel(
        name="omlx_loop_lora_up16_qsa3_add",
        input_names=["h", "b", "in0", "in1", "in2", "scale"],
        output_names=["out0", "out1", "out2"],
        header=_DOT16_HDR,
        source=_LORA_UP16_QSA3_ADD_SRC,
    )


_SCALE_ONE = mx.array([1.0], dtype=mx.float32)


def make_fast_pair(a_t: mx.array, b_t: mx.array, scale: float) -> FastLoraPair:
    """Pre-transpose ``a_t`` / ``b_eff_t`` to contiguous row-major Metal layouts."""
    a_row = mx.contiguous(a_t.T)
    b_row = mx.contiguous(b_t.T)
    mx.eval(a_row, b_row)
    return (a_t, b_t, a_row, b_row, float(scale))


def _can_metal_down(x2d: mx.array, a_row: mx.array, *, row_exact: bool = False) -> bool:
    max_rows = _METAL_MAX_ROWS if row_exact else _METAL_PREFILL_MAX_ROWS
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and x2d.dtype in (mx.bfloat16, mx.float16)
        and a_row.dtype == x2d.dtype
        and 1 <= x2d.shape[0] <= max_rows
        and a_row.shape[1] % 128 == 0
    )


def _run_down(x2d: mx.array, a_row: mx.array) -> mx.array:
    rows = x2d.shape[0]
    r_tot = a_row.shape[0]
    return _k_down()(
        inputs=[x2d, a_row],
        template=[("T", x2d.dtype)],
        grid=(32, ((r_tot + 3) // 4) * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, r_tot)],
        output_dtypes=[x2d.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Pre-stacked per-submodule LoRA packs
# ---------------------------------------------------------------------------

class GdnLoraPack(NamedTuple):
    qkv: Optional[FastLoraPair]
    z: Optional[FastLoraPair]
    b: Optional[FastLoraPair]
    a: Optional[FastLoraPair]
    out: Optional[FastLoraPair]
    # Pre-stacked 4-way input weights when all 4 sites are rank-16 same-dtype/scale:
    # (a_stack [64, K], b_stack [N_total, 16], s1, s2, s3, scale_arr, has_scale)
    in4_fast: Optional[tuple[mx.array, mx.array, int, int, int, mx.array, int]] = None


class QsaLoraPack(NamedTuple):
    q: Optional[FastLoraPair]
    k: Optional[FastLoraPair]
    v: Optional[FastLoraPair]
    o: Optional[FastLoraPair]
    # Pre-stacked 3-way QKV weights: (a_stack [48, K], b_stack [N0+N1+N2, 16], n0, n1, n2, scale_arr, has_scale)
    qkv3_fast: Optional[tuple[mx.array, mx.array, int, int, int, mx.array, int]] = None


class MoeLoraPack(NamedTuple):
    gate: Optional[FastLoraPair]
    sh_gate: Optional[FastLoraPair]
    sh_up: Optional[FastLoraPair]
    sh_down: Optional[FastLoraPair]
    # Pre-stacked 3-way input weights: (a_stack [48, K], b_stack [N0+N1+N2, 16], n0, n1, n2, scale_arr, has_scale)
    in3_fast: Optional[tuple[mx.array, mx.array, int, int, int, mx.array, int]] = None


def build_gdn_pack(qkv, z, b, a, out) -> GdnLoraPack:
    in4 = None
    if qkv and z and b and a:
        pairs = (qkv, z, b, a)
        if (
            all(p[2].shape[0] == 16 and p[2].dtype == qkv[2].dtype and p[4] == qkv[4] for p in pairs)
            and all(p[2].shape[1] == qkv[2].shape[1] for p in pairs)
        ):
            a_st = mx.contiguous(mx.concatenate([p[2] for p in pairs], axis=0))
            b_st = mx.contiguous(mx.concatenate([p[3] for p in pairs], axis=0))
            mx.eval(a_st, b_st)
            s1 = qkv[3].shape[0]
            s2 = s1 + z[3].shape[0]
            s3 = s2 + b[3].shape[0]
            sc = qkv[4]
            sc_arr = _SCALE_ONE if sc == 1.0 else mx.array([sc], dtype=mx.float32)
            in4 = (a_st, b_st, s1, s2, s3, sc_arr, 0 if sc == 1.0 else 1)
    return GdnLoraPack(qkv=qkv, z=z, b=b, a=a, out=out, in4_fast=in4)


def build_qsa_pack(q, k, v, o) -> QsaLoraPack:
    qkv3 = None
    if q and k and v:
        pairs = (q, k, v)
        if (
            all(p[2].shape[0] == 16 and p[2].dtype == q[2].dtype and p[4] == q[4] for p in pairs)
            and all(p[2].shape[1] == q[2].shape[1] for p in pairs)
        ):
            a_st = mx.contiguous(mx.concatenate([p[2] for p in pairs], axis=0))
            b_st = mx.contiguous(mx.concatenate([p[3] for p in pairs], axis=0))
            mx.eval(a_st, b_st)
            sc = q[4]
            sc_arr = _SCALE_ONE if sc == 1.0 else mx.array([sc], dtype=mx.float32)
            qkv3 = (a_st, b_st, q[3].shape[0], k[3].shape[0], v[3].shape[0], sc_arr, 0 if sc == 1.0 else 1)
    return QsaLoraPack(q=q, k=k, v=v, o=o, qkv3_fast=qkv3)


def build_moe_pack(gate, sh_gate, sh_up, sh_down) -> MoeLoraPack:
    in3 = None
    if gate and sh_gate and sh_up:
        pairs = (gate, sh_gate, sh_up)
        if (
            all(p[2].shape[0] == 16 and p[2].dtype == gate[2].dtype and p[4] == gate[4] for p in pairs)
            and all(p[2].shape[1] == gate[2].shape[1] for p in pairs)
        ):
            a_st = mx.contiguous(mx.concatenate([p[2] for p in pairs], axis=0))
            b_st = mx.contiguous(mx.concatenate([p[3] for p in pairs], axis=0))
            mx.eval(a_st, b_st)
            sc = gate[4]
            sc_arr = _SCALE_ONE if sc == 1.0 else mx.array([sc], dtype=mx.float32)
            in3 = (a_st, b_st, gate[3].shape[0], sh_gate[3].shape[0], sh_up[3].shape[0], sc_arr, 0 if sc == 1.0 else 1)
    return MoeLoraPack(gate=gate, sh_gate=sh_gate, sh_up=sh_up, sh_down=sh_down, in3_fast=in3)


# ---------------------------------------------------------------------------
# Runtime dispatch (fast Metal for M=1..16, exact fallback for prefill/other)
# ---------------------------------------------------------------------------

def lowrank_mm(
    x: mx.array, a_t: mx.array, b_t: mx.array, *, row_exact: bool = False
) -> mx.array:
    """Fallback low-rank matmul for prefill / non-standard shapes."""
    dt = a_t.dtype
    if row_exact:
        if x.ndim == 3 and x.shape[0] == 1 and 1 < x.shape[1] <= 32:
            return mx.concatenate(
                [
                    (mx.contiguous(x[:, i : i + 1]).astype(dt) @ a_t) @ b_t
                    for i in range(x.shape[1])
                ],
                axis=1,
            )
        if x.ndim == 2 and 1 < x.shape[0] <= 32:
            x3 = x.reshape(1, x.shape[0], x.shape[1])
            return mx.concatenate(
                [
                    (mx.contiguous(x3[:, i : i + 1]).astype(dt) @ a_t) @ b_t
                    for i in range(x.shape[0])
                ],
                axis=1,
            ).reshape(x.shape[0], b_t.shape[1])
    return (x.astype(dt) @ a_t) @ b_t


def lora_delta(
    pair: Optional[FastLoraPair], x: mx.array, *, row_exact: bool = False
) -> Optional[mx.array]:
    """Compute ``scale * (x @ a_t) @ b_eff_t`` in ``x.dtype``, or None."""
    if pair is None:
        return None
    a_t, b_t, a_row, b_row, scale = pair
    if scale == 0.0:
        return None
    k = a_row.shape[1]
    rows = x.size // k
    x2d = x.reshape(rows, k)
    if a_row.shape[0] == 16 and _can_metal_down(x2d, a_row, row_exact=row_exact):
        h = _run_down(x2d, a_row)
        n = b_row.shape[0]
        sc_arr = _SCALE_ONE if scale == 1.0 else mx.array([scale], dtype=mx.float32)
        out = _k_up16_only()(
            inputs=[h, b_row, sc_arr],
            template=[("T", x2d.dtype), ("HAS_SCALE", 0 if scale == 1.0 else 1)],
            grid=(((n + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n)],
            output_dtypes=[x2d.dtype],
        )[0]
        return out.reshape(*x.shape[:-1], n)
    delta = lowrank_mm(x, a_t, b_t, row_exact=row_exact)
    if scale != 1.0:
        delta = delta * scale
    return delta.astype(x.dtype)


def lora_add(
    y: mx.array, pair: Optional[FastLoraPair], x: mx.array, *, row_exact: bool = False
) -> mx.array:
    """Return ``y + lora_delta(pair, x)`` with fused Metal add for M=1..16."""
    if pair is None:
        return y
    a_t, b_t, a_row, b_row, scale = pair
    if scale == 0.0:
        return y
    k = a_row.shape[1]
    rows = x.size // k
    n = b_row.shape[0]
    x2d = x.reshape(rows, k)
    if a_row.shape[0] == 16 and _can_metal_down(x2d, a_row, row_exact=row_exact) and y.dtype == x2d.dtype:
        h = _run_down(x2d, a_row)
        sc_arr = _SCALE_ONE if scale == 1.0 else mx.array([scale], dtype=mx.float32)
        out = _k_up16_add()(
            inputs=[h, b_row, y.reshape(rows, n), sc_arr],
            template=[
                ("T", x2d.dtype),
                ("HAS_SCALE", 0 if scale == 1.0 else 1),
                ("ADD_BASE", 1),
            ],
            grid=(((n + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n)],
            output_dtypes=[x2d.dtype],
        )[0]
        return out.reshape(y.shape)
    delta = lowrank_mm(x, a_t, b_t, row_exact=row_exact)
    if scale != 1.0:
        delta = delta * scale
    return y + delta.astype(x.dtype)


def add_gdn_proj_lora(
    proj: mx.array,
    lora: GdnLoraPack,
    x: mx.array,
    c_dim: int,
    v_dim: int,
    hv: int,
    *,
    row_exact: bool = False,
) -> mx.array:
    """Add ``(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)`` LoRAs onto stacked ``proj``."""
    in4 = lora.in4_fast
    if in4 is not None:
        a_st, b_st, s1, s2, s3, sc_arr, has_sc = in4
        k = a_st.shape[1]
        rows = x.size // k
        n_tot = b_st.shape[0]
        x2d = x.reshape(rows, k)
        if (
            s1 == c_dim
            and s2 == c_dim + v_dim
            and s3 == c_dim + v_dim + hv
            and proj.shape[-1] == n_tot
            and proj.dtype == x2d.dtype
            and _can_metal_down(x2d, a_st, row_exact=row_exact)
        ):
            h = _run_down(x2d, a_st)
            out = _k_up16_gdn4_add()(
                inputs=[h, b_st, proj.reshape(rows, n_tot), sc_arr],
                template=[
                    ("T", x2d.dtype),
                    ("S1", s1),
                    ("S2", s2),
                    ("S3", s3),
                    ("HAS_SCALE", has_sc),
                ],
                grid=(((n_tot + 255) // 256) * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, n_tot)],
                output_dtypes=[x2d.dtype],
            )[0]
            return out.reshape(proj.shape)
    s1 = c_dim
    s2 = c_dim + v_dim
    s3 = s2 + hv
    qkv, z, b, a = mx.split(proj, [s1, s2, s3], axis=-1)
    qkv = lora_add(qkv, lora.qkv, x, row_exact=row_exact)
    z = lora_add(z, lora.z, x, row_exact=row_exact)
    b = lora_add(b, lora.b, x, row_exact=row_exact)
    a = lora_add(a, lora.a, x, row_exact=row_exact)
    return mx.concatenate([qkv, z, b, a], axis=-1)


def lora_add_qkv(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    lora: QsaLoraPack,
    x: mx.array,
    *,
    row_exact: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused 3-way QKV LoRA add onto ``(q, k, v)`` in 2 Metal launches for M=1..16."""
    qkv3 = lora.qkv3_fast
    if qkv3 is not None:
        a_st, b_st, n0, n1, n2, sc_arr, has_sc = qkv3
        in_k = a_st.shape[1]
        rows = x.size // in_k
        x2d = x.reshape(rows, in_k)
        if (
            q.shape[-1] == n0
            and k.shape[-1] == n1
            and v.shape[-1] == n2
            and q.dtype == k.dtype == v.dtype == x2d.dtype
            and _can_metal_down(x2d, a_st, row_exact=row_exact)
        ):
            h = _run_down(x2d, a_st)
            total = n0 + n1 + n2
            oq, ok, ov = _k_up16_qsa3_add()(
                inputs=[
                    h, b_st,
                    q.reshape(rows, n0), k.reshape(rows, n1), v.reshape(rows, n2),
                    sc_arr,
                ],
                template=[
                    ("T", x2d.dtype),
                    ("N0", n0),
                    ("N1", n1),
                    ("N2", n2),
                    ("HAS_SCALE", has_sc),
                ],
                grid=(((total + 255) // 256) * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, n0), (rows, n1), (rows, n2)],
                output_dtypes=[x2d.dtype, x2d.dtype, x2d.dtype],
            )
            return oq.reshape(q.shape), ok.reshape(k.shape), ov.reshape(v.shape)
    return (
        lora_add(q, lora.q, x, row_exact=row_exact),
        lora_add(k, lora.k, x, row_exact=row_exact),
        lora_add(v, lora.v, x, row_exact=row_exact),
    )


def moe_in_deltas(
    lora: MoeLoraPack, x: mx.array, width: int, *, row_exact: bool = False
) -> tuple[Optional[mx.array], mx.array, mx.array]:
    """Return ``(gate_delta_or_None, sg_delta [rows, width], su_delta [rows, width])``."""
    in3 = lora.in3_fast
    if in3 is not None:
        a_st, b_st, n0, n1, n2, sc_arr, has_sc = in3
        k = a_st.shape[1]
        rows = x.shape[0]
        if n1 == width and n2 == width and _can_metal_down(x, a_st, row_exact=row_exact):
            h = _run_down(x, a_st)
            total = n0 + n1 + n2
            gd, sgd, sud = _k_up16_moe3()(
                inputs=[h, b_st, sc_arr],
                template=[
                    ("T", x.dtype),
                    ("N0", n0),
                    ("N1", n1),
                    ("N2", n2),
                    ("HAS_SCALE", has_sc),
                ],
                grid=(((total + 255) // 256) * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, n0), (rows, n1), (rows, n2)],
                output_dtypes=[x.dtype, x.dtype, x.dtype],
            )
            return gd, sgd, sud
    gate_d = lora_delta(lora.gate, x, row_exact=row_exact)
    sg_d = lora_delta(lora.sh_gate, x, row_exact=row_exact)
    su_d = lora_delta(lora.sh_up, x, row_exact=row_exact)
    rows = x.shape[0]
    if sg_d is None:
        sg_d = mx.zeros((rows, width), dtype=x.dtype)
    if su_d is None:
        su_d = mx.zeros((rows, width), dtype=x.dtype)
    return gate_d, sg_d, su_d


def moe_sd_delta(
    lora: MoeLoraPack, sh_act: mx.array, hidden: int, *, row_exact: bool = False
) -> mx.array:
    """Return ``sd_delta [rows, hidden]`` in ``sh_act.dtype``."""
    sd_d = lora_delta(lora.sh_down, sh_act, row_exact=row_exact)
    if sd_d is None:
        return mx.zeros((sh_act.shape[0], hidden), dtype=sh_act.dtype)
    return sd_d
