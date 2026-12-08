# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from functools import cache
import json
import logging
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

logger = logging.getLogger(__name__)

__all__ = [
    "LoopAdapter",
]

_EPS = 1e-6
_METAL_HDR = "#pragma clang fp contract(off)\n"

# Batched NL-mixer norm + mix_a down-projection (1 launch across all mixer layers).
# Grid: (32, NL * R, 1), threadgroup: (32, 4, 1) -> 1 simdgroup per (layer, rank_col).
_MIXER_DOWN_ALL_SRC = r"""
    const int idx = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
    const int l = idx / R;
    const int rcol = idx - l * R;
    if (l >= NL) return;
    const int rows = m_norm_shape[0];
    const int lane = int(thread_index_in_simdgroup);
    const device T* wrow = all_mix_a + size_t(idx) * K;
    const device float* nw = all_nw + size_t(l) * K;
    float acc[16];
    for (int m = 0; m < rows; ++m) acc[m] = 0.0f;
    for (int bn = lane * 4; bn < K; bn += 128) {
        float w0 = float(wrow[bn + 0]);
        float w1 = float(wrow[bn + 1]);
        float w2 = float(wrow[bn + 2]);
        float w3 = float(wrow[bn + 3]);
        float n0 = nw[bn + 0];
        float n1 = nw[bn + 1];
        float n2 = nw[bn + 2];
        float n3 = nw[bn + 3];
        for (int m = 0; m < rows; ++m) {
            const device float* mr = m_norm + size_t(m) * K + bn;
            float u0 = float(static_cast<T>(mr[0] * n0));
            float u1 = float(static_cast<T>(mr[1] * n1));
            float u2 = float(static_cast<T>(mr[2] * n2));
            float u3 = float(static_cast<T>(mr[3] * n3));
            acc[m] = fma(w0, u0, acc[m]);
            acc[m] = fma(w1, u1, acc[m]);
            acc[m] = fma(w2, u2, acc[m]);
            acc[m] = fma(w3, u3, acc[m]);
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
            z_all[(size_t(l) * rows + m) * R + rcol] = static_cast<T>(((v + v1) + v2) + v3);
        }
    }
"""

# Single-layer mixer up-projection + optional pending _hc_write + blend (delta_rms_match=False).
# SN=8 (8 lanes per column, 4 columns per simdgroup) matches MLX gemv_t(K=128) to 0 ULP
# across both bfloat16 and float16 with 3-step shuffle reduction and zero wasted lanes.
# Grid: (32, K / 4, 1), threadgroup: (32, 4, 1).
_MIXER_UP_COMBINE_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sub = lane >> 3;
    const int kl = lane & 7;
    const int col = (int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup)) * 4 + sub;
    if (col >= K) return;
    const int rows = h_shape[0];
    const device T* brow = mix_b + size_t(col) * 128;
    float w[16];
    for (int i = 0; i < 4; ++i) {
        int kk = i * 32 + kl * 4;
        w[i * 4 + 0] = float(brow[kk + 0]);
        w[i * 4 + 1] = float(brow[kk + 1]);
        w[i * 4 + 2] = float(brow[kk + 2]);
        w[i * 4 + 3] = float(brow[kk + 3]);
    }
    const float ok = (kl == 0) ? one_plus_dk[col] : 0.0f;
    const float gm = (kl == 0) ? gamma[col] : 0.0f;
    const int stream = col / D;
    const int d_off = col - stream * D;
    for (int m = 0; m < rows; ++m) {
        const device T* zr = z_all + (size_t(L_IDX) * rows + m) * 128;
        float a = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int kk = i * 32 + kl * 4;
            a = fma(w[i * 4 + 0], float(zr[kk + 0]), a);
            a = fma(w[i * 4 + 1], float(zr[kk + 1]), a);
            a = fma(w[i * 4 + 2], float(zr[kk + 2]), a);
            a = fma(w[i * 4 + 3], float(zr[kk + 3]), a);
        }
        a += simd_shuffle_down(a, 4);
        a += simd_shuffle_down(a, 2);
        a += simd_shuffle_down(a, 1);
        if (kl == 0) {
            T dlt = static_cast<T>(a);
            const size_t idx = size_t(m) * K + col;
            T hv = h[idx];
            if (HAS_WRITE) {
                float gv = float(gate[size_t(m) * HC + stream]);
                T inj = static_cast<T>(float(branch[size_t(m) * D + d_off]) * gv);
                hv = static_cast<T>(float(hv) + float(inj));
            }
            float p1 = ok * float(hv);
            float p2 = gm * float(dlt);
            out[idx] = static_cast<T>(p1 + p2);
        }
    }
"""

# Single-layer mixer up-projection + optional pending _hc_write emitting (delta, h_written)
# for delta_rms_match=True sidecars (e.g. Qwen4-35B-A3B T=3).
# Grid: (32, K / 4, 1), threadgroup: (32, 4, 1).
_MIXER_UP_DELTA_WRITE_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sub = lane >> 3;
    const int kl = lane & 7;
    const int col = (int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup)) * 4 + sub;
    if (col >= K) return;
    const int rows = h_shape[0];
    const device T* brow = mix_b + size_t(col) * 128;
    float w[16];
    for (int i = 0; i < 4; ++i) {
        int kk = i * 32 + kl * 4;
        w[i * 4 + 0] = float(brow[kk + 0]);
        w[i * 4 + 1] = float(brow[kk + 1]);
        w[i * 4 + 2] = float(brow[kk + 2]);
        w[i * 4 + 3] = float(brow[kk + 3]);
    }
    const int stream = col / D;
    const int d_off = col - stream * D;
    for (int m = 0; m < rows; ++m) {
        const device T* zr = z_all + (size_t(L_IDX) * rows + m) * 128;
        float a = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int kk = i * 32 + kl * 4;
            a = fma(w[i * 4 + 0], float(zr[kk + 0]), a);
            a = fma(w[i * 4 + 1], float(zr[kk + 1]), a);
            a = fma(w[i * 4 + 2], float(zr[kk + 2]), a);
            a = fma(w[i * 4 + 3], float(zr[kk + 3]), a);
        }
        a += simd_shuffle_down(a, 4);
        a += simd_shuffle_down(a, 2);
        a += simd_shuffle_down(a, 1);
        if (kl == 0) {
            const size_t idx = size_t(m) * K + col;
            delta_out[idx] = static_cast<T>(a);
            T hv = h[idx];
            if (HAS_WRITE) {
                float gv = float(gate[size_t(m) * HC + stream]);
                T inj = static_cast<T>(float(branch[size_t(m) * D + d_off]) * gv);
                hv = static_cast<T>(float(hv) + float(inj));
            }
            h_out[idx] = hv;
        }
    }
"""

# Fused workspace_entry up-projection + combine (delta_rms_match=False), SN=8 4-col/sg.
_WS_UP_COMBINE_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sub = lane >> 3;
    const int kl = lane & 7;
    const int col = (int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup)) * 4 + sub;
    if (col >= K) return;
    const int rows = anchor_shape[0];
    const device T* brow = ws_b + size_t(col) * 128;
    float w[16];
    for (int i = 0; i < 4; ++i) {
        int kk = i * 32 + kl * 4;
        w[i * 4 + 0] = float(brow[kk + 0]);
        w[i * 4 + 1] = float(brow[kk + 1]);
        w[i * 4 + 2] = float(brow[kk + 2]);
        w[i * 4 + 3] = float(brow[kk + 3]);
    }
    const float gst = (kl == 0) ? gs_tanh[col] : 0.0f;
    const float gmv = (kl == 0) ? gm[col] : 0.0f;
    for (int m = 0; m < rows; ++m) {
        const device T* zr = z + size_t(m) * 128;
        float a = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int kk = i * 32 + kl * 4;
            a = fma(w[i * 4 + 0], float(zr[kk + 0]), a);
            a = fma(w[i * 4 + 1], float(zr[kk + 1]), a);
            a = fma(w[i * 4 + 2], float(zr[kk + 2]), a);
            a = fma(w[i * 4 + 3], float(zr[kk + 3]), a);
        }
        a += simd_shuffle_down(a, 4);
        a += simd_shuffle_down(a, 2);
        a += simd_shuffle_down(a, 1);
        if (kl == 0) {
            T dlt = static_cast<T>(a);
            const size_t idx = size_t(m) * K + col;
            float af = float(anchor[idx]);
            float sh = s_hat[idx];
            float t1 = gst * (sh - af);
            float t2 = gmv * float(dlt);
            out[idx] = static_cast<T>((af + t1) + t2);
        }
    }
"""

# SN=8 4-col/sg rank-128 up-projection returning delta [rows, K] (for delta_rms_match=True).
_WS_UP_DELTA_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sub = lane >> 3;
    const int kl = lane & 7;
    const int col = (int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup)) * 4 + sub;
    if (col >= K) return;
    const int rows = z_shape[0];
    const device T* brow = ws_b + size_t(col) * 128;
    float w[16];
    for (int i = 0; i < 4; ++i) {
        int kk = i * 32 + kl * 4;
        w[i * 4 + 0] = float(brow[kk + 0]);
        w[i * 4 + 1] = float(brow[kk + 1]);
        w[i * 4 + 2] = float(brow[kk + 2]);
        w[i * 4 + 3] = float(brow[kk + 3]);
    }
    for (int m = 0; m < rows; ++m) {
        const device T* zr = z + size_t(m) * 128;
        float a = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int kk = i * 32 + kl * 4;
            a = fma(w[i * 4 + 0], float(zr[kk + 0]), a);
            a = fma(w[i * 4 + 1], float(zr[kk + 1]), a);
            a = fma(w[i * 4 + 2], float(zr[kk + 2]), a);
            a = fma(w[i * 4 + 3], float(zr[kk + 3]), a);
        }
        a += simd_shuffle_down(a, 4);
        a += simd_shuffle_down(a, 2);
        a += simd_shuffle_down(a, 1);
        if (kl == 0) {
            delta_out[size_t(m) * K + col] = static_cast<T>(a);
        }
    }
"""


@cache
def _k_mixer_down_all():
    return mx.fast.metal_kernel(
        name="omlx_loop_mixer_down_all",
        input_names=["m_norm", "all_nw", "all_mix_a"],
        output_names=["z_all"],
        header=_METAL_HDR,
        source=_MIXER_DOWN_ALL_SRC,
    )


@cache
def _k_mixer_up_combine():
    return mx.fast.metal_kernel(
        name="omlx_loop_mixer_up_combine",
        input_names=["z_all", "mix_b", "h", "one_plus_dk", "gamma", "branch", "gate"],
        output_names=["out"],
        header=_METAL_HDR,
        source=_MIXER_UP_COMBINE_SRC,
    )


@cache
def _k_mixer_up_delta_write():
    return mx.fast.metal_kernel(
        name="omlx_loop_mixer_up_delta_write",
        input_names=["z_all", "mix_b", "h", "branch", "gate"],
        output_names=["delta_out", "h_out"],
        header=_METAL_HDR,
        source=_MIXER_UP_DELTA_WRITE_SRC,
    )


@cache
def _k_ws_up_combine():
    return mx.fast.metal_kernel(
        name="omlx_loop_ws_up_combine",
        input_names=["z", "ws_b", "anchor", "s_hat", "gs_tanh", "gm"],
        output_names=["out"],
        header=_METAL_HDR,
        source=_WS_UP_COMBINE_SRC,
    )


@cache
def _k_ws_up_delta():
    return mx.fast.metal_kernel(
        name="omlx_loop_ws_up_delta",
        input_names=["z", "ws_b"],
        output_names=["delta_out"],
        header=_METAL_HDR,
        source=_WS_UP_DELTA_SRC,
    )


@mx.compile
def _compiled_loop_cd_global(
    s_final: mx.array, s_ref: mx.array, eff: mx.array
) -> mx.array:
    mf = s_final.astype(mx.float32)
    rf = s_ref.astype(mx.float32)
    ext = mf + eff * (mf - rf)
    src_rms = mx.sqrt(mx.mean(ext * ext, axis=-1, keepdims=True) + _EPS)
    ref_rms = mx.sqrt(mx.mean(mf * mf, axis=-1, keepdims=True) + _EPS)
    return (ext * (ref_rms / src_rms)).astype(s_final.dtype)


@mx.compile
def _compiled_loop_cd_stream(
    s_final: mx.array, s_ref: mx.array, eff: mx.array, hc: int, d: int
) -> mx.array:
    prefix = s_final.shape[:-1]
    mf4 = s_final.astype(mx.float32).reshape(*prefix, hc, d)
    rf4 = s_ref.astype(mx.float32).reshape(*prefix, hc, d)
    ext4 = mf4 + eff * (mf4 - rf4)
    src_rms = mx.sqrt(mx.mean(ext4 * ext4, axis=-1, keepdims=True) + _EPS)
    ref_rms = mx.sqrt(mx.mean(mf4 * mf4, axis=-1, keepdims=True) + _EPS)
    return (ext4 * (ref_rms / src_rms)).reshape(*prefix, hc * d).astype(s_final.dtype)


def _rms_match(src: mx.array, ref: mx.array, eps: float = _EPS) -> mx.array:
    """Match the last-axis RMS of `src` to `ref` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


def _rms_norm_one_plus(x: mx.array, w: mx.array, eps: float = _EPS) -> mx.array:
    # Sidecar norm weights are stored zero-centered: the scale is `1 + w`.
    ms = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(ms + eps) * (1.0 + w.astype(mx.float32))


class LoopAdapter:
    """Runtime for a pre-folded `loop_adapter_mlx` recurrent-depth sidecar.

    Loops the core layer span `core_start..core_end` for `num_passes` total
    passes. Each extra pass re-enters through the workspace entry gate, and
    the mixer layers blend the previous pass's core-exit stream into the
    layer input. The trunk weights are untouched; all adapter math runs on
    the `[..., hc_count * hidden_size]` hyper-connection stream.

    The sidecar format is `mlx_serve_looped_qwen4_exp_v1`; per-pass gates are
    pre-folded for the sidecar's `num_passes`, so T is fixed at load time.
    """

    def __init__(self, weights: dict[str, mx.array], meta: dict[str, Any]):
        self.weights = weights
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start = int(meta["core_start"])
        self.core_end = int(meta["core_end"])
        self.hc_count = int(meta["hc_count"])
        self.hidden_size = int(meta["hidden_size"])
        self.mixer_layers = {int(x) for x in meta["mixer_layers"]}
        self.mixer_source = str(meta["mixer_source"])
        self.s_hat_mode = str(meta["s_hat_mode"])
        self.delta_rms_match = bool(meta["delta_rms_match"])
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "first"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "per_stream"))
        if self.mixer_source != "core_exit":
            raise ValueError(f"unsupported mixer_source {self.mixer_source!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"unsupported s_hat_mode {self.s_hat_mode!r}")
        if self.num_passes < 2:
            raise ValueError("loop sidecar requires num_passes >= 2")
        # LoRA pairs (``.a_t`` / ``.b_eff_t``) are applied by the runtime at the
        # projection sites named by their prefix; nothing to do at load time.
        self.lora_prefixes = {
            key.rsplit(".", 1)[0]
            for key in weights
            if key.endswith((".a_t", ".b_eff_t"))
        }
        self.dflash_bridges = bool(meta.get("has_dflash_bridges", False))
        self._init_fast_metal_tables()

    def _init_fast_metal_tables(self) -> None:
        """Pre-transpose and stack mixer & workspace_entry weights for Metal."""
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        k = hc * d
        self._fast_mixer_ready = False
        self._mixer_lid_to_slot: dict[int, int] = {}
        self._all_mixer_nw = None
        self._all_mixer_a = None
        self._mixer_rank = 0
        self._mixer_b_rows: list[mx.array] = []
        self._mixer_pass_params: dict[int, list[tuple[mx.array, mx.array]]] = {}

        lids = sorted(self.mixer_layers)
        if lids and k % 128 == 0 and d % 4 == 0:
            first_a = w.get(f"mixer.{lids[0]}.mix_a_t")
            first_b = w.get(f"mixer.{lids[0]}.mix_b_t")
            if (
                first_a is not None
                and first_b is not None
                and first_a.shape == (k, 128)
                and first_b.shape == (128, k)
                and first_a.dtype in (mx.bfloat16, mx.float16)
                and first_b.dtype == first_a.dtype
            ):
                nw_list = []
                a_list = []
                b_list = []
                ok = True
                for slot, lid in enumerate(lids):
                    ma = w.get(f"mixer.{lid}.mix_a_t")
                    mb = w.get(f"mixer.{lid}.mix_b_t")
                    nw = w.get(f"mixer.{lid}.norm.weight")
                    if (
                        ma is None
                        or mb is None
                        or nw is None
                        or ma.shape != first_a.shape
                        or mb.shape != first_b.shape
                        or ma.dtype != first_a.dtype
                        or mb.dtype != first_b.dtype
                    ):
                        ok = False
                        break
                    self._mixer_lid_to_slot[lid] = slot
                    nw_list.append((1.0 + nw.astype(mx.float32)).reshape(k))
                    a_list.append(ma.T)
                    b_list.append(mx.contiguous(mb.T))
                if ok:
                    for p in range(1, self.num_passes):
                        pp = []
                        for lid in lids:
                            odk_w = w.get(f"pass.{p}.mixer.{lid}.one_plus_dkappa")
                            gam_w = w.get(f"pass.{p}.mixer.{lid}.gamma")
                            if odk_w is None or gam_w is None:
                                ok = False
                                break
                            odk = odk_w.astype(mx.float32)
                            gam = gam_w.astype(mx.float32)
                            if self.delta_rms_match:
                                odk = 1.0 + mx.tanh(odk - 1.0)
                                gam = mx.tanh(gam)
                            else:
                                odk = odk.reshape(k)
                                gam = gam.reshape(k)
                            pp.append((mx.contiguous(odk), mx.contiguous(gam)))
                        if not ok:
                            break
                        self._mixer_pass_params[p] = pp
                if ok:
                    self._all_mixer_nw = mx.contiguous(mx.stack(nw_list, axis=0))
                    self._all_mixer_a = mx.contiguous(mx.stack(a_list, axis=0))
                    self._mixer_b_rows = b_list
                    self._mixer_rank = 128
                    to_eval = [self._all_mixer_nw, self._all_mixer_a, *self._mixer_b_rows]
                    for pp in self._mixer_pass_params.values():
                        for odk, gam in pp:
                            to_eval.extend((odk, gam))
                    mx.eval(*to_eval)
                    self._fast_mixer_ready = True
                else:
                    self._mixer_lid_to_slot.clear()
                    self._mixer_pass_params.clear()

        # Pre-transpose workspace_entry weights for both delta_rms_match modes.
        self._fast_ws_ready = False
        self._ws_pass_params: dict[int, tuple[mx.array, mx.array]] = {}
        ea = w.get("workspace_entry.entry_a_t")
        eb = w.get("workspace_entry.entry_b_t")
        if (
            ea is not None
            and eb is not None
            and ea.shape == (2 * k, 128)
            and eb.shape == (128, k)
            and ea.dtype in (mx.bfloat16, mx.float16)
            and eb.dtype == ea.dtype
            and (2 * k) % 128 == 0
            and k % 4 == 0
            and "workspace_entry.norm_s.weight" in w
            and "workspace_entry.norm_a.weight" in w
        ):
            ok_ws = True
            ws_pass: dict[int, tuple[mx.array, mx.array]] = {}
            for p in range(1, self.num_passes):
                gst_w = w.get(f"pass.{p}.workspace_entry.gs_tanh")
                gm_w = w.get(f"pass.{p}.workspace_entry.gm")
                if gst_w is None or gm_w is None:
                    ok_ws = False
                    break
                gst = gst_w.astype(mx.float32)
                gm = gm_w.astype(mx.float32)
                if self.delta_rms_match:
                    gm = mx.tanh(gm)
                else:
                    gst = gst.reshape(k)
                    gm = gm.reshape(k)
                ws_pass[p] = (mx.contiguous(gst), mx.contiguous(gm))
            if ok_ws:
                self._ws_ns_1p = 1.0 + w["workspace_entry.norm_s.weight"].astype(mx.float32)
                self._ws_na_1p = 1.0 + w["workspace_entry.norm_a.weight"].astype(mx.float32)
                self._ws_a_row = mx.contiguous(ea.T)
                self._ws_b_row = mx.contiguous(eb.T)
                self._ws_pass_params = ws_pass
                to_eval = [self._ws_ns_1p, self._ws_na_1p, self._ws_a_row, self._ws_b_row]
                for gst, gm in self._ws_pass_params.values():
                    to_eval.extend((gst, gm))
                mx.eval(*to_eval)
                self._fast_ws_ready = True

        self._static_omega_arr = mx.array(self.loop_cd_omega, dtype=mx.float32)
        mx.eval(self._static_omega_arr)

    @classmethod
    def from_dir(cls, path: str | Path) -> "LoopAdapter":
        path = Path(path)
        if path.is_dir():
            return cls._load(
                path / "loop_adapter_mlx.safetensors",
                path / "loop_adapter_mlx.json",
            )
        return cls._load(path, path.with_suffix(".json"))

    @classmethod
    def _load(cls, st_path: Path, json_path: Path) -> "LoopAdapter":
        meta = json.loads(json_path.read_text())
        weights = mx.load(str(st_path))
        # mx.load arrays bind to the loading stream; evaluate here or the
        # first request on another thread has no stream to run them on.
        mx.eval(list(weights.values()))
        if any(k.startswith("dflash_bridges.") for k in weights):
            logger.warning(
                "loop sidecar carries dflash_bridges tensors; "
                "this runtime does not consume them"
            )
        return cls(weights, meta)

    @staticmethod
    def _lowrank_mm(
        x: mx.array, a_t: mx.array, b_t: mx.array, *, row_exact: bool = False
    ) -> mx.array:
        if row_exact and x.ndim == 3 and x.shape[0] == 1 and 1 < x.shape[1] <= 32:
            dt = a_t.dtype
            return mx.concatenate(
                [
                    (mx.contiguous(x[:, i : i + 1]).astype(dt) @ a_t) @ b_t
                    for i in range(x.shape[1])
                ],
                axis=1,
            )
        return (x.astype(a_t.dtype) @ a_t) @ b_t

    def workspace_entry(
        self,
        pass_idx: int,
        anchor: mx.array,
        s_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Gated re-entry for extra pass `pass_idx` (1..T-1)."""
        hc, d = self.hc_count, self.hidden_size
        k = hc * d
        prefix = anchor.shape[:-1]
        rows = anchor.size // k
        max_rows = 16 if row_exact else 4
        if (
            self._fast_ws_ready
            and 1 <= rows <= max_rows
            and anchor.dtype == self._ws_a_row.dtype
            and s_prev.dtype == anchor.dtype
            and pass_idx in self._ws_pass_params
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        ):
            from .loop_lora_ops import _run_down

            af = anchor.astype(mx.float32).reshape(rows, hc, d)
            sf = s_prev.astype(mx.float32).reshape(rows, hc, d)
            ns = sf * mx.rsqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + _EPS) * self._ws_ns_1p
            af_ms = mx.mean(af * af, axis=-1, keepdims=True) + _EPS
            na = af * mx.rsqrt(af_ms) * self._ws_na_1p
            if self.s_hat_mode == "mul_ref_rms":
                s_hat4 = ns * mx.sqrt(af_ms)
            else:
                s_hat4 = _rms_match(ns, af)
            cat = mx.concatenate([ns.reshape(rows, k), na.reshape(rows, k)], axis=-1).astype(
                anchor.dtype
            )
            z = _run_down(cat, self._ws_a_row)
            gst, gm = self._ws_pass_params[pass_idx]
            if not self.delta_rms_match:
                out = _k_ws_up_combine()(
                    inputs=[
                        z,
                        self._ws_b_row,
                        anchor.reshape(rows, k),
                        s_hat4.reshape(rows, k),
                        gst,
                        gm,
                    ],
                    template=[("T", anchor.dtype), ("K", k)],
                    grid=(32, k // 4, 1),
                    threadgroup=(32, 4, 1),
                    output_shapes=[(rows, k)],
                    output_dtypes=[anchor.dtype],
                )[0]
                return out.reshape(*prefix, k)
            delta = _k_ws_up_delta()(
                inputs=[z, self._ws_b_row],
                template=[("T", anchor.dtype), ("K", k)],
                grid=(32, k // 4, 1),
                threadgroup=(32, 4, 1),
                output_shapes=[(rows, k)],
                output_dtypes=[anchor.dtype],
            )[0]
            delta4 = _rms_match(delta.astype(mx.float32).reshape(rows, hc, d), af)
            out4 = af + gst * (s_hat4 - af) + gm * delta4
            return out4.reshape(*prefix, k).astype(anchor.dtype)

        w = self.weights
        af = anchor.astype(mx.float32).reshape(*prefix, hc, d)
        sf = s_prev.astype(mx.float32).reshape(*prefix, hc, d)

        ns = _rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
        na = _rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS)
        else:
            s_hat = _rms_match(ns, af)

        cat = mx.concatenate(
            [ns.reshape(*prefix, hc * d), na.reshape(*prefix, hc * d)], axis=-1
        )
        delta = self._lowrank_mm(
            cat,
            w["workspace_entry.entry_a_t"],
            w["workspace_entry.entry_b_t"],
            row_exact=row_exact,
        )
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        gs_tanh = w[f"pass.{pass_idx}.workspace_entry.gs_tanh"].astype(mx.float32)
        gm = w[f"pass.{pass_idx}.workspace_entry.gm"].astype(mx.float32)
        if self.delta_rms_match:
            gm = mx.tanh(gm)
            delta = _rms_match(delta, af)
        out = af + gs_tanh * (s_hat - af) + gm * delta
        return out.reshape(*prefix, hc * d).astype(anchor.dtype)

    def prepare_pass_mixers(
        self, pass_idx: int, m_prev: mx.array, *, row_exact: bool = False
    ) -> Optional[mx.array]:
        """Compute all mixer layers' rank-128 projections in ONE batched Metal launch."""
        if not self._fast_mixer_ready or pass_idx not in self._mixer_pass_params:
            return None
        hc, d = self.hc_count, self.hidden_size
        k = hc * d
        rows = m_prev.size // k
        max_rows = 16 if row_exact else 4
        if (
            not (1 <= rows <= max_rows)
            or m_prev.dtype != self._all_mixer_a.dtype
            or not mx.metal.is_available()
            or mx.default_device() != mx.gpu
        ):
            return None
        nl = len(self._mixer_b_rows)
        m4 = m_prev.astype(mx.float32).reshape(rows, hc, d)
        m_norm = (
            m4 * mx.rsqrt(mx.mean(m4 * m4, axis=-1, keepdims=True) + _EPS)
        ).reshape(rows, k)
        return _k_mixer_down_all()(
            inputs=[m_norm, self._all_mixer_nw, self._all_mixer_a],
            template=[
                ("T", m_prev.dtype),
                ("NL", nl),
                ("R", self._mixer_rank),
                ("K", k),
            ],
            grid=(32, nl * self._mixer_rank, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(nl, rows, self._mixer_rank)],
            output_dtypes=[m_prev.dtype],
        )[0]

    def apply_prepared_mixer(
        self,
        pass_idx: int,
        layer_idx: int,
        h: mx.array,
        m_prev: mx.array,
        z_all: Optional[mx.array],
        *,
        row_exact: bool = False,
        write=None,
    ) -> mx.array:
        """Apply prepared mixer, fusing any pending ``write=(branch, gate)``."""
        slot = self._mixer_lid_to_slot.get(layer_idx)
        if z_all is not None and slot is not None:
            hc, d = self.hc_count, self.hidden_size
            k = hc * d
            rows = h.size // k
            h2d = h.reshape(rows, k)
            odk, gam = self._mixer_pass_params[pass_idx][slot]
            if write is not None:
                branch, gate = write
                br2 = branch.reshape(rows, d)
                gt2 = gate.reshape(rows, hc)
                has_w = 1
            else:
                br2 = h2d
                gt2 = h2d
                has_w = 0
            if not self.delta_rms_match:
                out = _k_mixer_up_combine()(
                    inputs=[
                        z_all,
                        self._mixer_b_rows[slot],
                        h2d,
                        odk,
                        gam,
                        br2,
                        gt2,
                    ],
                    template=[
                        ("T", h.dtype),
                        ("K", k),
                        ("D", d),
                        ("HC", hc),
                        ("HAS_WRITE", has_w),
                        ("L_IDX", slot),
                    ],
                    grid=(32, k // 4, 1),
                    threadgroup=(32, 4, 1),
                    output_shapes=[(rows, k)],
                    output_dtypes=[h.dtype],
                )[0]
                return out.reshape(h.shape)
            delta, h_written = _k_mixer_up_delta_write()(
                inputs=[z_all, self._mixer_b_rows[slot], h2d, br2, gt2],
                template=[
                    ("T", h.dtype),
                    ("K", k),
                    ("D", d),
                    ("HC", hc),
                    ("HAS_WRITE", has_w),
                    ("L_IDX", slot),
                ],
                grid=(32, k // 4, 1),
                threadgroup=(32, 4, 1),
                output_shapes=[(rows, k), (rows, k)],
                output_dtypes=[h.dtype, h.dtype],
            )
            x4 = h_written.astype(mx.float32).reshape(rows, hc, d)
            d4 = _rms_match(delta.astype(mx.float32).reshape(rows, hc, d), x4)
            out4 = odk * x4 + gam * d4
            return out4.reshape(h.shape).astype(h.dtype)

        if write is not None:
            branch, gate = write
            h = h + (branch[..., None, :] * gate[..., None]).reshape(*h.shape)
        return self.mixer(pass_idx, layer_idx, h, m_prev, row_exact=row_exact)

    def mixer(
        self,
        pass_idx: int,
        layer_idx: int,
        h: mx.array,
        m_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Cross-pass message blend before layer `layer_idx` on pass `pass_idx`."""
        if layer_idx not in self.mixer_layers:
            return h
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        prefix = h.shape[:-1]
        m4 = m_prev.astype(mx.float32).reshape(*prefix, hc, d)
        u = _rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"])
        delta = self._lowrank_mm(
            u.reshape(*prefix, hc * d),
            w[f"mixer.{layer_idx}.mix_a_t"],
            w[f"mixer.{layer_idx}.mix_b_t"],
            row_exact=row_exact,
        )
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        x4 = h.astype(mx.float32).reshape(*prefix, hc, d)
        one_plus_dk = w[
            f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"
        ].astype(mx.float32)
        gamma = w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"].astype(mx.float32)
        if self.delta_rms_match:
            one_plus_dk = 1.0 + mx.tanh(one_plus_dk - 1.0)
            gamma = mx.tanh(gamma)
            delta = _rms_match(delta, x4)
        out = one_plus_dk * x4 + gamma * delta
        return out.reshape(*prefix, hc * d).astype(h.dtype)

    def lora_delta(
        self, prefix: str, x: mx.array, *, row_exact: bool = False
    ) -> mx.array | None:
        """``(x @ a_t) @ b_eff_t`` for ``prefix``, or None when absent."""
        a = self.weights.get(f"{prefix}.a_t")
        b = self.weights.get(f"{prefix}.b_eff_t")
        if a is None or b is None:
            return None
        delta = self._lowrank_mm(x, a, b, row_exact=row_exact)
        return delta.astype(x.dtype)

    def core_lora(
        self,
        pass_idx: int,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Extra-pass Core LoRA for ``sub`` on layer ``layer_idx`` (pass >= 1)."""
        return self.lora_delta(
            f"pass.{pass_idx}.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def coda_lora(
        self,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Coda LoRA for ``sub`` on layer ``layer_idx``."""
        return self.lora_delta(
            f"coda.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def lora_sites(self, scope: str) -> dict[int, set[str]]:
        """``layer_idx -> {projection subkey, ...}`` carrying LoRAs in ``scope``.

        ``scope='core'`` unions the extra passes ``1 .. num_passes-1``; the
        trunk pass 0 never carries LoRAs.  ``scope='coda'`` is the coda span.
        """
        sites: dict[int, set[str]] = {}
        core_prefixes = tuple(
            f"pass.{p}.layers." for p in range(1, self.num_passes)
        )
        coda_prefix = "coda.layers."
        for prefix in self.lora_prefixes:
            if scope == "core":
                split = next(
                    (
                        prefix[len(cp) :]
                        for cp in core_prefixes
                        if prefix.startswith(cp)
                    ),
                    None,
                )
            else:
                split = (
                    prefix[len(coda_prefix) :]
                    if prefix.startswith(coda_prefix)
                    else None
                )
            if not split:
                continue
            lid_s, _, sub = split.partition(".")
            if not sub:
                continue
            sites.setdefault(int(lid_s), set()).add(sub)
        return sites

    def apply_loop_cd(
        self, s_final: mx.array, s_ref: mx.array, omega: float | None = None
    ) -> mx.array:
        """Optional LoopCD-Hidden contrastive decode before the coda."""
        eff = self.loop_cd_omega if omega is None else float(omega)
        if eff == 0.0 or self.num_passes < 2:
            return s_final
        eff_arr = (
            self._static_omega_arr
            if omega is None
            else mx.array(eff, dtype=mx.float32)
        )
        if self.loop_cd_rms_mode == "global":
            return _compiled_loop_cd_global(s_final, s_ref, eff_arr)
        return _compiled_loop_cd_stream(
            s_final, s_ref, eff_arr, self.hc_count, self.hidden_size
        )
