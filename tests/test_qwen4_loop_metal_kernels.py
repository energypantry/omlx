# SPDX-License-Identifier: Apache-2.0
"""Focused 0-ULP tests for unwrapped Looped Qwen4-Exp LoRA and Metal sidecar kernels."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat


def _qwen4_mods():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import (
        language as qwen4_language,
        loop as qwen4_loop,
        loop_lora_ops,
    )

    return qwen4_language, qwen4_loop, loop_lora_ops


def _ref_one_row_lowrank(x: mx.array, a_t: mx.array, b_t: mx.array) -> mx.array:
    """Reference one-row MLX arithmetic ``(x[r:r+1] @ a_t) @ b_t`` per row."""
    rows = x.shape[0]
    return mx.concatenate(
        [(x[r : r + 1].astype(a_t.dtype) @ a_t) @ b_t for r in range(rows)],
        axis=0,
    ).astype(x.dtype)


def _ref_hc_write(h: mx.array, branch: mx.array, gate: mx.array) -> mx.array:
    return h + (branch[..., None, :] * gate[..., None]).reshape(*h.shape)


def _ref_workspace_entry(
    adapter,
    pass_idx: int,
    anchor: mx.array,
    s_prev: mx.array,
) -> mx.array:
    _, qwen4_loop, _ = _qwen4_mods()
    w = adapter.weights
    hc, d = adapter.hc_count, adapter.hidden_size
    prefix = anchor.shape[:-1]
    af = anchor.astype(mx.float32).reshape(*prefix, hc, d)
    sf = s_prev.astype(mx.float32).reshape(*prefix, hc, d)
    ns = qwen4_loop._rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
    na = qwen4_loop._rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
    if adapter.s_hat_mode == "mul_ref_rms":
        s_hat = ns * mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + qwen4_loop._EPS)
    else:
        s_hat = qwen4_loop._rms_match(ns, af)
    cat = mx.concatenate([ns.reshape(*prefix, hc * d), na.reshape(*prefix, hc * d)], axis=-1)
    rows = cat.size // (2 * hc * d)
    delta = _ref_one_row_lowrank(
        cat.reshape(rows, 2 * hc * d).astype(anchor.dtype),
        w["workspace_entry.entry_a_t"],
        w["workspace_entry.entry_b_t"],
    )
    delta = delta.astype(mx.float32).reshape(*prefix, hc, d)
    gs_tanh = w[f"pass.{pass_idx}.workspace_entry.gs_tanh"].astype(mx.float32)
    gm = w[f"pass.{pass_idx}.workspace_entry.gm"].astype(mx.float32)
    if adapter.delta_rms_match:
        gm = mx.tanh(gm)
        delta = qwen4_loop._rms_match(delta, af)
    out = af + gs_tanh * (s_hat - af) + gm * delta
    return out.reshape(*prefix, hc * d).astype(anchor.dtype)


def _ref_mixer(
    adapter,
    pass_idx: int,
    layer_idx: int,
    h: mx.array,
    m_prev: mx.array,
    write=None,
) -> mx.array:
    _, qwen4_loop, _ = _qwen4_mods()
    if write is not None:
        h = _ref_hc_write(h, *write)
    w = adapter.weights
    hc, d = adapter.hc_count, adapter.hidden_size
    prefix = h.shape[:-1]
    m4 = m_prev.astype(mx.float32).reshape(*prefix, hc, d)
    u = qwen4_loop._rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"])
    rows = u.size // (hc * d)
    delta = _ref_one_row_lowrank(
        u.reshape(rows, hc * d).astype(h.dtype),
        w[f"mixer.{layer_idx}.mix_a_t"],
        w[f"mixer.{layer_idx}.mix_b_t"],
    )
    delta = delta.astype(mx.float32).reshape(*prefix, hc, d)
    x4 = h.astype(mx.float32).reshape(*prefix, hc, d)
    one_plus_dk = w[f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"].astype(mx.float32)
    gamma = w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"].astype(mx.float32)
    if adapter.delta_rms_match:
        one_plus_dk = 1.0 + mx.tanh(one_plus_dk - 1.0)
        gamma = mx.tanh(gamma)
        delta = qwen4_loop._rms_match(delta, x4)
    out = one_plus_dk * x4 + gamma * delta
    return out.reshape(*prefix, hc * d).astype(h.dtype)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8])
def test_metal_lora_kernels_bit_exact(dtype, rows):
    """Metal LoRA down/up kernels match one-row MLX arithmetic to 0 ULP."""
    _, _, loop_lora_ops = _qwen4_mods()
    mx.random.seed(42 + rows)
    k = 256
    x = mx.random.normal((rows, k)).astype(dtype)

    # 1. Single projection add & delta (including non-256-multiple output dim)
    a_t = (mx.random.normal((k, 16)) * 0.1).astype(dtype)
    b_t = (mx.random.normal((16, 300)) * 0.1).astype(dtype)
    base = mx.random.normal((rows, 300)).astype(dtype)
    pair = loop_lora_ops.make_fast_pair(a_t, b_t, 1.0)
    mx.eval(x, base)

    want_delta = _ref_one_row_lowrank(x, a_t, b_t)
    got_delta = loop_lora_ops.lora_delta(pair, x, row_exact=(rows > 1))
    got_add = loop_lora_ops.lora_add(base, pair, x, row_exact=(rows > 1))
    want_add = base + want_delta
    mx.eval(want_delta, got_delta, got_add, want_add)
    assert mx.array_equal(got_delta, want_delta).item()
    assert mx.array_equal(got_add, want_add).item()

    # 2. Fused 4-way GDN projection LoRA
    dims = (192, 128, 16, 16)
    gdn_pairs = [
        loop_lora_ops.make_fast_pair(
            (mx.random.normal((k, 16)) * 0.1).astype(dtype),
            (mx.random.normal((16, n)) * 0.1).astype(dtype),
            1.0,
        )
        for n in dims
    ]
    gdn_pack = loop_lora_ops.build_gdn_pack(*gdn_pairs, None)
    assert gdn_pack.in4_fast is not None
    proj = mx.random.normal((1, rows, sum(dims))).astype(dtype)
    got_gdn = loop_lora_ops.add_gdn_proj_lora(
        proj, gdn_pack, x[None], dims[0], dims[1], dims[2], row_exact=(rows > 1)
    )
    want_parts = [
        p + _ref_one_row_lowrank(x, pair[0], pair[1])
        for p, pair in zip(
            mx.split(proj[0], [dims[0], dims[0] + dims[1], dims[0] + dims[1] + dims[2]], axis=-1),
            gdn_pairs,
        )
    ]
    want_gdn = mx.concatenate(want_parts, axis=-1)[None]
    mx.eval(got_gdn, want_gdn)
    assert mx.array_equal(got_gdn, want_gdn).item()

    # 3. Fused 3-way QSA QKV LoRA
    qkv_dims = (384, 128, 128)
    qsa_pairs = [
        loop_lora_ops.make_fast_pair(
            (mx.random.normal((k, 16)) * 0.1).astype(dtype),
            (mx.random.normal((16, n)) * 0.1).astype(dtype),
            1.0,
        )
        for n in qkv_dims
    ]
    qsa_pack = loop_lora_ops.build_qsa_pack(*qsa_pairs, None)
    assert qsa_pack.qkv3_fast is not None
    q0 = mx.random.normal((1, rows, qkv_dims[0])).astype(dtype)
    k0 = mx.random.normal((1, rows, qkv_dims[1])).astype(dtype)
    v0 = mx.random.normal((1, rows, qkv_dims[2])).astype(dtype)
    gq, gk, gv = loop_lora_ops.lora_add_qkv(q0, k0, v0, qsa_pack, x[None], row_exact=(rows > 1))
    wq = q0 + _ref_one_row_lowrank(x, qsa_pairs[0][0], qsa_pairs[0][1])[None]
    wk = k0 + _ref_one_row_lowrank(x, qsa_pairs[1][0], qsa_pairs[1][1])[None]
    wv = v0 + _ref_one_row_lowrank(x, qsa_pairs[2][0], qsa_pairs[2][1])[None]
    mx.eval(gq, gk, gv, wq, wk, wv)
    assert mx.array_equal(gq, wq).item()
    assert mx.array_equal(gk, wk).item()
    assert mx.array_equal(gv, wv).item()

    # 4. Fused 3-way MoE input LoRA
    moe_dims = (64, 128, 128)
    moe_pairs = [
        loop_lora_ops.make_fast_pair(
            (mx.random.normal((k, 16)) * 0.1).astype(dtype),
            (mx.random.normal((16, n)) * 0.1).astype(dtype),
            1.0,
        )
        for n in moe_dims
    ]
    moe_pack = loop_lora_ops.build_moe_pack(*moe_pairs, None)
    assert moe_pack.in3_fast is not None
    gd, sgd, sud = loop_lora_ops.moe_in_deltas(moe_pack, x, moe_dims[1], row_exact=(rows > 1))
    wgd = _ref_one_row_lowrank(x, moe_pairs[0][0], moe_pairs[0][1])
    wsgd = _ref_one_row_lowrank(x, moe_pairs[1][0], moe_pairs[1][1])
    wsud = _ref_one_row_lowrank(x, moe_pairs[2][0], moe_pairs[2][1])
    mx.eval(gd, sgd, sud, wgd, wsgd, wsud)
    assert mx.array_equal(gd, wgd).item()
    assert mx.array_equal(sgd, wsgd).item()
    assert mx.array_equal(sud, wsud).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "s_hat_mode,delta_rms_match,mixer_layers,num_passes",
    [
        ("mul_ref_rms", False, [2, 3, 4, 5], 2),  # Qwen3.8-Flash-Next T=2 dense style
        ("rms_match", True, [3, 5], 3),  # Qwen4-35B-A3B T=3 sparse style
    ],
)
@pytest.mark.parametrize("rows", [1, 4])
def test_metal_mixer_and_workspace_entry_bit_exact(
    dtype, s_hat_mode, delta_rms_match, mixer_layers, num_passes, rows
):
    """Batched Metal mixer (with/without fused _hc_write) and workspace_entry are 0-ULP."""
    _, qwen4_loop, _ = _qwen4_mods()
    mx.random.seed(123)
    hc, d, rank = 4, 256, 128
    k = hc * d
    meta = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": num_passes,
        "core_start": 2,
        "core_end": 6,
        "hc_count": hc,
        "hidden_size": d,
        "mixer_layers": mixer_layers,
        "mixer_source": "core_exit",
        "s_hat_mode": s_hat_mode,
        "delta_rms_match": delta_rms_match,
        "loop_cd_omega": 0.08,
        "loop_cd_ref": "first",
    }
    w = {
        "workspace_entry.norm_s.weight": (mx.random.normal((hc, d)) * 0.1).astype(mx.float32),
        "workspace_entry.norm_a.weight": (mx.random.normal((hc, d)) * 0.1).astype(mx.float32),
        "workspace_entry.entry_a_t": (mx.random.normal((2 * k, rank)) * 0.05).astype(dtype),
        "workspace_entry.entry_b_t": (mx.random.normal((rank, k)) * 0.05).astype(dtype),
    }
    for p in range(1, num_passes):
        w[f"pass.{p}.workspace_entry.gs_tanh"] = (mx.random.normal((hc, d)) * 0.2).astype(mx.float32)
        w[f"pass.{p}.workspace_entry.gm"] = (mx.random.normal((hc, d)) * 0.2).astype(mx.float32)
    for lid in mixer_layers:
        w[f"mixer.{lid}.norm.weight"] = (mx.random.normal((hc, d)) * 0.1).astype(mx.float32)
        w[f"mixer.{lid}.mix_a_t"] = (mx.random.normal((k, rank)) * 0.05).astype(dtype)
        w[f"mixer.{lid}.mix_b_t"] = (mx.random.normal((rank, k)) * 0.05).astype(dtype)
        for p in range(1, num_passes):
            w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = (
                1.0 + mx.random.normal((hc, d)) * 0.1
            ).astype(mx.float32)
            w[f"pass.{p}.mixer.{lid}.gamma"] = (mx.random.normal((hc, d)) * 0.2).astype(mx.float32)

    mx.eval(list(w.values()))
    adapter = qwen4_loop.LoopAdapter(w, meta)
    assert adapter._fast_mixer_ready
    assert adapter._fast_ws_ready

    anchor = mx.random.normal((1, rows, k)).astype(dtype)
    m_prev = mx.random.normal((1, rows, k)).astype(dtype)
    h = mx.random.normal((1, rows, k)).astype(dtype)
    branch = mx.random.normal((1, rows, d)).astype(dtype)
    gate = mx.random.normal((1, rows, hc)).astype(dtype)
    mx.eval(anchor, m_prev, h, branch, gate)

    for p in range(1, num_passes):
        got_ws = adapter.workspace_entry(p, anchor, m_prev, row_exact=(rows > 1))
        want_ws = _ref_workspace_entry(adapter, p, anchor, m_prev)
        mx.eval(got_ws, want_ws)
        assert mx.array_equal(got_ws, want_ws).item(), (
            f"workspace_entry diff: {float(mx.max(mx.abs(got_ws.astype(mx.float32) - want_ws.astype(mx.float32))).item())}"
        )

        z_all = adapter.prepare_pass_mixers(p, m_prev, row_exact=(rows > 1))
        assert z_all is not None
        for lid in mixer_layers:
            for write in (None, (branch, gate)):
                got_m = adapter.apply_prepared_mixer(
                    p, lid, h, m_prev, z_all, row_exact=(rows > 1), write=write
                )
                want_m = _ref_mixer(adapter, p, lid, h, m_prev, write=write)
                mx.eval(got_m, want_m)
                assert mx.array_equal(got_m, want_m).item(), (
                    f"mixer diff (delta_rms_match={delta_rms_match}, write={write is not None}): "
                    f"{float(mx.max(mx.abs(got_m.astype(mx.float32) - want_m.astype(mx.float32))).item())}"
                )


def _tiny_loop_model(
    hidden=128,
    dtype=mx.bfloat16,
    *,
    head_dim=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=64,
    partial_rotary_factor=1.0,
    mrope_section=None,
):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    text = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=hidden,
        num_hidden_layers=8,
        num_attention_heads=num_attention_heads,
        head_dim=head_dim,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        shared_expert_intermediate_size=hidden,
        moe_intermediate_size=moe_intermediate_size,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=128,
        hc_count=4,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=2,
        mtp_num_hidden_layers=0,
        tie_word_embeddings=True,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": mrope_section or [4, 3, 3],
            "rope_theta": 10_000,
            "partial_rotary_factor": partial_rotary_factor,
        },
    )
    model = LanguageModel(
        text, ModelConfig(text_config=text, vision_config=None, model_type="qwen4_exp")
    )
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def _write_sidecar(
    tmp_path: Path,
    model,
    *,
    num_passes: int,
    mixer_layers: list[int],
    s_hat_mode: str,
    delta_rms_match: bool,
    with_loras: bool,
    dtype=mx.bfloat16,
):
    hc = model.model.args.hc_count
    d = model.model.args.hidden_size
    k = hc * d
    rank = 128
    meta = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": num_passes,
        "core_start": 2,
        "core_end": 6,
        "hc_count": hc,
        "hidden_size": d,
        "mixer_layers": mixer_layers,
        "mixer_source": "core_exit",
        "s_hat_mode": s_hat_mode,
        "delta_rms_match": delta_rms_match,
        "loop_cd_omega": 0.08,
        "loop_cd_ref": "first",
    }
    mx.random.seed(999)
    w = {
        "workspace_entry.norm_s.weight": (mx.random.normal((hc, d)) * 0.1).astype(mx.float32),
        "workspace_entry.norm_a.weight": (mx.random.normal((hc, d)) * 0.1).astype(mx.float32),
        "workspace_entry.entry_a_t": (mx.random.normal((2 * k, rank)) * 0.02).astype(dtype),
        "workspace_entry.entry_b_t": (mx.random.normal((rank, k)) * 0.02).astype(dtype),
    }
    for p in range(1, num_passes):
        w[f"pass.{p}.workspace_entry.gs_tanh"] = (mx.random.normal((hc, d)) * 0.1).astype(mx.float32)
        w[f"pass.{p}.workspace_entry.gm"] = (mx.random.normal((hc, d)) * 0.1).astype(mx.float32)
    for lid in mixer_layers:
        w[f"mixer.{lid}.norm.weight"] = (mx.random.normal((hc, d)) * 0.1).astype(mx.float32)
        w[f"mixer.{lid}.mix_a_t"] = (mx.random.normal((k, rank)) * 0.02).astype(dtype)
        w[f"mixer.{lid}.mix_b_t"] = (mx.random.normal((rank, k)) * 0.02).astype(dtype)
        for p in range(1, num_passes):
            w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = (
                1.0 + mx.random.normal((hc, d)) * 0.05
            ).astype(mx.float32)
            w[f"pass.{p}.mixer.{lid}.gamma"] = (mx.random.normal((hc, d)) * 0.1).astype(mx.float32)

    if with_loras:
        for lid in range(2, 8):
            layer = model.model.layers[lid]
            prefixes = (
                [f"pass.{p}.layers.{lid}" for p in range(1, num_passes)]
                if lid < 6
                else [f"coda.layers.{lid}"]
            )
            for pfx in prefixes:
                if layer.is_linear:
                    sites = [
                        ("linear_attn.in_proj_qkv", d, layer.linear_attn.conv_dim),
                        ("linear_attn.in_proj_z", d, layer.linear_attn.value_dim),
                        ("linear_attn.in_proj_b", d, layer.linear_attn.num_v_heads),
                        ("linear_attn.in_proj_a", d, layer.linear_attn.num_v_heads),
                        ("linear_attn.out_proj", layer.linear_attn.value_dim, d),
                    ]
                else:
                    sites = [
                        ("self_attn.q_proj", d, layer.self_attn.q_proj.weight.shape[0]),
                        ("self_attn.k_proj", d, layer.self_attn.k_proj.weight.shape[0]),
                        ("self_attn.v_proj", d, layer.self_attn.v_proj.weight.shape[0]),
                        ("self_attn.o_proj", layer.self_attn.o_proj.weight.shape[1], d),
                    ]
                sites += [
                    ("mlp.gate.lora_proj", d, layer.mlp.gate.weight.shape[0]),
                    ("mlp.shared_expert.gate_proj", d, layer.mlp.shared_expert.gate_proj.weight.shape[0]),
                    ("mlp.shared_expert.up_proj", d, layer.mlp.shared_expert.up_proj.weight.shape[0]),
                    ("mlp.shared_expert.down_proj", layer.mlp.shared_expert.down_proj.weight.shape[1], d),
                ]
                for sub, in_d, out_d in sites:
                    w[f"{pfx}.{sub}.a_t"] = (mx.random.normal((in_d, 16)) * 0.02).astype(dtype)
                    w[f"{pfx}.{sub}.b_eff_t"] = (mx.random.normal((16, out_d)) * 0.02).astype(dtype)

    mx.eval(list(w.values()))
    (tmp_path / "loop_adapter_mlx.json").write_text(json.dumps(meta))
    mx.save_safetensors(str(tmp_path / "loop_adapter_mlx.safetensors"), w)


@pytest.mark.parametrize(
    "num_passes,mixer_layers,s_hat_mode,delta_rms_match,with_loras",
    [
        (2, [2, 3, 4, 5], "mul_ref_rms", False, True),  # 180B T=2 with LoRAs
        (3, [3, 5], "rms_match", True, False),  # 35B T=3 sparse 0-LoRA
    ],
)
def test_unwrapped_looped_model_matches_wrapped_reference_bit_exact(
    tmp_path, num_passes, mixer_layers, s_hat_mode, delta_rms_match, with_loras
):
    """End-to-end Looped forward with unwrapped LoRA + Metal kernels matches #6017 wrapped reference."""
    qwen4_language, qwen4_loop, _ = _qwen4_mods()
    mx.random.seed(7)
    m_fast = _tiny_loop_model(hidden=128, dtype=mx.bfloat16)
    mx.random.seed(7)
    m_ref = _tiny_loop_model(hidden=128, dtype=mx.bfloat16)

    _write_sidecar(
        tmp_path,
        m_fast,
        num_passes=num_passes,
        mixer_layers=mixer_layers,
        s_hat_mode=s_hat_mode,
        delta_rms_match=delta_rms_match,
        with_loras=with_loras,
        dtype=mx.bfloat16,
    )

    # Fast path: unwrapped attach_loop + Metal sidecar + defer_write=True
    m_fast.model.attach_loop(tmp_path)
    if with_loras:
        # Projections stay bare nn.Linear (not wrapped in _LoopLoraProj)
        assert type(m_fast.model.layers[2].linear_attn.in_proj_qkv) is nn.Linear
        assert type(m_fast.model.layers[3].self_attn.q_proj) is nn.Linear
        assert type(m_fast.model.layers[2].mlp.gate) is nn.Linear
        assert hasattr(m_fast.model.layers[2].linear_attn, "_get_loop_lora")
        assert hasattr(m_fast.model.layers[3].self_attn, "_get_loop_lora")
        assert hasattr(m_fast.model.layers[2].mlp, "_get_loop_lora")

    # Reference path: classic #6017 _LoopLoraProj wrapping + pure MLX sidecar
    loop_ref = qwen4_loop.LoopAdapter.from_dir(tmp_path)
    loop_ref._fast_mixer_ready = False
    loop_ref._fast_ws_ready = False
    for kind in ("core", "coda"):
        for lid, subs in loop_ref.lora_sites(kind).items():
            layer = m_ref.model.layers[lid]
            for sub in sorted(subs):
                parent, leaf = qwen4_language._loop_lora_target(layer, sub)
                base = getattr(parent, leaf)
                setattr(parent, leaf, qwen4_language._LoopLoraProj(base, loop_ref, kind, lid, sub))
    m_ref.model.loop = loop_ref

    c_fast = m_fast.make_cache()
    c_ref = m_ref.make_cache()
    for tok in (1, 2, 3, 4, 5, 6):
        step = mx.array([[tok]], dtype=mx.int32)
        s_fast = m_fast(step, cache=c_fast).logits
        s_ref = m_ref(step, cache=c_ref).logits
        mx.eval(s_fast, s_ref)
        assert mx.array_equal(s_fast, s_ref).item(), (
            f"decode S=1 tok={tok} diff={float(mx.max(mx.abs(s_fast.astype(mx.float32) - s_ref.astype(mx.float32))).item())}"
        )

    long_prompt = mx.array([list(range(1, 18))], dtype=mx.int32)
    lp_fast = m_fast(long_prompt, cache=m_fast.make_cache()).logits
    lp_ref = m_ref(long_prompt, cache=m_ref.make_cache()).logits
    mx.eval(lp_fast, lp_ref)
    assert mx.array_equal(lp_fast, lp_ref).item(), (
        f"prefill S=17 diff={float(mx.max(mx.abs(lp_fast.astype(mx.float32) - lp_ref.astype(mx.float32))).item())}"
    )


def test_stock_non_looped_model_unaffected():
    """Stock (non-looped) Qwen4ExpModel keeps loop=None and zero LoRA hooks."""
    mx.random.seed(11)
    model = _tiny_loop_model(hidden=128, dtype=mx.bfloat16)
    assert model.model.loop is None
    for layer in model.model.layers:
        assert not hasattr(layer.mlp, "_get_loop_lora")
        if layer.is_linear:
            assert not hasattr(layer.linear_attn, "_get_loop_lora")
        else:
            assert not hasattr(layer.self_attn, "_get_loop_lora")
    out = model(mx.array([[1, 2, 3]], dtype=mx.int32), cache=model.make_cache()).logits
    mx.eval(out)
    assert out.shape == (1, 3, 128)


@pytest.mark.parametrize(
    "num_passes,mixer_layers,s_hat_mode,delta_rms_match,with_loras",
    [
        (2, [2, 3, 4, 5], "mul_ref_rms", False, True),
        (3, [3, 5], "rms_match", True, False),
    ],
)
def test_quantized_patched_superkernels_engaged_and_bit_exact(
    tmp_path, num_passes, mixer_layers, s_hat_mode, delta_rms_match, with_loras
):
    """With all oMLX patches active on a Q4 model, super-kernels stay engaged and match #6017."""
    qwen4_language, qwen4_loop, _ = _qwen4_mods()
    from omlx.patches.qwen35_gdn_prework import (
        _qwen4_decode_plan,
        apply_qwen35_gdn_prework_patch,
    )
    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion
    from omlx.patches.qwen35_moe_routed_decode import (
        _build_plan,
        apply_qwen35_moe_routed_decode_patch,
    )
    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch

    apply_qwen35_gdn_prework_patch()
    apply_qwen35_moe_router_patch()
    apply_qwen35_moe_routed_decode_patch()

    mx.random.seed(7)
    kw = dict(
        hidden=512,
        dtype=mx.bfloat16,
        head_dim=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=64,
        num_experts_per_tok=8,
        moe_intermediate_size=128,
        partial_rotary_factor=0.25,
        mrope_section=[11, 11, 10],
    )
    m_fast = _tiny_loop_model(**kw)
    mx.random.seed(7)
    m_ref = _tiny_loop_model(**kw)

    _write_sidecar(
        tmp_path,
        m_fast,
        num_passes=num_passes,
        mixer_layers=mixer_layers,
        s_hat_mode=s_hat_mode,
        delta_rms_match=delta_rms_match,
        with_loras=with_loras,
        dtype=mx.bfloat16,
    )
    # Match real Qwen4 checkpoints: keep router gate in BF16 and quantize projections + experts.
    def _q_pred(path, module):
        return hasattr(module, "to_quantized") and not path.endswith(".mlp.gate")

    nn.quantize(m_fast, group_size=64, bits=4, class_predicate=_q_pred)
    nn.quantize(m_ref, group_size=64, bits=4, class_predicate=_q_pred)
    m_fast.eval()
    m_ref.eval()
    apply_qwen35_moe_gate_up_fusion(m_fast)
    apply_qwen35_moe_gate_up_fusion(m_ref)
    mx.eval(m_fast.parameters(), m_ref.parameters())

    m_fast.model.attach_loop(tmp_path)

    loop_ref = qwen4_loop.LoopAdapter.from_dir(tmp_path)
    loop_ref._fast_mixer_ready = False
    loop_ref._fast_ws_ready = False
    for kind in ("core", "coda"):
        for lid, subs in loop_ref.lora_sites(kind).items():
            layer = m_ref.model.layers[lid]
            for sub in sorted(subs):
                parent, leaf = qwen4_language._loop_lora_target(layer, sub)
                base = getattr(parent, leaf)
                setattr(parent, leaf, qwen4_language._LoopLoraProj(base, loop_ref, kind, lid, sub))
    m_ref.model.loop = loop_ref

    c_fast, c_ref = m_fast.make_cache(), m_ref.make_cache()
    for tok in (1, 2, 3, 6):
        step = mx.array([[tok]], dtype=mx.int32)
        s_fast = m_fast(step, cache=c_fast).logits
        s_ref = m_ref(step, cache=c_ref).logits
        mx.eval(s_fast, s_ref)
        assert mx.array_equal(s_fast, s_ref).item(), (
            f"patched Q4 decode S=1 tok={tok} diff={float(mx.max(mx.abs(s_fast.astype(mx.float32) - s_ref.astype(mx.float32))).item())}"
        )

    long_prompt = mx.array([list(range(1, 18))], dtype=mx.int32)
    lp_fast = m_fast(long_prompt, cache=m_fast.make_cache()).logits
    lp_ref = m_ref(long_prompt, cache=m_ref.make_cache()).logits
    mx.eval(lp_fast, lp_ref)
    assert mx.array_equal(lp_fast, lp_ref).item(), (
        f"patched Q4 prefill S=17 diff={float(mx.max(mx.abs(lp_fast.astype(mx.float32) - lp_ref.astype(mx.float32))).item())}"
    )

    # Confirm super-kernels engaged on core layers (GDN decode plan, QSA fused QKV, MoE routed plan)
    l_gdn = m_fast.model.layers[2]
    l_qsa = m_fast.model.layers[3]
    probe_x = mx.zeros((1, 1, 512), dtype=mx.bfloat16)
    assert _qwen4_decode_plan(l_gdn.linear_attn) is not None
    assert l_qsa.self_attn._fused_projections_ready(probe_x, None) is True
    plan_fast = _build_plan(l_gdn.mlp)
    assert plan_fast is not None
    assert plan_fast.fold is True
    assert bool(plan_fast.shared_gate_up_operands)
    assert plan_fast.router_logits is not None
    if with_loras:
        # Classic #6017 wrapping kicked GDN/QSA off super-kernels and disabled shared+router fusion:
        assert _qwen4_decode_plan(m_ref.model.layers[2].linear_attn) is None
        assert m_ref.model.layers[3].self_attn._fused_projections_ready(probe_x, None) is False
        plan_ref = _build_plan(m_ref.model.layers[2].mlp)
        assert plan_ref is not None
        assert plan_ref.fold is False
        assert not plan_ref.shared_gate_up_operands
        assert plan_ref.router_logits is None


def test_loop_qsa_lora_left_padded_decode_parity(tmp_path):
    """Unwrapped LoRA QSA attention handles 'left_padded_decode' bit-identically to B=1 decode."""
    from omlx.patches.qwen35_padded_row_attention import (
        apply_qwen35_padded_row_attention_patch,
    )

    apply_qwen35_padded_row_attention_patch()
    qwen4_language, _, _ = _qwen4_mods()
    mx.random.seed(23)
    model = _tiny_loop_model(hidden=128, dtype=mx.bfloat16)
    _write_sidecar(
        tmp_path,
        model,
        num_passes=2,
        mixer_layers=[2, 3, 4, 5],
        s_hat_mode="mul_ref_rms",
        delta_rms_match=False,
        with_loras=True,
        dtype=mx.bfloat16,
    )
    model.model.attach_loop(tmp_path)
    attn = model.model.layers[3].self_attn
    assert hasattr(attn, "_get_loop_lora")

    # Prefill two rows of different lengths (5 and 3) into single caches and a merged BatchQSAKVCache.
    x0_pre = mx.random.normal((1, 5, 128)).astype(mx.bfloat16)
    x1_pre = mx.random.normal((1, 3, 128)).astype(mx.bfloat16)
    x0_step = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    x1_step = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    mx.eval(x0_pre, x1_pre, x0_step, x1_step)

    c0, c1 = qwen4_language.QSAKVCache(), qwen4_language.QSAKVCache()
    token = qwen4_language._LOOP_LORA_SCOPE.set(("core", 1))
    try:
        mx.eval(attn(x0_pre, mask="causal", cache=c0))
        mx.eval(attn(x1_pre, mask="causal", cache=c1))
        batch_cache = qwen4_language.BatchQSAKVCache.merge([c0, c1])
        c0_ref, c1_ref = qwen4_language.QSAKVCache(), qwen4_language.QSAKVCache()
        mx.eval(attn(x0_pre, mask="causal", cache=c0_ref))
        mx.eval(attn(x1_pre, mask="causal", cache=c1_ref))

        y0_ref = attn(x0_step, mask=None, cache=c0_ref)
        y1_ref = attn(x1_step, mask=None, cache=c1_ref)

        x_batched = mx.concatenate([x0_step, x1_step], axis=0)
        mask = qwen4_language._create_qwen3_5_attention_mask(x_batched, batch_cache)
        assert mask == "left_padded_decode"
        y_batched = attn(x_batched, mask=mask, cache=batch_cache)
        mx.eval(y0_ref, y1_ref, y_batched)
    finally:
        qwen4_language._LOOP_LORA_SCOPE.reset(token)

    assert mx.array_equal(y_batched[0:1], y0_ref).item()
    assert mx.array_equal(y_batched[1:2], y1_ref).item()


def test_loop_qsa_lora_target_verify_row_exact_parity(tmp_path):
    """Unwrapped LoRA QSA target_verify (length > 1) matches serial S=1 decode bit-for-bit."""
    from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

    qwen4_language, _, _ = _qwen4_mods()
    mx.random.seed(29)
    model = _tiny_loop_model(hidden=128, dtype=mx.bfloat16)
    _write_sidecar(
        tmp_path,
        model,
        num_passes=2,
        mixer_layers=[2, 3, 4, 5],
        s_hat_mode="mul_ref_rms",
        delta_rms_match=False,
        with_loras=True,
        dtype=mx.bfloat16,
    )
    model.model.attach_loop(tmp_path)
    attn = model.model.layers[3].self_attn

    x_pre = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    x_win = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    mx.eval(x_pre, x_win)

    c_ser, c_ver = qwen4_language.QSAKVCache(), qwen4_language.QSAKVCache()
    token = qwen4_language._LOOP_LORA_SCOPE.set(("core", 1))
    try:
        mx.eval(attn(x_pre, mask="causal", cache=c_ser))
        mx.eval(attn(x_pre, mask="causal", cache=c_ver))

        ser_outs = []
        for idx in range(x_win.shape[1]):
            o = attn(x_win[:, idx : idx + 1], mask=None, cache=c_ser)
            mx.eval(o)
            ser_outs.append(o)
        y_ser = mx.concatenate(ser_outs, axis=1)

        set_verify_qmm_armed(True, row_exact=True)
        try:
            y_ver = attn(x_win, mask="causal", cache=c_ver, target_verify=True)
            mx.eval(y_ver)
        finally:
            set_verify_qmm_armed(False)
    finally:
        qwen4_language._LOOP_LORA_SCOPE.reset(token)

    assert mx.array_equal(y_ver, y_ser).item()
