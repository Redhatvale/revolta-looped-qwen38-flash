"""Verify TP=4 LoRA sharding + plugin registration against exact TP=1 math."""
from __future__ import annotations

import types
import torch
from torch import nn

import vllm_looped_qwen38
from vllm_looped_qwen38 import register
from vllm_looped_qwen38.layers import SlicedLoRALinear
from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
    _plan_qwen4_layer_loras,
    build_qwen4_exp_classes,
)
import vllm_looped_qwen38.modeling_looped_qwen4_exp as mod4


class MockLinear(nn.Module):
    def __init__(self, in_f, out_f, *, is_row=False, reduce_results=True, disable_tp=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_f, in_f))
        if is_row:
            self.input_size_per_partition = in_f
            self.output_size = out_f
            self.reduce_results = reduce_results
            self.disable_tp = disable_tp
        else:
            self.input_size = in_f
            self.output_size_per_partition = out_f
            self.disable_tp = disable_tp

    def forward(self, x):
        return (x @ self.weight.t(), None)


def make_dummy_config():
    return types.SimpleNamespace(
        hidden_size=2560,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        num_experts=512,
        shared_expert_intermediate_size=640,
    )


def make_tensors(cfg):
    torch.manual_seed(42)
    r = 16
    H = cfg.hidden_size
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim  # 2048
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim  # 6144
    qkv_dim = 2 * key_dim + val_dim  # 10240
    num_v = cfg.linear_num_value_heads  # 48
    q_dim = cfg.num_attention_heads * cfg.head_dim * 2  # 12288
    kv_dim = cfg.num_key_value_heads * cfg.head_dim  # 512
    o_in = cfg.num_attention_heads * cfg.head_dim  # 6144
    se = cfg.shared_expert_intermediate_size  # 640

    specs = {
        "linear_attn.in_proj_qkv": (qkv_dim, H),
        "linear_attn.in_proj_z": (val_dim, H),
        "linear_attn.in_proj_b": (num_v, H),
        "linear_attn.in_proj_a": (num_v, H),
        "linear_attn.out_proj": (H, val_dim),
        "self_attn.q_proj": (q_dim, H),
        "self_attn.k_proj": (kv_dim, H),
        "self_attn.v_proj": (kv_dim, H),
        "self_attn.o_proj": (H, o_in),
        "mlp.gate": (cfg.num_experts, H),
        "mlp.shared_expert.gate_proj": (se, H),
        "mlp.shared_expert.up_proj": (se, H),
        "mlp.shared_expert.down_proj": (H, se),
    }
    t = {}
    for k, (out_d, in_d) in specs.items():
        t[f"p.{k}.lora_a"] = torch.randn(r, in_d) * 0.05
        t[f"p.{k}.lora_b"] = torch.randn(out_d, r) * 0.05
    return t


def build_mock_layer(cfg, layer_type, tp_size):
    H = cfg.hidden_size
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    num_v = cfg.linear_num_value_heads
    q_dim = cfg.num_attention_heads * cfg.head_dim * 2
    l_kv = max(1, cfg.num_key_value_heads // tp_size) * cfg.head_dim
    o_in = cfg.num_attention_heads * cfg.head_dim
    se = cfg.shared_expert_intermediate_size

    layer = nn.Module()
    layer.layer_type = layer_type
    if layer_type == "linear_attention":
        la = nn.Module()
        la.gqa_interleaved_layout = False
        la.disable_tp_for_ba_proj = False
        la.in_proj_qkvz = MockLinear(H, (2 * key_dim + 2 * val_dim) // tp_size)
        la.in_proj_ba = MockLinear(H, (2 * num_v) // tp_size)
        la.out_proj = MockLinear(val_dim // tp_size, H, is_row=True, reduce_results=False)
        layer.linear_attn = la
    else:
        sa = nn.Module()
        sa.qkv_proj = MockLinear(H, q_dim // tp_size + 2 * l_kv)
        sa.o_proj = MockLinear(o_in // tp_size, H, is_row=True, reduce_results=False)
        layer.self_attn = sa
    mlp = nn.Module()
    mlp.gate = MockLinear(H, cfg.num_experts)
    se_mod = nn.Module()
    se_mod.gate_up_proj = MockLinear(H, (2 * se) // tp_size)
    se_mod.down_proj = MockLinear(se // tp_size, H, is_row=True, reduce_results=False)
    mlp.shared_expert = se_mod
    layer.mlp = mlp
    return layer


def test_tp4_exact_equivalence():
    cfg = make_dummy_config()
    tensors = make_tensors(cfg)
    tp_size = 4
    x_h = torch.randn(3, cfg.hidden_size)
    x_v = torch.randn(3, 6144)
    x_se = torch.randn(3, 640)

    for layer_type in ("linear_attention", "full_attention"):
        # Reference TP=1
        mod4.get_tensor_model_parallel_world_size = lambda: 1
        mod4.get_tensor_model_parallel_rank = lambda: 0
        ref = build_mock_layer(cfg, layer_type, 1)
        _, commits = _plan_qwen4_layer_loras(
            ref, tensors, key_prefix="p", lora_alpha=32.0,
            p_idx=None, rem_idx=None, per_pass=False, fp32_eval=True,
            dtype=torch.float32, device=torch.device("cpu"), config=cfg,
        )
        for fn in commits:
            fn()

        # TP=4 across 4 ranks
        shards = []
        for r in range(tp_size):
            mod4.get_tensor_model_parallel_world_size = lambda: tp_size
            mod4.get_tensor_model_parallel_rank = lambda r=r: r
            sh = build_mock_layer(cfg, layer_type, tp_size)
            _, commits = _plan_qwen4_layer_loras(
                sh, tensors, key_prefix="p", lora_alpha=32.0,
                p_idx=None, rem_idx=None, per_pass=False, fp32_eval=True,
                dtype=torch.float32, device=torch.device("cpu"), config=cfg,
            )
            for fn in commits:
                fn()
            shards.append(sh)

        if layer_type == "linear_attention":
            ref_qkvz, _ = ref.linear_attn.in_proj_qkvz(x_h)
            ref_q, ref_k, ref_v, ref_z = ref_qkvz.split([2048, 2048, 6144, 6144], dim=-1)
            sh_qs, sh_ks, sh_vs, sh_zs = [], [], [], []
            for sh in shards:
                o, _ = sh.linear_attn.in_proj_qkvz(x_h)
                q, k, v, z = o.split([512, 512, 1536, 1536], dim=-1)
                sh_qs.append(q); sh_ks.append(k); sh_vs.append(v); sh_zs.append(z)
            assert torch.allclose(torch.cat(sh_qs, -1), ref_q, atol=1e-5)
            assert torch.allclose(torch.cat(sh_ks, -1), ref_k, atol=1e-5)
            assert torch.allclose(torch.cat(sh_vs, -1), ref_v, atol=1e-5)
            assert torch.allclose(torch.cat(sh_zs, -1), ref_z, atol=1e-5)

            ref_ba, _ = ref.linear_attn.in_proj_ba(x_h)
            ref_b, ref_a = ref_ba.split([48, 48], dim=-1)
            sh_bs, sh_as = [], []
            for sh in shards:
                o, _ = sh.linear_attn.in_proj_ba(x_h)
                b, a = o.split([12, 12], dim=-1)
                sh_bs.append(b); sh_as.append(a)
            assert torch.allclose(torch.cat(sh_bs, -1), ref_b, atol=1e-5)
            assert torch.allclose(torch.cat(sh_as, -1), ref_a, atol=1e-5)

            ref_out, _ = ref.linear_attn.out_proj(x_v)
            sh_out = sum(
                sh.linear_attn.out_proj(x_v[:, r * 1536 : (r + 1) * 1536])[0]
                for r, sh in enumerate(shards)
            )
            assert torch.allclose(sh_out, ref_out, atol=1e-5)
        else:
            ref_qkv, _ = ref.self_attn.qkv_proj(x_h)
            ref_q, ref_k, ref_v = ref_qkv.split([12288, 512, 512], dim=-1)
            sh_qs = []
            for r, sh in enumerate(shards):
                o, _ = sh.self_attn.qkv_proj(x_h)
                q, k, v = o.split([3072, 256, 256], dim=-1)
                sh_qs.append(q)
                kv_r = r // 2  # num_kv_heads=2, tp=4 -> replicas=2
                assert torch.allclose(k, ref_k[:, kv_r * 256 : (kv_r + 1) * 256], atol=1e-5)
                assert torch.allclose(v, ref_v[:, kv_r * 256 : (kv_r + 1) * 256], atol=1e-5)
            assert torch.allclose(torch.cat(sh_qs, -1), ref_q, atol=1e-5)

            ref_o, _ = ref.self_attn.o_proj(x_v)
            sh_o = sum(
                sh.self_attn.o_proj(x_v[:, r * 1536 : (r + 1) * 1536])[0]
                for r, sh in enumerate(shards)
            )
            assert torch.allclose(sh_o, ref_o, atol=1e-5)

        # Shared expert gate_up + down_proj
        ref_gu, _ = ref.mlp.shared_expert.gate_up_proj(x_h)
        ref_g, ref_u = ref_gu.split([640, 640], dim=-1)
        sh_gs, sh_us = [], []
        for sh in shards:
            o, _ = sh.mlp.shared_expert.gate_up_proj(x_h)
            g, u = o.split([160, 160], dim=-1)
            sh_gs.append(g); sh_us.append(u)
        assert torch.allclose(torch.cat(sh_gs, -1), ref_g, atol=1e-5)
        assert torch.allclose(torch.cat(sh_us, -1), ref_u, atol=1e-5)

        ref_d, _ = ref.mlp.shared_expert.down_proj(x_se)
        sh_d = sum(
            sh.mlp.shared_expert.down_proj(x_se[:, r * 160 : (r + 1) * 160])[0]
            for r, sh in enumerate(shards)
        )
        assert torch.allclose(sh_d, ref_d, atol=1e-5)

        # Verify forward_fused_silu_and_mul is blocked
        assert getattr(shards[0].mlp.shared_expert.gate_up_proj, "forward_fused_silu_and_mul", None) is None

    print("ALL TP=4 EQUIVALENCE TESTS PASSED (atol=1e-5)!")


if __name__ == "__main__":
    register()
    m_cls, c_cls, cg_cls = build_qwen4_exp_classes()
    print("Registered & built classes:", m_cls.__name__, c_cls.__name__, cg_cls.__name__)
    test_tp4_exact_equivalence()
