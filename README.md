# `revolta-looped-qwen38-flash` — Native TP4 Recurrent-Depth Plugin for Qwen3.8-Flash on ReVolta

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Engine: ReVolta](https://img.shields.io/badge/Engine-ReVolta%20SM70-blue.svg)](https://github.com/Leonccaa/ReVolta)
[![Hardware: 4x V100-SXM2](https://img.shields.io/badge/Tested-4%C3%97%20V100--SXM2%20NVLink-cyan.svg)](#verified-benchmarks-4x-v100-sxm2-32gb)
[![TP4 + DCP2 + MTP](https://img.shields.io/badge/Parallelism-TP4%20%2B%20DCP2%20%2B%20MTP--5-amber.svg)](#how-it-works-technical-deep-dive)
[![Speed: 121 tok/s @ T=2](https://img.shields.io/badge/Looped%20T%3D2%20%2B%20MTP--5-121.1%20tok%2Fs-purple.svg)](#verified-benchmarks-4x-v100-sxm2-32gb)
[![Commercial Use](https://img.shields.io/badge/Commercial%20Use-Permitted%20(MIT)-brightgreen.svg)](#commercial-use--licensing)

A **zero-fork `vllm.general_plugins` package** that brings **Recurrent Depth (Looping)** from [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) to **[ReVolta](https://github.com/Leonccaa/ReVolta)** (`@Leonccaa/ReVolta`, SM70 / NVIDIA V100) with **native multi-GPU Tensor Parallelism (`TP4`), Decode Context Parallelism (`DCP2`), AWQ-g32 512-expert sharing, MTP speculative decoding, and full CUDA Graphs**.

Instead of dropping from `TP4` to `TP=1 + CPU RAM expert offloading` (~8 tok/s), this plugin keeps **100% of your 4× V100-SXM2 NVLink 2.0 mesh bandwidth**, delivering **90–105 tok/s at `T=2`** with **+0 GiB extra weight VRAM** and **zero MTP acceptance loss**.

---

<p align="center">
  <img src="assets/architecture.svg" alt="Looped Qwen3.8-Flash-Next TP4 + DCP2 + MTP Architecture on ReVolta" width="100%"/>
</p>

---

## Why This Exists

The upstream `vllm_looped_qwen38` plugin enforces `tensor_parallel_size == 1`, which works on a single 141 GB H200 but prevents running the 125B `Qwen3.8-Flash-Next` model across 4× 32 GB V100-SXM2 GPUs under **ReVolta** without losing NVLink TP4 speed.

This repository extends `vllm_looped_qwen38` with **six ReVolta-native engineering upgrades** — zero changes to ReVolta's core codebase required:

1. **Exact TP4 LoRA Sharding (`modeling_looped_qwen4_exp.py` + `layers.py`)**
   * **GDN (`in_proj_qkvz`, `in_proj_ba`):** Splits `in_proj_qkv` (`[Q | K | V]`) per logical head group before slicing by `tp_rank`, matching `MergedColumnParallelLinear(output_sizes=[key_dim, key_dim, val_dim, val_dim])` bit-for-bit.
   * **QSA (`qkv_proj`):** Handles replicated KV heads (`num_key_value_heads=2 < tp_size=4`, `kv_rank = tp_rank // num_kv_head_replicas`).
   * **Row-Parallel LoRAs (`o_proj`, `out_proj`, `shared_expert.down_proj`):** Slices `A` along the input partition. When ReVolta's `VLLM_SM70_NVLINK_HC=1` defers TP reduction (`reduce_results=False`), the local LoRA partial adds directly into `HCTensorParallelPartial` with **zero extra all-reduce**. When `reduce_results=True`, it all-reduces only the rank-16 bottleneck `[T, 16]` (160× smaller than `[T, 2560]`).
   * **Fused Fastpath Guard:** Blocks `forward_fused_silu_and_mul` proxy passthrough on `SlicedLoRALinear` so `shared_expert.gate_up_proj` LoRAs are never silently bypassed.
2. **Zero-VRAM AWQ 512-Expert Sharing + `awq_coverage` Compatibility**
   * Extra-pass layers keep distinct `FusedMoE` + `MoERunner` shells (so pass-specific `mlp.gate` and `mlp.shared_expert` LoRAs stay completely isolated from pass 0) while sharing all 512 AWQ int4 routed-expert tensors by reference (`+0 GiB` VRAM).
   * `_SharedMoEPostLoadHook(QuantizeMethodBase)` keeps ReVolta's `awq_checkpoint_coverage` happy and syncs post-load SM70 AWQ workspace attributes (`sm70_int4_zero_workspace_bytes`, etc.) automatically after pass-0 processing.
3. **Unique Virtual Layer IDs (`48..63`) for Hybrid QSA + GDN KV Caches**
   * ReVolta's CSA+linear KV cache manager groups `main-KV`, `compressed`, and `compressor-state` by integer layer index. Assigning unique virtual layer indices (`48..63` for pass 1) gives every looped pass cleanly isolated QSA, QSAIndexer, and GDN state caches.
4. **Full DCP2 & MTP-5 Speculative Decoding Integration**
   * Passes ReVolta's `dcp_local_indices_buffer`, `dcp_partial_output_buffer`, and `dcp_partial_lse_buffer` to extra-pass QSA layers.
   * Populates `self._mtp_hidden_buffer[:num_tokens]` with the pre-final-mixer `multi_hidden` tensor (`[T, 4×2560]`) so ReVolta's native MTP-5 drafter works out-of-the-box.
5. **Native ReVolta SM70 Profile Activation (`VLLM_LOOPED_OVERRIDE_QWEN4_EXP=1`)**
   * Opt-in registry override allows launching without `--hf-overrides`, keeping **100% of ReVolta's SM70 Qwen3.8 profile, MRv2, dynamic MTP, NVLink HC, and `FULL_AND_PIECEWISE` CUDA graphs** active. When unset, stock production serving is 100% untouched.
6. **SM70 V100 Performance & DFlash2 Bridges (`v0.5.0`)**
   * **FP16 Tensor Core Mixers (`VLLM_LOOPED_FP16_MIXER=1`):** Keeps RMSNorm + residual interpolation in FP32 while executing the heavy `[T, 10240] × [10240, 128]` low-rank GEMMs in `HCPreFoldedWorkspaceEntry` and `HCPreFoldedCrossPassMixer` on V100 FP16 Tensor Cores (`max diff = 0.000977`, 1 FP16 ULP).
   * **Fused-A, Zero-Clone `SlicedLoRALinear`:** Pre-concatenates `A` across multi-slice fused projections (`qkv_proj`, `in_proj_qkvz`, `in_proj_ba`, `gate_up_proj`) into **1 input GEMM** instead of 2–3, and eliminates `out.clone()` on contiguous full-width updates.
   * **SM70 `dual_moe_partials` across all 64 effective layers** + **DFlash2 hidden-state bridges** (`dflash_bridges.layer_25 / 35 / 45`) wired into `aux_hidden_states` for DFlash2 speculative decoding.
   * Includes `tests/test_tp4_sharding.py`, verifying every sharded projection against the exact `TP=1` reference to `atol=1e-5`.

---

## Verified Benchmarks (4× V100-SXM2 32GB, with MTP-5 Speculative Decoding)

Measured live on **4× NVIDIA Tesla V100-SXM2-32GB (NVLink 2.0 mesh)** running **[ReVolta](https://github.com/Leonccaa/ReVolta) `v0.2.0rc15.post1`**, `Qwen3.8-Flash-Next-Uncensored-AWQ-g32`, **262K native context**, **`TP4 + DCP2 + MTP-5 + FULL_AND_PIECEWISE CUDA Graphs`**:

| Metric (all runs **with MTP-5 active**) | Stock `T=1` (MTP-5) | Looped `T=2` `v0.4.0` (MTP-5) | Looped `T=2` `v0.5.0` Opt (MTP-5) |
|---|---|---|---|
| **Model VRAM / GPU** | ~21.9 GiB | 21.92 GiB (+0 GiB) | **21.92 GiB (+0 GiB)** |
| **Available GPU KV Cache** | 262K native | 756,394 tok (`4.86 GiB`) | **756,394 tok (262K native)** |
| **EN Coding (`en_code_async`, Python)** | — | — | **`121.1 tok/s`** (TTFT `0.24s`) |
| **RO Coding (`code_algo`, Python)** | 1024 tok (cap), `170.5 tok/s` | 916 tok, `104.7 tok/s` | **980 tok, `101.9 tok/s`** |
| **RO Technical (`romanian_tech`)** | 768 tok (cap), `133.5 tok/s` | 664 tok, `66.8 tok/s` | **607 tok, `73.9 tok/s` (+10.6%)** |
| **RO Logic / Math (`logic_math`)** | 793 tok, `165.9 tok/s` | 547 tok, `90.5 tok/s` | **556 tok, `95.7 tok/s` (+5.7%)** |
| **MTP-5 Acceptance Rate** | `55.1%` (`3.03` tok/step) | `55.9%` (`3.09` tok/step) | **`59.6%` (`3.29` tok/step)** |

> **Key takeaway:** With `v0.5.0` optimizations and **MTP-5 enabled**, Looped `T=2` achieves up to **`121.1 tok/s`** on English Python coding (`59.6%` MTP-5 acceptance = `3.29` tokens/step) while reducing output verbosity by **10–31%** at **262K native context** on 4× V100-SXM2.

---

## Quickstart

### 1. Install the Plugin into Your ReVolta Environment

```bash
git clone https://github.com/Redhatvale/revolta-looped-qwen38-flash.git
cd revolta-looped-qwen38-flash
/path/to/revolta/venv/bin/pip install --no-deps -e .
```

### 2. Download the 268 MB Looped Adapter

```bash
mkdir -p /mnt/nvme/revolta/looped-adapter
curl -L -o /mnt/nvme/revolta/looped-adapter/ckpt_final.safetensors \
  https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/resolve/main/ckpt_final.safetensors
curl -L -o /mnt/nvme/revolta/looped-adapter/ckpt_final.json \
  https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/raw/main/ckpt_final.json

# Verify SHA256:
# 021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602
sha256sum /mnt/nvme/revolta/looped-adapter/ckpt_final.safetensors
```

### 3. Run Unit Tests (Verify TP4 = TP1 Equivalence)

```bash
/path/to/revolta/venv/bin/python tests/test_tp4_sharding.py
# Expected: ALL TP=4 EQUIVALENCE TESTS PASSED (atol=1e-5)!
```

### 4. Serve on 4× V100-SXM2 (TP4 + DCP2 + MTP)

```bash
# Default: T=2 (64 effective layers), 262K native context
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/Qwen3.8-Flash-Next-AWQ-g32 \
VLLM_LOOPED_CKPT=/mnt/nvme/revolta/looped-adapter/ckpt_final.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
./scripts/serve_revolta_awq_looped.sh

# Optional: T=3 + LoopCD-Hidden (ω=0.15) for maximum reasoning depth
VLLM_LOOPED_NUM_PASSES=3 VLLM_LOOPED_CD_OMEGA=0.15 \
./scripts/serve_revolta_awq_looped.sh
```

### 5. Run A/B Benchmark

```bash
python3 scripts/bench_ab.py looped_t2 bench_t2.json
```

---

## Configuration Reference

| Environment Variable | Default | Description |
|---|---|---|
| `VLLM_LOOPED_OVERRIDE_QWEN4_EXP` | `0` | Set to `1` to transparently map `Qwen4ExpForConditionalGeneration` / `Qwen4ExpForCausalLM` to the looped implementation, preserving ReVolta's native SM70 + MRv2 + MTP profile. Leave unset for stock serving. |
| `VLLM_LOOPED_CKPT` | *(required)* | Local path or `"org/repo:file.safetensors"` for the looped adapter checkpoint. |
| `VLLM_LOOPED_NUM_PASSES` | `2` | Number of recurrent passes `T` through layers `16..31` (`1` = stock identity, `2` = 64 effective layers, `3` = 80 effective layers). |
| `VLLM_LOOPED_CD_OMEGA` | `0.0` | `LoopCD-Hidden` extrapolation weight (`0.15` recommended when `T >= 3`). |
| `VLLM_LOOPED_CD_REF` | `prev` | Reference pass for `LoopCD-Hidden`: `"prev"` (`m_{T-2}`) or `"first"` (`m_0`). |
| `VLLM_LOOPED_CD_RMS_MATCH` | `1` | Per-token FP32 RMS matching (`1` or `0`). |
| `VLLM_LOOPED_FP16_MIXER` | `1` | Run `HCWorkspaceEntry` / `HCCrossPassMixer` / `DFlashBridge` low-rank GEMMs on FP16/BF16 Tensor Cores (`1`) or strict FP32 (`0`). |

---

## Repository Structure

```text
revolta-looped-qwen38-flash/
├── assets/
│   └── architecture.svg             # Full TP4 + DCP2 + MTP + Recurrent-Depth diagram
├── scripts/
│   ├── serve_revolta_awq_looped.sh  # Production-ready 4x V100 ReVolta launch script
│   └── bench_ab.py                  # Streaming A/B benchmark (tok/s, TTFT, MTP metrics)
├── tests/
│   └── test_tp4_sharding.py         # Exact TP4 vs TP1 mathematical equivalence tests
├── vllm_looped_qwen38/
│   ├── __init__.py                  # vllm.general_plugins entry point + ReVolta override
│   ├── layers.py                    # HCWorkspaceEntry, CrossPassMixer, TP-aware SlicedLoRALinear
│   ├── modeling_looped_qwen4_exp.py # Looped Qwen4Exp (TP4, DCP2, MTP, SM70, zero-VRAM AWQ MoE)
│   ├── modeling_looped_qwen3_5.py   # Looped Qwen3.8-27B support
│   ├── loop_guards.py               # LoopCD-Hidden, thinking masks, Riccati guards
│   ├── form_a_u1_quant.py           # U-1 lattice quantizer helper
│   └── worker_ext.py                # Hot-reload / runtime LoopCD worker extension
├── pyproject.toml
├── LICENSE                          # MIT License (commercial-friendly)
└── README.md
```

---

## Commercial Use & Licensing

This plugin code is released under the **MIT License** ([LICENSE](LICENSE)) — **free for commercial use, modification, distribution, and private deployment**, provided the copyright and permission notices are preserved.

> **Note on third-party components:** When deploying commercially, ensure you also comply with the respective licenses of the runtime engine ([ReVolta](https://github.com/Leonccaa/ReVolta) — Apache-2.0), base model weights (Qwen license), and adapter checkpoint ([`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)).

---

## Acknowledgments & Ecosystem

* **[ReVolta (`@Leonccaa/ReVolta`)](https://github.com/Leonccaa/ReVolta)** — High-performance NVIDIA Volta / V100 (SM70) inference engine (based on 1Cat-vLLM & vLLM) with NVLink HC, AWQ-g32 SM70 MoE kernels, FlashAttention-V100, and MTP speculative decoding.
* **[Strata (`@alesha-pro/Strata`)](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp)** — Original `vllm_looped_qwen38` plugin and `gated_workspace` recurrent-depth implementation.
* **[Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)** — Pre-trained 268 MB recurrent-depth adapter weights (`ckpt_final.safetensors`).
