#!/usr/bin/env bash
# Launch ReVolta with Looped Qwen3.8-Flash-Next AWQ-g32 on 4x V100-SXM2 (TP4 + DCP2 + MTP + CUDA Graphs).
# Zero-fork plugin mode: keeps ReVolta's native SM70 Qwen3.8 profile active via VLLM_LOOPED_OVERRIDE_QWEN4_EXP=1.
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

REVOLTA_VENV="${REVOLTA_VENV:-/mnt/nvme/revolta/venv}"
MODEL_PATH="${MODEL_PATH:-/mnt/nvme/revolta/models/Qwen3.8-Flash-Next-Uncensored-AWQ-g32}"
MTP_MODEL_PATH="${MTP_MODEL_PATH:-$MODEL_PATH/mtp-fp8}"
ADAPTER_PATH="${VLLM_LOOPED_CKPT:-/mnt/nvme/revolta/looped-adapter/ckpt_final.safetensors}"

export PATH="$REVOLTA_VENV/bin:/usr/local/cuda/bin:$PATH"

# ReVolta SM70 (V100-SXM2 NVLink 2.0) settings
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_GRAPH_REGISTER=0
export VLLM_SM70_AWQ_MOE_INT4_ZERO=1
export VLLM_PLE_OFFLOAD_READY_TIMEOUT=1200
export VLLM_QWEN4EXP_PLE_HOST_GIB="${VLLM_QWEN4EXP_PLE_HOST_GIB:-12}"
export VLLM_SM70_NVLINK_HC="${VLLM_SM70_NVLINK_HC:-1}"
export VLLM_1CAT_ADAPTIVE_MTP="${VLLM_1CAT_ADAPTIVE_MTP:-auto}"

# Looped recurrent-depth settings
export VLLM_LOOPED_OVERRIDE_QWEN4_EXP=1
export VLLM_LOOPED_CKPT="$ADAPTER_PATH"
export VLLM_LOOPED_NUM_PASSES="${VLLM_LOOPED_NUM_PASSES:-2}"
export VLLM_LOOPED_CD_OMEGA="${VLLM_LOOPED_CD_OMEGA:-0.0}"

MAX_MODEL_LEN="${LOOPED_MAX_MODEL_LEN:-262144}"
PORT="${LOOPED_PORT:-8080}"
HOST="${LOOPED_HOST:-127.0.0.1}"
SERVED_NAME="${SERVED_NAME:-qwen3.8-flash-next-loop}"
DRAFT_MODE="${REVOLTA_DRAFT:-mtp4}"

SPEC_ARGS=()
if [ "$DRAFT_MODE" = "mtp4" ]; then
  SPEC_CONFIG='{"method":"mtp","model":"'"$MTP_MODEL_PATH"'","quantization":"modelopt_mixed","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,3,5],[4,8,3]],"draft_sample_method":"greedy","attention_backend":"FLASH_ATTN_V100"}'
  SPEC_ARGS=(--speculative-config "$SPEC_CONFIG")
fi

exec "$REVOLTA_VENV/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --dtype half \
  --tensor-parallel-size 4 \
  --decode-context-parallel-size 2 \
  --gpu-memory-utilization 0.95 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 0 \
  --mamba-cache-mode align \
  --no-async-scheduling \
  --kv-cache-dtype auto \
  --no-language-model-only \
  --limit-mm-per-prompt '{"image": 16, "video": 1}' \
  --media-io-kwargs '{"video": {"num_frames": 16}}' \
  --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  --seed 0 \
  "${SPEC_ARGS[@]}" \
  --attention-backend FLASH_ATTN_V100 \
  --kernel-config '{"ple_disk_cascade": false}' \
  --shutdown-timeout 30 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-prompt-tokens-details \
  --sse-keep-alive-interval 15 \
  --host "$HOST" \
  --port "$PORT"
