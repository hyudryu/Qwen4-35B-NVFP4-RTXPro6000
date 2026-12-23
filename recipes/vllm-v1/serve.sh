#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patch"
HF_HOME_HOST="${HF_HOME_HOST:-$HOME/.cache/huggingface}"
JIT_CACHE_HOST="${JIT_CACHE_HOST:-$HOME/.cache/vllm-qwen4-jit}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-nvfp4-vllm-v1}"
MODEL="${MODEL:-nvidia/Qwen4-35B-A3B-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-nvfp4}"
MOE_BACKEND="${MOE_BACKEND:-humming}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"

mkdir -p "${JIT_CACHE_HOST}/flashinfer" "${JIT_CACHE_HOST}/triton" "${JIT_CACHE_HOST}/vllm"

exec docker run --rm \
  --name "$CONTAINER_NAME" \
  --gpus "device=$GPU_ID" \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v "${JIT_CACHE_HOST}/flashinfer:/root/.cache/flashinfer" \
  -v "${JIT_CACHE_HOST}/triton:/root/.triton" \
  -v "${JIT_CACHE_HOST}/vllm:/root/.cache/vllm" \
  -v "${PATCH_DIR}/hyperconnection.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py:ro" \
  -v "${PATCH_DIR}/low_latency_gemm.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py:ro" \
  -v "${PATCH_DIR}/deep_gemm_moe.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e HF_HOME=/root/.cache/huggingface \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 \
  "$MODEL" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len 1048576 \
    --moe-backend "$MOE_BACKEND" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --kv-cache-dtype nvfp4 \
    --mamba-ssm-cache-dtype bfloat16 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
