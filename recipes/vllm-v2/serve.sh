#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patch"
HF_HOME_HOST="${HF_HOME_HOST:-$HOME/.cache/huggingface}"
JIT_CACHE_HOST="${JIT_CACHE_HOST:-$HOME/.cache/vllm-qwen4-jit}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-nvfp4-vllm-v2}"
MODEL="${MODEL:-nvidia/Qwen4-35B-A3B-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-nvfp4}"
MOE_BACKEND="${MOE_BACKEND:-humming}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
MAX_CUDAGRAPH_SIZE="${MAX_CUDAGRAPH_SIZE:-1024}"
MTP_MOE_QUANT="${VLLM_QWEN4_MTP_MOE_QUANT:-fp8}"
DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT:-fp8}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4}"

mkdir -p "${JIT_CACHE_HOST}/flashinfer" "${JIT_CACHE_HOST}/triton" "${JIT_CACHE_HOST}/vllm" "${JIT_CACHE_HOST}/qwen4_v2"

SO_HOST="${JIT_CACHE_HOST}/qwen4_v2/libqwen4_gdn_mtp_sm120.so"
CU_SRC="${PATCH_DIR}/qwen4_gdn_mtp_sm120.cu"

if [[ ! -f "${SO_HOST}" || "${CU_SRC}" -nt "${SO_HOST}" ]]; then
  echo "[vllm-v2] Building SM120 Lazy Rank-1 GDN MTP kernel (${SO_HOST})..."
  if command -v nvcc >/dev/null 2>&1; then
    nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC "${CU_SRC}" -o "${SO_HOST}.tmp"
    mv -f "${SO_HOST}.tmp" "${SO_HOST}"
  else
    docker run --rm \
      -v "${PATCH_DIR}:/src:ro" \
      -v "${JIT_CACHE_HOST}/qwen4_v2:/out" \
      --entrypoint bash "${IMAGE}" -c \
      "nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC /src/qwen4_gdn_mtp_sm120.cu -o /out/libqwen4_gdn_mtp_sm120.so.tmp && mv -f /out/libqwen4_gdn_mtp_sm120.so.tmp /out/libqwen4_gdn_mtp_sm120.so"
  fi
fi

MODEL_MOUNT_ARGS=()
MODEL_ARG="${MODEL}"
if [[ -d "${MODEL}" ]]; then
  MODEL_REAL="$(cd "${MODEL}" && pwd)"
  MODEL_MOUNT_ARGS=(-v "${MODEL_REAL}:/model:ro" -e HF_HUB_OFFLINE=1)
  MODEL_ARG="/model"
fi

exec docker run --rm \
  --name "$CONTAINER_NAME" \
  --gpus "device=$GPU_ID" \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  "${MODEL_MOUNT_ARGS[@]}" \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v "${JIT_CACHE_HOST}/flashinfer:/root/.cache/flashinfer" \
  -v "${JIT_CACHE_HOST}/triton:/root/.triton" \
  -v "${JIT_CACHE_HOST}/vllm:/root/.cache/vllm" \
  -v "${SO_HOST}:/opt/qwen4_v2/libqwen4_gdn_mtp_sm120.so:ro" \
  -v "${PATCH_DIR}/qwen_gdn_linear_attn.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro" \
  -v "${PATCH_DIR}/mamba_utils.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/mamba_utils.py:ro" \
  -v "${PATCH_DIR}/mtp.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/mtp.py:ro" \
  -v "${PATCH_DIR}/hyperconnection.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py:ro" \
  -v "${PATCH_DIR}/low_latency_gemm.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py:ro" \
  -v "${PATCH_DIR}/deep_gemm_moe.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e HF_HOME=/root/.cache/huggingface \
  -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_QWEN4_LAZY_GDN="${VLLM_QWEN4_LAZY_GDN:-1}" \
  -e VLLM_QWEN4_GDN_SO=/opt/qwen4_v2/libqwen4_gdn_mtp_sm120.so \
  -e VLLM_QWEN4_MTP_MOE_QUANT="${MTP_MOE_QUANT}" \
  "${IMAGE}" \
  "${MODEL_ARG}" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len 1048576 \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens 8192 \
    --moe-backend "$MOE_BACKEND" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --kv-cache-dtype nvfp4 \
    --mamba-ssm-cache-dtype bfloat16 \
    --attention-config.indexer_kv_dtype fp8 \
    --compilation-config "{\"max_cudagraph_capture_size\":${MAX_CUDAGRAPH_SIZE}}" \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true,\"draft_lm_head_quantization\":\"${DRAFT_LM_HEAD_QUANT}\"}"
