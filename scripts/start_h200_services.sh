#!/usr/bin/env bash
# 双卡 H200 智能启动脚本（兼容整卡 141GB 与每卡仅 ~20GB 可用显存的共享/切分环境）：
#
# 自动检测每张卡当前实际可用显存：
#   - 根据空闲显存自动计算安全的 vLLM `--gpu-memory-utilization`（避免因读取整卡 141GB 比例而启动报错）
#   - 显存 < 30GB 时自动开启 `--enforce-eager`、默认 `--max-model-len 4096`，且每张卡只放 2 个 TTS worker
#
# 常用启动方式：
#   1) 20GB 显存双卡常驻模式（GPU0 跑 LLM，GPU1 跑 2 路 TTS）：
#      bash scripts/start_h200_services.sh
#
#   2) 20GB 显存“分时满速”模式（推荐大批量生产）：
#      # Stage 1 只起 LLM：
#      RUN_MODE=llm bash scripts/start_h200_services.sh
#      # 跑完 scripts 后停掉 LLM，双卡共起 4 路 TTS 跑 render：
#      bash scripts/stop_services.sh
#      RUN_MODE=tts TTS_GPUS=0,1 NUM_TTS_WORKERS=4 bash scripts/start_h200_services.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VLLM_BIN="${VLLM_BIN:-${ROOT_DIR}/envs/vllm/bin/vllm}"
VLLM_PYTHON="${VLLM_PYTHON:-${ROOT_DIR}/envs/vllm/bin/python}"
TTS_PYTHON="${TTS_PYTHON:-${ROOT_DIR}/envs/datagen/bin/python}"
DATAGEN_BIN="${DATAGEN_BIN:-${ROOT_DIR}/envs/datagen/bin/datagen}"

if [ ! -x "${VLLM_BIN}" ]; then VLLM_BIN="$(command -v vllm)"; fi
if [ ! -x "${VLLM_PYTHON}" ]; then VLLM_PYTHON="$(command -v python3)"; fi
if [ ! -x "${TTS_PYTHON}" ]; then TTS_PYTHON="$(command -v python3)"; fi

RUN_MODE="${RUN_MODE:-all}"   # all | llm | tts
LLM_GPU="${LLM_GPU:-0}"
TTS_GPUS="${TTS_GPUS:-1}"     # e.g. "1" or "0,1"
LLM_MODEL="${LLM_MODEL:-/lizhou/models/Qwen3-8B}"
TTS_MODEL="${TTS_MODEL:-/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign}"
TTS_MODE="${TTS_MODE:-voice_design}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
LOG_DIR="${LOG_DIR:-logs/services}"

mkdir -p "${LOG_DIR}"

gpu_mem_info() {
  local gpu_id="$1"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${TTS_PYTHON}" -c "
import torch
free_b, total_b = torch.cuda.mem_get_info(0)
print(f'{free_b / (1024**3):.2f} {total_b / (1024**3):.2f}')
" 2>/dev/null || echo "20.0 20.0"
}

if [ "${RUN_MODE}" = "all" ] || [ "${RUN_MODE}" = "llm" ]; then
  read -r FREE_GB TOTAL_GB < <(gpu_mem_info "${LLM_GPU}")
  # Reserve ~1.5 GiB safety headroom for CUDA context / other processes, cap at 0.88 of total
  VLLM_UTIL="$("${TTS_PYTHON}" -c "
free_gb, total_gb = ${FREE_GB}, ${TOTAL_GB}
target = max(4.0, free_gb - 1.5)
util = min(0.88, max(0.08, target / max(total_gb, 1.0)))
print(f'{util:.3f}')
")"

  EXTRA_VLLM_FLAGS=()
  IS_LOW_VRAM="$("${TTS_PYTHON}" -c "print(1 if ${FREE_GB} < 30.0 else 0)")"
  if [ "${IS_LOW_VRAM}" = "1" ]; then
    EXTRA_VLLM_FLAGS+=(--enforce-eager)
  fi

  echo "[LLM] GPU ${LLM_GPU}: free=${FREE_GB}GiB / total=${TOTAL_GB}GiB -> gpu-memory-utilization=${VLLM_UTIL}, max-model-len=${MAX_MODEL_LEN}"
  CUDA_VISIBLE_DEVICES="${LLM_GPU}" nohup "${VLLM_BIN}" serve "${LLM_MODEL}" \
    --host 127.0.0.1 \
    --port 8000 \
    --gpu-memory-utilization "${VLLM_UTIL}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    "${EXTRA_VLLM_FLAGS[@]}" \
    > "${LOG_DIR}/vllm_8000.log" 2>&1 &
  echo "  -> vLLM launched on port 8000 (log: ${LOG_DIR}/vllm_8000.log)"
fi

if [ "${RUN_MODE}" = "all" ] || [ "${RUN_MODE}" = "tts" ]; then
  IFS=',' read -r -a GPU_ARR <<< "${TTS_GPUS}"
  FIRST_TTS_GPU="${GPU_ARR[0]}"
  read -r TTS_FREE_GB TTS_TOTAL_GB < <(gpu_mem_info "${FIRST_TTS_GPU}")

  if [ -z "${NUM_TTS_WORKERS:-}" ]; then
    # ~5.5 GiB per Qwen3-TTS-1.7B worker -> max 2 per 20GB card, 4 per full card
    PER_GPU="$("${TTS_PYTHON}" -c "print(2 if ${TTS_FREE_GB} < 28.0 else 4)")"
    NUM_TTS_WORKERS=$((PER_GPU * ${#GPU_ARR[@]}))
  fi

  echo "[TTS] GPUs=${TTS_GPUS} (free=${TTS_FREE_GB}GiB on GPU ${FIRST_TTS_GPU}) -> launching ${NUM_TTS_WORKERS} workers (${TTS_MODE})..."
  for i in $(seq 0 $((NUM_TTS_WORKERS - 1))); do
    PORT=$((9001 + i))
    GPU_IDX=$((i % ${#GPU_ARR[@]}))
    TARGET_GPU="${GPU_ARR[$GPU_IDX]}"
    CUDA_VISIBLE_DEVICES="${TARGET_GPU}" nohup "${TTS_PYTHON}" scripts/serve_qwen3_tts.py \
      --model-path "${TTS_MODEL}" \
      --mode "${TTS_MODE}" \
      --device cuda:0 \
      --host 127.0.0.1 \
      --port "${PORT}" \
      > "${LOG_DIR}/tts_${PORT}.log" 2>&1 &
    echo "  -> TTS worker port=${PORT} on GPU ${TARGET_GPU} (log: ${LOG_DIR}/tts_${PORT}.log)"
  done
fi

echo ""
echo "Services launching in background. Wait ~30-60s, then check with:"
echo "  ${DATAGEN_BIN} check -m configs/models.20g.yaml"
