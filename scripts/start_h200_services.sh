#!/usr/bin/env bash
# 双卡 H200 动态显存自适应启动脚本：
#
# 计算公式（每张卡独立计算）：
#   空闲显存   = 全部显存 - 已用显存
#   可用预算   = 空闲显存 - RESERVE_VRAM_GB（默认预留 18GiB 防 OOM，可在 15~20 间调整）
#   vLLM 占比  = 可用预算 / 全部显存
#   TTS 数量   = floor(可用预算 / 6GiB)
#
# 启动后会自动生成完全匹配的运行时配置：configs/models.runtime.yaml
#
# 常用启动方式：
#   1) 默认双卡同时启动（默认预留 18GiB 防 OOM）：
#      bash scripts/start_h200_services.sh
#
#   2) 自定义预留显存（例如 15GiB 或 20GiB）：
#      RESERVE_VRAM_GB=15 bash scripts/start_h200_services.sh
#
#   3) 分时生产（当单卡扣除 18GiB 后不够大，先全卡跑 Stage 1，再全卡跑 Stage 2/3）：
#      RUN_MODE=llm bash scripts/start_h200_services.sh
#      ... 跑完 datagen scripts 后 ...
#      bash scripts/stop_services.sh
#      RUN_MODE=tts TTS_GPUS=0,1 bash scripts/start_h200_services.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VLLM_BIN="${VLLM_BIN:-${ROOT_DIR}/envs/vllm/bin/vllm}"
TTS_PYTHON="${TTS_PYTHON:-${ROOT_DIR}/envs/datagen/bin/python}"
DATAGEN_BIN="${DATAGEN_BIN:-${ROOT_DIR}/envs/datagen/bin/datagen}"

if [ ! -x "${VLLM_BIN}" ]; then VLLM_BIN="$(command -v vllm)"; fi
if [ ! -x "${TTS_PYTHON}" ]; then TTS_PYTHON="$(command -v python3)"; fi

RUN_MODE="${RUN_MODE:-all}"         # all | llm | tts
LLM_GPU="${LLM_GPU:-0}"
TTS_GPUS="${TTS_GPUS:-1}"           # e.g. "1" or "0,1"
LLM_PORT="${LLM_PORT:-8000}"
TTS_BASE_PORT="${TTS_BASE_PORT:-9001}"
LLM_MODEL="${LLM_MODEL:-/lizhou/models/Qwen3-8B}"
TTS_MODEL="${TTS_MODEL:-/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign}"
TTS_MODE="${TTS_MODE:-voice_design}"
RESERVE_VRAM_GB="${RESERVE_VRAM_GB:-18}"
MAX_TTS_PER_GPU="${MAX_TTS_PER_GPU:-6}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-configs/models.runtime.yaml}"
LOG_DIR="${LOG_DIR:-logs/services}"

mkdir -p "${LOG_DIR}"

PLAN_ARGS=(
  --run-mode "${RUN_MODE}"
  --llm-gpu "${LLM_GPU}"
  --tts-gpus "${TTS_GPUS}"
  --llm-port "${LLM_PORT}"
  --tts-base-port "${TTS_BASE_PORT}"
  --llm-model "${LLM_MODEL}"
  --tts-model "${TTS_MODEL}"
  --reserve-gb "${RESERVE_VRAM_GB}"
  --max-tts-per-gpu "${MAX_TTS_PER_GPU}"
  --out-config "${RUNTIME_CONFIG}"
)
if [ -n "${NUM_TTS_WORKERS:-}" ]; then
  PLAN_ARGS+=(--num-tts-workers "${NUM_TTS_WORKERS}")
fi

PLAN_JSON="$("${TTS_PYTHON}" scripts/vram_planner.py "${PLAN_ARGS[@]}")"

# Parse plan and launch exact processes
"${TTS_PYTHON}" -c "
import json, sys
p = json.loads(sys.argv[1])
print(f'=== Dynamic VRAM Plan (extra safety reserve = {p[\"reserve_gb\"]} GiB) ===')
if p['llm']:
    l = p['llm']
    print(f'  [LLM] GPU {l[\"gpu_id\"]}: total={l[\"total_gb\"]}GiB used={l[\"used_gb\"]}GiB free={l[\"free_gb\"]}GiB '
          f'-> usable={l[\"usable_gb\"]}GiB (util={l[\"gpu_memory_utilization\"]}, max_len={l[\"max_model_len\"]}, eager={l[\"enforce_eager\"]})')
if p['tts']:
    for g in p['tts']['per_gpu']:
        print(f'  [TTS] GPU {g[\"gpu_id\"]}: total={g[\"total_gb\"]}GiB used={g[\"used_gb\"]}GiB free={g[\"free_gb\"]}GiB '
              f'-> usable={g[\"usable_gb\"]}GiB -> {g[\"assigned_workers\"]} worker(s)')
print(f'  -> Runtime config written to: {p[\"runtime_config\"]}')
" "${PLAN_JSON}"

if [ "${RUN_MODE}" = "all" ] || [ "${RUN_MODE}" = "llm" ]; then
  read -r LLM_UTIL LLM_MAX_LEN LLM_EAGER < <("${TTS_PYTHON}" -c "
import json, sys
l = json.loads(sys.argv[1])['llm']
print(l['gpu_memory_utilization'], l['max_model_len'], '1' if l['enforce_eager'] else '0')
" "${PLAN_JSON}")

  EXTRA_VLLM_FLAGS=()
  if [ "${LLM_EAGER}" = "1" ]; then
    EXTRA_VLLM_FLAGS+=(--enforce-eager)
  fi

  CUDA_VISIBLE_DEVICES="${LLM_GPU}" nohup "${VLLM_BIN}" serve "${LLM_MODEL}" \
    --host 127.0.0.1 \
    --port "${LLM_PORT}" \
    --gpu-memory-utilization "${LLM_UTIL}" \
    --max-model-len "${LLM_MAX_LEN}" \
    "${EXTRA_VLLM_FLAGS[@]}" \
    > "${LOG_DIR}/vllm_${LLM_PORT}.log" 2>&1 &
  echo "  -> vLLM started on GPU ${LLM_GPU} port ${LLM_PORT} (log: ${LOG_DIR}/vllm_${LLM_PORT}.log)"
fi

if [ "${RUN_MODE}" = "all" ] || [ "${RUN_MODE}" = "tts" ]; then
  while read -r TARGET_GPU PORT; do
    CUDA_VISIBLE_DEVICES="${TARGET_GPU}" nohup "${TTS_PYTHON}" scripts/serve_qwen3_tts.py \
      --model-path "${TTS_MODEL}" \
      --mode "${TTS_MODE}" \
      --device cuda:0 \
      --host 127.0.0.1 \
      --port "${PORT}" \
      > "${LOG_DIR}/tts_${PORT}.log" 2>&1 &
    echo "  -> TTS worker started on GPU ${TARGET_GPU} port ${PORT} (log: ${LOG_DIR}/tts_${PORT}.log)"
  done < <("${TTS_PYTHON}" -c "
import json, sys
for w in json.loads(sys.argv[1])['tts']['workers']:
    print(w['gpu_id'], w['port'])
" "${PLAN_JSON}")
fi

echo ""
echo "Wait ~30-60s for model loading, then verify & run using the auto-generated runtime config:"
echo "  ${DATAGEN_BIN} check -m ${RUNTIME_CONFIG}"
echo "  ${DATAGEN_BIN} run   -m ${RUNTIME_CONFIG} -c configs/full_duplex.yaml -n 10 -o outputs/trial10"
