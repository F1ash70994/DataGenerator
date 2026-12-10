#!/usr/bin/env bash
# 双卡 H200 一键启动脚本：
#   GPU 0 -> vLLM (Qwen3-8B, port 8000)
#   GPU 1 -> 4 个 Qwen3-TTS FastAPI worker (ports 9001~9004)
#
# 用法 1（直接用现有 VoiceDesign 跑通全链路）：
#   bash scripts/start_h200_services.sh
#
# 用法 2（补充下载 Qwen3-TTS-12Hz-1.7B-Base 后，强烈推荐，多轮音色 100% 一致）：
#   TTS_MODEL=/lizhou/models/Qwen3-TTS-12Hz-1.7B-Base TTS_MODE=voice_clone bash scripts/start_h200_services.sh

set -euo pipefail

LLM_MODEL="${LLM_MODEL:-/lizhou/models/Qwen3-8B}"
TTS_MODEL="${TTS_MODEL:-/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign}"
TTS_MODE="${TTS_MODE:-voice_design}"
NUM_TTS_WORKERS="${NUM_TTS_WORKERS:-4}"
LOG_DIR="${LOG_DIR:-logs/services}"

mkdir -p "${LOG_DIR}"

echo "[1/2] Starting vLLM (${LLM_MODEL}) on GPU 0 (port 8000)..."
CUDA_VISIBLE_DEVICES=0 nohup vllm serve "${LLM_MODEL}" \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu-memory-utilization 0.55 \
  --max-model-len 8192 \
  > "${LOG_DIR}/vllm_8000.log" 2>&1 &

echo "[2/2] Starting ${NUM_TTS_WORKERS} Qwen3-TTS workers (${TTS_MODEL}, mode=${TTS_MODE}) on GPU 1..."
for i in $(seq 0 $((NUM_TTS_WORKERS - 1))); do
  PORT=$((9001 + i))
  CUDA_VISIBLE_DEVICES=1 nohup python scripts/serve_qwen3_tts.py \
    --model-path "${TTS_MODEL}" \
    --mode "${TTS_MODE}" \
    --device cuda:0 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    > "${LOG_DIR}/tts_${PORT}.log" 2>&1 &
  echo "  -> TTS worker launched on port ${PORT} (log: ${LOG_DIR}/tts_${PORT}.log)"
done

echo ""
echo "All services launching in background. Wait ~30-60s for model loading, then verify with:"
echo "  datagen check -m configs/models.h200.yaml"
