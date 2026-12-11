#!/usr/bin/env bash
# Stop background vLLM and Qwen3-TTS worker processes launched for DataGenerator.

set -euo pipefail

echo "Stopping DataGenerator model services..."
pkill -f "vllm serve" || true
pkill -f "scripts/serve_qwen3_tts.py" || true
sleep 2
echo "Done. Check GPU memory with: nvidia-smi"
