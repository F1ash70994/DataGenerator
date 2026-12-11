#!/usr/bin/env bash
# 在项目根目录的 envs/ 下创建两个互相隔离的虚拟环境（避免 vllm 与 qwen-tts 的 transformers 版本冲突）：
#   1) envs/datagen : 运行 datagen CLI 与 Qwen3-TTS 服务
#   2) envs/vllm    : 专门运行 vLLM (Qwen3-8B / Audio-LLM)
#
# 用法（在 H200 服务器项目根目录执行）：
#   bash scripts/setup_envs.sh
# 指定 Python 解释器（推荐 3.11）：
#   PYTHON_BIN=python3.11 bash scripts/setup_envs.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
  # Avoid symlinking against an ephemeral conda sub-env that might later be removed
  if [ -n "${CONDA_EXE:-}" ] && [ -x "$(dirname "${CONDA_EXE}")/python" ]; then
    PYTHON_BIN="$(dirname "${CONDA_EXE}")/python"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.11)"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi
PYTHON_REAL="$(readlink -f "${PYTHON_BIN}" 2>/dev/null || echo "${PYTHON_BIN}")"
echo "Using Python interpreter: ${PYTHON_BIN} -> ${PYTHON_REAL} ($("${PYTHON_BIN}" --version))"

mkdir -p envs

# ---------- 1. envs/datagen (datagen + qwen-tts) ----------
echo ""
echo "[1/2] Creating envs/datagen ..."
if command -v uv >/dev/null 2>&1; then
  uv venv --python "${PYTHON_BIN}" envs/datagen
  uv pip install --python envs/datagen/bin/python -e ".[audio,server]" qwen-tts
else
  "${PYTHON_BIN}" -m venv envs/datagen
  envs/datagen/bin/python -m pip install -U pip
  envs/datagen/bin/pip install -e ".[audio,server]" qwen-tts
fi

# ---------- 2. envs/vllm (vLLM serving) ----------
echo ""
echo "[2/2] Creating envs/vllm ..."
if command -v uv >/dev/null 2>&1; then
  uv venv --python "${PYTHON_BIN}" envs/vllm
  uv pip install --python envs/vllm/bin/python vllm
else
  "${PYTHON_BIN}" -m venv envs/vllm
  envs/vllm/bin/python -m pip install -U pip
  envs/vllm/bin/pip install vllm
fi

echo ""
echo "Setup complete!"
echo "  - datagen CLI : ./envs/datagen/bin/datagen"
echo "  - TTS worker  : ./envs/datagen/bin/python scripts/serve_qwen3_tts.py"
echo "  - vLLM server : ./envs/vllm/bin/vllm"
echo ""
echo "Quick verify:"
envs/datagen/bin/python -c "import qwen_tts, datagen; print('  [OK] envs/datagen ready')"
envs/vllm/bin/python -c "import vllm; print('  [OK] envs/vllm ready (vllm', vllm.__version__, ')')"
