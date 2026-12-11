#!/usr/bin/env bash
# 在项目根目录的 envs/ 下创建两个互相隔离的 Python 3.11 虚拟环境（避免 vllm 与 qwen-tts 依赖冲突）：
#   1) envs/datagen : 运行 datagen CLI 与 Qwen3-TTS 服务
#   2) envs/vllm    : 专门运行 vLLM (Qwen3-8B / Audio-LLM)
#
# 优先使用 uv 创建独立 Python 3.11 环境（不依赖 Ubuntu 的 python3-venv / ensurepip）。
# 用法（在服务器项目根目录执行）：
#   bash scripts/setup_envs.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [ -n "${CONDA_EXE:-}" ] && [ -x "$(dirname "${CONDA_EXE}")/uv" ]; then
    echo "$(dirname "${CONDA_EXE}")/uv"
    return 0
  fi
  if [ -x "${HOME}/.local/bin/uv" ]; then
    echo "${HOME}/.local/bin/uv"
    return 0
  fi
  return 1
}

UV_BIN="$(find_uv || true)"
if [ -z "${UV_BIN}" ]; then
  BASE_PY="$(command -v python3 || command -v python)"
  echo "Installing uv via ${BASE_PY} (avoids python3-venv/ensurepip issues & fetches clean Python 3.11)..."
  "${BASE_PY}" -m pip install -U uv
  UV_BIN="$(find_uv || true)"
fi

if [ -z "${UV_BIN}" ]; then
  echo "ERROR: Failed to locate uv after installation. Check PATH or install uv manually." >&2
  exit 1
fi

echo "Using uv: ${UV_BIN} ($("${UV_BIN}" --version))"
mkdir -p envs

# Clean up any broken/incomplete venvs from previous failed attempts
for name in datagen vllm; do
  if [ -e "envs/${name}" ] && [ ! -x "envs/${name}/bin/python" ]; then
    echo "Removing incomplete envs/${name}..."
    rm -rf "envs/${name}"
  fi
done

TARGET_PYTHON="${PYTHON_BIN:-3.11}"

echo ""
echo "[1/2] Creating envs/datagen (Python ${TARGET_PYTHON}: datagen + qwen-tts)..."
"${UV_BIN}" venv --clear --python "${TARGET_PYTHON}" envs/datagen
"${UV_BIN}" pip install --python envs/datagen/bin/python -e ".[audio,server]" qwen-tts

echo ""
echo "[2/2] Creating envs/vllm (Python ${TARGET_PYTHON}: vLLM serving)..."
"${UV_BIN}" venv --clear --python "${TARGET_PYTHON}" envs/vllm
"${UV_BIN}" pip install --python envs/vllm/bin/python vllm

echo ""
echo "Setup complete!"
echo "  - datagen Python : $(envs/datagen/bin/python --version)"
echo "  - vllm Python    : $(envs/vllm/bin/python --version)"
echo ""
echo "Quick verify:"
envs/datagen/bin/python -c "import qwen_tts, datagen; print('  [OK] envs/datagen ready')"
envs/vllm/bin/python -c "import vllm; print('  [OK] envs/vllm ready (vllm', vllm.__version__, ')')"
