#!/usr/bin/env bash
# 在项目根目录的 envs/ 下创建两个互相隔离的 Python 3.11 虚拟环境（避免 vllm 与 qwen-tts 依赖冲突）：
#   1) envs/datagen : 运行 datagen CLI 与 Qwen3-TTS 服务
#   2) envs/vllm    : 专门运行 vLLM (Qwen3-8B / Audio-LLM)
#
# 用法（在服务器项目根目录执行）：
#   bash scripts/setup_envs.sh
# 指定本地 Python 3.10~3.12 解释器（可选）：
#   PYTHON_BIN=/usr/bin/python3.11 bash scripts/setup_envs.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Prefer uv so we can provision a standalone Python 3.11 even if system/conda base is 3.14
find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [ -n "${CONDA_EXE:-}" ] && [ -x "$(dirname "${CONDA_EXE}")/uv" ]; then
    echo "$(dirname "${CONDA_EXE}")/uv"
    return 0
  fi
  return 1
}

# Check if a candidate python binary is 3.10 ~ 3.12 and not inside a temporary sub-env
is_good_python() {
  local py="$1"
  [ -x "${py}" ] || return 1
  local real
  real="$(readlink -f "${py}" 2>/dev/null || echo "${py}")"
  [ -x "${real}" ] || return 1
  "${real}" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" 2>/dev/null
}

UV_BIN="$(find_uv || true)"
PYTHON_BIN="${PYTHON_BIN:-}"

if [ -z "${PYTHON_BIN}" ]; then
  for cand in /usr/bin/python3.11 /usr/local/bin/python3.11 /usr/bin/python3.12 /usr/local/bin/python3.12 python3.11 python3.12 python3.10; do
    if command -v "${cand}" >/dev/null 2>&1; then
      resolved="$(command -v "${cand}")"
      # Skip ephemeral /conda_envs/ sub-envs other than base
      case "${resolved}" in
        /conda_envs/base/*) ;;
        /conda_envs/*) continue ;;
      esac
      if is_good_python "${resolved}"; then
        PYTHON_BIN="${resolved}"
        break
      fi
    fi
  done
fi

# If no local Python 3.10~3.12 exists (e.g. base is 3.14), bootstrap uv to fetch standalone Python 3.11
if [ -z "${PYTHON_BIN}" ] && [ -z "${UV_BIN}" ]; then
  BASE_PY="$(command -v python3 || command -v python)"
  echo "System/base Python is $("${BASE_PY}" --version) (vllm & qwen-tts require 3.10~3.12)."
  echo "Installing uv into current Python so we can fetch standalone Python 3.11..."
  "${BASE_PY}" -m pip install -U uv
  UV_BIN="$(find_uv || true)"
fi

if [ -z "${PYTHON_BIN}" ] && [ -z "${UV_BIN}" ]; then
  echo "ERROR: Could not find Python 3.10~3.12 or uv. Please pass PYTHON_BIN=/path/to/python3.11" >&2
  exit 1
fi

mkdir -p envs

# Clean up any broken/dangling venvs from previous failed attempts
for name in datagen vllm; do
  if [ -e "envs/${name}" ] && [ ! -x "envs/${name}/bin/python" ]; then
    echo "Removing broken envs/${name} (dangling symlink or incomplete venv)..."
    rm -rf "envs/${name}"
  fi
done

create_venv() {
  local target_dir="$1"
  if [ -n "${UV_BIN}" ]; then
    if [ -n "${PYTHON_BIN}" ]; then
      "${UV_BIN}" venv --clear --python "${PYTHON_BIN}" "${target_dir}"
    else
      "${UV_BIN}" venv --clear --python 3.11 --python-preference managed "${target_dir}"
    fi
  else
    rm -rf "${target_dir}"
    "${PYTHON_BIN}" -m venv "${target_dir}"
  fi
}

pip_install() {
  local target_dir="$1"
  shift
  if [ -n "${UV_BIN}" ]; then
    "${UV_BIN}" pip install --python "${target_dir}/bin/python" "$@"
  else
    "${target_dir}/bin/python" -m pip install -U pip
    "${target_dir}/bin/pip" install "$@"
  fi
}

echo ""
echo "[1/2] Creating envs/datagen (datagen + qwen-tts)..."
create_venv envs/datagen
pip_install envs/datagen -e ".[audio,server]" qwen-tts

echo ""
echo "[2/2] Creating envs/vllm (vLLM serving)..."
create_venv envs/vllm
pip_install envs/vllm vllm

echo ""
echo "Setup complete!"
echo "  - datagen Python : $(envs/datagen/bin/python --version)"
echo "  - vllm Python    : $(envs/vllm/bin/python --version)"
echo ""
echo "Quick verify:"
envs/datagen/bin/python -c "import qwen_tts, datagen; print('  [OK] envs/datagen ready')"
envs/vllm/bin/python -c "import vllm; print('  [OK] envs/vllm ready (vllm', vllm.__version__, ')')"
