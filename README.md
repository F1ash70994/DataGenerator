# DataGenerator

轻量、模块化、高并发的音频数据生产框架，当前聚焦 **全双工语音对话（Full-Duplex）** 数据生成（支持中英文），同时保留简洁扩展接口（`BaseTask`、`TTSProvider`、`Timeline`），方便后续扩展 TS-ASR、说话人日志、音频问答等任务。

## 核心特性

- **10 种全双工交互样式**：覆盖正常低延迟轮转、用户句中犹豫防抢话（Hold）、纠错/追问/叫停有效打断（Barge-in）、用户倾听反馈抗误打断（User Backchannel）、噪声/旁人干扰抗误打断、助手主动倾听反馈（Assistant Backchannel）、同时开口礼让（Double-Start）及多轮复合对话。
- **攻克合成失真细节**：
  - 完整句合成 + 字/词级时间戳锚点定位 + 真实反应延迟（`150~350ms`）+ 平滑淡出截断，保证被打断处的语调自然无降调、无爆音，且自动反推 `actual_spoken_text`。
  - 连续非零环境底噪铺底，杜绝纯零静音捷径；可选 AEC 回声残余模拟。
  - 中英文双语独立 Backchannel 短词池与双语 token 对齐。
- **双卡 H200 本地部署 + 外部 API 无缝切换**：
  - `TextLLM` / `AudioLLM` 统一走 OpenAI 兼容协议（本地 vLLM / SGLang 与外部 DeepSeek / OpenAI 等 API 只改 YAML 即可切换或混跑）。
  - `TTSProvider` 内置 **Qwen3-TTS** 多端口并发池适配器与本地 WAV 哈希缓存，并预留通用 HTTP / 外部 TTS API 扩展口。
- **四阶段可分步执行 + 断点续传**：支持一键端到端，也支持 `scripts -> render -> qc` 分阶段独立运行与重渲染。

## 快速开始

### 1. 安装（推荐在服务器上用 Python 3.10+）

```bash
pip install -e ".[audio,dev]"
```

### 2. 用内置 Mock 模型一键跑通全双工端到端测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

或通过 CLI 生成一批测试双声道 WAV + JSONL 标注：

```bash
PYTHONPATH=src python3 -m datagen.cli run \
  --models configs/models.yaml \
  --config configs/full_duplex.yaml \
  --num-samples 10 \
  --output-dir outputs/demo_mock \
  --mock
```

### 3. 部署到双卡 H200 服务器运行

在本地开发测试完成后，直接通过 `git` 或 `rsync` 同步到 H200 服务器：

```bash
# 1) 在项目根目录 envs/ 下自动创建两个隔离虚拟环境（envs/datagen 与 envs/vllm，零依赖冲突）
bash scripts/setup_envs.sh

# 2) 如需混用外部 API，配置环境变量
cp .env.example .env && set -a && source .env && set +a

# 3) 一键启动双卡 H200 服务（自动调用 envs/vllm 与 envs/datagen）
bash scripts/start_h200_services.sh

# 4) 等待 ~30-60 秒模型加载完毕，一键探活所有端点：
./envs/datagen/bin/datagen check -m configs/models.h200.yaml

# 5) 分阶段生产（推荐：先审剧本，再开满 GPU 并发合成）
./envs/datagen/bin/datagen scripts -m configs/models.h200.yaml -c configs/full_duplex.yaml -n 10000 -o outputs/run01
./envs/datagen/bin/datagen render  -m configs/models.h200.yaml -c configs/full_duplex.yaml -o outputs/run01
./envs/datagen/bin/datagen qc      -m configs/models.h200.yaml -c configs/full_duplex.yaml -o outputs/run01

# 或一键端到端执行（支持断点续传，重跑自动跳过已完成 sample_id）
./envs/datagen/bin/datagen run -m configs/models.h200.yaml -c configs/full_duplex.yaml -n 10000 -o outputs/run01

# 6) 启动内置 Web Demo 试听与查看双轨时间轴（本地通过 ssh -L 7860:127.0.0.1:7860 访问）
./envs/datagen/bin/python scripts/demo_viewer.py --dir outputs/run01 --port 7860
```

> 产出的 `dataset.jsonl` 中音频路径统一存为相对路径（如 `audio/fd_000000_stereo.wav`），整个 `outputs/run01/` 目录可直接打包迁移到其他训练节点或对象存储。

## 后期扩展新任务

1. **接入新的 TTS / 外部 API**：在 `src/datagen/providers/tts.py` 继承 `TTSProvider` 实现 `synthesize()`。
2. **新增音频数据类型（如 TS-ASR）**：在 `src/datagen/tasks/` 新建子类继承 `BaseTask`，复用 `providers/` 和 `audio/timeline.py`。
