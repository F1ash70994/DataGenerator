from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

_ENV_VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-(.*?))?\}")


def _expand_env(obj: Any) -> Any:
    """Recursively expand ${VAR} or ${VAR:-default} in YAML strings."""
    if isinstance(obj, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2)
            val = os.environ.get(var_name)
            if val is not None:
                return val
            return default if default is not None else ""

        return _ENV_VAR_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [_expand_env(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


class LLMEndpointConfig(BaseModel):
    name: str
    base_url: str
    api_key: str = "EMPTY"
    model: str
    max_concurrency: int = 32
    timeout_s: float = 90.0
    temperature: float = 0.8
    weight: float = 1.0
    extra_body: dict[str, Any] = Field(default_factory=dict)


class TTSEndpointConfig(BaseModel):
    name: str
    kind: Literal["qwen3_tts", "openai_speech", "generic_http", "mock"] = "qwen3_tts"
    endpoints: list[str] = Field(default_factory=list)
    api_key: str = "EMPTY"
    model: str = "qwen3-tts"
    # API wire format for qwen3_tts: "openai" (/v1/audio/speech) or "custom" (/tts JSON POST)
    api_format: Literal["openai", "custom"] = "openai"
    max_concurrency_per_endpoint: int = 8
    timeout_s: float = 60.0
    weight: float = 1.0
    default_sample_rate: int = 24000
    extra_params: dict[str, Any] = Field(default_factory=dict)


class AlignerConfig(BaseModel):
    kind: Literal["proportional", "http_aligner"] = "proportional"
    endpoints: list[str] = Field(default_factory=list)
    max_concurrency_per_endpoint: int = 16
    timeout_s: float = 30.0


class AudioLLMConfig(BaseModel):
    enabled: bool = False
    base_url: str = ""
    api_key: str = "EMPTY"
    model: str = "Qwen2.5-Omni-7B"
    max_concurrency: int = 8
    timeout_s: float = 90.0


class ModelsConfig(BaseModel):
    text_llms: list[LLMEndpointConfig] = Field(default_factory=list)
    tts_providers: list[TTSEndpointConfig] = Field(default_factory=list)
    aligner: AlignerConfig = Field(default_factory=AlignerConfig)
    audio_llm: AudioLLMConfig = Field(default_factory=AudioLLMConfig)
    tts_cache_dir: str = "cache/tts"


class AcousticParams(BaseModel):
    sample_rate: int = 16000
    export_mono_mix: bool = True
    # Normal turn-taking gap (ms)
    normal_turn_gap_ms: tuple[int, int] = (150, 400)
    # User intra-turn hesitation pause (ms)
    hesitation_pause_ms: tuple[int, int] = (650, 1450)
    # Barge-in: assistant reaction delay after user starts interrupting (ms)
    barge_in_reaction_ms: tuple[int, int] = (150, 350)
    # Barge-in: smooth fade-out duration (ms)
    barge_in_fade_out_ms: tuple[int, int] = (45, 85)
    # Double-start: time offset between user & assistant start (ms)
    double_start_offset_ms: tuple[int, int] = (20, 180)
    # Double-start: assistant yields after realizing collision (ms)
    double_start_yield_ms: tuple[int, int] = (250, 550)
    # Backchannel loudness offset relative to main speaker (dB)
    backchannel_gain_db: tuple[float, float] = (-6.0, -3.0)
    # Background bystander speech loudness offset relative to main speaker on User mic (dB)
    background_speech_gain_db: tuple[float, float] = (-11.0, -5.0)
    # Continuous non-zero ambient noise floor on User channel (dBFS)
    ambient_noise_dbfs: tuple[float, float] = (-44.0, -35.0)
    # Optional background noise directory (WAV files); falls back to shaped pink/room noise
    noise_dir: Optional[str] = None
    # Probability of injecting simulated AEC residual echo from Assistant -> User channel
    aec_echo_prob: float = 0.2
    aec_echo_attenuation_db: tuple[float, float] = (18.0, 28.0)
    aec_echo_delay_ms: tuple[int, int] = (20, 60)
    # Target speech loudness (dBFS RMS)
    speech_target_dbfs: float = -20.0


class QCParams(BaseModel):
    min_duration_ms: int = 2000
    max_duration_ms: int = 150000
    max_peak_abs: float = 0.995
    min_speech_rms_dbfs: float = -42.0
    audio_llm_sample_rate: float = 0.0  # Fraction (0.0~1.0) of passed samples scored by Audio-LLM
    audio_llm_min_score: float = 3.5  # 1~5 scale


class FullDuplexConfig(BaseModel):
    task: Literal["full_duplex"] = "full_duplex"
    seed: int = 42
    concurrency: int = 16
    languages: dict[Literal["zh", "en"], float] = Field(
        default_factory=lambda: {"zh": 0.7, "en": 0.3}
    )
    pattern_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "low_latency_turn": 0.11,
            "user_hesitation_hold": 0.13,
            "barge_in_correction": 0.11,
            "barge_in_pivot": 0.09,
            "barge_in_stop": 0.05,
            "user_backchannel": 0.10,
            "noise_interference": 0.06,
            "bystander_during_assistant": 0.07,
            "bystander_during_user": 0.07,
            "assistant_backchannel": 0.05,
            "double_start": 0.03,
            "multi_turn_mixed": 0.13,
        }
    )
    voices_jsonl: Optional[str] = None
    acoustic: AcousticParams = Field(default_factory=AcousticParams)
    qc: QCParams = Field(default_factory=QCParams)


def load_yaml_config(path: str | Path, model_cls: type[BaseModel]) -> Any:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    expanded = _expand_env(raw)
    return model_cls.model_validate(expanded)
