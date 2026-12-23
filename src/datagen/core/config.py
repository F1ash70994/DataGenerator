from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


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
    max_retries: int = 4
    rpm_limit: Optional[float] = None
    supports_json_mode: bool = True
    roles: list[Literal["script", "qc"]] = Field(default_factory=lambda: ["script", "qc"])
    extra_body: dict[str, Any] = Field(default_factory=dict)


class TTSEndpointConfig(BaseModel):
    name: str
    kind: Literal["qwen3_tts", "cosyvoice", "indextts", "openai_speech", "generic_http", "mock"] = "qwen3_tts"
    endpoints: list[str] = Field(default_factory=list)
    api_key: str = "EMPTY"
    model: str = "qwen3-tts"
    # Optional synthesis mode hint (e.g. voice_clone | voice_design | custom_voice | instruct_clone | zero_shot)
    mode: Optional[str] = None
    # API wire format: "openai" (/v1/audio/speech) or "custom" (/tts JSON POST)
    api_format: Literal["openai", "custom"] = "openai"
    max_concurrency_per_endpoint: int = 8
    timeout_s: float = 60.0
    weight: float = 1.0
    default_sample_rate: int = 24000
    # Optional explicit capability overrides (auto-inferred from kind/mode when None)
    supports_emotion_instruct: Optional[bool] = None
    requires_ref_audio: Optional[bool] = None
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
    # Room-tone floor on User channel (dBFS): wide range from near-zero (-60) to noticeable (-35)
    ambient_noise_dbfs: tuple[float, float] = (-60.0, -35.0)
    # Small probability of pure digital-zero silence floor (handles hardware-mute / WebRTC DTX / noise-gate)
    zero_floor_prob: float = 0.01
    # Independent probability of layering real MUSAN noise/music on top of room floor (recorded on Noise track)
    musan_ambient_prob: float = 0.40
    musan_ambient_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "real_sound": 0.45,
            "real_music": 0.25,
            "layered_sound_music": 0.20,
            "dynamic_ambient": 0.10,
        }
    )
    # Real-world ambient sound / music loudness range on User channel (dBFS, when MUSAN/real WAVs provided)
    real_noise_dbfs: tuple[float, float] = (-38.0, -27.0)
    music_noise_dbfs: tuple[float, float] = (-37.0, -26.0)
    # Optional background noise root (supports MUSAN layout: auto-scans sound/noise & music, skips speech!)
    noise_dir: Optional[str] = None
    # Optional explicit directories for non-speech sound effects / ambient noise and background music
    sound_dirs: list[str] = Field(default_factory=list)
    music_dirs: list[str] = Field(default_factory=list)
    # Probability of injecting simulated AEC residual echo from Assistant -> User channel
    aec_echo_prob: float = 0.2
    aec_echo_attenuation_db: tuple[float, float] = (18.0, 28.0)
    aec_echo_delay_ms: tuple[int, int] = (20, 60)
    # Target speech loudness (dBFS RMS)
    speech_target_dbfs: float = -20.0
    # Backchannel TTS cache strategy:
    #   0  = bypass disk cache so every backchannel clip is freshly synthesized (zero waveform repetition,
    #        while keeping server-side GPU micro-batching enabled because no fixed seed is sent)
    #   >0 = rotate across N cached prosody variants per (voice, text)
    backchannel_cache_variants: int = 0


class QCParams(BaseModel):
    min_duration_ms: int = 2000
    max_duration_ms: int = 150000
    max_peak_abs: float = 0.995
    min_speech_rms_dbfs: float = -42.0
    causal_qc_enabled: bool = True
    causal_llm_qc_enabled: bool = True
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
            "low_latency_turn": 0.10,
            "user_hesitation_hold": 0.12,
            "barge_in_modify": 0.07,
            "barge_in_correction": 0.09,
            "barge_in_pivot": 0.08,
            "barge_in_stop": 0.05,
            "user_backchannel": 0.10,
            "noise_interference": 0.06,
            "bystander_during_assistant": 0.07,
            "bystander_during_user": 0.07,
            "assistant_backchannel": 0.05,
            "double_start": 0.03,
            "multi_turn_mixed": 0.11,
        }
    )
    voices_jsonl: Optional[str] = None
    acoustic: AcousticParams = Field(default_factory=AcousticParams)
    qc: QCParams = Field(default_factory=QCParams)


def load_yaml_config(path: str | Path, model_cls: type[BaseModel]) -> Any:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    expanded = _expand_env(raw)
    return model_cls.model_validate(expanded)
