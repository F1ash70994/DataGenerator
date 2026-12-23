from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """Single word (EN) or character/token (ZH) timing in milliseconds."""

    text: str
    start_ms: int
    end_ms: int


class VoiceProfile(BaseModel):
    """Speaker voice metadata used by TTS providers (e.g. Qwen3-TTS / CosyVoice / IndexTTS / external API)."""

    voice_id: str
    language: Literal["zh", "en", "bilingual"] = "zh"
    gender: Literal["male", "female", "unknown"] = "unknown"
    role_hint: Literal["user", "assistant", "any"] = "any"
    # Optional fields for voice-cloning or instruct-based TTS (e.g. Qwen3-TTS CustomVoice / VoiceDesign / Clone)
    speaker_name: Optional[str] = None
    ref_audio_path: Optional[str] = None
    ref_text: Optional[str] = None
    instruct: Optional[str] = None
    tts_provider: Optional[str] = None
    # Optional structured provenance & quality metadata (populated by real-dataset voice bank builders)
    source: Optional[str] = None
    speaker_id: Optional[str] = None
    duration_s: Optional[float] = None
    dnsmos: Optional[float] = None


class AudioMeta(BaseModel):
    """Metadata for a persisted audio file on disk."""

    path: str
    sample_rate: int
    channels: int
    duration_ms: int


EventType = Literal[
    "normal",
    "user_hesitation",
    "barge_in_modify",
    "barge_in_correction",
    "barge_in_pivot",
    "barge_in_stop",
    "user_backchannel",
    "noise_interference",
    "bystander_during_user",
    "bystander_during_assistant",
    "assistant_backchannel",
    "double_start",
]

PatternType = Literal[
    "low_latency_turn",
    "user_hesitation_hold",
    "barge_in_modify",
    "barge_in_correction",
    "barge_in_pivot",
    "barge_in_stop",
    "user_backchannel",
    "noise_interference",
    "bystander_during_user",
    "bystander_during_assistant",
    "assistant_backchannel",
    "double_start",
    "multi_turn_mixed",
]


class BackchannelSpec(BaseModel):
    """An overlapping short listener backchannel placed during a speaker's turn."""

    speaker: Literal["user", "assistant"]
    text: str
    trigger_ratio: float = Field(default=0.5, ge=0.08, le=0.90)


class BackgroundSpeechSpec(BaseModel):
    """A bystander / background speaker talking on the user microphone track during a turn."""

    text: str
    trigger_ratio: float = Field(default=0.35, ge=0.05, le=0.85)
    speaker_idx: int = Field(default=1, ge=1, le=4)
    style_instruct: Optional[str] = None


class TurnSpec(BaseModel):
    """Script-level turn specification produced by TextLLM (Stage 1)."""

    turn_id: int
    speaker: Literal["user", "assistant"]
    event_type: EventType = "normal"
    text: str
    # For barge-in target turns (usually assistant turn that gets interrupted by next user turn):
    # Full text = spoken_prefix + unspoken_suffix. Synthesized as a whole for natural non-final prosody!
    spoken_prefix: Optional[str] = None
    unspoken_suffix: Optional[str] = None
    # For user_hesitation turns: text split around an intra-turn hesitation pause
    hesitation_parts: Optional[list[str]] = None
    hesitation_pause_ms: Optional[int] = None
    # For non-interrupting overlaps during this turn:
    backchannels: list[BackchannelSpec] = Field(default_factory=list)
    background_speeches: list[BackgroundSpeechSpec] = Field(default_factory=list)
    inject_noise: bool = False
    noise_trigger_ratio: Optional[float] = None
    # Optional TTS style/emotion instruction (used by Qwen3-TTS instruct mode, etc.)
    style_instruct: Optional[str] = None


class DialogueScript(BaseModel):
    """Stage 1 output: structured full-duplex script before audio synthesis."""

    sample_id: str
    pattern: PatternType
    language: Literal["zh", "en"]
    scenario: str
    user_persona: str
    assistant_persona: str
    planned_events: list[EventType]
    turns: list[TurnSpec]
    seed: int = 42
    llm_model: Optional[str] = None
    user_emotion: Optional[str] = None
    user_emotion_instruct: Optional[str] = None
    bystander_scenario: Optional[str] = None
    bystander_emotion: Optional[str] = None
    bystander_emotion_instruct: Optional[str] = None


class RenderedEvent(BaseModel):
    """Exact millisecond-level timeline annotation for one rendered audio event."""

    turn_id: Optional[int] = None
    track: Literal["user", "assistant", "noise", "bystander"]
    event_type: str
    start_ms: int
    end_ms: int
    full_text: str = ""
    actual_spoken_text: str = ""
    interrupted: bool = False
    interrupt_anchor_ms: Optional[int] = None
    reaction_delay_ms: Optional[int] = None
    fade_out_ms: Optional[int] = None
    tts_provider: Optional[str] = None
    voice_id: Optional[str] = None


class QCResult(BaseModel):
    """Stage 4 quality control report."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    audio_llm_score: Optional[float] = None
    audio_llm_notes: Optional[str] = None


class DuplexSample(BaseModel):
    """Final full-duplex dataset record saved to JSONL manifest."""

    sample_id: str
    pattern: PatternType
    language: Literal["zh", "en"]
    scenario: str
    user_emotion: Optional[str] = None
    user_voice_id: str
    assistant_voice_id: str
    stereo_audio: AudioMeta
    mono_audio: Optional[AudioMeta] = None
    duration_ms: int
    has_aec_echo: bool = False
    ambient_noise_dbfs: Optional[float] = None
    ambient_noise_scene: Optional[str] = None
    events: list[RenderedEvent]
    script: DialogueScript
    qc: Optional[QCResult] = None
