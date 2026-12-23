from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np

from datagen.audio.ops import load_wav, rms_dbfs
from datagen.core.config import QCParams
from datagen.core.schema import DuplexSample, QCResult
from datagen.providers.base import AudioLLMProvider
from datagen.providers.tts import check_tts_duration_anomaly

logger = logging.getLogger(__name__)


def _resolve_audio(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p
    return base_dir / p


async def evaluate_sample(
    sample: DuplexSample,
    qc_cfg: QCParams,
    audio_llm: AudioLLMProvider | None = None,
    rng: random.Random | None = None,
    base_dir: Path | None = None,
) -> QCResult:
    """Stage 4: Acoustic hard-rule verification + optional Audio-LLM naturalness scoring."""
    reasons: list[str] = []
    metrics: dict[str, Any] = {}

    if sample.duration_ms < qc_cfg.min_duration_ms:
        reasons.append(f"too_short:{sample.duration_ms}ms")
    if sample.duration_ms > qc_cfg.max_duration_ms:
        reasons.append(f"too_long:{sample.duration_ms}ms")

    stereo_path = _resolve_audio(sample.stereo_audio.path, base_dir)
    stereo, sr = load_wav(stereo_path)
    if stereo.ndim != 2 or stereo.shape[1] != 2:
        reasons.append(f"invalid_channels:{stereo.shape}")
        return QCResult(passed=False, reasons=reasons, metrics=metrics)

    user_ch = stereo[:, 0]
    asst_ch = stereo[:, 1]
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    user_rms = rms_dbfs(user_ch)
    asst_rms = rms_dbfs(asst_ch)
    metrics.update(
        {
            "sample_rate": sr,
            "duration_ms": sample.duration_ms,
            "peak_abs": round(peak, 4),
            "user_rms_dbfs": round(user_rms, 2),
            "assistant_rms_dbfs": round(asst_rms, 2),
        }
    )

    if peak > qc_cfg.max_peak_abs:
        reasons.append(f"clipping:{peak:.4f}")
    if user_rms < qc_cfg.min_speech_rms_dbfs:
        reasons.append(f"user_channel_too_quiet:{user_rms:.1f}dBFS")
    if asst_rms < qc_cfg.min_speech_rms_dbfs:
        reasons.append(f"assistant_channel_too_quiet:{asst_rms:.1f}dBFS")

    # Sanity check interrupted events & detect AR TTS hallucination / babbling loops per turn
    for ev in sample.events:
        if ev.interrupted and ev.interrupt_anchor_ms is not None:
            if ev.end_ms < ev.interrupt_anchor_ms:
                reasons.append(f"invalid_barge_in_timing:turn_{ev.turn_id}")
            if not ev.actual_spoken_text.strip():
                reasons.append(f"empty_truncated_text:turn_{ev.turn_id}")

        if ev.track in ("user", "assistant", "bystander") and ev.actual_spoken_text.strip():
            ev_dur_ms = max(0, ev.end_ms - ev.start_ms)
            anomaly = check_tts_duration_anomaly(ev_dur_ms, ev.actual_spoken_text)
            if anomaly is not None:
                if ev.interrupted and anomaly.startswith("too_short"):
                    continue
                reasons.append(f"tts_duration_anomaly:{ev.track}:turn_{ev.turn_id}:{anomaly}")

    audio_llm_score: float | None = None
    audio_llm_notes: str | None = None

    r = rng or random.Random(sample.script.seed)
    if (
        not reasons
        and audio_llm is not None
        and qc_cfg.audio_llm_sample_rate > 0
        and r.random() <= qc_cfg.audio_llm_sample_rate
    ):
        eval_audio_path = str(
            _resolve_audio(
                sample.mono_audio.path if sample.mono_audio else sample.stereo_audio.path,
                base_dir,
            )
        )
        prompt = (
            "You are auditing a synthetic full-duplex spoken dialogue between a User and an Assistant.\n"
            f"Pattern: {sample.pattern}, Language: {sample.language}.\n"
            "Listen carefully to turn-taking latency, interruption cutoffs, backchannel naturalness, and audio clarity.\n"
            'Return JSON: {"score": <1.0 to 5.0>, "natural_timing": <bool>, "notes": "<brief reason>"}'
        )
        try:
            raw = await audio_llm.evaluate_audio(eval_audio_path, prompt=prompt, json_mode=True)
            parsed = json.loads(raw)
            audio_llm_score = float(parsed.get("score", 0.0))
            audio_llm_notes = str(parsed.get("notes", ""))
            if audio_llm_score < qc_cfg.audio_llm_min_score:
                reasons.append(f"audio_llm_low_score:{audio_llm_score}")
        except Exception as exc:
            logger.warning("Audio-LLM QC failed for %s: %s", sample.sample_id, exc)

    return QCResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        metrics=metrics,
        audio_llm_score=audio_llm_score,
        audio_llm_notes=audio_llm_notes,
    )
