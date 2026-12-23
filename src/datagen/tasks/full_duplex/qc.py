from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

from datagen.audio.ops import load_wav, rms_dbfs
from datagen.core.config import QCParams
from datagen.core.schema import DuplexSample, QCResult, RenderedEvent
from datagen.providers.base import AudioLLMProvider, TextLLMProvider
from datagen.providers.tts import check_tts_audio_anomaly, check_tts_duration_anomaly
from datagen.tasks.full_duplex.script_gen import _extract_json_object

logger = logging.getLogger(__name__)

# Specific entity tokens (train/flight/model codes like G123, CA1501, or explicit numbers with units/prices/times)
_SPECIFIC_ENTITY_RE = re.compile(
    r"(?:"
    r"\b[A-Za-z]{1,3}\d{2,5}\b"
    r"|\$\d+(?:\.\d+)?"
    r"|\d+(?:\.\d+)?(?:元|块|万|千|折|号|日|点|分|小时|分钟|%|％|次|趟|班|栋|楼|室)"
    r"|\b\d{1,2}:\d{2}\b"
    r")",
    re.IGNORECASE,
)


def _resolve_audio(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p
    return base_dir / p


def _extract_unspoken_part(full_text: str, actual_spoken_text: str) -> str:
    full = full_text.strip()
    spoken = actual_spoken_text.strip()
    if not full or not spoken:
        return full
    if full.startswith(spoken):
        return full[len(spoken) :].strip()
    idx = full.find(spoken)
    if idx >= 0:
        return full[idx + len(spoken) :].strip()
    return ""


def _find_barge_in_contexts(
    sample: DuplexSample,
) -> list[tuple[list[RenderedEvent], RenderedEvent, str, RenderedEvent, RenderedEvent | None]]:
    """Extract every (prior_turns, interrupted_asst, unspoken_part, next_user, next_asst) barge-in tuple."""
    main_events = [
        ev
        for ev in sample.events
        if ev.track in ("user", "assistant")
        and ev.event_type not in ("user_backchannel_clip", "assistant_backchannel_clip", "hesitation_pause_hold")
        and (ev.actual_spoken_text.strip() or ev.full_text.strip())
    ]
    contexts: list[tuple[list[RenderedEvent], RenderedEvent, str, RenderedEvent, RenderedEvent | None]] = []
    for i, ev in enumerate(main_events):
        if ev.track != "assistant" or not ev.interrupted or ev.event_type != "interrupted_turn":
            continue
        unspoken = _extract_unspoken_part(ev.full_text, ev.actual_spoken_text)
        if not unspoken:
            continue
        next_user = next((e for e in main_events[i + 1 :] if e.track == "user"), None)
        if next_user is None:
            continue
        u_idx = main_events.index(next_user, i + 1)
        next_asst = next((e for e in main_events[u_idx + 1 :] if e.track == "assistant"), None)
        contexts.append((main_events[:i], ev, unspoken, next_user, next_asst))
    return contexts


def _detect_unspoken_entity_leaks(
    prior_events: list[RenderedEvent],
    interrupted_asst: RenderedEvent,
    unspoken_part: str,
    next_user: RenderedEvent,
) -> list[str]:
    """Deterministic zero-cost check: reject if specific codes/prices/times ONLY in unspoken_part appear in User Turn 3."""
    spoken_pool = " ".join(
        [e.actual_spoken_text for e in prior_events] + [interrupted_asst.actual_spoken_text]
    ).lower()
    unspoken_tokens = {m.group(0).lower() for m in _SPECIFIC_ENTITY_RE.finditer(unspoken_part)}
    strictly_unspoken = {tok for tok in unspoken_tokens if tok not in spoken_pool}
    if not strictly_unspoken:
        return []
    user_text_low = next_user.actual_spoken_text.lower()
    return sorted(tok for tok in strictly_unspoken if tok in user_text_low)


def _build_causal_qc_messages(
    language: str,
    prior_events: list[RenderedEvent],
    interrupted_asst: RenderedEvent,
    unspoken_part: str,
    next_user: RenderedEvent,
    next_asst: RenderedEvent | None,
) -> list[dict[str, str]]:
    if language == "en":
        system = (
            "You are a strict causal-consistency auditor for full-duplex speech barge-in dialogues.\n"
            "Return ONLY a valid JSON object: "
            '{"passed": true|false, "user_leakage": true|false, "assistant_hallucination": true|false, "reason": "<brief>"}.\n'
            "IMPORTANT RULES:\n"
            "1. Early interruptions after a short or polite opening (e.g. 'Sure, let me check flights to Denver...' "
            "followed by user modifying their own request or adding a constraint) are 100% VALID and MUST PASS.\n"
            "2. Mark user_leakage=true (and passed=false) ONLY IF the user's interrupting turn refers to specific options, "
            "quantities, pronouns (e.g. 'those two trains', 'the second option', 'that price'), or facts that ONLY appeared "
            "in the UNSPOKEN part and were NEVER mentioned in prior turns or the assistant's ACTUALLY SPOKEN prefix.\n"
            "3. Mark assistant_hallucination=true (and passed=false) ONLY IF the assistant's follow-up turn treats details "
            "from the UNSPOKEN part as if they had ALREADY been told to the user (e.g. answering a telepathic reference to "
            "unspoken items without introducing them)."
        )
        lines: list[str] = []
        for idx, pe in enumerate(prior_events, start=1):
            role = "User" if pe.track == "user" else "Assistant"
            lines.append(f"Turn {idx} [{role}]: {pe.actual_spoken_text}")
        lines.append(f"Assistant [ACTUALLY SPOKEN before cutoff]: {interrupted_asst.actual_spoken_text}")
        lines.append(f"Assistant [UNSPOKEN — user CANNOT hear this]: {unspoken_part}")
        lines.append(f"User [INTERRUPTING turn]: {next_user.actual_spoken_text}")
        if next_asst is not None:
            lines.append(f"Assistant [FOLLOW-UP turn]: {next_asst.actual_spoken_text}")
        user = "STAGE: causal_qc\nLANGUAGE: en\nDialogue to audit:\n" + "\n".join(lines) + "\nReturn JSON:"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    system = (
        "你是一位严格的全双工打断对话「因果一致性」质检裁判。\n"
        "请只输出合法 JSON 对象："
        '{"passed": true|false, "user_leakage": true|false, "assistant_hallucination": true|false, "reason": "<简短原因>"}。\n'
        "【核心判定准则】：\n"
        "1. 助手刚说完简短或客套过渡句（例如“好的，我帮您查一下北京到上海的高铁票”）就被用户打断、用户借机修改/补充自己的原始需求或叫停，属于**完全真实合理的极早打断，必须判 passed=true**！绝不要因为说出口内容短或客套就判失败。\n"
        "2. 仅当存在以下任一真实因果违背时判 passed=false：\n"
        "   - user_leakage=true（用户读心术）：用户的打断句引用了**只存在于【未说出部分】、在前文和【实际说出口】中从未出现过**的具体选项、车次/航班、价格、数量或指代（例如助手根本没报过车次，用户却问“那这两趟有商务座吗”“第二个方案多少钱”）；\n"
        "   - assistant_hallucination=true（助手记忆幻觉）：助手后续回复把【未说出部分】当成“刚才已经告诉过用户”的前提来直接省略或指代（例如把没报过的车次/方案直接当成已知前提接话）。"
    )
    lines_zh: list[str] = []
    for idx, pe in enumerate(prior_events, start=1):
        role = "用户" if pe.track == "user" else "助手"
        lines_zh.append(f"前文第 {idx} 轮 [{role}]：{pe.actual_spoken_text}")
    lines_zh.append(f"助手【实际说出口（用户听到了）】：{interrupted_asst.actual_spoken_text}")
    lines_zh.append(f"助手【被截断未说出（用户绝对听不到）】：{unspoken_part}")
    lines_zh.append(f"用户【打断插话】：{next_user.actual_spoken_text}")
    if next_asst is not None:
        lines_zh.append(f"助手【被打断后的回复】：{next_asst.actual_spoken_text}")
    user = "STAGE: causal_qc\nLANGUAGE: zh\n待校验对话：\n" + "\n".join(lines_zh) + "\n请直接输出 JSON："
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def _evaluate_barge_in_causality(
    sample: DuplexSample,
    qc_cfg: QCParams,
    text_llm: TextLLMProvider | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run deterministic entity-leak + optional Text-LLM causal consistency audit on every barge-in turn."""
    contexts = _find_barge_in_contexts(sample)
    if not contexts:
        return [], []

    fail_reasons: list[str] = []
    verdicts: list[dict[str, Any]] = []

    for prior_events, interrupted_asst, unspoken_part, next_user, next_asst in contexts:
        leaked_entities = _detect_unspoken_entity_leaks(
            prior_events=prior_events,
            interrupted_asst=interrupted_asst,
            unspoken_part=unspoken_part,
            next_user=next_user,
        )
        if leaked_entities:
            fail_reasons.append(f"causal_entity_leak:turn_{next_user.turn_id}:{','.join(leaked_entities)}")
            verdicts.append(
                {
                    "turn_id": next_user.turn_id,
                    "passed": False,
                    "user_leakage": True,
                    "assistant_hallucination": False,
                    "reason": f"Unspoken entities leaked into user turn: {leaked_entities}",
                }
            )
            continue

        if qc_cfg.causal_llm_qc_enabled and text_llm is not None:
            msgs = _build_causal_qc_messages(
                language=sample.language,
                prior_events=prior_events,
                interrupted_asst=interrupted_asst,
                unspoken_part=unspoken_part,
                next_user=next_user,
                next_asst=next_asst,
            )
            try:
                raw = await text_llm.generate(messages=msgs, json_mode=True, temperature=0.0, max_tokens=256)
                parsed = _extract_json_object(raw)
                user_leak = bool(parsed.get("user_leakage", False))
                asst_hall = bool(parsed.get("assistant_hallucination", False))
                passed = bool(parsed.get("passed", True)) and not user_leak and not asst_hall
                reason = str(parsed.get("reason", "")).strip()
                verdicts.append(
                    {
                        "turn_id": next_user.turn_id,
                        "passed": passed,
                        "user_leakage": user_leak,
                        "assistant_hallucination": asst_hall,
                        "reason": reason,
                    }
                )
                if not passed:
                    tag = "causal_user_leakage" if user_leak else (
                        "causal_assistant_hallucination" if asst_hall else "causal_inconsistency"
                    )
                    fail_reasons.append(f"{tag}:turn_{next_user.turn_id}:{reason[:120]}")
            except Exception as exc:
                logger.warning("Causal LLM QC failed for %s: %s", sample.sample_id, exc)

    return fail_reasons, verdicts


async def evaluate_sample(
    sample: DuplexSample,
    qc_cfg: QCParams,
    audio_llm: AudioLLMProvider | None = None,
    rng: random.Random | None = None,
    base_dir: Path | None = None,
    text_llm: TextLLMProvider | None = None,
) -> QCResult:
    """Stage 4: Acoustic hard-rule verification + barge-in causal consistency + optional Audio-LLM scoring."""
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

    # Sanity check interrupted events & detect AR TTS duration / internal-silence / gibberish collapses per turn
    has_musan_overlay = bool(sample.ambient_noise_scene and "+" in sample.ambient_noise_scene)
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
                    pass
                else:
                    reasons.append(f"tts_duration_anomaly:{ev.track}:turn_{ev.turn_id}:{anomaly}")

            # Waveform internal-silence / dropout check directly on the rendered stereo WAV:
            # - Assistant channel (Ch1) is 100% pure (zero noise/bystander), so always audit every turn!
            # - User channel (Ch0) is audited on non-hesitation turns when no MUSAN/bystander/noise overlaps.
            s0 = max(0, int(round(ev.start_ms * sr / 1000.0)))
            s1 = min(len(asst_ch), int(round(ev.end_ms * sr / 1000.0)))
            if s1 > s0:
                if ev.track == "assistant":
                    wf_err = check_tts_audio_anomaly(
                        asst_ch[s0:s1],
                        sr,
                        ev.actual_spoken_text,
                        check_duration=False,
                        max_internal_silence_ms=1500,
                    )
                    if wf_err is not None:
                        reasons.append(f"tts_waveform_anomaly:assistant:turn_{ev.turn_id}:{wf_err}")
                elif (
                    ev.track == "user"
                    and ev.event_type != "user_hesitation"
                    and not has_musan_overlay
                    and not any(
                        other.track in ("bystander", "noise")
                        and other.start_ms < ev.end_ms
                        and other.end_ms > ev.start_ms
                        for other in sample.events
                    )
                ):
                    wf_err = check_tts_audio_anomaly(
                        user_ch[s0:s1],
                        sr,
                        ev.actual_spoken_text,
                        check_duration=False,
                        max_internal_silence_ms=1700,
                    )
                    if wf_err is not None:
                        reasons.append(f"tts_waveform_anomaly:user:turn_{ev.turn_id}:{wf_err}")

    # Causal consistency audit on barge-in turns (actual_spoken_text vs unspoken_part)
    if not reasons and qc_cfg.causal_qc_enabled:
        causal_reasons, causal_verdicts = await _evaluate_barge_in_causality(
            sample=sample,
            qc_cfg=qc_cfg,
            text_llm=text_llm,
        )
        if causal_verdicts:
            metrics["causal_qc"] = causal_verdicts
        reasons.extend(causal_reasons)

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
