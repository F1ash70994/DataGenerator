from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from datagen.core.schema import BackchannelSpec, BackgroundSpeechSpec, DialogueScript, TurnSpec
from datagen.providers.base import TextLLMProvider, WeightedRouter
from datagen.tasks.full_duplex.planner import BACKCHANNEL_POOL, BYSTANDER_POOL, DialoguePlan, build_script_messages

logger = logging.getLogger(__name__)

_BARGE_IN_TYPES = {"barge_in_correction", "barge_in_pivot", "barge_in_stop"}
_VALID_EVENT_TYPES = {
    "normal",
    "user_hesitation",
    "barge_in_correction",
    "barge_in_pivot",
    "barge_in_stop",
    "user_backchannel",
    "noise_interference",
    "bystander_during_user",
    "bystander_during_assistant",
    "assistant_backchannel",
    "double_start",
}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BC_PUNCT_RE = re.compile(r"[\s，。！？、,.!?~～…\-—'\"“”‘’]+")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?")
_META_LEAK_RE = re.compile(
    r"(?:"
    r"环境噪[声音]|噪[声音]干扰|背景噪[声音]|突发噪[声音]|背景人声|"
    r"旁人(?:说话|交谈|声音|干扰)|忽略旁人|"
    r"不受(?:噪[声音]|背景|旁人)?干扰|"
    r"我这边可以正常回复|我会继续(?:正常)?回复|全双工|"
    r"\b(?:background|ambient|environment(?:al)?)\s+noise\b|"
    r"\bnoise\s+interference\b|"
    r"\bbackground\s+(?:speech|voices?|chatter)\b|"
    r"\bbystanders?\b|"
    r"\bignore\s+(?:the\s+)?(?:background|bystanders?|noise|people\s+talking)\b|"
    r"\b(?:continuing|continue)\s+unaffected\b|"
    r"\bfull[\s-]?duplex\b"
    r")",
    re.IGNORECASE,
)


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = _THINK_TAG_RE.sub("", raw).strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Expected top-level JSON object.")
    return obj


def _normalize_speaker(raw_speaker: Any, fallback_idx: int) -> str:
    s = str(raw_speaker or "").strip().lower()
    if s in ("user", "human", "customer", "caller", "speaker_user"):
        return "user"
    if s in ("assistant", "ai", "bot", "agent", "system", "model", "speaker_assistant"):
        return "assistant"
    return "user" if fallback_idx % 2 == 1 else "assistant"


def _clamp_ratio(val: Any, default: float = 0.5) -> float:
    try:
        r = float(val)
    except (TypeError, ValueError):
        return default
    if 1.0 < r <= 100.0:
        r /= 100.0
    return round(max(0.15, min(0.85, r)), 2)


def _normalize_event_type(raw_ev: Any, speaker: str, plan: DialoguePlan) -> str:
    s = str(raw_ev or "normal").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_EVENT_TYPES:
        return s
    if s in ("user_hesitation_hold", "hesitation", "hesitation_hold", "hesitation_pause"):
        return "user_hesitation"
    if s in ("barge_in", "interrupt", "interruption", "user_barge_in", "bargein"):
        return plan.pattern if plan.pattern in _BARGE_IN_TYPES else "barge_in_pivot"
    if "correction" in s and "barge" in s:
        return "barge_in_correction"
    if "pivot" in s and "barge" in s:
        return "barge_in_pivot"
    if "stop" in s and "barge" in s:
        return "barge_in_stop"
    if s in ("backchannel", "listener_backchannel"):
        return "assistant_backchannel" if speaker == "user" else "user_backchannel"
    if s in ("noise", "transient_noise", "transient_noise_interference", "background_noise"):
        return "noise_interference"
    if s in (
        "background_speech",
        "background_speech_interference",
        "bystander",
        "bystander_speech",
        "background_voice",
        "cocktail_party",
        "multi_speaker_interference",
    ):
        return "bystander_during_user" if speaker == "user" else "bystander_during_assistant"
    if s in ("double_start_yield", "simultaneous_start", "collision"):
        return "double_start"
    return "normal"


def _sanitize_raw_turn(item: dict[str, Any], idx: int, plan: DialoguePlan) -> dict[str, Any]:
    """Tolerate common 7B/8B LLM JSON quirks (null optionals, alias event_types, missing text)."""
    speaker = _normalize_speaker(item.get("speaker"), fallback_idx=idx)
    other_speaker = "assistant" if speaker == "user" else "user"
    event_type = _normalize_event_type(item.get("event_type"), speaker=speaker, plan=plan)

    spoken_prefix = item.get("spoken_prefix")
    spoken_prefix = str(spoken_prefix).strip() if isinstance(spoken_prefix, str) and spoken_prefix.strip() else None
    unspoken_suffix = item.get("unspoken_suffix")
    unspoken_suffix = (
        str(unspoken_suffix) if isinstance(unspoken_suffix, str) and unspoken_suffix.strip() else None
    )

    raw_hp = item.get("hesitation_parts")
    hesitation_parts: list[str] | None = None
    if isinstance(raw_hp, list):
        cleaned = [str(p).strip() for p in raw_hp if p is not None and str(p).strip()]
        if len(cleaned) >= 2:
            hesitation_parts = cleaned

    raw_text = item.get("text")
    text = str(raw_text).strip() if raw_text is not None else ""
    if spoken_prefix and unspoken_suffix:
        text = f"{spoken_prefix}{unspoken_suffix}"
    elif hesitation_parts:
        # Always reconcile text with all hesitation_parts (LLMs often put only part 1 in `text`)
        sep = "……" if plan.language == "zh" else "... "
        text = sep.join(hesitation_parts)
    if not text:
        raise ValueError(f"Turn {idx} has empty text.")

    raw_bcs = item.get("backchannels")
    if isinstance(raw_bcs, dict):
        raw_bcs = [raw_bcs]
    elif not isinstance(raw_bcs, list):
        raw_bcs = []

    backchannels: list[dict[str, Any]] = []
    default_ratios = [0.45, 0.72, 0.3, 0.6]
    for bc_i, bc in enumerate(raw_bcs):
        if isinstance(bc, str) and bc.strip():
            backchannels.append(
                {
                    "speaker": other_speaker,
                    "text": bc.strip(),
                    "trigger_ratio": default_ratios[bc_i % len(default_ratios)],
                }
            )
        elif isinstance(bc, dict):
            bc_text = str(bc.get("text") or "").strip()
            if not bc_text:
                continue
            bc_spk = _normalize_speaker(bc.get("speaker"), fallback_idx=0) if bc.get("speaker") else other_speaker
            backchannels.append(
                {
                    "speaker": bc_spk,
                    "text": bc_text,
                    "trigger_ratio": _clamp_ratio(
                        bc.get("trigger_ratio"), default=default_ratios[bc_i % len(default_ratios)]
                    ),
                }
            )

    raw_bgs = item.get("background_speeches")
    if isinstance(raw_bgs, dict):
        raw_bgs = [raw_bgs]
    elif not isinstance(raw_bgs, list):
        raw_bgs = []

    background_speeches: list[dict[str, Any]] = []
    bg_default_ratios = [0.25, 0.58, 0.4, 0.72]
    for bg_i, bg in enumerate(raw_bgs):
        if isinstance(bg, str) and bg.strip():
            background_speeches.append(
                {
                    "text": bg.strip(),
                    "trigger_ratio": bg_default_ratios[bg_i % len(bg_default_ratios)],
                    "speaker_idx": (bg_i % 2) + 1,
                }
            )
        elif isinstance(bg, dict):
            bg_text = str(bg.get("text") or "").strip()
            if not bg_text:
                continue
            try:
                spk_idx = int(bg.get("speaker_idx", (bg_i % 2) + 1))
            except (TypeError, ValueError):
                spk_idx = (bg_i % 2) + 1
            spk_idx = max(1, min(4, spk_idx))
            raw_r = bg.get("trigger_ratio")
            try:
                r = float(raw_r) if raw_r is not None else bg_default_ratios[bg_i % len(bg_default_ratios)]
            except (TypeError, ValueError):
                r = bg_default_ratios[bg_i % len(bg_default_ratios)]
            if 1.0 < r <= 100.0:
                r /= 100.0
            r = round(max(0.05, min(0.85, r)), 2)
            background_speeches.append(
                {
                    "text": bg_text,
                    "trigger_ratio": r,
                    "speaker_idx": spk_idx,
                }
            )

    raw_pause = item.get("hesitation_pause_ms")
    hesitation_pause_ms: int | None = None
    if raw_pause is not None:
        try:
            hesitation_pause_ms = max(200, int(raw_pause))
        except (TypeError, ValueError):
            hesitation_pause_ms = None

    raw_nratio = item.get("noise_trigger_ratio")
    noise_trigger_ratio = _clamp_ratio(raw_nratio, default=0.45) if raw_nratio is not None else None

    raw_tid = item.get("turn_id", idx)
    try:
        turn_id = int(raw_tid)
    except (TypeError, ValueError):
        turn_id = idx

    style_instruct = item.get("style_instruct")
    style_instruct = str(style_instruct).strip() if isinstance(style_instruct, str) and style_instruct.strip() else None

    return {
        "turn_id": turn_id,
        "speaker": speaker,
        "event_type": event_type,
        "text": text,
        "spoken_prefix": spoken_prefix,
        "unspoken_suffix": unspoken_suffix,
        "hesitation_parts": hesitation_parts,
        "hesitation_pause_ms": hesitation_pause_ms,
        "backchannels": backchannels,
        "background_speeches": background_speeches,
        "inject_noise": bool(item.get("inject_noise")),
        "noise_trigger_ratio": noise_trigger_ratio,
        "style_instruct": style_instruct,
    }


def _has_barge_in_pair(turns: list[TurnSpec]) -> bool:
    return any(
        turns[i].speaker == "assistant"
        and turns[i + 1].speaker == "user"
        and turns[i + 1].event_type in _BARGE_IN_TYPES
        for i in range(len(turns) - 1)
    )


def _has_double_start_pair(turns: list[TurnSpec]) -> bool:
    return any(
        turns[i].speaker == "assistant"
        and turns[i].event_type == "double_start"
        and turns[i + 1].speaker == "user"
        and turns[i + 1].event_type == "double_start"
        for i in range(len(turns) - 1)
    )


def _is_valid_short_backchannel(text: str, language: str) -> bool:
    """Enforce ultra-short backchannels (ZH: <=3 chars, EN: <=2 short words) so they never disturb the speaker."""
    stripped = text.strip()
    if not stripped:
        return False
    if language == "en":
        words = _EN_WORD_RE.findall(stripped)
        return 1 <= len(words) <= 2 and len(stripped) <= 14
    core = _BC_PUNCT_RE.sub("", stripped)
    return 1 <= len(core) <= 3


def _enforce_short_backchannels(
    backchannels: list[BackchannelSpec],
    language: str,
    rng: random.Random,
) -> list[BackchannelSpec]:
    if not backchannels:
        return backchannels
    capped = backchannels[:2]
    used_texts: set[str] = set()
    repaired: list[BackchannelSpec] = []
    for bc in capped:
        txt = bc.text.strip()
        if not _is_valid_short_backchannel(txt, language):
            pool = BACKCHANNEL_POOL[language].get(bc.speaker, BACKCHANNEL_POOL[language]["assistant"])
            candidates = [c for c in pool if c not in used_texts] or pool
            txt = rng.choice(candidates)
        used_texts.add(txt)
        repaired.append(BackchannelSpec(speaker=bc.speaker, text=txt, trigger_ratio=bc.trigger_ratio))

    if len(repaired) == 2:
        repaired.sort(key=lambda x: x.trigger_ratio)
        if repaired[1].trigger_ratio - repaired[0].trigger_ratio < 0.25:
            repaired[0].trigger_ratio = 0.32
            repaired[1].trigger_ratio = 0.68
    return repaired


def _normalize_turns(raw_turns: list[dict[str, Any]], plan: DialoguePlan) -> list[TurnSpec]:
    """Validate, repair minor 8B LLM formatting quirks, and enforce full-duplex pattern semantics."""
    rng = random.Random(plan.seed + 7919)
    turns: list[TurnSpec] = []

    for i, item in enumerate(raw_turns, start=1):
        if not isinstance(item, dict):
            continue
        sanitized = _sanitize_raw_turn(item, idx=i, plan=plan)
        turn = TurnSpec.model_validate(sanitized)

        # If model provided hesitation_parts on a user turn but left event_type='normal', promote it
        if turn.speaker == "user" and turn.hesitation_parts and len(turn.hesitation_parts) >= 2:
            if turn.event_type == "normal":
                turn.event_type = "user_hesitation"

        # Ensure user_hesitation has 2 split parts
        if turn.event_type == "user_hesitation" and (
            not turn.hesitation_parts or len(turn.hesitation_parts) < 2
        ):
            mid = max(2, len(turn.text) // 2)
            turn.hesitation_parts = [turn.text[:mid].strip(), turn.text[mid:].strip()]

        # Ensure backchannel turns actually carry a language-matched short backchannel (<=3 ZH chars / <=2 EN words)
        if turn.event_type == "user_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["user"])
            turn.backchannels = [BackchannelSpec(speaker="user", text=bc_text, trigger_ratio=0.5)]
        elif turn.event_type == "assistant_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["assistant"])
            turn.backchannels = [BackchannelSpec(speaker="assistant", text=bc_text, trigger_ratio=0.5)]
        if turn.backchannels:
            turn.backchannels = _enforce_short_backchannels(turn.backchannels, plan.language, rng)

        if turn.event_type == "noise_interference":
            turn.inject_noise = True
            if turn.noise_trigger_ratio is None:
                turn.noise_trigger_ratio = round(rng.uniform(0.3, 0.7), 2)

        if turn.event_type in ("bystander_during_user", "bystander_during_assistant") and not turn.background_speeches:
            pool = BYSTANDER_POOL[plan.language]
            n_bg = rng.choice([1, 2])
            chosen = rng.sample(pool, k=min(n_bg, len(pool)))
            ratios = [0.25, 0.58]
            turn.background_speeches = [
                BackgroundSpeechSpec(text=txt, trigger_ratio=ratios[k], speaker_idx=k + 1)
                for k, txt in enumerate(chosen)
            ]

        turns.append(turn)

    if len(turns) < 2:
        raise ValueError("Dialogue script must contain at least 2 turns.")

    # Auto-promote barge-in if assistant turn has spoken_prefix + unspoken_suffix followed by a user turn
    target_barge_type = plan.pattern if plan.pattern in _BARGE_IN_TYPES else "barge_in_pivot"
    for idx in range(len(turns) - 1):
        if (
            turns[idx].speaker == "assistant"
            and turns[idx].spoken_prefix
            and turns[idx].unspoken_suffix
            and turns[idx + 1].speaker == "user"
            and turns[idx + 1].event_type == "normal"
        ):
            turns[idx + 1].event_type = target_barge_type  # type: ignore[assignment]

    # Guarantee every barge-in user turn has a preceding assistant turn with spoken_prefix & unspoken_suffix
    for idx in range(1, len(turns)):
        if turns[idx].speaker == "user" and turns[idx].event_type in _BARGE_IN_TYPES:
            prev = turns[idx - 1]
            if prev.speaker == "assistant" and (not prev.spoken_prefix or not prev.unspoken_suffix):
                txt = prev.text.strip()
                if plan.language == "en":
                    words = txt.split()
                    split_i = max(2, int(len(words) * 0.55))
                    prev.spoken_prefix = " ".join(words[:split_i])
                    prev.unspoken_suffix = " " + " ".join(words[split_i:]) if split_i < len(words) else ""
                else:
                    split_i = max(4, int(len(txt) * 0.55))
                    prev.spoken_prefix = txt[:split_i]
                    prev.unspoken_suffix = txt[split_i:]

    # Auto-pair double_start if model only tagged one side of an adjacent (assistant, user) pair
    if plan.pattern == "double_start" and not _has_double_start_pair(turns):
        for idx in range(len(turns) - 1):
            if turns[idx].speaker == "assistant" and turns[idx + 1].speaker == "user":
                if turns[idx].event_type == "double_start" or turns[idx + 1].event_type == "double_start":
                    turns[idx].event_type = "double_start"
                    turns[idx + 1].event_type = "double_start"
                    break

    # Keep bystander_during_user and bystander_during_assistant cleanly separated and guaranteed present
    if plan.pattern == "bystander_during_user":
        pool = BYSTANDER_POOL[plan.language]
        for t in turns:
            if t.speaker == "assistant":
                t.background_speeches = []
                if t.event_type in ("bystander_during_user", "bystander_during_assistant"):
                    t.event_type = "normal"
        if not any(t.speaker == "user" and t.background_speeches for t in turns):
            for t in turns:
                if t.speaker == "user":
                    t.event_type = "bystander_during_user"
                    n_bg = rng.choice([1, 2])
                    chosen = rng.sample(pool, k=min(n_bg, len(pool)))
                    t.background_speeches = [
                        BackgroundSpeechSpec(text=txt, trigger_ratio=[0.22, 0.55][k], speaker_idx=k + 1)
                        for k, txt in enumerate(chosen)
                    ]
                    break
    elif plan.pattern == "bystander_during_assistant":
        pool = BYSTANDER_POOL[plan.language]
        for t in turns:
            if t.speaker == "user":
                t.background_speeches = []
                if t.event_type in ("bystander_during_user", "bystander_during_assistant"):
                    t.event_type = "normal"
        if not any(t.speaker == "assistant" and t.background_speeches for t in turns):
            for t in turns:
                if t.speaker == "assistant":
                    t.event_type = "bystander_during_assistant"
                    n_bg = rng.choice([1, 2])
                    chosen = rng.sample(pool, k=min(n_bg, len(pool)))
                    t.background_speeches = [
                        BackgroundSpeechSpec(text=txt, trigger_ratio=[0.28, 0.6][k], speaker_idx=k + 1)
                        for k, txt in enumerate(chosen)
                    ]
                    break

    # For noise_interference, the LLM prompt intentionally omits noise instructions so the dialogue
    # text stays 100% pure & natural; attach the noise injection trigger programmatically here.
    if plan.pattern == "noise_interference" and not any(t.speaker == "assistant" and t.inject_noise for t in turns):
        asst_turns = [t for t in turns if t.speaker == "assistant"]
        if asst_turns:
            # Prefer the first substantive assistant turn (typically Turn 2), else the longest assistant turn
            target = next((t for t in asst_turns if len(t.text) >= 15), max(asst_turns, key=lambda t: len(t.text)))
            target.event_type = "noise_interference"
            target.inject_noise = True
            target.noise_trigger_ratio = round(rng.uniform(0.25, 0.70), 2)

    # Reject scripts where the LLM broke the fourth wall (e.g. mentioning "环境噪声干扰" in spoken text)
    _verify_no_meta_leakage(turns)

    # Strict semantic check: never silently accept a plain dialogue when a full-duplex pattern was planned
    _verify_pattern_present(turns, plan)
    return turns


def _verify_no_meta_leakage(turns: list[TurnSpec]) -> None:
    for t in turns:
        m = _META_LEAK_RE.search(t.text)
        if m:
            raise ValueError(
                f"Turn {t.turn_id} ({t.speaker}) leaked prompt meta-text {m.group(0)!r} into spoken dialogue: {t.text!r}"
            )


def _verify_pattern_present(turns: list[TurnSpec], plan: DialoguePlan) -> None:
    p = plan.pattern
    has_hesitation = any(
        t.speaker == "user" and t.event_type == "user_hesitation" and t.hesitation_parts and len(t.hesitation_parts) >= 2
        for t in turns
    )
    has_barge_in = _has_barge_in_pair(turns)
    has_user_bc = any(
        t.speaker == "assistant" and any(bc.speaker == "user" for bc in t.backchannels) for t in turns
    )
    has_asst_bc = any(
        t.speaker == "user" and any(bc.speaker == "assistant" for bc in t.backchannels) for t in turns
    )
    has_noise = any(t.speaker == "assistant" and t.inject_noise for t in turns)
    has_bg_user = any(t.speaker == "user" and bool(t.background_speeches) for t in turns)
    has_bg_asst = any(t.speaker == "assistant" and bool(t.background_speeches) for t in turns)
    has_double = _has_double_start_pair(turns)

    if p == "user_hesitation_hold" and not has_hesitation:
        raise ValueError("Pattern user_hesitation_hold missing user_hesitation turn with hesitation_parts.")
    if p in _BARGE_IN_TYPES and not has_barge_in:
        raise ValueError(f"Pattern {p} missing assistant->user barge-in pair.")
    if p == "user_backchannel" and not has_user_bc:
        raise ValueError("Pattern user_backchannel missing user backchannel on assistant turn.")
    if p == "assistant_backchannel" and not has_asst_bc:
        raise ValueError("Pattern assistant_backchannel missing assistant backchannel on user turn.")
    if p == "noise_interference" and not has_noise:
        raise ValueError("Pattern noise_interference missing inject_noise on assistant turn.")
    if p == "bystander_during_user" and not has_bg_user:
        raise ValueError("Pattern bystander_during_user requires background_speeches during a user turn.")
    if p == "bystander_during_assistant" and not has_bg_asst:
        raise ValueError("Pattern bystander_during_assistant requires background_speeches during an assistant turn.")
    if p == "double_start" and not has_double:
        raise ValueError("Pattern double_start missing adjacent assistant+user double_start turns.")
    if p == "multi_turn_mixed":
        distinct_events = sum(
            [has_hesitation, has_barge_in, has_user_bc or has_asst_bc, has_noise, has_bg_user or has_bg_asst, has_double]
        )
        if distinct_events < 2:
            raise ValueError(
                f"Pattern multi_turn_mixed requires >=2 distinct full-duplex events, got {distinct_events}."
            )


async def generate_dialogue_script(
    plan: DialoguePlan,
    llm_router: WeightedRouter[TextLLMProvider],
    max_retries: int = 3,
) -> DialogueScript:
    """Stage 1: Generate a structured, validated full-duplex DialogueScript using TextLLM."""
    rng = random.Random(plan.seed)
    messages = build_script_messages(plan)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        llm = llm_router.pick(rng=rng)
        try:
            raw = await llm.generate(messages=messages, json_mode=True)
            parsed = _extract_json_object(raw)
            raw_turns = parsed.get("turns")
            if not isinstance(raw_turns, list) or not raw_turns:
                raise ValueError("JSON missing non-empty `turns` list.")
            turns = _normalize_turns(raw_turns, plan)
            if plan.user_emotion_instruct:
                for t in turns:
                    if t.speaker == "user" and not t.style_instruct:
                        t.style_instruct = plan.user_emotion_instruct
            if plan.bystander_emotion_instruct:
                for t in turns:
                    for bg in t.background_speeches:
                        if not bg.style_instruct:
                            bg.style_instruct = plan.bystander_emotion_instruct
            return DialogueScript(
                sample_id=plan.sample_id,
                pattern=plan.pattern,
                language=plan.language,
                scenario=plan.scenario,
                user_persona=plan.user_persona,
                assistant_persona=plan.assistant_persona,
                planned_events=plan.planned_events,
                turns=turns,
                seed=plan.seed,
                llm_model=llm.name,
                user_emotion=plan.user_emotion,
                user_emotion_instruct=plan.user_emotion_instruct,
                bystander_scenario=plan.bystander_scenario if plan.pattern in ("bystander_during_user", "bystander_during_assistant") else None,
                bystander_emotion=plan.bystander_emotion if plan.pattern in ("bystander_during_user", "bystander_during_assistant") else None,
                bystander_emotion_instruct=plan.bystander_emotion_instruct if plan.pattern in ("bystander_during_user", "bystander_during_assistant") else None,
            )
        except Exception as exc:
            last_err = exc
            logger.info(
                "Script attempt %d/%d failed for %s (%s): %s",
                attempt + 1,
                max_retries,
                plan.sample_id,
                plan.pattern,
                exc,
            )

    raise RuntimeError(f"Failed to generate valid script for {plan.sample_id}: {last_err}")
