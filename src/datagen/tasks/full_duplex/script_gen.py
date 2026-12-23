from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from datagen.core.schema import BackchannelSpec, BackgroundSpeechSpec, DialogueScript, TurnSpec
from datagen.providers.base import TextLLMProvider, WeightedRouter
from datagen.tasks.full_duplex.planner import (
    BACKCHANNEL_POOL,
    BYSTANDER_POOL,
    DialoguePlan,
    build_barge_in_pass1_messages,
    build_barge_in_pass2_messages,
    build_script_messages,
    get_effective_mixed_slots,
    plan_has_bystander,
    plan_uses_two_pass,
)

logger = logging.getLogger(__name__)

_BARGE_IN_TYPES = {"barge_in_modify", "barge_in_correction", "barge_in_pivot", "barge_in_stop"}
_VALID_EVENT_TYPES = {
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


_EN_FILLER_WORDS = {
    "uh", "uhh", "uhhh", "um", "umm", "ummm", "hmm", "hmmm", "hm",
    "er", "err", "ah", "ahh", "oh", "well", "so", "like", "huh", "mhm", "mm",
}
_EN_FILLER_ONLY_RE = re.compile(
    r"^(?:uh+|um+|hmm+|hm+|er+|ah+|oh+|well|so|like|wait|hold\s+on|let\s+me\s+(?:see|think)|"
    r"actually|basically|you\s+know|i\s+mean)"
    r"(?:[\s,.;:!?~…\-—]+(?:uh+|um+|hmm+|hm+|er+|ah+|oh+|well|so|like|wait|hold\s+on|"
    r"let\s+me\s+(?:see|think)|actually|basically|you\s+know|i\s+mean))*$",
    re.IGNORECASE,
)
_ZH_FILLER_ONLY_RE = re.compile(
    r"^(?:嗯+|呃+|啊+|哦+|哎+|诶+|唉+|那个|这个|就是|让我想想|我想想|我想一下|等一下|等等|其实|怎么说呢|那个什么)+$"
)
_ZH_LEADING_FILLER_RE = re.compile(
    r"^(?:嗯+|呃+|啊+|哦+|哎+|诶+|唉+|那个什么|那个|这个|就是|让我想想|我想想|我想一下|等一下|等等)+"
)


def _is_valid_hesitation_parts(parts: list[str] | None, language: str) -> tuple[bool, str]:
    """Reject filler-only hesitation prefixes (e.g. 'Hmm,' / '嗯，') and require substantive mid-thought pauses."""
    if not parts or len(parts) < 2:
        return False, "missing 2 hesitation parts"
    p0 = parts[0].strip()
    p1 = parts[1].strip()
    if not p0 or not p1:
        return False, "empty hesitation part"

    if language == "en":
        p0_clean = p0.strip(" \t\r\n.,!?;:~…-—'\"()[]")
        if not p0_clean or _EN_FILLER_ONLY_RE.fullmatch(p0_clean):
            return False, f"filler-only first part {p0!r}"
        words0 = _EN_WORD_RE.findall(p0_clean.lower())
        substantive0 = [w for w in words0 if w not in _EN_FILLER_WORDS]
        words1 = _EN_WORD_RE.findall(p1.lower())
        if len(words0) < 3 or len(substantive0) < 2:
            return False, f"first part too short/unsubstantive {p0!r}"
        if len(words1) < 2:
            return False, f"second part too short {p1!r}"
        return True, ""

    p0_core = _BC_PUNCT_RE.sub("", p0)
    p1_core = _BC_PUNCT_RE.sub("", p1)
    if not p0_core or _ZH_FILLER_ONLY_RE.fullmatch(p0_core):
        return False, f"filler-only first part {p0!r}"
    substantive_zh = _ZH_LEADING_FILLER_RE.sub("", p0_core)
    if len(substantive_zh) < 4:
        return False, f"first part too short/unsubstantive {p0!r}"
    if len(p1_core) < 3:
        return False, f"second part too short {p1!r}"
    return True, ""


def _split_hesitation_cleanly(text: str, language: str) -> list[str] | None:
    """Fallback split on word/clause boundary when LLM omitted hesitation_parts."""
    s = text.strip()
    if not s:
        return None
    if language == "en":
        words = s.split()
        if len(words) < 6:
            return None
        mid = max(3, min(len(words) - 3, len(words) // 2))
        parts = [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]
    else:
        if len(s) < 8:
            return None
        mid = max(4, min(len(s) - 4, len(s) // 2))
        parts = [s[:mid].strip(), s[mid:].strip()]
    ok, _ = _is_valid_hesitation_parts(parts, language)
    return parts if ok else None


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = _THINK_TAG_RE.sub("", raw or "").strip()
    if not text:
        raise ValueError("Empty LLM response content (check thinking mode or max_tokens).")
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


def _clamp_ratio(val: Any, default: float = 0.5, lo: float = 0.08, hi: float = 0.90) -> float:
    try:
        r = float(val)
    except (TypeError, ValueError):
        return default
    if 1.0 < r <= 100.0:
        r /= 100.0
    return round(max(lo, min(hi, r)), 2)


def _normalize_event_type(raw_ev: Any, speaker: str, plan: DialoguePlan) -> str:
    s = str(raw_ev or "normal").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_EVENT_TYPES:
        return s
    if s in ("user_hesitation_hold", "hesitation", "hesitation_hold", "hesitation_pause"):
        return "user_hesitation"
    if s in ("barge_in", "interrupt", "interruption", "user_barge_in", "bargein"):
        return plan.pattern if plan.pattern in _BARGE_IN_TYPES else "barge_in_pivot"
    if "modify" in s and "barge" in s:
        return "barge_in_modify"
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
    if raw_text is None or not str(raw_text).strip():
        for alias in ("content", "utterance", "dialogue", "speech", "message", "transcript", "spoken_text"):
            cand = item.get(alias)
            if isinstance(cand, str) and cand.strip():
                raw_text = cand
                break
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


def _max_backchannels_for_text(text: str, language: str) -> int:
    """Estimate maximum natural backchannels that fit comfortably inside a turn's utterance length."""
    if language == "en":
        n_words = len(_EN_WORD_RE.findall(text))
        if n_words < 7:
            return 1
        if n_words < 13:
            return 2
        if n_words < 20:
            return 3
        return 4
    n_chars = len(_BC_PUNCT_RE.sub("", text))
    if n_chars < 10:
        return 1
    if n_chars < 18:
        return 2
    if n_chars < 28:
        return 3
    return 4


def _sample_diverse_backchannel_ratios(count: int, rng: random.Random) -> list[float]:
    """Sample diverse non-overlapping trigger ratios across [0.09, 0.89] (early/mid/late/wide/clustered)."""
    count = max(1, min(4, count))
    if count == 1:
        zone = rng.choice(["early", "middle", "late"])
        if zone == "early":
            ratios = [rng.uniform(0.10, 0.30)]
        elif zone == "middle":
            ratios = [rng.uniform(0.35, 0.65)]
        else:
            ratios = [rng.uniform(0.68, 0.88)]
    elif count == 2:
        profile = rng.choice(["wide", "early_pair", "late_pair", "mid_spread"])
        if profile == "wide":
            ratios = [rng.uniform(0.10, 0.28), rng.uniform(0.70, 0.88)]
        elif profile == "early_pair":
            ratios = [rng.uniform(0.10, 0.24), rng.uniform(0.38, 0.54)]
        elif profile == "late_pair":
            ratios = [rng.uniform(0.45, 0.60), rng.uniform(0.73, 0.88)]
        else:
            ratios = [rng.uniform(0.24, 0.42), rng.uniform(0.56, 0.76)]
    elif count == 3:
        profile = rng.choice(["full_span", "front_loaded", "back_loaded"])
        if profile == "full_span":
            ratios = [rng.uniform(0.10, 0.23), rng.uniform(0.41, 0.58), rng.uniform(0.74, 0.88)]
        elif profile == "front_loaded":
            ratios = [rng.uniform(0.10, 0.20), rng.uniform(0.34, 0.46), rng.uniform(0.60, 0.78)]
        else:
            ratios = [rng.uniform(0.20, 0.34), rng.uniform(0.48, 0.62), rng.uniform(0.76, 0.89)]
    else:
        ratios = [
            rng.uniform(0.09, 0.18),
            rng.uniform(0.31, 0.42),
            rng.uniform(0.54, 0.66),
            rng.uniform(0.77, 0.89),
        ]

    ratios.sort()
    # Guarantee minimum separation >= 0.14 and valid [0.09, 0.89] bounds
    out: list[float] = []
    for r in ratios:
        if out and r - out[-1] < 0.14:
            r = out[-1] + 0.14
        out.append(round(max(0.09, min(0.89, r)), 2))
    return out


def _enforce_short_backchannels(
    backchannels: list[BackchannelSpec],
    language: str,
    rng: random.Random,
    *,
    turn_text: str = "",
    listener_speaker: str | None = None,
    target_count: int | None = None,
) -> list[BackchannelSpec]:
    if not backchannels and not target_count:
        return []
    spk = listener_speaker or (backchannels[0].speaker if backchannels else "assistant")
    pool = BACKCHANNEL_POOL[language].get(spk, BACKCHANNEL_POOL[language]["assistant"])

    max_allowed = _max_backchannels_for_text(turn_text, language) if turn_text else 4
    desired = target_count if target_count is not None else len(backchannels)
    desired = max(1, min(4, desired, max_allowed))

    cleaned_texts: list[str] = []
    for bc in backchannels:
        txt = bc.text.strip()
        if _is_valid_short_backchannel(txt, language):
            if not cleaned_texts or cleaned_texts[-1] != txt:
                cleaned_texts.append(txt)
        else:
            prev = cleaned_texts[-1] if cleaned_texts else None
            candidates = [c for c in pool if c != prev and c not in cleaned_texts] or [c for c in pool if c != prev] or pool
            cleaned_texts.append(rng.choice(candidates))

    if len(cleaned_texts) > desired:
        cleaned_texts = cleaned_texts[:desired]
    while len(cleaned_texts) < desired:
        prev = cleaned_texts[-1] if cleaned_texts else None
        candidates = [c for c in pool if c != prev and c not in cleaned_texts] or [c for c in pool if c != prev] or pool
        cleaned_texts.append(rng.choice(candidates))

    ratios = _sample_diverse_backchannel_ratios(len(cleaned_texts), rng)
    return [
        BackchannelSpec(speaker=spk, text=txt, trigger_ratio=ratio)  # type: ignore[arg-type]
        for txt, ratio in zip(cleaned_texts, ratios)
    ]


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

        # Validate user_hesitation parts strictly: forbid filler-only prefixes like 'Hmm,' / '嗯，'
        if turn.event_type == "user_hesitation":
            if turn.hesitation_parts and len(turn.hesitation_parts) >= 2:
                ok_hes, hes_reason = _is_valid_hesitation_parts(turn.hesitation_parts, plan.language)
                if not ok_hes:
                    raise ValueError(f"Turn {turn.turn_id} invalid user_hesitation ({hes_reason}).")
            else:
                split_parts = _split_hesitation_cleanly(turn.text, plan.language)
                if split_parts is None:
                    raise ValueError(f"Turn {turn.turn_id} user_hesitation missing valid split parts: {turn.text!r}")
                turn.hesitation_parts = split_parts

        # Ensure backchannel turns carry valid short backchannels with diverse counts & timings
        if turn.event_type == "user_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["user"])
            turn.backchannels = [BackchannelSpec(speaker="user", text=bc_text, trigger_ratio=0.5)]
        elif turn.event_type == "assistant_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["assistant"])
            turn.backchannels = [BackchannelSpec(speaker="assistant", text=bc_text, trigger_ratio=0.5)]
        if turn.backchannels and plan.pattern not in ("user_backchannel", "assistant_backchannel"):
            listener = "user" if turn.speaker == "assistant" else "assistant"
            turn.backchannels = _enforce_short_backchannels(
                turn.backchannels,
                plan.language,
                rng,
                turn_text=turn.text,
                listener_speaker=listener,
            )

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
    mixed_slots = get_effective_mixed_slots(plan) if plan.pattern == "multi_turn_mixed" else []
    planned_mixed_barge = next((s.barge_in_type for s in mixed_slots if s.is_interrupted_assistant and s.barge_in_type), None)
    target_barge_type = (
        plan.pattern if plan.pattern in _BARGE_IN_TYPES else (planned_mixed_barge or "barge_in_pivot")
    )
    for idx in range(len(turns) - 1):
        if (
            turns[idx].speaker == "assistant"
            and turns[idx].spoken_prefix
            and turns[idx].unspoken_suffix
            and turns[idx + 1].speaker == "user"
            and turns[idx + 1].event_type == "normal"
        ):
            turns[idx + 1].event_type = target_barge_type  # type: ignore[assignment]

    # Enforce planned multi_turn_mixed slot semantics (noise injection, double_start pairing, clean non-collision)
    if plan.pattern == "multi_turn_mixed" and mixed_slots:
        planned_noise_tids = {s.turn_id for s in mixed_slots if s.event_type == "noise_interference"}
        for t in turns:
            if t.turn_id in planned_noise_tids and t.speaker == "assistant" and not (t.spoken_prefix and t.unspoken_suffix):
                t.event_type = "noise_interference"
                t.inject_noise = True
                if t.noise_trigger_ratio is None:
                    t.noise_trigger_ratio = round(rng.uniform(0.25, 0.70), 2)
        if any(s.event_type == "double_start" for s in mixed_slots) and not _has_double_start_pair(turns):
            for s_idx in range(len(mixed_slots) - 1):
                if (
                    mixed_slots[s_idx].event_type == "double_start"
                    and mixed_slots[s_idx + 1].event_type == "double_start"
                    and s_idx + 1 < len(turns)
                    and turns[s_idx].speaker == "assistant"
                    and turns[s_idx + 1].speaker == "user"
                ):
                    turns[s_idx].event_type = "double_start"
                    turns[s_idx + 1].event_type = "double_start"
                    break
        # Prevent conflicting overlays on interrupted assistant turns or double_start turns
        for idx, t in enumerate(turns):
            is_cut_asst = (
                t.speaker == "assistant"
                and idx + 1 < len(turns)
                and turns[idx + 1].speaker == "user"
                and turns[idx + 1].event_type in _BARGE_IN_TYPES
            )
            if is_cut_asst or t.event_type == "double_start":
                t.backchannels = []
                t.background_speeches = []
                t.inject_noise = False
                if is_cut_asst:
                    t.event_type = "normal"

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

    # Enforce diverse backchannel count (1~4), timing (early/mid/late/wide), and turn position
    # so models cannot learn spurious shortcuts like "always 2 backchannels in the middle of Turn 2".
    if plan.pattern in ("user_backchannel", "assistant_backchannel"):
        host_speaker = "assistant" if plan.pattern == "user_backchannel" else "user"
        listener_speaker = "user" if plan.pattern == "user_backchannel" else "assistant"
        bc_event = plan.pattern
        host_turns = [t for t in turns if t.speaker == host_speaker]

        if host_turns:
            if plan.backchannel_turn_mode == "multi_turn" and len(host_turns) >= 2:
                selected = [host_turns[0], host_turns[-1]]
                for sel in selected:
                    sel.event_type = bc_event  # type: ignore[assignment]
                    sub_count = rng.choices([1, 2, 3], weights=[0.35, 0.40, 0.25], k=1)[0]
                    sel.backchannels = _enforce_short_backchannels(
                        sel.backchannels,
                        plan.language,
                        rng,
                        turn_text=sel.text,
                        listener_speaker=listener_speaker,
                        target_count=sub_count,
                    )
            else:
                if plan.backchannel_turn_mode == "late_turn" and len(host_turns) >= 2:
                    preferred = host_turns[-1]
                else:
                    existing = [t for t in host_turns if t.backchannels]
                    preferred = existing[0] if existing else host_turns[0]
                if (
                    len(host_turns) >= 2
                    and _max_backchannels_for_text(preferred.text, plan.language) < plan.backchannel_count
                ):
                    longest = max(host_turns, key=lambda t: len(t.text))
                    if _max_backchannels_for_text(longest.text, plan.language) > _max_backchannels_for_text(
                        preferred.text, plan.language
                    ):
                        preferred = longest
                for t in host_turns:
                    if t is not preferred and t.backchannels:
                        t.backchannels = []
                        if t.event_type == bc_event:
                            t.event_type = "normal"
                preferred.event_type = bc_event  # type: ignore[assignment]
                preferred.backchannels = _enforce_short_backchannels(
                    preferred.backchannels,
                    plan.language,
                    rng,
                    turn_text=preferred.text,
                    listener_speaker=listener_speaker,
                    target_count=plan.backchannel_count,
                )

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
            [has_hesitation, has_barge_in, has_user_bc, has_asst_bc, has_noise, has_bg_user, has_bg_asst, has_double]
        )
        if distinct_events < 2:
            raise ValueError(
                f"Pattern multi_turn_mixed requires >=2 distinct full-duplex events, got {distinct_events}."
            )


def _has_sufficient_unspoken_suffix(suffix: str, language: str) -> bool:
    """Ensure unspoken_suffix has enough length so audio renderer clamping never eats into spoken_prefix."""
    s = suffix.strip()
    if not s:
        return False
    if language == "en":
        return len(_EN_WORD_RE.findall(s)) >= 4
    return len(_BC_PUNCT_RE.sub("", s)) >= 6


async def _generate_two_pass_barge_in_raw_turns(
    plan: DialoguePlan,
    llm: TextLLMProvider,
) -> list[dict[str, Any]]:
    """Physical information-isolated two-pass generation for barge-in patterns.

    Pass 1 generates turns up to the interrupted assistant turn (with `spoken_prefix` + `unspoken_suffix`).
    Pass 2 NEVER receives `unspoken_suffix` — it sees ONLY `[prior turns, truncated spoken_prefix]` —
    so neither User Turn 3 nor Assistant Turn 4 can leak or hallucinate unspoken facts!
    """
    mixed_slots = get_effective_mixed_slots(plan) if plan.pattern == "multi_turn_mixed" else []
    cut_idx = next((idx for idx, s in enumerate(mixed_slots) if s.is_interrupted_assistant), 3) if mixed_slots else 1
    p1_slots = mixed_slots[: cut_idx + 1] if mixed_slots else []
    p2_slots = mixed_slots[cut_idx + 1 :] if mixed_slots else []
    target_barge_ev = (
        (mixed_slots[cut_idx].barge_in_type or "barge_in_pivot")
        if mixed_slots
        else plan.pattern
    )

    pass1_msgs = build_barge_in_pass1_messages(plan)
    raw1 = await llm.generate(messages=pass1_msgs, json_mode=True, max_tokens=4096)
    parsed1 = _extract_json_object(raw1)
    p1_turns = parsed1.get("turns")
    if not isinstance(p1_turns, list) or len(p1_turns) < 2:
        raise ValueError("Pass 1 JSON missing >=2 turns.")

    # Sanitize Pass 1 turns and validate the final interrupted assistant turn
    cleaned_p1: list[dict[str, Any]] = []
    for idx, item in enumerate(p1_turns[: len(p1_slots) or len(p1_turns)], start=1):
        if not isinstance(item, dict):
            continue
        san = _sanitize_raw_turn(item, idx=idx, plan=plan)
        if p1_slots and idx - 1 < len(p1_slots):
            san["speaker"] = p1_slots[idx - 1].speaker
        cleaned_p1.append(san)

    if len(cleaned_p1) < 2 or cleaned_p1[-1]["speaker"] != "assistant":
        raise ValueError("Pass 1 must end with an assistant turn to be interrupted.")
    if p1_slots and len(cleaned_p1) != len(p1_slots):
        raise ValueError(f"Pass 1 returned {len(cleaned_p1)} turns, expected {len(p1_slots)}.")

    asst_turn = cleaned_p1[-1]
    prefix = (asst_turn.get("spoken_prefix") or "").strip()
    suffix = asst_turn.get("unspoken_suffix") or ""

    # If the LLM omitted split fields in Pass 1, split deterministically BEFORE Pass 2 starts
    # so Pass 2 is STILL 100% blind to `unspoken_suffix`!
    if not prefix or not _has_sufficient_unspoken_suffix(suffix, plan.language):
        full_txt = str(asst_turn.get("text") or "").strip()
        ratio = 0.28 if target_barge_ev == "barge_in_modify" else 0.50
        if plan.language == "en":
            words = full_txt.split()
            if len(words) < 7:
                raise ValueError("Pass 1 assistant turn too short to split cleanly.")
            split_i = max(3, min(len(words) - 4, int(len(words) * ratio)))
            prefix = " ".join(words[:split_i])
            suffix = " " + " ".join(words[split_i:])
        else:
            if len(full_txt) < 12:
                raise ValueError("Pass 1 assistant turn too short to split cleanly.")
            split_i = max(4, min(len(full_txt) - 6, int(len(full_txt) * ratio)))
            prefix = full_txt[:split_i]
            suffix = full_txt[split_i:]
        asst_turn["spoken_prefix"] = prefix
        asst_turn["unspoken_suffix"] = suffix
        asst_turn["text"] = f"{prefix}{suffix}"

    if not _has_sufficient_unspoken_suffix(suffix, plan.language):
        raise ValueError("Pass 1 unspoken_suffix too short after split.")

    # Pass 2: physically strip `unspoken_suffix` — feed ONLY prior turns + `spoken_prefix`!
    prior_for_p2 = [{"speaker": t["speaker"], "text": t["text"]} for t in cleaned_p1[:-1]]
    pass2_msgs = build_barge_in_pass2_messages(
        plan=plan,
        prior_turns=prior_for_p2,
        truncated_asst_prefix=prefix,
    )
    raw2 = await llm.generate(messages=pass2_msgs, json_mode=True, max_tokens=4096)
    parsed2 = _extract_json_object(raw2)
    p2_turns = parsed2.get("turns")
    if not isinstance(p2_turns, list) or len(p2_turns) < 1:
        raise ValueError("Pass 2 JSON missing continuation turns.")

    max_p2 = len(p2_slots) if p2_slots else 2
    cleaned_p2: list[dict[str, Any]] = []
    base_tid = len(cleaned_p1)
    for k, item in enumerate(p2_turns[:max_p2], start=1):
        if not isinstance(item, dict):
            continue
        san = _sanitize_raw_turn(item, idx=base_tid + k, plan=plan)
        san["turn_id"] = base_tid + k
        if k == 1:
            san["speaker"] = "user"
            san["event_type"] = target_barge_ev
        elif p2_slots and k - 1 < len(p2_slots):
            slot = p2_slots[k - 1]
            san["speaker"] = slot.speaker
            if slot.event_type == "double_start":
                san["event_type"] = "double_start"
        else:
            san["speaker"] = "assistant"
            san["event_type"] = "normal"
        cleaned_p2.append(san)

    if not cleaned_p2 or cleaned_p2[0]["speaker"] != "user":
        raise ValueError("Pass 2 must begin with the interrupting user turn.")
    if p2_slots and len(cleaned_p2) != len(p2_slots):
        raise ValueError(f"Pass 2 returned {len(cleaned_p2)} turns, expected {len(p2_slots)}.")

    # Re-index turn_ids sequentially 1..N
    merged = cleaned_p1 + cleaned_p2
    for tid, t in enumerate(merged, start=1):
        t["turn_id"] = tid
    return merged


async def generate_dialogue_script(
    plan: DialoguePlan,
    llm_router: WeightedRouter[TextLLMProvider],
    max_retries: int = 3,
) -> DialogueScript:
    """Stage 1: Generate a structured, validated full-duplex DialogueScript using TextLLM."""
    rng = random.Random(plan.seed)
    use_two_pass = plan_uses_two_pass(plan)
    messages = None if use_two_pass else build_script_messages(plan)
    has_bg = plan_has_bystander(plan)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        llm = llm_router.pick(rng=rng)
        try:
            if use_two_pass:
                raw_turns = await _generate_two_pass_barge_in_raw_turns(plan=plan, llm=llm)
            else:
                assert messages is not None
                raw = await llm.generate(messages=messages, json_mode=True, max_tokens=4096)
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
                bystander_scenario=plan.bystander_scenario if has_bg else None,
                bystander_emotion=plan.bystander_emotion if has_bg else None,
                bystander_emotion_instruct=plan.bystander_emotion_instruct if has_bg else None,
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
