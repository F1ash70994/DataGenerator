from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from datagen.core.schema import BackchannelSpec, DialogueScript, TurnSpec
from datagen.providers.base import TextLLMProvider, WeightedRouter
from datagen.tasks.full_duplex.planner import BACKCHANNEL_POOL, DialoguePlan, build_script_messages

logger = logging.getLogger(__name__)

_BARGE_IN_TYPES = {"barge_in_correction", "barge_in_pivot", "barge_in_stop"}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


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


def _normalize_turns(raw_turns: list[dict[str, Any]], plan: DialoguePlan) -> list[TurnSpec]:
    """Validate and lightly repair minor small-LLM formatting quirks so Stage 2 never crashes."""
    rng = random.Random(plan.seed + 7919)
    turns: list[TurnSpec] = []

    for i, item in enumerate(raw_turns, start=1):
        turn = TurnSpec.model_validate({**item, "turn_id": item.get("turn_id", i)})
        # Reconcile spoken_prefix + unspoken_suffix with text
        if turn.spoken_prefix and turn.unspoken_suffix:
            turn.text = f"{turn.spoken_prefix}{turn.unspoken_suffix}"
        elif turn.hesitation_parts and len(turn.hesitation_parts) >= 2:
            if not turn.text.strip():
                sep = "……" if plan.language == "zh" else "... "
                turn.text = sep.join(turn.hesitation_parts)

        # Ensure user_hesitation has 2 split parts
        if turn.event_type == "user_hesitation" and (
            not turn.hesitation_parts or len(turn.hesitation_parts) < 2
        ):
            mid = max(2, len(turn.text) // 2)
            turn.hesitation_parts = [turn.text[:mid].strip(), turn.text[mid:].strip()]

        # Ensure backchannel turns actually carry a language-matched backchannel
        if turn.event_type == "user_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["user"])
            turn.backchannels = [BackchannelSpec(speaker="user", text=bc_text, trigger_ratio=0.5)]
        elif turn.event_type == "assistant_backchannel" and not turn.backchannels:
            bc_text = rng.choice(BACKCHANNEL_POOL[plan.language]["assistant"])
            turn.backchannels = [BackchannelSpec(speaker="assistant", text=bc_text, trigger_ratio=0.5)]

        if turn.event_type == "noise_interference":
            turn.inject_noise = True
            if turn.noise_trigger_ratio is None:
                turn.noise_trigger_ratio = round(rng.uniform(0.3, 0.7), 2)

        turns.append(turn)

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

    if len(turns) < 2:
        raise ValueError("Dialogue script must contain at least 2 turns.")
    return turns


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
            )
        except Exception as exc:
            last_err = exc
            logger.debug("Script generation attempt %d failed for %s: %s", attempt + 1, plan.sample_id, exc)

    raise RuntimeError(f"Failed to generate valid script for {plan.sample_id}: {last_err}")
