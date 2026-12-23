from __future__ import annotations

import asyncio
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np

from datagen.audio.ops import (
    apply_aec_echo_leakage,
    cut_with_fade_out,
    generate_musan_overlay,
    generate_room_floor,
    generate_transient_noise_with_label,
    normalize_rms,
    resample,
    rms_dbfs,
    save_wav,
    soft_limit,
    trim_silence,
)
from datagen.audio.timeline import Timeline
from datagen.core.config import FullDuplexConfig
from datagen.core.schema import (
    AudioMeta,
    DialogueScript,
    DuplexSample,
    RenderedEvent,
    TurnSpec,
    VoiceProfile,
)
from datagen.providers.aligner import (
    find_prefix_end_ms,
    slice_text_until_ms,
    snap_cutoff_to_word_boundary,
)
from datagen.providers.base import AlignerProvider, AudioBuffer, TTSProvider, WeightedRouter
from datagen.providers.tts import check_tts_audio_anomaly

logger = logging.getLogger(__name__)
_BARGE_IN_TYPES = {"barge_in_modify", "barge_in_correction", "barge_in_pivot", "barge_in_stop"}

_DEFAULT_VOICES = [
    VoiceProfile(voice_id="zh_asst_01", language="zh", gender="female", role_hint="assistant", speaker_name="Vivian"),
    VoiceProfile(voice_id="zh_user_01", language="zh", gender="male", role_hint="user", speaker_name="Uncle_Fu"),
    VoiceProfile(voice_id="zh_user_02", language="zh", gender="female", role_hint="user", speaker_name="Serena"),
    VoiceProfile(voice_id="en_asst_01", language="en", gender="female", role_hint="assistant", speaker_name="Vivian"),
    VoiceProfile(voice_id="en_user_01", language="en", gender="male", role_hint="user", speaker_name="Aiden"),
    VoiceProfile(voice_id="en_user_02", language="en", gender="female", role_hint="user", speaker_name="Serena"),
]


class VoiceBank:
    """Loads bilingual speaker voice profiles and assigns consistent user/assistant voices per dialogue."""

    def __init__(self, voices: list[VoiceProfile]) -> None:
        self.voices = voices or list(_DEFAULT_VOICES)

    @classmethod
    def from_jsonl(cls, path: str | Path | None) -> VoiceBank:
        if not path:
            return cls(list(_DEFAULT_VOICES))
        p = Path(path)
        if not p.exists():
            return cls(list(_DEFAULT_VOICES))
        loaded: list[VoiceProfile] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    loaded.append(VoiceProfile.model_validate(json.loads(line)))
        return cls(loaded or list(_DEFAULT_VOICES))

    def pick_pair(self, language: str, rng: random.Random) -> tuple[VoiceProfile, VoiceProfile]:
        lang_pool = [v for v in self.voices if v.language in (language, "bilingual")] or self.voices
        asst_pool = [v for v in lang_pool if v.role_hint in ("assistant", "any")] or lang_pool
        user_pool = [v for v in lang_pool if v.role_hint in ("user", "any")] or lang_pool

        asst = rng.choice(asst_pool)
        # Prefer a distinct voice for user vs assistant
        distinct_users = [v for v in user_pool if v.voice_id != asst.voice_id]
        user = rng.choice(distinct_users or user_pool)
        return user, asst

    def pick_bystanders(
        self,
        language: str,
        exclude_ids: set[str],
        count: int,
        rng: random.Random,
    ) -> list[VoiceProfile]:
        """Pick distinct bystander voices (different from both user & assistant) for background speech."""
        if count <= 0:
            return []
        lang_pool = [v for v in self.voices if v.language in (language, "bilingual")] or self.voices
        preferred = [v for v in lang_pool if v.voice_id not in exclude_ids]
        pool = preferred if preferred else lang_pool
        shuffled = list(pool)
        rng.shuffle(shuffled)
        if len(shuffled) >= count:
            return shuffled[:count]
        # Cycle only if voice bank has fewer distinct entries than requested count
        return [shuffled[i % len(shuffled)] for i in range(count)]


class FullDuplexRenderer:
    """Stages 2 & 3: Concurrent TTS synthesis -> Alignment -> Dual-Channel Timeline Rendering."""

    def __init__(
        self,
        cfg: FullDuplexConfig,
        tts_router: WeightedRouter[TTSProvider],
        aligner: AlignerProvider,
        voice_bank: VoiceBank,
    ) -> None:
        self.cfg = cfg
        self.tts_router = tts_router
        self.aligner = aligner
        self.voice_bank = voice_bank

    def _pick_provider_for_voice(
        self,
        voice: VoiceProfile,
        rng: random.Random,
    ) -> TTSProvider:
        """Select one compatible, healthy TTS provider for a speaker role (locked for the whole dialogue)."""

        def _is_compatible(prov: TTSProvider) -> bool:
            if not getattr(prov, "has_active_endpoints", True):
                return False
            if getattr(prov, "requires_ref_audio", False) and not voice.ref_audio_path:
                return False
            # Never silently replace a reference-audio voice (e.g. zh_asst_05.wav or emilia_*)
            # with a built-in speaker backend (e.g. Qwen3 CustomVoice) that ignores `ref_audio_path`.
            if (
                getattr(prov, "ignores_ref_audio", False)
                and voice.ref_audio_path
                and not voice.speaker_name
                and voice.tts_provider != getattr(prov, "name", None)
            ):
                return False
            return True

        return self.tts_router.pick_matching(
            predicate=_is_compatible,
            rng=rng,
            preferred_name=voice.tts_provider,
        )

    async def _synth_clip(
        self,
        text: str,
        voice: VoiceProfile,
        language: str,
        rng: random.Random,
        style_instruct: str | None = None,
        provider: TTSProvider | None = None,
        use_cache: bool = True,
        cache_variant: int | None = None,
        max_hallucination_retries: int = 2,
    ) -> tuple[AudioBuffer, str]:
        chosen_provider = provider or self._pick_provider_for_voice(voice=voice, rng=rng)
        sr = self.cfg.acoustic.sample_rate
        last_buf: AudioBuffer | None = None

        for attempt in range(max_hallucination_retries + 1):
            # On retry after an anomalous clip (babbling loop / mid-sentence silence dropout), always bypass
            # disk cache and re-seed non-batched backends so the AR decoder samples a fresh trajectory.
            eff_use_cache = use_cache if attempt == 0 else False
            retry_seed: int | None = None
            if attempt > 0 and getattr(getattr(chosen_provider, "cfg", None), "kind", None) != "qwen3_tts":
                retry_seed = rng.randint(1, 2_000_000_000)
            raw = await chosen_provider.synthesize(
                text=text,
                voice=voice,
                language=language,
                style_instruct=style_instruct,
                seed=retry_seed,
                use_cache=eff_use_cache,
                cache_variant=cache_variant if eff_use_cache else None,
            )

            def _postprocess() -> tuple[AudioBuffer, str | None]:
                wav = resample(raw.samples, raw.sample_rate, sr)
                wav = trim_silence(wav, sr, threshold=0.006, pad_ms=25)
                wav = normalize_rms(wav, target_dbfs=self.cfg.acoustic.speech_target_dbfs)
                out_buf = AudioBuffer(samples=wav, sample_rate=sr)
                err = check_tts_audio_anomaly(out_buf.samples, out_buf.sample_rate, text)
                return out_buf, err

            buf, anomaly = await asyncio.to_thread(_postprocess)
            last_buf = buf

            if anomaly is None:
                return buf, chosen_provider.name

            logger.warning(
                "TTS audio anomaly on attempt %d/%d [%s/%s] %s: %r",
                attempt + 1,
                max_hallucination_retries + 1,
                chosen_provider.name,
                voice.voice_id,
                anomaly,
                text[:32],
            )

        assert last_buf is not None
        return last_buf, chosen_provider.name

    async def render_sample(
        self,
        script: DialogueScript,
        audio_dir: Path,
    ) -> DuplexSample:
        rng = random.Random(script.seed + 31337)
        ac = self.cfg.acoustic
        sr = ac.sample_rate

        user_voice, asst_voice = self.voice_bank.pick_pair(script.language, rng)
        max_bg_spk = max(
            (bg.speaker_idx for t in script.turns for bg in t.background_speeches),
            default=0,
        )
        bystander_voices = self.voice_bank.pick_bystanders(
            language=script.language,
            exclude_ids={user_voice.voice_id, asst_voice.voice_id},
            count=max_bg_spk,
            rng=rng,
        )

        # Lock one TTS engine per speaker role for the entire dialogue so intra-dialogue timbre stays consistent,
        # while still allowing user, assistant, and bystanders to draw from heterogeneous TTS engines.
        user_provider = self._pick_provider_for_voice(user_voice, rng)
        asst_provider = self._pick_provider_for_voice(asst_voice, rng)
        bystander_providers = [self._pick_provider_for_voice(v, rng) for v in bystander_voices]

        # ---- Stage 2: Synthesize all turns, backchannels & bystander speeches concurrently ----
        synth_tasks: dict[str, Any] = {}
        bc_variants = max(0, int(ac.backchannel_cache_variants))
        for turn in script.turns:
            voice = user_voice if turn.speaker == "user" else asst_voice
            role_provider = user_provider if turn.speaker == "user" else asst_provider
            turn_style = turn.style_instruct or (script.user_emotion_instruct if turn.speaker == "user" else None)
            if turn.event_type == "user_hesitation" and turn.hesitation_parts and len(turn.hesitation_parts) >= 2:
                for p_idx, part in enumerate(turn.hesitation_parts):
                    key = f"turn_{turn.turn_id}_part_{p_idx}"
                    synth_tasks[key] = self._synth_clip(
                        part, voice, script.language, rng, turn_style, provider=role_provider
                    )
            else:
                key = f"turn_{turn.turn_id}"
                synth_tasks[key] = self._synth_clip(
                    turn.text, voice, script.language, rng, turn_style, provider=role_provider
                )

            for bc_idx, bc in enumerate(turn.backchannels):
                bc_voice = user_voice if bc.speaker == "user" else asst_voice
                bc_provider = user_provider if bc.speaker == "user" else asst_provider
                bc_style = script.user_emotion_instruct if bc.speaker == "user" else None
                bc_use_cache = bc_variants > 0
                bc_variant = rng.randint(0, bc_variants - 1) if bc_use_cache else None
                bc_key = f"turn_{turn.turn_id}_bc_{bc_idx}"
                synth_tasks[bc_key] = self._synth_clip(
                    bc.text,
                    bc_voice,
                    script.language,
                    rng,
                    bc_style,
                    provider=bc_provider,
                    use_cache=bc_use_cache,
                    cache_variant=bc_variant,
                )

            for bg_idx, bg in enumerate(turn.background_speeches):
                spk_slot = (bg.speaker_idx - 1) % len(bystander_voices)
                bg_voice = bystander_voices[spk_slot]
                bg_provider = bystander_providers[spk_slot]
                bg_key = f"turn_{turn.turn_id}_bg_{bg_idx}"
                bg_style = bg.style_instruct or script.bystander_emotion_instruct
                synth_tasks[bg_key] = self._synth_clip(
                    bg.text, bg_voice, script.language, rng, bg_style, provider=bg_provider
                )

        keys = list(synth_tasks.keys())
        results = await asyncio.gather(*[synth_tasks[k] for k in keys])
        clips: dict[str, tuple[AudioBuffer, str]] = dict(zip(keys, results))

        # ---- Stage 3: Millisecond-accurate dual-channel timeline placement ----
        timeline = Timeline(sample_rate=sr)
        events: list[RenderedEvent] = []
        used_transient_files: set[str] = set()
        cursor_ms = rng.randint(150, 350)  # natural leading room tone before first turn

        turns = script.turns
        i = 0
        while i < len(turns):
            turn = turns[i]
            voice = user_voice if turn.speaker == "user" else asst_voice

            # Case A: Double-Start collision (assistant & user start simultaneously, assistant yields)
            if (
                i + 1 < len(turns)
                and turn.speaker == "assistant"
                and turn.event_type == "double_start"
                and turns[i + 1].speaker == "user"
                and turns[i + 1].event_type == "double_start"
            ):
                asst_turn = turn
                user_turn = turns[i + 1]
                asst_buf, asst_prov = clips[f"turn_{asst_turn.turn_id}"]
                user_buf, user_prov = clips[f"turn_{user_turn.turn_id}"]

                offset_ms = rng.randint(*ac.double_start_offset_ms)
                raw_yield_ms = min(asst_buf.duration_ms, rng.randint(*ac.double_start_yield_ms))
                fade_ms = rng.randint(*ac.barge_in_fade_out_ms)

                asst_ts = await self.aligner.align(asst_buf, asst_turn.text, script.language)
                yield_ms = snap_cutoff_to_word_boundary(
                    asst_ts,
                    target_cutoff_ms=raw_yield_ms,
                    min_cutoff_ms=min(asst_buf.duration_ms, max(offset_ms + 80, ac.double_start_yield_ms[0])),
                    max_cutoff_ms=min(asst_buf.duration_ms, ac.double_start_yield_ms[1] + 150),
                    duration_ms=asst_buf.duration_ms,
                )
                asst_cut = cut_with_fade_out(asst_buf.samples, sr, cutoff_ms=yield_ms, fade_out_ms=fade_ms)
                actual_asst_text = slice_text_until_ms(asst_ts, yield_ms, full_text=asst_turn.text)

                asst_start = cursor_ms
                user_start = cursor_ms + offset_ms

                a0, a1 = timeline.add_clip("assistant", asst_cut, start_ms=asst_start)
                u0, u1 = timeline.add_clip("user", user_buf.samples, start_ms=user_start)

                events.append(
                    RenderedEvent(
                        turn_id=asst_turn.turn_id,
                        track="assistant",
                        event_type="double_start_yield",
                        start_ms=a0,
                        end_ms=a1,
                        full_text=asst_turn.text,
                        actual_spoken_text=actual_asst_text,
                        interrupted=True,
                        interrupt_anchor_ms=user_start,
                        reaction_delay_ms=max(0, a1 - user_start),
                        fade_out_ms=fade_ms,
                        tts_provider=asst_prov,
                        voice_id=asst_voice.voice_id,
                    )
                )
                events.append(
                    RenderedEvent(
                        turn_id=user_turn.turn_id,
                        track="user",
                        event_type="double_start",
                        start_ms=u0,
                        end_ms=u1,
                        full_text=user_turn.text,
                        actual_spoken_text=user_turn.text,
                        tts_provider=user_prov,
                        voice_id=user_voice.voice_id,
                    )
                )
                cursor_ms = max(a1, u1) + rng.randint(*ac.normal_turn_gap_ms)
                i += 2
                continue

            # Case B: Valid Barge-In (Assistant turn interrupted mid-sentence by next User turn)
            if (
                i + 1 < len(turns)
                and turn.speaker == "assistant"
                and turns[i + 1].speaker == "user"
                and turns[i + 1].event_type in _BARGE_IN_TYPES
            ):
                asst_turn = turn
                user_turn = turns[i + 1]
                asst_buf, asst_prov = clips[f"turn_{asst_turn.turn_id}"]
                user_buf, user_prov = clips[f"turn_{user_turn.turn_id}"]

                # Align full sentence (synthesized whole for natural non-final prosody)
                asst_ts = await self.aligner.align(asst_buf, asst_turn.text, script.language)
                prefix = asst_turn.spoken_prefix or asst_turn.text[: max(1, len(asst_turn.text) // 2)]
                anchor_rel_ms = find_prefix_end_ms(asst_ts, prefix, asst_buf.duration_ms)
                # Clamp anchor safely inside utterance
                anchor_rel_ms = max(250, min(anchor_rel_ms, max(250, asst_buf.duration_ms - 250)))

                reaction_ms = rng.randint(*ac.barge_in_reaction_ms)
                fade_ms = rng.randint(*ac.barge_in_fade_out_ms)
                raw_cutoff_ms = min(asst_buf.duration_ms, anchor_rel_ms + reaction_ms)
                cutoff_rel_ms = snap_cutoff_to_word_boundary(
                    asst_ts,
                    target_cutoff_ms=raw_cutoff_ms,
                    min_cutoff_ms=min(asst_buf.duration_ms, anchor_rel_ms + 60),
                    max_cutoff_ms=min(asst_buf.duration_ms, anchor_rel_ms + ac.barge_in_reaction_ms[1] + 150),
                    duration_ms=asst_buf.duration_ms,
                )
                effective_reaction_ms = max(0, cutoff_rel_ms - anchor_rel_ms)

                asst_cut = cut_with_fade_out(
                    asst_buf.samples, sr, cutoff_ms=cutoff_rel_ms, fade_out_ms=fade_ms
                )
                actual_asst_text = slice_text_until_ms(asst_ts, cutoff_rel_ms, full_text=asst_turn.text)

                asst_start = cursor_ms
                user_start = asst_start + anchor_rel_ms

                a0, a1 = timeline.add_clip("assistant", asst_cut, start_ms=asst_start)
                u0, u1 = timeline.add_clip("user", user_buf.samples, start_ms=user_start)

                events.append(
                    RenderedEvent(
                        turn_id=asst_turn.turn_id,
                        track="assistant",
                        event_type="interrupted_turn",
                        start_ms=a0,
                        end_ms=a1,
                        full_text=asst_turn.text,
                        actual_spoken_text=actual_asst_text,
                        interrupted=True,
                        interrupt_anchor_ms=user_start,
                        reaction_delay_ms=effective_reaction_ms,
                        fade_out_ms=fade_ms,
                        tts_provider=asst_prov,
                        voice_id=asst_voice.voice_id,
                    )
                )
                events.append(
                    RenderedEvent(
                        turn_id=user_turn.turn_id,
                        track="user",
                        event_type=user_turn.event_type,
                        start_ms=u0,
                        end_ms=u1,
                        full_text=user_turn.text,
                        actual_spoken_text=user_turn.text,
                        tts_provider=user_prov,
                        voice_id=user_voice.voice_id,
                    )
                )
                cursor_ms = max(a1, u1) + rng.randint(*ac.normal_turn_gap_ms)
                i += 2
                continue

            # Case C: User Intra-Turn Hesitation (Assistant holds silence across pause)
            if turn.event_type == "user_hesitation" and turn.hesitation_parts and len(turn.hesitation_parts) >= 2:
                pause_ms = turn.hesitation_pause_ms or rng.randint(*ac.hesitation_pause_ms)
                part_cursor = cursor_ms

                for p_idx, part_text in enumerate(turn.hesitation_parts):
                    p_buf, used_prov = clips[f"turn_{turn.turn_id}_part_{p_idx}"]
                    p0, p1 = timeline.add_clip("user", p_buf.samples, start_ms=part_cursor)
                    events.append(
                        RenderedEvent(
                            turn_id=turn.turn_id,
                            track="user",
                            event_type="user_hesitation",
                            start_ms=p0,
                            end_ms=p1,
                            full_text=part_text,
                            actual_spoken_text=part_text,
                            tts_provider=used_prov,
                            voice_id=voice.voice_id,
                        )
                    )
                    part_cursor = p1
                    if p_idx < len(turn.hesitation_parts) - 1:
                        events.append(
                            RenderedEvent(
                                turn_id=turn.turn_id,
                                track="user",
                                event_type="hesitation_pause_hold",
                                start_ms=p1,
                                end_ms=p1 + pause_ms,
                                full_text="",
                                actual_spoken_text="",
                                voice_id=voice.voice_id,
                            )
                        )
                        part_cursor += pause_ms

                cursor_ms = part_cursor + rng.randint(*ac.normal_turn_gap_ms)
                i += 1
                continue

            # Case D: Standard turn (+ optional non-interrupting backchannels / noise interference)
            buf, prov = clips[f"turn_{turn.turn_id}"]
            t0, t1 = timeline.add_clip(turn.speaker, buf.samples, start_ms=cursor_ms)
            turn_dur = max(1, t1 - t0)

            events.append(
                RenderedEvent(
                    turn_id=turn.turn_id,
                    track=turn.speaker,
                    event_type=turn.event_type,
                    start_ms=t0,
                    end_ms=t1,
                    full_text=turn.text,
                    actual_spoken_text=turn.text,
                    tts_provider=prov,
                    voice_id=voice.voice_id,
                )
            )

            # Overlay non-interrupting backchannels on the listener track (sorted, non-overlapping, within turn)
            ordered_bcs = sorted(enumerate(turn.backchannels), key=lambda pair: pair[1].trigger_ratio)
            if ordered_bcs:
                win_start = t0 + 100
                win_end = max(win_start + 120, t1 - 150)
                min_gap_ms = 140
                bc_items = []
                for bc_idx, bc in ordered_bcs:
                    bc_buf, bc_prov = clips[f"turn_{turn.turn_id}_bc_{bc_idx}"]
                    bc_dur_ms = max(80, int(len(bc_buf.samples) * 1000 / ac.sample_rate))
                    bc_items.append((bc, bc_buf, bc_prov, bc_dur_ms))

                # First pass: place at planned trigger_ratio with gentle non-overlap nudging
                planned_starts: list[int] = []
                prev_end = -1
                for bc, _, _, bc_dur_ms in bc_items:
                    s_ms = t0 + int(turn_dur * bc.trigger_ratio)
                    if prev_end >= 0:
                        s_ms = max(s_ms, prev_end + rng.randint(min_gap_ms, 260))
                    s_ms = max(win_start, s_ms)
                    planned_starts.append(s_ms)
                    prev_end = s_ms + bc_dur_ms

                # If the last clip spilled past win_end, repack cleanly inside [win_start, win_end]
                # whenever the actual audio turn has enough physical space (avoids silently dropping clips).
                if len(bc_items) > 1 and planned_starts[-1] >= win_end:
                    avail = win_end - win_start
                    total_durs = sum(x[3] for x in bc_items[:-1])
                    if total_durs + (len(bc_items) - 1) * min_gap_ms <= avail:
                        slack = max(0, avail - total_durs - (len(bc_items) - 1) * min_gap_ms)
                        step_extra = slack // len(bc_items)
                        cur = win_start + min(step_extra, rng.randint(0, max(0, step_extra)))
                        repacked: list[int] = []
                        for k, (_, _, _, bc_dur_ms) in enumerate(bc_items):
                            repacked.append(cur)
                            if k < len(bc_items) - 1:
                                cur += bc_dur_ms + min_gap_ms + step_extra
                        planned_starts = repacked

                for out_idx, ((bc, bc_buf, bc_prov, _), bc_start) in enumerate(zip(bc_items, planned_starts)):
                    if out_idx == 0:
                        bc_start = min(bc_start, max(win_start, win_end - 80))
                    elif bc_start >= win_end:
                        continue
                    bc_voice = user_voice if bc.speaker == "user" else asst_voice
                    bc_gain = rng.uniform(*ac.backchannel_gain_db)
                    b0, b1 = timeline.add_clip(
                        bc.speaker, bc_buf.samples, start_ms=bc_start, gain_db=bc_gain
                    )
                    events.append(
                        RenderedEvent(
                            turn_id=turn.turn_id,
                            track=bc.speaker,
                            event_type=f"{bc.speaker}_backchannel_clip",
                            start_ms=b0,
                            end_ms=b1,
                            full_text=bc.text,
                            actual_spoken_text=bc.text,
                            tts_provider=bc_prov,
                            voice_id=bc_voice.voice_id,
                        )
                    )

            # Overlay bystander background speech(es) onto the User microphone channel (Ch0).
            # Assistant ignores bystanders during user turns and does NOT stop during assistant turns.
            for bg_idx, bg in enumerate(turn.background_speeches):
                bg_buf, bg_prov = clips[f"turn_{turn.turn_id}_bg_{bg_idx}"]
                bg_voice = bystander_voices[(bg.speaker_idx - 1) % len(bystander_voices)]
                bg_start = t0 + int(turn_dur * bg.trigger_ratio)
                bg_gain = rng.uniform(*ac.background_speech_gain_db)
                g0, g1 = timeline.add_clip("user", bg_buf.samples, start_ms=bg_start, gain_db=bg_gain)
                bg_ev_type = (
                    "background_speech_during_user"
                    if turn.speaker == "user"
                    else "background_speech_during_assistant"
                )
                events.append(
                    RenderedEvent(
                        turn_id=turn.turn_id,
                        track="bystander",
                        event_type=bg_ev_type,
                        start_ms=g0,
                        end_ms=g1,
                        full_text=bg.text,
                        actual_spoken_text=bg.text,
                        tts_provider=bg_prov,
                        voice_id=bg_voice.voice_id,
                    )
                )

            # Overlay 1~2 realistic non-speech sound or music bursts (up to ~3s) on User mic while Assistant continues
            if turn.inject_noise:
                base_ratio = turn.noise_trigger_ratio if turn.noise_trigger_ratio is not None else 0.45
                use_music_burst = rng.random() < 0.25
                max_burst_ms = min(2950, max(700, int(turn_dur * 0.85)))
                min_burst_ms = min(max_burst_ms, 800 if use_music_burst else 350)
                first_dur = rng.randint(min_burst_ms, max_burst_ms)

                burst_specs: list[tuple[float, int]] = [(base_ratio, first_dur)]
                # Allow a second short burst on longer assistant turns when the first burst isn't already long
                if not use_music_burst and first_dur <= 1400 and turn_dur >= 2800 and rng.random() < 0.40:
                    second_ratio = min(0.82, max(0.15, base_ratio + rng.choice([-0.30, 0.30])))
                    second_dur = rng.randint(350, min(1400, max_burst_ms))
                    burst_specs.append((second_ratio, second_dur))

                for b_ratio, noise_dur in sorted(burst_specs, key=lambda x: x[0]):
                    noise_dbfs = ac.speech_target_dbfs - rng.uniform(2.0, 10.0)
                    noise_wav, noise_label = generate_transient_noise_with_label(
                        noise_dur,
                        sr,
                        target_dbfs=noise_dbfs,
                        rng=rng,
                        noise_dir=ac.noise_dir,
                        sound_dirs=ac.sound_dirs,
                        music_dirs=ac.music_dirs,
                        prefer_music=use_music_burst,
                        exclude_names=used_transient_files,
                    )
                    if ":" in noise_label:
                        used_transient_files.add(noise_label.split(":", 1)[1])
                    # Keep burst anchored inside the assistant turn without spilling too far past turn end
                    n_start = t0 + int(turn_dur * b_ratio)
                    n0, n1 = timeline.add_clip("user", noise_wav, start_ms=n_start)
                    events.append(
                        RenderedEvent(
                            turn_id=turn.turn_id,
                            track="noise",
                            event_type="transient_noise_interference",
                            start_ms=n0,
                            end_ms=n1,
                            actual_spoken_text=noise_label,
                        )
                    )

            cursor_ms = t1 + rng.randint(*ac.normal_turn_gap_ms)
            i += 1

        # ---- Render Dual-Channel Stereo + MUSAN/AEC + Disk Write off the asyncio event loop ----
        def _finalize_mix_and_save() -> tuple[str, int, AudioMeta | None, bool, float | None, str]:
            stereo = timeline.render_tracks(["user", "assistant"], tail_ms=300)
            user_ch = stereo[:, 0]
            asst_ch = stereo[:, 1]

            # 1. Base room-tone floor on User channel (random wide range -60..-35 dBFS, plus ~1% exact digital zero)
            room_floor, room_label = generate_room_floor(
                len(user_ch),
                sr,
                dbfs_range=ac.ambient_noise_dbfs,
                zero_floor_prob=ac.zero_floor_prob,
                rng=rng,
            )
            total_bg = room_floor.copy()
            ambient_scene_local = room_label

            # 2. Independent real MUSAN noise/music overlay (coexists with room floor & recorded on dedicated Noise track).
            # On `noise_interference` samples, keep ambient sparser & 6 dB quieter + disjoint from burst files for crisp contrast.
            has_transient = bool(used_transient_files) or any(t.inject_noise for t in script.turns)
            eff_musan_prob = min(0.25, ac.musan_ambient_prob) if has_transient else ac.musan_ambient_prob
            eff_attenuation_db = 6.0 if has_transient else 0.0
            if rng.random() < eff_musan_prob:
                musan_wav, musan_events, musan_label = generate_musan_overlay(
                    n_samples=len(user_ch),
                    sample_rate=sr,
                    real_noise_dbfs_range=ac.real_noise_dbfs,
                    music_noise_dbfs_range=ac.music_noise_dbfs,
                    rng=rng,
                    noise_dir=ac.noise_dir,
                    sound_dirs=ac.sound_dirs,
                    music_dirs=ac.music_dirs,
                    weights=ac.musan_ambient_weights,
                    exclude_names=used_transient_files,
                    attenuation_db=eff_attenuation_db,
                )
                if musan_events:
                    total_bg = soft_limit(total_bg + musan_wav, ceiling=0.45)
                    ambient_scene_local = f"{room_label}+{musan_label}"
                    for mev in musan_events:
                        events.append(
                            RenderedEvent(
                                turn_id=None,
                                track="noise",
                                event_type=str(mev["event_type"]),
                                start_ms=int(mev["start_ms"]),
                                end_ms=int(mev["end_ms"]),
                                actual_spoken_text=str(mev["label"]),
                            )
                        )

            ambient_db_local = round(rms_dbfs(total_bg), 2) if np.any(total_bg != 0) else None
            user_ch = user_ch + total_bg

            # 3. Optionally simulate speakerphone AEC residual echo from Assistant -> User
            has_aec_local = rng.random() < ac.aec_echo_prob
            if has_aec_local:
                att_db = rng.uniform(*ac.aec_echo_attenuation_db)
                delay_ms = rng.randint(*ac.aec_echo_delay_ms)
                user_ch = apply_aec_echo_leakage(
                    user_ch, asst_ch, sr, attenuation_db=att_db, delay_ms=delay_ms
                )

            user_ch = soft_limit(user_ch, ceiling=0.98)
            asst_ch = soft_limit(asst_ch, ceiling=0.98)
            final_stereo = np.stack([user_ch, asst_ch], axis=1).astype(np.float32)

            audio_dir.mkdir(parents=True, exist_ok=True)
            stereo_path = audio_dir / f"{script.sample_id}_stereo.wav"
            save_wav(stereo_path, final_stereo, sr)

            # Store portable relative paths (e.g. "audio/fd_000000_stereo.wav") so datasets can move across servers
            base_dir = audio_dir.parent
            try:
                stereo_rel_local = stereo_path.relative_to(base_dir).as_posix()
            except ValueError:
                stereo_rel_local = stereo_path.as_posix()

            duration_ms_local = int(round(len(final_stereo) * 1000.0 / sr))
            mono_meta_local: AudioMeta | None = None
            if ac.export_mono_mix:
                mono = soft_limit(0.5 * (user_ch + asst_ch), ceiling=0.98)
                mono_path = audio_dir / f"{script.sample_id}_mono.wav"
                save_wav(mono_path, mono, sr)
                try:
                    mono_rel = mono_path.relative_to(base_dir).as_posix()
                except ValueError:
                    mono_rel = mono_path.as_posix()
                mono_meta_local = AudioMeta(
                    path=mono_rel,
                    sample_rate=sr,
                    channels=1,
                    duration_ms=duration_ms_local,
                )

            events.sort(key=lambda e: (e.start_ms, e.end_ms))
            return (
                stereo_rel_local,
                duration_ms_local,
                mono_meta_local,
                has_aec_local,
                ambient_db_local,
                ambient_scene_local,
            )

        stereo_rel, duration_ms, mono_meta, has_aec, ambient_db, ambient_scene = await asyncio.to_thread(
            _finalize_mix_and_save
        )

        return DuplexSample(
            sample_id=script.sample_id,
            pattern=script.pattern,
            language=script.language,
            scenario=script.scenario,
            user_emotion=script.user_emotion,
            user_voice_id=user_voice.voice_id,
            assistant_voice_id=asst_voice.voice_id,
            stereo_audio=AudioMeta(
                path=stereo_rel,
                sample_rate=sr,
                channels=2,
                duration_ms=duration_ms,
            ),
            mono_audio=mono_meta,
            duration_ms=duration_ms,
            has_aec_echo=has_aec,
            ambient_noise_dbfs=ambient_db,
            ambient_noise_scene=ambient_scene,
            events=events,
            script=script,
        )
