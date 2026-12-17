from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datagen.audio.ops import load_wav, rms_dbfs
from datagen.core.config import AudioLLMConfig, FullDuplexConfig, ModelsConfig
from datagen.core.schema import DuplexSample
from datagen.core.task import TaskContext
from datagen.providers import build_providers
from datagen.tasks.full_duplex import FullDuplexTask
from datagen.tasks.full_duplex.planner import PATTERN_EVENTS, DialoguePlan
from datagen.tasks.full_duplex.qc import evaluate_sample
from datagen.tasks.full_duplex.renderer import FullDuplexRenderer, VoiceBank
from datagen.tasks.full_duplex.script_gen import _extract_json_object, _normalize_turns, generate_dialogue_script


class TestFullDuplexPipeline(unittest.TestCase):
    def test_extract_json_strips_qwen3_think_tags(self) -> None:
        raw = '<think>let me plan the dialogue carefully...</think>\n```json\n{"turns": [{"turn_id": 1}]}\n```'
        parsed = _extract_json_object(raw)
        self.assertEqual(parsed["turns"][0]["turn_id"], 1)

    def test_normalize_repairs_8b_llm_quirks_and_enforces_pattern(self) -> None:
        # 1) Typical 8B quirks: pattern name in event_type, null backchannels/inject_noise, missing text
        plan_hes = DialoguePlan(
            sample_id="q1",
            seed=1,
            language="zh",
            pattern="user_hesitation_hold",
            scenario="test",
            user_persona="u",
            assistant_persona="a",
            planned_events=PATTERN_EVENTS["user_hesitation_hold"],
        )
        raw_turns = [
            {
                "turn_id": 1,
                "speaker": "User",
                "event_type": "user_hesitation_hold",
                "text": "我想订一张去",  # LLM mistakenly put only part 1 into text
                "hesitation_parts": ["我想订一张去", "嗯，去杭州的高铁票"],
                "backchannels": None,
                "inject_noise": None,
            },
            {
                "turn_id": 2,
                "speaker": "Assistant",
                "event_type": None,
                "text": "好的，帮您查一下去杭州的高铁。",
                "backchannels": None,
            },
        ]
        turns = _normalize_turns(raw_turns, plan_hes)
        self.assertEqual(turns[0].event_type, "user_hesitation")
        self.assertEqual(turns[0].text, "我想订一张去……嗯，去杭州的高铁票")
        self.assertEqual(turns[0].hesitation_parts, ["我想订一张去", "嗯，去杭州的高铁票"])

        # 2) Barge-in auto-promoted when assistant has spoken_prefix + unspoken_suffix, and plain dialogue rejected
        plan_barge = DialoguePlan(
            sample_id="q2",
            seed=2,
            language="en",
            pattern="barge_in_stop",
            scenario="test",
            user_persona="u",
            assistant_persona="a",
            planned_events=PATTERN_EVENTS["barge_in_stop"],
        )
        turns_b = _normalize_turns(
            [
                {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "Read the headlines."},
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "spoken_prefix": "First story, markets opened higher",
                    "unspoken_suffix": " led by semiconductor stocks.",
                },
                {"turn_id": 3, "speaker": "user", "event_type": "normal", "text": "Okay stop, that is enough."},
                {"turn_id": 4, "speaker": "assistant", "event_type": "normal", "text": "Stopping now."},
            ],
            plan_barge,
        )
        self.assertEqual(turns_b[2].event_type, "barge_in_stop")

        with self.assertRaises(ValueError):
            _normalize_turns(
                [
                    {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "Hello"},
                    {"turn_id": 2, "speaker": "assistant", "event_type": "normal", "text": "Hi there!"},
                ],
                plan_barge,
            )
    def _make_ctx(self, tmpdir: Path, enable_audio_llm: bool = False) -> TaskContext:
        models_cfg = ModelsConfig(
            tts_cache_dir=str(tmpdir / "tts_cache"),
            audio_llm=AudioLLMConfig(enabled=enable_audio_llm),
        )
        llm_router, tts_router, aligner, audio_llm = build_providers(
            models_cfg, mock=True, sample_rate=16000
        )
        return TaskContext(
            output_dir=tmpdir / "out",
            llm_router=llm_router,
            tts_router=tts_router,
            aligner=aligner,
            audio_llm=audio_llm,
        )

    def test_all_10_patterns_bilingual(self) -> None:
        """Verify all 10 full-duplex patterns render cleanly in both ZH and EN with valid stereo WAVs."""

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                cfg = FullDuplexConfig()
                cfg.acoustic.aec_echo_prob = 0.5
                cfg.qc.audio_llm_sample_rate = 1.0
                ctx = self._make_ctx(tmpdir, enable_audio_llm=True)
                renderer = FullDuplexRenderer(
                    cfg=cfg,
                    tts_router=ctx.tts_router,
                    aligner=ctx.aligner,
                    voice_bank=VoiceBank.from_jsonl(None),
                )

                for lang in ("zh", "en"):
                    for idx, pattern in enumerate(PATTERN_EVENTS.keys()):
                        sample_id = f"{lang}_{pattern}"
                        plan = DialoguePlan(
                            sample_id=sample_id,
                            seed=100 + idx,
                            language=lang,  # type: ignore[arg-type]
                            pattern=pattern,  # type: ignore[arg-type]
                            scenario="test_scenario",
                            user_persona="user",
                            assistant_persona="assistant",
                            planned_events=PATTERN_EVENTS[pattern],
                        )
                        script = await generate_dialogue_script(plan, ctx.llm_router)
                        sample = await renderer.render_sample(script, ctx.output_dir / "audio")
                        qc = await evaluate_sample(
                            sample, cfg.qc, audio_llm=ctx.audio_llm, base_dir=ctx.output_dir
                        )

                        self.assertTrue(qc.passed, f"{sample_id} failed QC: {qc.reasons}")
                        self.assertIsNotNone(qc.audio_llm_score)
                        self.assertFalse(Path(sample.stereo_audio.path).is_absolute())

                        stereo, sr = load_wav(ctx.output_dir / sample.stereo_audio.path)
                        self.assertEqual(sr, 16000)
                        self.assertEqual(stereo.ndim, 2)
                        self.assertEqual(stereo.shape[1], 2)

                        # User channel must have continuous non-zero ambient floor (no digital zero shortcut)
                        self.assertGreater(rms_dbfs(stereo[:, 0]), -55.0)
                        self.assertLessEqual(float(np.max(np.abs(stereo))), 0.995)

                        # Pattern-specific structural invariants
                        if pattern in ("barge_in_correction", "barge_in_pivot", "barge_in_stop"):
                            interrupted = [e for e in sample.events if e.interrupted]
                            self.assertGreaterEqual(len(interrupted), 1, f"{sample_id} missing barge-in event")
                            ev = interrupted[0]
                            self.assertIsNotNone(ev.interrupt_anchor_ms)
                            self.assertGreater(ev.end_ms, ev.interrupt_anchor_ms or 0)
                            self.assertTrue(ev.actual_spoken_text)
                            self.assertLessEqual(len(ev.actual_spoken_text), len(ev.full_text))

                        if pattern == "user_hesitation_hold":
                            pauses = [e for e in sample.events if e.event_type == "hesitation_pause_hold"]
                            self.assertEqual(len(pauses), 1)
                            p0, p1 = pauses[0].start_ms, pauses[0].end_ms
                            self.assertGreaterEqual(p1 - p0, cfg.acoustic.hesitation_pause_ms[0])
                            hes_parts = [e for e in sample.events if e.event_type == "user_hesitation"]
                            self.assertEqual(len(hes_parts), 2)
                            self.assertLessEqual(hes_parts[0].end_ms, p0)
                            self.assertGreaterEqual(hes_parts[1].start_ms, p1)
                            self.assertTrue(hes_parts[0].actual_spoken_text)
                            self.assertTrue(hes_parts[1].actual_spoken_text)
                            # Assistant must remain silent during user's hesitation pause
                            asst_events = [e for e in sample.events if e.track == "assistant"]
                            for ae in asst_events:
                                self.assertFalse(ae.start_ms < p1 and ae.end_ms > p0)

                        if pattern == "user_backchannel":
                            bcs = [e for e in sample.events if e.event_type == "user_backchannel_clip"]
                            self.assertGreaterEqual(len(bcs), 1)
                            # Assistant must NOT be marked interrupted
                            self.assertFalse(any(e.interrupted for e in sample.events))

                        if pattern == "bystander_during_user":
                            bg_u = [e for e in sample.events if e.event_type == "background_speech_during_user"]
                            bg_a = [e for e in sample.events if e.event_type == "background_speech_during_assistant"]
                            self.assertGreaterEqual(len(bg_u), 1, f"{sample_id} missing bystander during user turn")
                            self.assertEqual(len(bg_a), 0, f"{sample_id} should not have bystander during assistant turn")
                            for bg in bg_u:
                                self.assertEqual(bg.track, "bystander")
                                self.assertNotEqual(bg.voice_id, sample.user_voice_id)
                                self.assertNotEqual(bg.voice_id, sample.assistant_voice_id)
                            self.assertFalse(any(e.interrupted for e in sample.events))

                        if pattern == "bystander_during_assistant":
                            bg_u = [e for e in sample.events if e.event_type == "background_speech_during_user"]
                            bg_a = [e for e in sample.events if e.event_type == "background_speech_during_assistant"]
                            self.assertEqual(len(bg_u), 0, f"{sample_id} should not have bystander during user turn")
                            self.assertGreaterEqual(len(bg_a), 1, f"{sample_id} missing bystander during assistant turn")
                            for bg in bg_a:
                                self.assertEqual(bg.track, "bystander")
                                self.assertNotEqual(bg.voice_id, sample.user_voice_id)
                                self.assertNotEqual(bg.voice_id, sample.assistant_voice_id)
                            self.assertFalse(any(e.interrupted for e in sample.events))

                        if pattern == "double_start":
                            yields = [e for e in sample.events if e.event_type == "double_start_yield"]
                            self.assertEqual(len(yields), 1)
                            self.assertTrue(yields[0].interrupted)

        asyncio.run(_run())

    def test_staged_pipeline_and_resume(self) -> None:
        """Verify Stage 1 -> Stage 2/3 -> Stage 4 separation and crash-safe resume."""

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                cfg = FullDuplexConfig(concurrency=4)
                ctx = self._make_ctx(tmpdir)
                task = FullDuplexTask(cfg)

                # Stage 1: scripts
                s1 = await task.run_stage1_scripts(num_samples=6, ctx=ctx, resume=True)
                self.assertEqual(s1.succeeded, 6)
                # Re-running Stage 1 with resume=True skips all 6
                s1_again = await task.run_stage1_scripts(num_samples=6, ctx=ctx, resume=True)
                self.assertEqual(s1_again.skipped_existing, 6)
                self.assertEqual(s1_again.succeeded, 0)

                # Stages 2 & 3: render from scripts.jsonl
                s23 = await task.run_stage2_3_render(ctx=ctx, resume=True)
                self.assertEqual(s23.succeeded, 6)

                # Stage 4: QC into dataset.jsonl
                s4 = await task.run_stage4_qc(ctx=ctx, resume=True)
                self.assertEqual(s4.succeeded, 6)

                lines = (ctx.output_dir / "dataset.jsonl").read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 6)
                sample = DuplexSample.model_validate(json.loads(lines[0]))
                self.assertTrue((ctx.output_dir / sample.stereo_audio.path).exists())
                self.assertIsNotNone(sample.mono_audio)
                self.assertTrue((ctx.output_dir / sample.mono_audio.path).exists())

        asyncio.run(_run())

    def test_balanced_per_pattern_generates_exact_36_samples(self) -> None:
        """Verify per_pattern=3 produces exact 3 samples for each of the 12 patterns (2 zh + 1 en)."""
        from collections import Counter

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                cfg = FullDuplexConfig(concurrency=6)
                ctx = self._make_ctx(tmpdir)
                task = FullDuplexTask(cfg)

                expected_total = len(PATTERN_EVENTS) * 3
                stats = await task.run_end_to_end(num_samples=1, ctx=ctx, resume=True, per_pattern=3)
                self.assertEqual(stats.succeeded, expected_total)

                rows = [
                    json.loads(line)
                    for line in (ctx.output_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(rows), expected_total)
                by_pattern = Counter(r["pattern"] for r in rows)
                self.assertEqual(len(by_pattern), len(PATTERN_EVENTS))
                for p, cnt in by_pattern.items():
                    self.assertEqual(cnt, 3, f"{p} expected 3, got {cnt}")
                by_pat_lang = Counter((r["pattern"], r["language"]) for r in rows)
                for p in PATTERN_EVENTS:
                    self.assertEqual(by_pat_lang[(p, "zh")], 2)
                    self.assertEqual(by_pat_lang[(p, "en")], 1)

        asyncio.run(_run())

    def test_word_boundary_snap_and_punctuation_preserving_slice(self) -> None:
        from datagen.core.schema import WordTimestamp
        from datagen.providers.aligner import slice_text_until_ms, snap_cutoff_to_word_boundary

        full_text = "今天天气总体来说还不错，不过早晚温差有点大。"
        # Simulated Qwen3-ForcedAligner output with a 340ms comma pause after "不错"
        ts = [
            WordTimestamp(text="今", start_ms=50, end_ms=190),
            WordTimestamp(text="天", start_ms=190, end_ms=330),
            WordTimestamp(text="天", start_ms=330, end_ms=470),
            WordTimestamp(text="气", start_ms=470, end_ms=620),
            WordTimestamp(text="总", start_ms=620, end_ms=780),
            WordTimestamp(text="体", start_ms=780, end_ms=940),
            WordTimestamp(text="来", start_ms=940, end_ms=1100),
            WordTimestamp(text="说", start_ms=1100, end_ms=1260),
            WordTimestamp(text="还", start_ms=1260, end_ms=1430),
            WordTimestamp(text="不", start_ms=1430, end_ms=1600),
            WordTimestamp(text="错", start_ms=1600, end_ms=1780),
            # 340ms comma pause here
            WordTimestamp(text="不", start_ms=2120, end_ms=2280),
            WordTimestamp(text="过", start_ms=2280, end_ms=2450),
        ]
        # Target cutoff lands near end of "不错" (1720ms): snaps cleanly to 1795ms (after "错", well before "不"@2120ms)
        cut = snap_cutoff_to_word_boundary(
            ts, target_cutoff_ms=1720, min_cutoff_ms=1500, max_cutoff_ms=1950, duration_ms=3200
        )
        self.assertGreaterEqual(cut, 1780)
        self.assertLessEqual(cut, 2120)
        spoken = slice_text_until_ms(ts, cut, full_text=full_text)
        self.assertEqual(spoken, "今天天气总体来说还不错")
        self.assertTrue(full_text.startswith(spoken))

        # Cutoff crossing the comma keeps the original comma inside actual_spoken_text
        spoken_with_comma = slice_text_until_ms(ts, 2460, full_text=full_text)
        self.assertEqual(spoken_with_comma, "今天天气总体来说还不错，不过")
        self.assertTrue(full_text.startswith(spoken_with_comma))

    def test_diversity_pools_size_and_emotion_propagation(self) -> None:
        from datagen.tasks.full_duplex.planner import (
            EN_EMOTIONS,
            EN_SCENARIOS,
            ZH_EMOTIONS,
            ZH_SCENARIOS,
            build_script_messages,
            sample_plan,
        )

        self.assertGreaterEqual(len(ZH_SCENARIOS), 20)
        self.assertGreaterEqual(len(EN_SCENARIOS), 20)
        self.assertGreaterEqual(len(ZH_EMOTIONS), 10)
        self.assertGreaterEqual(len(EN_EMOTIONS), 10)

        cfg = FullDuplexConfig()
        seen_scenarios = set()
        seen_emotions = set()
        seen_bg_scenarios = set()
        seen_bg_emotions = set()
        for i in range(60):
            p = sample_plan(i, f"div_{i:03d}", cfg)
            seen_scenarios.add(p.scenario)
            seen_emotions.add(p.user_emotion)
            seen_bg_scenarios.add(p.bystander_scenario)
            seen_bg_emotions.add(p.bystander_emotion)
            self.assertNotEqual(p.bystander_scenario, p.scenario)
            self.assertTrue(p.user_emotion_instruct)
            self.assertTrue(p.bystander_emotion_instruct)
            self.assertTrue(p.context_hint)
        self.assertGreaterEqual(len(seen_scenarios), 15)
        self.assertGreaterEqual(len(seen_emotions), 8)
        self.assertGreaterEqual(len(seen_bg_scenarios), 15)
        self.assertGreaterEqual(len(seen_bg_emotions), 8)

        # Ensure bystander prompts inject the shared scenario/emotion pools without hardcoded delivery clichés
        p_bg = sample_plan(0, "bg_check", cfg, forced_pattern="bystander_during_assistant", forced_language="zh")
        msgs = build_script_messages(p_bg)
        user_msg = msgs[1]["content"]
        self.assertIn(p_bg.bystander_scenario, user_msg)
        self.assertIn(p_bg.bystander_emotion_label, user_msg)
        self.assertNotIn("刚才快递放前台了", user_msg)

    def test_musan_recursive_noise_and_music_pools_exclude_speech(self) -> None:
        import random
        from datagen.audio.ops import (
            generate_musan_overlay,
            generate_room_floor,
            generate_transient_noise_with_label,
            get_categorized_noise_pools,
            save_wav,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "musan"
            sr = 16000
            t = np.arange(sr * 3, dtype=np.float32) / float(sr)
            save_wav(root / "noise" / "free-sound" / "cafe_01.wav", 0.2 * np.sin(2 * np.pi * 220 * t), sr)
            save_wav(root / "noise" / "sound-bible" / "door_knock.wav", 0.2 * np.sin(2 * np.pi * 330 * t), sr)
            save_wav(root / "music" / "fma" / "jazz_01.wav", 0.2 * np.sin(2 * np.pi * 440 * t), sr)
            save_wav(root / "speech" / "librispeech" / "talk_01.wav", 0.2 * np.sin(2 * np.pi * 660 * t), sr)

            amb_sounds, tr_sounds, musics = get_categorized_noise_pools(noise_dir=str(root))
            self.assertEqual([p.name for p in amb_sounds], ["cafe_01.wav"])
            self.assertEqual([p.name for p in tr_sounds], ["door_knock.wav"])
            self.assertEqual([p.name for p in musics], ["jazz_01.wav"])

            # Verify 100% zero_floor_prob produces exact digital zero
            z_wav, z_lbl = generate_room_floor(sr * 2, sr, (-60.0, -35.0), zero_floor_prob=1.0, rng=random.Random(1))
            self.assertEqual(z_lbl, "zero_floor")
            self.assertTrue(np.all(z_wav == 0.0))

            # Verify MUSAN ambient overlay routes to free-sound + music, excludes sound-bible & speech
            seen_types = set()
            for i in range(40):
                wav, evs, scene = generate_musan_overlay(
                    n_samples=sr * 4,
                    sample_rate=sr,
                    real_noise_dbfs_range=(-36.0, -28.0),
                    music_noise_dbfs_range=(-35.0, -27.0),
                    rng=random.Random(100 + i),
                    noise_dir=str(root),
                )
                self.assertEqual(len(wav), sr * 4)
                self.assertGreaterEqual(len(evs), 1)
                self.assertNotIn("talk_01.wav", scene)
                self.assertNotIn("door_knock.wav", scene)
                seen_types.add(scene.split(":")[0])
            self.assertGreaterEqual(len(seen_types), 4)

            # Verify transient bursts prioritize sound-bible/ (sfx_burst)
            sfx_hits = 0
            for i in range(20):
                _, lbl = generate_transient_noise_with_label(
                    duration_ms=500, sample_rate=sr, target_dbfs=-24.0, rng=random.Random(i), noise_dir=str(root)
                )
                if lbl == "sfx_burst:door_knock.wav":
                    sfx_hits += 1
            self.assertGreaterEqual(sfx_hits, 10)

            burst, label = generate_transient_noise_with_label(
                duration_ms=600,
                sample_rate=sr,
                target_dbfs=-24.0,
                rng=random.Random(7),
                noise_dir=str(root),
                prefer_music=True,
            )
            self.assertEqual(len(burst), int(sr * 0.6))
            self.assertEqual(label, "music_burst:jazz_01.wav")

            # Verify multi-window peak slicing picks the loud event AND re-centers it away from edges
            from datagen.audio.ops import _find_peak_center_index, _sample_peak_slice

            long_sig = np.full(sr * 10, 0.002, dtype=np.float32)
            # Place a sharp 0.4s burst centered at 4.7s
            long_sig[int(sr * 4.5) : int(sr * 4.9)] = 0.6 * np.sin(2 * np.pi * 500 * np.arange(int(sr * 0.4)) / sr)
            peak_wav_path = root / "peak_test.wav"
            save_wav(peak_wav_path, long_sig, sr)
            picked = _sample_peak_slice(
                [peak_wav_path], n_samples=sr * 2, sample_rate=sr, rng=random.Random(42), num_windows=12
            )
            self.assertIsNotNone(picked)
            assert picked is not None
            self.assertGreater(float(np.max(np.abs(picked[0]))), 0.4)
            peak_pos_ratio = _find_peak_center_index(picked[0], sr) / float(len(picked[0]))
            self.assertGreaterEqual(peak_pos_ratio, 0.25)
            self.assertLessEqual(peak_pos_ratio, 0.55)

    def test_noise_interference_prompt_decoupling_and_meta_leak_guard(self) -> None:
        from datagen.tasks.full_duplex.planner import build_script_messages, sample_plan
        from datagen.tasks.full_duplex.script_gen import _normalize_turns

        cfg = FullDuplexConfig()
        p_zh = sample_plan(3, "noise_zh", cfg, forced_pattern="noise_interference", forced_language="zh")
        msgs_zh = build_script_messages(p_zh)
        # User prompt must NOT mention noise_interference or 环境噪声 so LLM stays 100% natural
        self.assertNotIn("noise_interference", msgs_zh[1]["content"])
        self.assertNotIn("环境噪声", msgs_zh[1]["content"])

        p_en = sample_plan(4, "noise_en", cfg, forced_pattern="noise_interference", forced_language="en")
        msgs_en = build_script_messages(p_en)
        self.assertNotIn("noise_interference", msgs_en[1]["content"])
        self.assertNotIn("background noise", msgs_en[1]["content"].lower())

        # Pure normal 4-turn output should automatically receive noise_interference trigger on Turn 2
        clean_turns = [
            {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "今天下午接孩子放学是几点来着？"},
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "今天小学部下午四点半放学，校门口四点二十开始允许家长排队接人，您记得提前出门。",
            },
            {"turn_id": 3, "speaker": "user", "event_type": "normal", "text": "那今天中午学校有特别安排吗？"},
            {"turn_id": 4, "speaker": "assistant", "event_type": "normal", "text": "今天中午正常午休，没有额外活动。"},
        ]
        norm = _normalize_turns(clean_turns, p_zh)
        self.assertEqual(norm[1].event_type, "noise_interference")
        self.assertTrue(norm[1].inject_noise)
        self.assertIsNotNone(norm[1].noise_trigger_ratio)

        # Meta-leakage (like "不过您这边有环境噪声干扰，我这边可以正常回复") must be rejected
        leaked_zh = [
            {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "帮我查一下今天放学时间。"},
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "好的，我帮您查一下今天放学的时间是几点。不过您这边有环境噪声干扰，我这边可以正常回复。",
            },
        ]
        with self.assertRaises(ValueError):
            _normalize_turns(leaked_zh, p_zh)

        leaked_en = [
            {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "What time is school pickup today?"},
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "School pickup is at three thirty, and I will continue unaffected despite the background noise.",
            },
        ]
        with self.assertRaises(ValueError):
            _normalize_turns(leaked_en, p_en)

        # Legitimate mention of noise-canceling headphones must NOT be falsely rejected
        ok_headphones = [
            {"turn_id": 1, "speaker": "user", "event_type": "normal", "text": "这两款降噪耳机哪个续航更久？"},
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "第二款降噪耳机开启主动降噪后续航能到三十小时，比第一款多出将近八小时，通勤用更省心。",
            },
        ]
        norm_hp = _normalize_turns(ok_headphones, p_zh)
        self.assertEqual(norm_hp[1].event_type, "noise_interference")

    def test_backchannel_length_strictly_capped_at_3_zh_chars_or_2_en_words(self) -> None:
        from datagen.tasks.full_duplex.planner import sample_plan
        from datagen.tasks.full_duplex.script_gen import _is_valid_short_backchannel, _normalize_turns

        cfg = FullDuplexConfig()
        p_zh = sample_plan(5, "bc_zh", cfg, forced_pattern="assistant_backchannel", forced_language="zh")
        p_zh.backchannel_count = 2
        p_zh.backchannel_turn_mode = "early_turn"
        raw_zh = [
            {
                "turn_id": 1,
                "speaker": "user",
                "event_type": "assistant_backchannel",
                "text": "哎呀最近加班太累了，就想找个轻松点的片单看看，或者听听歌放松一下，感觉整个人都快被工作压垮了！",
                "backchannels": [
                    {"speaker": "assistant", "text": "嗯嗯", "trigger_ratio": 0.40},
                    {"speaker": "assistant", "text": "听起来很需要放松呢", "trigger_ratio": 0.48},
                ],
            },
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "那我给你推荐几部轻松治愈的电影吧，晚上看完会舒服很多。",
            },
        ]
        norm_zh = _normalize_turns(raw_zh, p_zh)
        bcs_zh = norm_zh[0].backchannels
        self.assertEqual(len(bcs_zh), 2)
        self.assertEqual(bcs_zh[0].text, "嗯嗯")
        self.assertNotEqual(bcs_zh[1].text, "听起来很需要放松呢")
        self.assertNotEqual(bcs_zh[1].text, bcs_zh[0].text)
        for bc in bcs_zh:
            self.assertTrue(_is_valid_short_backchannel(bc.text, "zh"), f"Too long ZH backchannel: {bc.text}")
        self.assertGreaterEqual(bcs_zh[1].trigger_ratio - bcs_zh[0].trigger_ratio, 0.14)

        p_en = sample_plan(6, "bc_en", cfg, forced_pattern="assistant_backchannel", forced_language="en")
        p_en.backchannel_count = 2
        p_en.backchannel_turn_mode = "early_turn"
        raw_en = [
            {
                "turn_id": 1,
                "speaker": "user",
                "event_type": "assistant_backchannel",
                "text": "I have been working overtime all week and just want a lighthearted comedy movie to unwind tonight with some snacks.",
                "backchannels": [
                    {"speaker": "assistant", "text": "mm-hmm", "trigger_ratio": 0.30},
                    {"speaker": "assistant", "text": "that sounds really exhausting for you", "trigger_ratio": 0.65},
                ],
            },
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "Let me recommend a couple of cozy comedies that are easy to watch tonight.",
            },
        ]
        norm_en = _normalize_turns(raw_en, p_en)
        for bc in norm_en[0].backchannels:
            self.assertTrue(_is_valid_short_backchannel(bc.text, "en"), f"Too long EN backchannel: {bc.text}")

    def test_backchannel_count_timing_and_turn_diversity(self) -> None:
        from datagen.tasks.full_duplex.planner import sample_plan
        from datagen.tasks.full_duplex.script_gen import _is_valid_short_backchannel, _normalize_turns

        cfg = FullDuplexConfig()
        long_zh_turns = [
            {
                "turn_id": 1,
                "speaker": "user",
                "event_type": "normal",
                "text": "这周末我想带家人去郊外露营两天，顺便爬爬山放松一下，但之前没怎么准备过户外装备，不知道该先买哪些东西。",
            },
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "user_backchannel",
                "text": "第一次露营建议先准备三件核心装备：第一是双层防雨帐篷和防潮垫，第二是适合夜间温差的睡袋，第三是便携营地灯和卡式炉，这样过夜会舒服很多。",
                "backchannels": [{"speaker": "user", "text": "嗯", "trigger_ratio": 0.45}],
            },
            {
                "turn_id": 3,
                "speaker": "user",
                "event_type": "normal",
                "text": "那食材和饮用水大概需要按什么标准带，晚上山里会不会特别冷，需要多准备厚外套吗？",
            },
            {
                "turn_id": 4,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "山区夜晚通常比市区低八到十度，每人最好备一件防风抓绒衣或轻羽绒，饮用水按每人每天三升准备，食材选提前腌好的半成品最省心也最安全。",
            },
        ]

        seen_counts: set[int] = set()
        seen_ratios: list[float] = []
        seen_turn_ids: set[tuple[int, ...]] = set()
        for i in range(80):
            p = sample_plan(i, f"ubc_{i:03d}", cfg, forced_pattern="user_backchannel", forced_language="zh")
            norm = _normalize_turns(long_zh_turns, p)
            bc_turns = [t for t in norm if t.backchannels]
            self.assertGreaterEqual(len(bc_turns), 1)
            seen_turn_ids.add(tuple(t.turn_id for t in bc_turns))
            for t in bc_turns:
                seen_counts.add(len(t.backchannels))
                for k, bc in enumerate(t.backchannels):
                    self.assertTrue(_is_valid_short_backchannel(bc.text, "zh"))
                    seen_ratios.append(bc.trigger_ratio)
                    if k > 0:
                        self.assertGreaterEqual(bc.trigger_ratio - t.backchannels[k - 1].trigger_ratio, 0.139)

        # Must cover 1, 2, 3, and 4 backchannels (breaking the "always 2" shortcut)
        self.assertEqual(seen_counts, {1, 2, 3, 4})
        # Must cover early (<0.30), middle (0.35..0.65), and late (>0.70) timings
        self.assertTrue(any(r <= 0.30 for r in seen_ratios))
        self.assertTrue(any(0.35 <= r <= 0.65 for r in seen_ratios))
        self.assertTrue(any(r >= 0.70 for r in seen_ratios))
        # Must cover Turn 2 only, Turn 4 only, AND both Turn 2 & Turn 4
        self.assertIn((2,), seen_turn_ids)
        self.assertIn((4,), seen_turn_ids)
        self.assertIn((2, 4), seen_turn_ids)


if __name__ == "__main__":
    unittest.main()
