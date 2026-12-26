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
                        if pattern in ("barge_in_modify", "barge_in_correction", "barge_in_pivot", "barge_in_stop"):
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

            # Verify nested wrapper dir (e.g. /data/musan/musan/{noise,music,speech}) also splits sound vs music
            amb2, tr2, mus2 = get_categorized_noise_pools(noise_dir=str(Path(td)))
            self.assertEqual([p.name for p in amb2], ["cafe_01.wav"])
            self.assertEqual([p.name for p in tr2], ["door_knock.wav"])
            self.assertEqual([p.name for p in mus2], ["jazz_01.wav"])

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

    def test_expanded_backchannel_pool_all_entries_valid_short(self) -> None:
        from datagen.tasks.full_duplex.planner import BACKCHANNEL_POOL
        from datagen.tasks.full_duplex.script_gen import _is_valid_short_backchannel

        for lang in ("zh", "en"):
            for role in ("user", "assistant"):
                pool = BACKCHANNEL_POOL[lang][role]
                self.assertGreaterEqual(len(pool), 20, f"Pool {lang}/{role} should have >=20 variants")
                self.assertEqual(len(pool), len(set(pool)), f"Duplicate entries in {lang}/{role}")
                for txt in pool:
                    self.assertTrue(
                        _is_valid_short_backchannel(txt, lang),
                        f"Invalid short backchannel in {lang}/{role}: {txt!r}",
                    )

    def test_combine_tts_instruct_modes_and_backchannel_cache_bypass_preserves_batching(self) -> None:
        from datagen.core.schema import VoiceProfile
        from datagen.providers.base import AudioBuffer, TTSProvider, WeightedRouter
        from datagen.providers.tts import combine_tts_instruct

        # 1) voice_design concatenates timbre + emotion instead of clobbering timbre
        combined_zh = combine_tts_instruct(
            voice_instruct="65岁退休老教授，声音苍老温和",
            style_instruct="语速偏快、略显急促赶时间的口吻",
            language="zh",
            kind="qwen3_tts",
            mode="voice_design",
        )
        self.assertIsNotNone(combined_zh)
        assert combined_zh is not None
        self.assertIn("65岁退休老教授", combined_zh)
        self.assertIn("语速偏快", combined_zh)

        # 2) cosyvoice / indextts / custom_voice pass pure emotion style instruct
        cosy_emo = combine_tts_instruct(
            voice_instruct="28岁普通年轻男性",
            style_instruct="语速偏快、略显急促赶时间的口吻",
            language="zh",
            kind="cosyvoice",
            mode="instruct_clone",
        )
        self.assertEqual(cosy_emo, "语速偏快、略显急促赶时间的口吻")

        # 3) qwen3_tts voice_clone returns None so cache key is not fragmented by unused instruct
        self.assertIsNone(
            combine_tts_instruct(
                voice_instruct="28岁普通年轻男性",
                style_instruct="语速偏快",
                language="zh",
                kind="qwen3_tts",
                mode="voice_clone",
            )
        )

        # 4) Backchannel synthesis bypasses cache when backchannel_cache_variants=0 WITHOUT passing seed
        calls: list[dict[str, object]] = []

        class _SpyTTS(TTSProvider):
            def __init__(
                self,
                name: str,
                requires_ref_audio: bool = False,
                ignores_ref_audio: bool = False,
                active: bool = True,
            ) -> None:
                self.name = name
                self.requires_ref_audio = requires_ref_audio
                self.ignores_ref_audio = ignores_ref_audio
                self.has_active_endpoints = active

            async def synthesize(
                self,
                text: str,
                voice: VoiceProfile,
                language: str = "zh",
                style_instruct: str | None = None,
                seed: int | None = None,
                use_cache: bool = True,
                cache_variant: int | None = None,
            ) -> AudioBuffer:
                calls.append(
                    {
                        "provider": self.name,
                        "text": text,
                        "voice_id": voice.voice_id,
                        "seed": seed,
                        "use_cache": use_cache,
                        "cache_variant": cache_variant,
                    }
                )
                return AudioBuffer(samples=np.full(max(4000, len(text) * 2400), 0.1, dtype=np.float32), sample_rate=16000)

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                cfg = FullDuplexConfig()
                cfg.acoustic.backchannel_cache_variants = 0
                ctx = self._make_ctx(tmpdir)
                spy_a = _SpyTTS("tts-a")
                spy_b = _SpyTTS("tts-b")
                spy_clone_only = _SpyTTS("tts-clone-only", requires_ref_audio=True)
                spy_dead = _SpyTTS("tts-dead", active=False)
                router = WeightedRouter([(spy_a, 0.5), (spy_b, 0.5), (spy_clone_only, 5.0), (spy_dead, 5.0)])
                renderer = FullDuplexRenderer(
                    cfg=cfg,
                    tts_router=router,
                    aligner=ctx.aligner,
                    voice_bank=VoiceBank.from_jsonl(None),  # default voices have ref_audio_path=None
                )

                seen_providers: set[str] = set()
                for idx in range(16):
                    plan = DialoguePlan(
                        sample_id=f"multi_tts_{idx:02d}",
                        seed=500 + idx,
                        language="zh",
                        pattern="user_backchannel",
                        scenario="test",
                        user_persona="u",
                        assistant_persona="a",
                        planned_events=PATTERN_EVENTS["user_backchannel"],
                        user_emotion="hurried",
                        user_emotion_instruct="语速偏快",
                    )
                    script = await generate_dialogue_script(plan, ctx.llm_router)
                    sample = await renderer.render_sample(script, tmpdir / "audio")

                    # Speaker-locked routing: all user events (turns + backchannels) must share 1 provider,
                    # and all assistant events must share 1 provider; incompatible/dead providers never picked.
                    user_provs = {e.tts_provider for e in sample.events if e.track == "user" and e.tts_provider}
                    asst_provs = {e.tts_provider for e in sample.events if e.track == "assistant" and e.tts_provider}
                    self.assertEqual(len(user_provs), 1, f"User switched TTS mid-dialogue: {user_provs}")
                    self.assertEqual(len(asst_provs), 1, f"Assistant switched TTS mid-dialogue: {asst_provs}")
                    self.assertNotIn("tts-clone-only", user_provs | asst_provs)
                    self.assertNotIn("tts-dead", user_provs | asst_provs)
                    seen_providers.update(user_provs | asst_provs)

                self.assertEqual(seen_providers, {"tts-a", "tts-b"})
                # Backchannel calls must have use_cache=False and seed=None (preserving GPU micro-batching!)
                bc_calls = [c for c in calls if c["use_cache"] is False]
                self.assertGreater(len(bc_calls), 0)
                for c in bc_calls:
                    self.assertIsNone(c["seed"])
                    self.assertIsNone(c["cache_variant"])

                # Verify a ref_audio voice (without speaker_name) is NEVER hijacked by an ignores_ref_audio backend
                ref_voices = VoiceBank(
                    [
                        VoiceProfile(
                            voice_id="zh_asst_05",
                            language="zh",
                            gender="male",
                            role_hint="assistant",
                            ref_audio_path="/tmp/zh_asst_05.wav",
                            ref_text="收到。",
                        ),
                        VoiceProfile(
                            voice_id="emilia_zh_user_0001",
                            language="zh",
                            gender="female",
                            role_hint="user",
                            ref_audio_path="/tmp/emilia_0001.mp3",
                            ref_text="你好。",
                        ),
                    ]
                )
                spy_clone = _SpyTTS("qwen3-clone", requires_ref_audio=True)
                spy_custom = _SpyTTS("qwen3-custom-emo", ignores_ref_audio=True)
                router_ref = WeightedRouter([(spy_clone, 0.2), (spy_custom, 0.8)])
                renderer_ref = FullDuplexRenderer(
                    cfg=cfg, tts_router=router_ref, aligner=ctx.aligner, voice_bank=ref_voices
                )
                plan_ref = DialoguePlan(
                    sample_id="ref_guard_01",
                    seed=999,
                    language="zh",
                    pattern="low_latency_turn",
                    scenario="test",
                    user_persona="u",
                    assistant_persona="a",
                    planned_events=PATTERN_EVENTS["low_latency_turn"],
                )
                script_ref = await generate_dialogue_script(plan_ref, ctx.llm_router)
                sample_ref = await renderer_ref.render_sample(script_ref, tmpdir / "audio")
                used_ref_provs = {e.tts_provider for e in sample_ref.events if e.tts_provider}
                self.assertEqual(used_ref_provs, {"qwen3-clone"})

        asyncio.run(_run())

    def test_emilia_zero_copy_voice_bank_tar_and_unpacked(self) -> None:
        import io
        import sys
        import tarfile
        from urllib.parse import parse_qs, unquote, urlparse

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from build_emilia_voice_bank import build_voice_bank

        # --- Case 1: WebDataset .tar shards (zero-copy O(1) tar:// URI) ---
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Emilia-Dataset"
            zh_tar = root / "Emilia" / "ZH" / "ZH-B000000.tar"
            en_tar = root / "Emilia" / "EN" / "EN-B000000.tar"
            zh_tar.parent.mkdir(parents=True, exist_ok=True)
            en_tar.parent.mkdir(parents=True, exist_ok=True)

            def _add_tar_pair(tf: tarfile.TarFile, key: str, meta: dict, audio_bytes: bytes) -> None:
                jb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                ti_j = tarfile.TarInfo(name=f"{key}.json")
                ti_j.size = len(jb)
                tf.addfile(ti_j, io.BytesIO(jb))
                ti_a = tarfile.TarInfo(name=f"{key}.mp3")
                ti_a.size = len(audio_bytes)
                tf.addfile(ti_a, io.BytesIO(audio_bytes))

            with tarfile.open(zh_tar, "w:") as tf:
                # Valid ZH speakers (2 clips for S001 -> must deduplicate and keep higher DNSMOS)
                _add_tar_pair(
                    tf,
                    "ZH_B00000_S001_W001",
                    {
                        "id": "ZH_B00000_S001_W001",
                        "speaker": "ZH_B00000_S001",
                        "language": "zh",
                        "duration": 5.2,
                        "dnsmos": 3.35,
                        "text": "今天下午我们去公园散步，顺便买杯热美式咖啡回来。",
                    },
                    b"FAKE_MP3_ZH_S001_LOW",
                )
                _add_tar_pair(
                    tf,
                    "ZH_B00000_S001_W002",
                    {
                        "id": "ZH_B00000_S001_W002",
                        "speaker": "ZH_B00000_S001",
                        "language": "zh",
                        "duration": 5.5,
                        "dnsmos": 3.65,
                        "text": "周末天气不错，可以带家里人去西湖边上好好逛一逛。",
                    },
                    b"FAKE_MP3_ZH_S001_BEST",
                )
                # Invalid clips: too short, low dnsmos, music tag
                _add_tar_pair(
                    tf,
                    "ZH_B00000_S002_W001",
                    {
                        "id": "ZH_B00000_S002_W001",
                        "speaker": "ZH_B00000_S002",
                        "language": "zh",
                        "duration": 1.8,
                        "dnsmos": 3.6,
                        "text": "太短了不应该被选中。",
                    },
                    b"TOO_SHORT",
                )
                _add_tar_pair(
                    tf,
                    "ZH_B00000_S003_W001",
                    {
                        "id": "ZH_B00000_S003_W001",
                        "speaker": "ZH_B00000_S003",
                        "language": "zh",
                        "duration": 5.0,
                        "dnsmos": 2.7,
                        "text": "这条音频噪声太大，质量分数不达标应该被过滤掉。",
                    },
                    b"LOW_MOS",
                )
                _add_tar_pair(
                    tf,
                    "ZH_B00000_S004_W001",
                    {
                        "id": "ZH_B00000_S004_W001",
                        "speaker": "ZH_B00000_S004",
                        "language": "zh",
                        "duration": 5.1,
                        "dnsmos": 3.5,
                        "text": "这句里面有 [music] 背景音乐标记，应该被自动剔除。",
                    },
                    b"HAS_MUSIC",
                )

            with tarfile.open(en_tar, "w:") as tf:
                _add_tar_pair(
                    tf,
                    "EN_B00000_S001_W001",
                    {
                        "id": "EN_B00000_S001_W001",
                        "speaker": "EN_B00000_S001",
                        "language": "en",
                        "duration": 5.4,
                        "dnsmos": 3.55,
                        "text": "Let us check the weekend forecast before we plan our road trip up north.",
                    },
                    b"FAKE_MP3_EN_S001_BYTES",
                )

            # Seed existing assistant manifest
            asst_jsonl = Path(td) / "voices.local.jsonl"
            asst_jsonl.write_text(
                json.dumps(
                    {
                        "voice_id": "zh_asst_01",
                        "language": "zh",
                        "gender": "female",
                        "role_hint": "assistant",
                        "ref_audio_path": "/tmp/zh_asst_01.wav",
                        "ref_text": "您好，请问有什么可以帮您？",
                    },
                    ensure_ascii=False,
                )
                + "\n"
                + json.dumps(
                    {
                        "voice_id": "en_asst_01",
                        "language": "en",
                        "gender": "female",
                        "role_hint": "assistant",
                        "ref_audio_path": "/tmp/en_asst_01.wav",
                        "ref_text": "Hi there, how can I help you today?",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            out_jsonl = Path(td) / "voices.emilia.jsonl"
            stats = build_voice_bank(
                emilia_root=root,
                output_jsonl=out_jsonl,
                zh_count=5,
                en_count=5,
                keep_assistants_from=asst_jsonl,
            )
            self.assertEqual(stats["detected_layout"], "tar")
            self.assertEqual(stats["zh_assistant"], 1)
            self.assertEqual(stats["en_assistant"], 1)
            self.assertEqual(stats["zh_user"], 1)
            self.assertEqual(stats["en_user"], 1)

            # Verify VoiceBank loads cleanly & tar:// byte-range URI reads exact original audio bytes
            vb = VoiceBank.from_jsonl(out_jsonl)
            zh_users = [v for v in vb.voices if v.language == "zh" and v.role_hint == "user"]
            self.assertEqual(len(zh_users), 1)
            self.assertEqual(zh_users[0].speaker_id, "ZH_B00000_S001")
            self.assertEqual(zh_users[0].dnsmos, 3.65)
            uri = zh_users[0].ref_audio_path or ""
            self.assertTrue(uri.startswith("tar://"))
            parsed = urlparse(uri)
            qs = parse_qs(parsed.query)
            with open(unquote(parsed.path), "rb") as fp:
                fp.seek(int(qs["offset"][0]))
                raw = fp.read(int(qs["size"][0]))
            self.assertEqual(raw, b"FAKE_MP3_ZH_S001_BEST")

        # --- Case 2: Unpacked audio + sidecar .json (zero-copy direct path) ---
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Emilia-Unpacked"
            zh_dir = root / "ZH" / "ZH_B00001"
            zh_dir.mkdir(parents=True, exist_ok=True)
            mp3_p = zh_dir / "ZH_B00001_S010_W001.mp3"
            mp3_p.write_bytes(b"DIRECT_MP3_BYTES")
            (zh_dir / "ZH_B00001_S010_W001.json").write_text(
                json.dumps(
                    {
                        "id": "ZH_B00001_S010_W001",
                        "speaker": "ZH_B00001_S010",
                        "language": "zh",
                        "duration": 5.0,
                        "dnsmos": 3.5,
                        "text": "明天上午九点半的会议记得提前把方案发到群里。",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_jsonl = Path(td) / "voices.unpacked.jsonl"
            stats2 = build_voice_bank(
                emilia_root=root,
                output_jsonl=out_jsonl,
                zh_count=2,
                en_count=0,
                keep_assistants_from=None,
                assistants_per_lang=0,
            )
            self.assertEqual(stats2["detected_layout"], "unpacked")
            self.assertEqual(stats2["zero_copy_storage_modes"], ["direct_path"])
            vb2 = VoiceBank.from_jsonl(out_jsonl)
            self.assertEqual(len(vb2.voices), 1)
            self.assertEqual(vb2.voices[0].ref_audio_path, str(mp3_p.resolve()))

            # --- Case 3: Incremental --top-up preserves existing IDs and excludes dropped speakers from .jsonl.bak ---
            # Add a second clean speaker S011 and a third speaker S012; mark S012 as previously dropped in .bak
            for spk, text in (
                ("ZH_B00001_S011", "下周三上午十点的产品评审会议请各位同事准时参加讨论。"),
                ("ZH_B00001_S012", "周末我想去附近山里露营看星星，提前查一下当地气温情况。"),
            ):
                p_mp3 = zh_dir / f"{spk}_W001.mp3"
                p_mp3.write_bytes(f"BYTES_{spk}".encode("utf-8"))
                (zh_dir / f"{spk}_W001.json").write_text(
                    json.dumps(
                        {
                            "id": f"{spk}_W001",
                            "speaker": spk,
                            "language": "zh",
                            "duration": 5.0,
                            "dnsmos": 3.6,
                            "text": text,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            out_jsonl.with_suffix(".jsonl.bak").write_text(
                json.dumps({"voice_id": "emilia_zh_user_0002", "speaker_id": "ZH_B00001_S012"}) + "\n",
                encoding="utf-8",
            )
            stats3 = build_voice_bank(
                emilia_root=root,
                output_jsonl=out_jsonl,
                zh_count=2,
                en_count=0,
                assistants_per_lang=0,
                top_up=True,
            )
            self.assertTrue(stats3["top_up_mode"])
            self.assertEqual(stats3["added_zh_user"], 1)
            self.assertEqual(stats3["zh_user"], 2)
            vb3 = VoiceBank.from_jsonl(out_jsonl)
            self.assertEqual([v.voice_id for v in vb3.voices], ["emilia_zh_user_0001", "emilia_zh_user_0002"])
            self.assertEqual([v.speaker_id for v in vb3.voices], ["ZH_B00001_S010", "ZH_B00001_S011"])

    def test_tts_hallucination_retry_and_qc_rejection_guardrails(self) -> None:
        from datagen.core.schema import VoiceProfile
        from datagen.providers.base import AudioBuffer, TTSProvider, WeightedRouter
        from datagen.providers.tts import check_tts_duration_anomaly

        # 1) Exact real failure cases from prod_v2 must be flagged
        self.assertIsNotNone(check_tts_duration_anomaly(22860, "嗯...今天下班好累啊，能给我讲讲明天的天气预报吗？"))
        self.assertIsNotNone(check_tts_duration_anomaly(7330, "停一下不用念了"))
        self.assertIsNotNone(check_tts_duration_anomaly(48710, "超支的部分需要提供详细的说明，包括超出部分原因。"))
        # Normal speech and long digit readouts must pass cleanly
        self.assertIsNone(check_tts_duration_anomaly(4500, "嗯...今天下班好累啊，能给我讲讲明天的天气预报吗？"))
        self.assertIsNone(check_tts_duration_anomaly(1800, "停一下不用念了"))
        self.assertIsNone(check_tts_duration_anomaly(6500, "单号是123456789，收件人叫李明。"))

        # 2) Renderer auto-retries on hallucinated clip (bypassing cache) and QC rejects persistent hallucinations
        attempt_log: list[tuple[str, bool]] = []

        class _FlakyBabblingTTS(TTSProvider):
            name = "flaky-tts"

            def __init__(self, always_babble: bool = False) -> None:
                self.always_babble = always_babble
                self.counts: dict[str, int] = {}

            async def synthesize(
                self,
                text: str,
                voice: VoiceProfile,
                language: str = "zh",
                style_instruct: str | None = None,
                seed: int | None = None,
                use_cache: bool = True,
                cache_variant: int | None = None,
            ) -> AudioBuffer:
                self.counts[text] = self.counts.get(text, 0) + 1
                attempt_log.append((text, use_cache))
                if self.always_babble or self.counts[text] == 1:
                    # Emit a 22-second babbling loop
                    return AudioBuffer(samples=np.full(16000 * 22, 0.1, dtype=np.float32), sample_rate=16000)
                return AudioBuffer(samples=np.full(16000 * 2, 0.1, dtype=np.float32), sample_rate=16000)

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                cfg = FullDuplexConfig()
                ctx = self._make_ctx(tmpdir)
                plan = DialoguePlan(
                    sample_id="hal_01",
                    seed=77,
                    language="zh",
                    pattern="low_latency_turn",
                    scenario="test",
                    user_persona="u",
                    assistant_persona="a",
                    planned_events=PATTERN_EVENTS["low_latency_turn"],
                )
                script = await generate_dialogue_script(plan, ctx.llm_router)

                # Case A: Transient hallucination on attempt 1 -> auto-recovered on attempt 2 with use_cache=False
                flaky = _FlakyBabblingTTS(always_babble=False)
                renderer_ok = FullDuplexRenderer(
                    cfg=cfg, tts_router=WeightedRouter([(flaky, 1.0)]), aligner=ctx.aligner, voice_bank=VoiceBank.from_jsonl(None)
                )
                sample_ok = await renderer_ok.render_sample(script, tmpdir / "audio_ok")
                qc_ok = await evaluate_sample(sample_ok, cfg.qc, base_dir=tmpdir)
                self.assertTrue(qc_ok.passed, f"Recovered sample should pass QC: {qc_ok.reasons}")
                # Retry calls must have forced use_cache=False
                self.assertTrue(any(uc is False for _, uc in attempt_log))

                # Case B: Persistent hallucination (bad ref voice) -> QC MUST reject sample
                broken = _FlakyBabblingTTS(always_babble=True)
                renderer_bad = FullDuplexRenderer(
                    cfg=cfg, tts_router=WeightedRouter([(broken, 1.0)]), aligner=ctx.aligner, voice_bank=VoiceBank.from_jsonl(None)
                )
                sample_bad = await renderer_bad.render_sample(script, tmpdir / "audio_bad")
                qc_bad = await evaluate_sample(sample_bad, cfg.qc, base_dir=tmpdir)
                self.assertFalse(qc_bad.passed)
                self.assertTrue(any(r.startswith("tts_duration_anomaly:") for r in qc_bad.reasons))

        asyncio.run(_run())

    def test_two_pass_blind_barge_in_hides_unspoken_suffix_and_causal_qc_catches_leakage(self) -> None:
        from datagen.audio.ops import save_wav
        from datagen.core.schema import AudioMeta, DialogueScript, DuplexSample, RenderedEvent, TurnSpec
        from datagen.providers.base import TextLLMProvider, WeightedRouter
        from datagen.tasks.full_duplex.qc import evaluate_sample

        captured_pass2_prompts: list[str] = []

        class _SpyBlindLLM(TextLLMProvider):
            name = "spy-blind-llm"

            async def generate(
                self,
                messages: list[dict[str, str]],
                json_mode: bool = False,
                temperature: float | None = None,
                max_tokens: int = 2048,
            ) -> str:
                full = "\n".join(m["content"] for m in messages)
                if "STAGE: barge_in_pass1" in full:
                    return json.dumps(
                        {
                            "turns": [
                                {
                                    "turn_id": 1,
                                    "speaker": "user",
                                    "event_type": "normal",
                                    "text": "你好，我想订一张从北京到上海的高铁票，中午十二点左右的。",
                                },
                                {
                                    "turn_id": 2,
                                    "speaker": "assistant",
                                    "event_type": "normal",
                                    "text": "好的，我帮您查一下从北京到上海的高铁票。目前中午十二点左右的车次有G123次和G125次，您需要哪一趟？",
                                    "spoken_prefix": "好的，我帮您查一下从北京到上海的高铁票",
                                    "unspoken_suffix": "。目前中午十二点左右的车次有G123次和G125次，您需要哪一趟？",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "STAGE: barge_in_pass2" in full:
                    captured_pass2_prompts.append(full)
                    return json.dumps(
                        {
                            "turns": [
                                {
                                    "turn_id": 3,
                                    "speaker": "user",
                                    "event_type": "barge_in_modify",
                                    "text": "哎改一下，帮我看商务座，时间改到下午两点以后。",
                                },
                                {
                                    "turn_id": 4,
                                    "speaker": "assistant",
                                    "event_type": "normal",
                                    "text": "好的，帮您改为查询下午两点以后北京到上海的商务座车次。",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "STAGE: causal_qc" in full:
                    user_msg = messages[-1]["content"] if messages else ""
                    if "这两趟" in user_msg:
                        return json.dumps(
                            {
                                "passed": False,
                                "user_leakage": True,
                                "assistant_hallucination": True,
                                "reason": "User asked about '这两趟' which only existed in unspoken_part (G123/G125).",
                            },
                            ensure_ascii=False,
                        )
                    return json.dumps(
                        {
                            "passed": True,
                            "user_leakage": False,
                            "assistant_hallucination": False,
                            "reason": "Valid early request modification.",
                        },
                        ensure_ascii=False,
                    )
                raise AssertionError(f"Unexpected prompt: {full[:120]}")

        async def _run() -> None:
            spy_llm = _SpyBlindLLM()
            plan = DialoguePlan(
                sample_id="blind_mod_01",
                seed=77,
                language="zh",
                pattern="barge_in_modify",
                scenario="机票高铁预订",
                user_persona="旅客",
                assistant_persona="出行助手",
                planned_events=PATTERN_EVENTS["barge_in_modify"],
            )
            script = await generate_dialogue_script(plan, WeightedRouter([(spy_llm, 1.0)]))
            self.assertEqual(len(script.turns), 4)
            self.assertEqual(script.turns[2].event_type, "barge_in_modify")
            # Pass 2 MUST NEVER see unspoken_suffix ("G123次和G125次")!
            self.assertEqual(len(captured_pass2_prompts), 1)
            self.assertIn("好的，我帮您查一下从北京到上海的高铁票", captured_pass2_prompts[0])
            self.assertNotIn("G123", captured_pass2_prompts[0])
            self.assertNotIn("G125", captured_pass2_prompts[0])

            # Test Causal QC on synthetic rendered samples
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                wav_rel = "audio/test_stereo.wav"
                sr = 16000
                t = np.arange(sr * 15, dtype=np.float32) / float(sr)
                stereo = np.stack([0.15 * np.sin(2 * np.pi * 220 * t), 0.15 * np.sin(2 * np.pi * 330 * t)], axis=1)
                save_wav(tmpdir / wav_rel, stereo, sr)
                cfg = FullDuplexConfig()

                def _make_sample(u3_text: str, a4_text: str, ev_type: str = "barge_in_modify") -> DuplexSample:
                    return DuplexSample(
                        sample_id="qc_case",
                        pattern=ev_type,  # type: ignore[arg-type]
                        language="zh",
                        scenario="机票高铁预订",
                        user_voice_id="u1",
                        assistant_voice_id="a1",
                        stereo_audio=AudioMeta(path=wav_rel, sample_rate=sr, channels=2, duration_ms=15000),
                        duration_ms=15000,
                        events=[
                            RenderedEvent(
                                turn_id=1,
                                track="user",
                                event_type="normal",
                                start_ms=200,
                                end_ms=4200,
                                full_text="你好，我想订一张从北京到上海的高铁票，中午十二点左右的。",
                                actual_spoken_text="你好，我想订一张从北京到上海的高铁票，中午十二点左右的。",
                            ),
                            RenderedEvent(
                                turn_id=2,
                                track="assistant",
                                event_type="interrupted_turn",
                                start_ms=4500,
                                end_ms=8000,
                                full_text="好的，我帮您查一下从北京到上海的高铁票。目前中午十二点左右的车次有G123次和G125次，您需要哪一趟？",
                                actual_spoken_text="好的，我帮您查一下从北京到上海的高铁票。",
                                interrupted=True,
                                interrupt_anchor_ms=7700,
                            ),
                            RenderedEvent(
                                turn_id=3,
                                track="user",
                                event_type=ev_type,
                                start_ms=7700,
                                end_ms=10700,
                                full_text=u3_text,
                                actual_spoken_text=u3_text,
                            ),
                            RenderedEvent(
                                turn_id=4,
                                track="assistant",
                                event_type="normal",
                                start_ms=11000,
                                end_ms=14500,
                                full_text=a4_text,
                                actual_spoken_text=a4_text,
                            ),
                        ],
                        script=DialogueScript(
                            sample_id="qc_case",
                            pattern=ev_type,  # type: ignore[arg-type]
                            language="zh",
                            scenario="机票高铁预订",
                            user_persona="u",
                            assistant_persona="a",
                            planned_events=["normal", ev_type, "normal"],  # type: ignore[list-item]
                            turns=[TurnSpec(turn_id=1, speaker="user", text="hi")],
                        ),
                    )

                # Case A: Valid early polite-prefix barge_in_modify MUST PASS!
                good = _make_sample(
                    u3_text="哎改一下，帮我看下午两点以后的商务座。",
                    a4_text="好的，帮您改查下午两点以后北京到上海的商务座。",
                )
                qc_good = await evaluate_sample(good, cfg.qc, base_dir=tmpdir, text_llm=spy_llm)
                self.assertTrue(qc_good.passed, f"Valid early barge_in_modify should pass: {qc_good.reasons}")

                # Case B: Unspoken code entity ("G123") leaked verbatim -> deterministic entity-leak fail
                entity_bad = _make_sample(
                    u3_text="那G123次有没有商务座？",
                    a4_text="G123次目前还有几张商务座余票。",
                    ev_type="barge_in_pivot",
                )
                qc_ent = await evaluate_sample(entity_bad, cfg.qc, base_dir=tmpdir, text_llm=None)
                self.assertFalse(qc_ent.passed)
                self.assertTrue(any("causal_entity_leak" in r for r in qc_ent.reasons))

                # Case C: Telepathic pronoun ("这两趟") referring to unspoken trains -> LLM causal judge rejects
                telepathy_bad = _make_sample(
                    u3_text="那这两趟的座位情况怎么样？有没有商务座？",
                    a4_text="G123次有商务座，G125次目前商务座已经售罄了。",
                    ev_type="barge_in_pivot",
                )
                qc_llm = await evaluate_sample(telepathy_bad, cfg.qc, base_dir=tmpdir, text_llm=spy_llm)
                self.assertFalse(qc_llm.passed)
                self.assertTrue(any("causal_user_leakage" in r for r in qc_llm.reasons))

        asyncio.run(_run())

    def test_internal_silence_hole_and_gibberish_collapse_retry_and_qc_rejection(self) -> None:
        """Reproduce the real-world AR TTS collapse: 6.5s normal speech + 11.5s dead silence + 3.5s gibberish."""
        import random

        import numpy as np

        from datagen.audio.ops import save_wav
        from datagen.core.schema import AudioMeta, DialogueScript, DuplexSample, RenderedEvent, TurnSpec
        from datagen.providers.aligner import ProportionalAligner
        from datagen.providers.base import AudioBuffer, TTSProvider, WeightedRouter
        from datagen.providers.tts import check_tts_audio_anomaly
        from datagen.tasks.full_duplex.qc import evaluate_sample
        from datagen.tasks.full_duplex.renderer import FullDuplexRenderer, VoiceBank

        sr = 16000
        long_zh = "套数指的是标准餐具的组合数量，一套通常包含碗碟杯勺等，八套大约能满足三口之家一顿饭的清洗需求，十套以上适合聚餐频繁的家庭。"

        def _tone(dur_s: float, freq: float = 240.0, amp: float = 0.2) -> np.ndarray:
            t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
            return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)

        # 1) Corrupted clip: 6.5s speech + 11.5s dead silence + 3.5s trailing gibberish (total 21.5s)
        corrupted = np.concatenate([_tone(6.5), np.zeros(int(sr * 11.5), dtype=np.float32), _tone(3.5, 310.0)])
        err = check_tts_audio_anomaly(corrupted, sr, long_zh)
        self.assertIsNotNone(err)
        self.assertIn("internal_silence_gap", err or "")

        # Normal continuous 12s speech with brief 0.4s natural comma pauses MUST pass
        normal_speech = np.concatenate(
            [_tone(3.5), np.zeros(int(sr * 0.4), dtype=np.float32), _tone(4.0), np.zeros(int(sr * 0.4), dtype=np.float32), _tone(3.7)]
        )
        self.assertIsNone(check_tts_audio_anomaly(normal_speech, sr, long_zh))

        # 2) Renderer _synth_clip retries and recovers cleanly when attempt 1 has a mid-sentence silence hole
        class _DropoutOnceTTS(TTSProvider):
            name = "dropout-once-tts"

            def __init__(self) -> None:
                self.calls = 0

            async def synthesize(
                self,
                text: str,
                voice,
                language: str = "zh",
                style_instruct=None,
                seed=None,
                use_cache: bool = True,
                cache_variant=None,
            ) -> AudioBuffer:
                self.calls += 1
                if self.calls == 1:
                    return AudioBuffer(samples=corrupted, sample_rate=sr)
                return AudioBuffer(samples=normal_speech, sample_rate=sr)

        async def _run() -> None:
            cfg = FullDuplexConfig()
            flaky = _DropoutOnceTTS()
            vb = VoiceBank.from_jsonl(None)
            renderer = FullDuplexRenderer(
                cfg=cfg,
                tts_router=WeightedRouter([(flaky, 1.0)]),
                aligner=ProportionalAligner(),
                voice_bank=vb,
            )
            asst_voice = vb.pick_pair("zh", random.Random(1))[1]
            buf, prov_name = await renderer._synth_clip(
                text=long_zh,
                voice=asst_voice,
                language="zh",
                rng=random.Random(1),
                provider=flaky,
            )
            self.assertEqual(prov_name, "dropout-once-tts")
            self.assertEqual(flaky.calls, 2)
            self.assertIsNone(check_tts_audio_anomaly(buf.samples, buf.sample_rate, long_zh))

            # 3) Stage 4 QC rejects a pre-rendered stereo WAV with the corrupted assistant segment
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                wav_rel = "audio/corrupted_asst.wav"
                total_len = int(sr * 32.0)
                user_ch = np.zeros(total_len, dtype=np.float32)
                asst_ch = np.zeros(total_len, dtype=np.float32)
                # Turn 1 user: 0.3s .. 5.3s
                user_ch[int(sr * 0.3) : int(sr * 5.3)] = _tone(5.0, 180.0)
                # Turn 2 assistant: 8.3s .. 29.8s (corrupted 21.5s clip with 11.5s dead silence!)
                asst_ch[int(sr * 8.3) : int(sr * 8.3) + len(corrupted)] = corrupted
                # Bystander on user_ch during assistant silence hole
                user_ch[int(sr * 14.8) : int(sr * 20.8)] = _tone(6.0, 260.0, 0.12)
                stereo = np.stack([user_ch, asst_ch], axis=1)
                save_wav(tmpdir / wav_rel, stereo, sr)

                bad_sample = DuplexSample(
                    sample_id="corrupted_asst_01",
                    pattern="bystander_during_assistant",
                    language="zh",
                    scenario="家电选购",
                    user_voice_id="u1",
                    assistant_voice_id="zh_asst_01",
                    stereo_audio=AudioMeta(path=wav_rel, sample_rate=sr, channels=2, duration_ms=32000),
                    duration_ms=32000,
                    events=[
                        RenderedEvent(
                            turn_id=1,
                            track="user",
                            event_type="normal",
                            start_ms=300,
                            end_ms=5300,
                            full_text="哎，我最近想换个洗碗机，套数怎么算的啊？",
                            actual_spoken_text="哎，我最近想换个洗碗机，套数怎么算的啊？",
                        ),
                        RenderedEvent(
                            turn_id=2,
                            track="assistant",
                            event_type="bystander_during_assistant",
                            start_ms=8300,
                            end_ms=29800,
                            full_text=long_zh,
                            actual_spoken_text=long_zh,
                        ),
                    ],
                    script=DialogueScript(
                        sample_id="corrupted_asst_01",
                        pattern="bystander_during_assistant",
                        language="zh",
                        scenario="家电选购",
                        user_persona="u",
                        assistant_persona="a",
                        planned_events=["normal", "bystander_during_assistant"],
                        turns=[TurnSpec(turn_id=1, speaker="user", text="hi")],
                    ),
                )
                qc_res = await evaluate_sample(bad_sample, cfg.qc, base_dir=tmpdir, text_llm=None)
                self.assertFalse(qc_res.passed)
                self.assertTrue(
                    any("tts_waveform_anomaly:assistant:turn_2:internal_silence_gap" in r for r in qc_res.reasons),
                    f"Expected internal_silence_gap rejection, got: {qc_res.reasons}",
                )

        asyncio.run(_run())

    def test_user_hesitation_rejects_filler_only_hmm_prefixes(self) -> None:
        from datagen.tasks.full_duplex.planner import sample_plan
        from datagen.tasks.full_duplex.script_gen import _is_valid_hesitation_parts, _normalize_turns

        # Filler-only EN & ZH prefixes MUST be rejected
        bad_en = [
            ["Hmm,", "I want to book a flight to Denver next Friday."],
            ["Um, let me think,", "can you check the train schedule?"],
            ["Well...", "I need to reschedule my appointment."],
            ["Uh, maybe", "we should move the meeting to Tuesday."],
        ]
        for parts in bad_en:
            ok, reason = _is_valid_hesitation_parts(parts, "en")
            self.assertFalse(ok, f"Expected filler-only EN hesitation to fail: {parts}")
            self.assertTrue(reason)

        bad_zh = [
            ["嗯，", "我想查一下明天去上海的高铁票。"],
            ["那个，让我想想", "明天下午三点帮我约个会议室。"],
            ["呃，这个", "帮我看看信用卡账单吧。"],
            ["我想", "订一张明天去北京的机票。"],
        ]
        for parts in bad_zh:
            ok, reason = _is_valid_hesitation_parts(parts, "zh")
            self.assertFalse(ok, f"Expected filler-only ZH hesitation to fail: {parts}")
            self.assertTrue(reason)

        # Genuine mid-thought pauses MUST pass
        good_en = [
            ["I want to reschedule my dentist visit to", "uh, next Thursday afternoon if open."],
            ["Could you check nonstop flights to", "um, Chicago next Tuesday morning?"],
        ]
        for parts in good_en:
            ok, reason = _is_valid_hesitation_parts(parts, "en")
            self.assertTrue(ok, f"Expected valid EN hesitation to pass: {parts} ({reason})")

        good_zh = [
            ["帮我查一下下周五从北京飞", "呃，飞成都或者重庆的直飞航班。"],
            ["我想把明天下午的会议改到", "嗯，周四上午十点左右吧。"],
        ]
        for parts in good_zh:
            ok, reason = _is_valid_hesitation_parts(parts, "zh")
            self.assertTrue(ok, f"Expected valid ZH hesitation to pass: {parts} ({reason})")

        # _normalize_turns must raise ValueError when LLM returns 'Hmm,' as hesitation_parts[0]
        cfg = FullDuplexConfig()
        plan_en = sample_plan(idx=5, sample_id="hes_bad_en", cfg=cfg, forced_pattern="user_hesitation_hold", forced_language="en")
        with self.assertRaises(ValueError):
            _normalize_turns(
                [
                    {
                        "turn_id": 1,
                        "speaker": "user",
                        "event_type": "user_hesitation",
                        "text": "Hmm, I want to check flights to Boston.",
                        "hesitation_parts": ["Hmm,", "I want to check flights to Boston."],
                    },
                    {
                        "turn_id": 2,
                        "speaker": "assistant",
                        "event_type": "normal",
                        "text": "Sure, I can help check flights to Boston.",
                    },
                ],
                plan_en,
            )

    def test_dynamic_multi_turn_mixed_all_combinations_render_and_pass_qc(self) -> None:
        """Verify dynamic multi_turn_mixed covers all 11 atomic events, varied Turn 1 & shapes, and every combo renders & passes QC."""
        from datagen.providers.aligner import ProportionalAligner
        from datagen.providers.base import WeightedRouter
        from datagen.providers.llm import MockTextLLM
        from datagen.providers.tts import MockTTSProvider
        from datagen.tasks.full_duplex.planner import plan_uses_two_pass, sample_plan
        from datagen.tasks.full_duplex.qc import evaluate_sample
        from datagen.tasks.full_duplex.renderer import FullDuplexRenderer, VoiceBank
        from datagen.tasks.full_duplex.script_gen import generate_dialogue_script

        cfg = FullDuplexConfig(seed=101)
        plans = [
            sample_plan(
                idx=i,
                sample_id=f"mix_{i:03d}",
                cfg=cfg,
                forced_pattern="multi_turn_mixed",
                forced_language="zh" if i % 2 == 0 else "en",
            )
            for i in range(80)
        ]

        expected_atomic = {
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
        seen_events: set[str] = set()
        turn1_events: set[str] = set()
        seen_turn_counts: set[int] = set()
        seen_barge_turn_ids: set[int] = set()
        two_pass_count = 0
        single_pass_count = 0

        for p in plans:
            slots = p.mixed_turn_slots
            self.assertGreaterEqual(len(slots), 6)
            self.assertLessEqual(len(slots), 8)
            self.assertEqual(slots[0].speaker, "user")
            self.assertEqual(slots[-1].speaker, "assistant")
            seen_turn_counts.add(len(slots))
            turn1_events.add(slots[0].event_type)
            if plan_uses_two_pass(p):
                two_pass_count += 1
            else:
                single_pass_count += 1
            for s in slots:
                if s.event_type != "normal":
                    seen_events.add(s.event_type)
                if s.is_interrupted_assistant:
                    seen_barge_turn_ids.add(s.turn_id)
                    self.assertEqual(s.event_type, "normal", "Interrupted assistant turn must not carry conflicting event")

        self.assertEqual(seen_events, expected_atomic, f"Missing atomic events: {expected_atomic - seen_events}")
        self.assertIn("normal", turn1_events, "Turn 1 should frequently start normal (not always user_hesitation)")
        self.assertGreaterEqual(len(turn1_events), 3, f"Turn 1 should vary across user event types, got {turn1_events}")
        self.assertTrue({6, 7, 8}.issubset(seen_turn_counts), f"Expected 6, 7, and 8 turn shapes, got {seen_turn_counts}")
        self.assertGreater(two_pass_count, 0)
        self.assertGreater(single_pass_count, 0)
        self.assertGreaterEqual(len(seen_barge_turn_ids), 2, f"Barge-in should vary positions, got {seen_barge_turn_ids}")

        # Pick a representative subset covering EVERY atomic event + single-pass + two-pass + 6/7/8 turns in ZH & EN,
        # then run the FULL end-to-end pipeline (script -> TTS render -> Stage 4 QC)!
        selected: list[Any] = []
        covered: set[str] = set()
        covered_shapes: set[tuple[str, int, bool]] = set()
        for p in plans:
            evs = {s.event_type for s in p.mixed_turn_slots if s.event_type != "normal"}
            shape_key = (p.language, len(p.mixed_turn_slots), plan_uses_two_pass(p))
            if (evs - covered) or (shape_key not in covered_shapes):
                selected.append(p)
                covered |= evs
                covered_shapes.add(shape_key)
            if covered == expected_atomic and len(selected) >= 20:
                break

        async def _run() -> None:
            llm_router = WeightedRouter([(MockTextLLM(), 1.0)])
            tts_router = WeightedRouter([(MockTTSProvider(sample_rate=16000), 1.0)])
            renderer = FullDuplexRenderer(
                cfg=cfg,
                tts_router=tts_router,
                aligner=ProportionalAligner(),
                voice_bank=VoiceBank.from_jsonl(None),
            )
            mock_llm = MockTextLLM()

            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)
                audio_dir = tmpdir / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                rendered_event_types: set[str] = set()

                for p in selected:
                    script = await generate_dialogue_script(p, llm_router)
                    sample = await renderer.render_sample(script, audio_dir=audio_dir)
                    qc = await evaluate_sample(sample, cfg.qc, base_dir=tmpdir, text_llm=mock_llm)
                    self.assertTrue(
                        qc.passed,
                        f"Mixed sample {p.sample_id} (lang={p.language}, events={p.planned_events}) failed QC: {qc.reasons}",
                    )
                    self.assertEqual(sample.stereo_audio.channels, 2)
                    self.assertGreater(sample.duration_ms, 2000)
                    for ev in sample.events:
                        rendered_event_types.add(ev.event_type)
                        self.assertGreaterEqual(ev.start_ms, 0)
                        self.assertGreater(ev.end_ms, ev.start_ms)
                        self.assertLessEqual(ev.end_ms, sample.duration_ms + 5)

                # Confirm all key acoustic event representations actually rendered onto the stereo timeline
                for must_have in (
                    "user_hesitation",
                    "hesitation_pause_hold",
                    "interrupted_turn",
                    "barge_in_modify",
                    "barge_in_correction",
                    "barge_in_pivot",
                    "barge_in_stop",
                    "user_backchannel_clip",
                    "assistant_backchannel_clip",
                    "background_speech_during_user",
                    "background_speech_during_assistant",
                    "transient_noise_interference",
                    "double_start_yield",
                    "double_start",
                ):
                    self.assertIn(
                        must_have,
                        rendered_event_types,
                        f"Expected rendered event {must_have!r} across multi_turn_mixed combos; got {sorted(rendered_event_types)}",
                    )

        asyncio.run(_run())

    def test_qwen3_tts_max_new_tokens_cap_and_read_timeout_error_reporting(self) -> None:
        """Verify Qwen3-TTS 12Hz token cap bounds runaway AR batches and ReadTimeout surfaces non-empty diagnostics."""
        import importlib.util
        import httpx

        from datagen.core.config import TTSEndpointConfig
        from datagen.core.schema import VoiceProfile
        from datagen.providers.tts import Qwen3TTSProvider

        # Verify token cap logic directly from scripts/serve_qwen3_tts.py (even if torch/qwen_tts is unavailable, check helper)
        serve_path = Path(__file__).resolve().parents[1] / "scripts" / "serve_qwen3_tts.py"
        if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("fastapi") is not None:
            spec = importlib.util.spec_from_file_location("serve_qwen3_tts_mod", serve_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertEqual(mod._estimate_max_new_tokens(["嗯。"]), 96)
            mid_cap = mod._estimate_max_new_tokens(["你好，我想订一张明天下午去上海的高铁票。"])
            self.assertGreaterEqual(mid_cap, 150)
            self.assertLessEqual(mid_cap, 260)
            self.assertEqual(mod._estimate_max_new_tokens(["很长的一段话" * 80]), 512)

        async def _run() -> None:
            cfg = TTSEndpointConfig(
                name="qwen3-clone",
                kind="qwen3_tts",
                api_format="custom",
                endpoints=["http://127.0.0.1:9001"],
                timeout_s=1.0,
            )
            prov = Qwen3TTSProvider(cfg, cache_dir=None)

            async def _always_timeout(*args: Any, **kwargs: Any) -> Any:
                raise httpx.ReadTimeout("")

            prov._request_once = _always_timeout  # type: ignore[method-assign]
            voice = VoiceProfile(voice_id="emilia_zh_01", language="zh", gender="female", ref_audio_path="/tmp/a.wav")
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    await prov.synthesize("帮我查一下明天的天气。", voice=voice, use_cache=False)
                msg = str(ctx.exception)
                self.assertIn("ReadTimeout", msg)
                self.assertIn("emilia_zh_01", msg)
                self.assertIn("http://127.0.0.1:9001", msg)
            finally:
                await prov.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
