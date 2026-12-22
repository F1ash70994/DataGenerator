from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from datagen.core.config import ModelsConfig, load_yaml_config
from datagen.runtime import vram as vp


class TestVRAMPlanner(unittest.TestCase):
    def test_reserve_18gb_on_shared_h200(self) -> None:
        # GPU 0: 141 GiB total, 100 GiB used -> 41 GiB free -> minus 18 GiB reserve = 23 GiB usable
        st0 = vp.GPUStatus(gpu_id=0, total_gb=141.0, used_gb=100.0, free_gb=41.0)
        llm_p = vp.plan_llm(st0, "/lizhou/models/Qwen3-8B", reserve_gb=18.0)
        self.assertAlmostEqual(llm_p.usable_gb, 23.0)
        self.assertAlmostEqual(llm_p.gpu_memory_utilization, round(23.0 / 141.0, 3))
        self.assertTrue(llm_p.enforce_eager)
        self.assertEqual(llm_p.max_model_len, 4096)

        # GPU 1: 141 GiB total, 99 GiB used -> 42 GiB free -> minus 18 GiB reserve = 24 GiB usable -> 4 TTS workers
        st1 = vp.GPUStatus(gpu_id=1, total_gb=141.0, used_gb=99.0, free_gb=42.0)
        tts_p = vp.plan_tts([st1], reserve_gb=18.0)
        self.assertEqual(len(tts_p.workers), 4)
        self.assertEqual([w.port for w in tts_p.workers], [9001, 9002, 9003, 9004])

    def test_fails_loudly_when_free_minus_reserve_insufficient(self) -> None:
        # 20 GiB free minus 18 GiB reserve = only 2 GiB usable -> must fail rather than OOM
        st = vp.GPUStatus(gpu_id=0, total_gb=141.0, used_gb=121.0, free_gb=20.0)
        with self.assertRaises(RuntimeError):
            vp.plan_llm(st, "/lizhou/models/Qwen3-8B", reserve_gb=18.0)
        with self.assertRaises(RuntimeError):
            vp.plan_tts([st], reserve_gb=18.0)

    def test_emits_valid_runtime_yaml_and_preserves_across_stages(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_cfg = Path(td) / "models.runtime.yaml"
            st0 = vp.GPUStatus(gpu_id=0, total_gb=141.0, used_gb=80.0, free_gb=61.0)
            st1 = vp.GPUStatus(gpu_id=1, total_gb=141.0, used_gb=105.0, free_gb=36.0)

            llm_p = vp.plan_llm(st0, "/lizhou/models/Qwen3-8B", reserve_gb=18.0)
            tts_p = vp.plan_tts([st1], reserve_gb=18.0)  # 36 - 18 = 18 usable -> 3 workers

            vp.write_runtime_config(
                out_path=out_cfg,
                run_mode="all",
                llm_model="/lizhou/models/Qwen3-8B",
                llm_plan=llm_p,
                tts_model="/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                tts_plan=tts_p,
            )
            cfg = load_yaml_config(out_cfg, ModelsConfig)
            self.assertEqual(cfg.text_llms[0].model, "/lizhou/models/Qwen3-8B")
            self.assertEqual(len(cfg.tts_providers[0].endpoints), 3)
            self.assertEqual(
                cfg.tts_providers[0].endpoints,
                ["http://127.0.0.1:9001", "http://127.0.0.1:9002", "http://127.0.0.1:9003"],
            )

    def test_shared_gpu_caps_8b_llm_so_tts_workers_still_fit(self) -> None:
        # Empty 140.4 GiB GPU 3 shared between Qwen3-8B and TTS workers
        st3 = vp.GPUStatus(gpu_id=3, total_gb=140.4, used_gb=17.9, free_gb=122.5)

        # Without shared_with_tts: takes full 107.5 GiB
        dedicated = vp.plan_llm(st3, "/models/Qwen3-8B", reserve_gb=15.0, shared_with_tts=False)
        self.assertAlmostEqual(dedicated.usable_gb, 107.5)

        # With shared_with_tts=True: auto-caps 8B to 30.0 GiB (~0.214 util), leaving ~77.5 GiB for TTS!
        shared = vp.plan_llm(st3, "/models/Qwen3-8B", reserve_gb=15.0, shared_with_tts=True)
        self.assertAlmostEqual(shared.usable_gb, 30.0)
        self.assertAlmostEqual(shared.gpu_memory_utilization, round(30.0 / 140.4, 3))
        self.assertEqual(shared.max_model_len, 8192)
        self.assertEqual(shared.max_concurrency, 32)
        self.assertFalse(shared.enforce_eager)

        # Explicit max_vram_gb + enforce_eager override
        custom = vp.plan_llm(
            st3, "/models/Qwen3-8B", reserve_gb=15.0, max_vram_gb=24.0, shared_with_tts=True, enforce_eager=True
        )
        self.assertAlmostEqual(custom.usable_gb, 24.0)
        self.assertTrue(custom.enforce_eager)


if __name__ == "__main__":
    unittest.main()
