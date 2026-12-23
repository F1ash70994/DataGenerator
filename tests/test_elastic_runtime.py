from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from datagen.core.config import TTSEndpointConfig  # noqa: E402
from datagen.core.runner import AsyncBatchRunner  # noqa: E402
from datagen.providers.tts import Qwen3TTSProvider  # noqa: E402
from datagen.runtime.supervisor import ElasticServiceSupervisor, ManagedTTSWorker  # noqa: E402
from datagen.runtime.vram import DEFAULT_RESERVE_GB, GPUStatus, plan_tts_delta  # noqa: E402


class TestElasticRuntime(unittest.TestCase):
    def test_elastic_scale_up_when_100gb_training_finishes_and_scale_down_on_spike(self) -> None:
        # Phase 1: Both H200 GPUs have 100 GiB occupied by training -> 41 GiB free each
        # GPU 0 runs LLM (~22 GiB used -> 19 GiB free), GPU 1 runs 3 TTS workers (~18 GiB used -> 23 GiB free)
        st_busy = {
            0: GPUStatus(gpu_id=0, total_gb=141.0, used_gb=122.0, free_gb=19.0),
            1: GPUStatus(gpu_id=1, total_gb=141.0, used_gb=118.0, free_gb=23.0),
        }
        delta_steady = plan_tts_delta(
            statuses=st_busy,
            active_counts_by_gpu={0: 0, 1: 3},
            reserve_gb=18.0,
            worker_vram_gb=6.0,
            max_workers_per_gpu=6,
            max_total_workers=12,
        )
        # Neither scale up nor scale down while steady inside safe budget
        self.assertEqual(delta_steady.add_gpus, [])
        self.assertEqual(delta_steady.remove_gpu_counts, {})

        # Phase 2: Co-located training finishes -> 100 GiB freed on BOTH GPU 0 & GPU 1!
        st_freed = {
            0: GPUStatus(gpu_id=0, total_gb=141.0, used_gb=22.0, free_gb=119.0),
            1: GPUStatus(gpu_id=1, total_gb=141.0, used_gb=18.0, free_gb=123.0),
        }
        delta_up = plan_tts_delta(
            statuses=st_freed,
            active_counts_by_gpu={0: 0, 1: 3},
            reserve_gb=18.0,
            worker_vram_gb=6.0,
            max_workers_per_gpu=6,
            max_total_workers=12,
        )
        # Should add 3 more on GPU 1 (reaching cap 6) and 6 on GPU 0 (total 3 -> 12 workers!)
        self.assertEqual(delta_up.add_gpus.count(0), 6)
        self.assertEqual(delta_up.add_gpus.count(1), 3)
        self.assertEqual(delta_up.remove_gpu_counts, {})

        # Phase 3: External memory spike eats into the 18 GiB safety buffer (free drops to 11 GiB on GPU 1)
        st_spike = {
            0: GPUStatus(gpu_id=0, total_gb=141.0, used_gb=100.0, free_gb=41.0),
            1: GPUStatus(gpu_id=1, total_gb=141.0, used_gb=130.0, free_gb=11.0),
        }
        delta_down = plan_tts_delta(
            statuses=st_spike,
            active_counts_by_gpu={0: 3, 1: 4},
            reserve_gb=18.0,
            worker_vram_gb=6.0,
            max_workers_per_gpu=6,
            max_total_workers=12,
        )
        # Deficit = 18 - 11 = 7 GiB -> ceil(7/6) = 2 workers drained from GPU 1
        self.assertEqual(delta_down.remove_gpu_counts.get(1), 2)
        self.assertEqual(delta_down.add_gpus, [])

    def test_tts_pool_hot_add_and_graceful_drain(self) -> None:
        async def _run() -> None:
            cfg = TTSEndpointConfig(
                name="qwen3",
                kind="qwen3_tts",
                api_format="custom",
                endpoints=["http://127.0.0.1:9001", "http://127.0.0.1:9002"],
            )
            provider = Qwen3TTSProvider(cfg)
            self.assertEqual(provider.active_endpoints, ["http://127.0.0.1:9001", "http://127.0.0.1:9002"])

            # Simulate an in-flight request on :9002 before draining it
            provider._pool._slots["http://127.0.0.1:9002"].inflight = 1
            provider.set_endpoints(["http://127.0.0.1:9001", "http://127.0.0.1:9003", "http://127.0.0.1:9004"])

            # Active endpoints immediately exclude draining :9002 and include :9003, :9004
            self.assertEqual(
                provider.active_endpoints,
                ["http://127.0.0.1:9001", "http://127.0.0.1:9003", "http://127.0.0.1:9004"],
            )
            # In-flight count on :9002 remains tracked until request completes
            self.assertEqual(provider.inflight_count("http://127.0.0.1:9002"), 1)

            await provider.close()

        asyncio.run(_run())

    def test_runner_ctrl_c_stop_event_and_exact_resume(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "dataset.jsonl"
                runner = AsyncBatchRunner(concurrency=2, log_every=50)
                items = [(f"fd_{i:06d}", i) for i in range(10)]
                stop_ev = asyncio.Event()

                async def worker(sid: str, idx: int) -> dict[str, int | str]:
                    await asyncio.sleep(0.01)
                    if idx >= 3:
                        stop_ev.set()
                    return {"sample_id": sid, "idx": idx, "duration_ms": 15000}

                # First run interrupted mid-way
                s1 = await runner.run(items, worker, out, resume=True, stop_event=stop_ev)
                self.assertTrue(s1.interrupted)
                self.assertLess(s1.succeeded, 10)
                first_done = s1.succeeded
                self.assertEqual(s1.batch_duration_ms, first_done * 15000)

                # Simulate an extra corrupt/incomplete line from power loss (must be safely ignored)
                with out.open("a", encoding="utf-8") as f:
                    f.write('{"sample_id": "corrupt_partial\n')

                # Second run resumes and finishes only the remaining items
                s2 = await runner.run(items, worker, out, resume=True)
                self.assertFalse(s2.interrupted)
                self.assertEqual(s2.skipped_existing, first_done)
                self.assertEqual(s2.succeeded, 10 - first_done)
                self.assertEqual(s2.existing_duration_ms, first_done * 15000)
                self.assertEqual(s2.total_duration_ms, 10 * 15000)

                valid_rows = []
                for line in out.read_text(encoding="utf-8").splitlines():
                    try:
                        valid_rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
                self.assertEqual(len(valid_rows), 10)

        asyncio.run(_run())

    def test_runner_continuous_mode_resumes_and_stops_on_event(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "dataset.jsonl"
                # Seed 3 existing completed samples
                with out.open("w", encoding="utf-8") as f:
                    for i in range(3):
                        f.write(json.dumps({"sample_id": f"fd_{i:06d}", "duration_ms": 10000}) + "\n")

                runner = AsyncBatchRunner(concurrency=2, log_every=50)
                stop_ev = asyncio.Event()
                seen_new: list[str] = []

                async def worker(sid: str, idx: int) -> dict[str, int | str]:
                    seen_new.append(sid)
                    await asyncio.sleep(0.01)
                    if len(seen_new) >= 5:
                        stop_ev.set()
                    return {"sample_id": sid, "idx": idx, "duration_ms": 12000}

                stats = await runner.run_continuous(
                    id_prefix="fd",
                    worker_fn=worker,
                    output_jsonl=out,
                    resume=True,
                    stop_event=stop_ev,
                )
                self.assertTrue(stats.interrupted)
                self.assertEqual(stats.skipped_existing, 3)
                self.assertGreaterEqual(stats.succeeded, 5)
                self.assertEqual(stats.existing_duration_ms, 30000)
                self.assertEqual(stats.total_duration_ms, 30000 + stats.succeeded * 12000)
                # Ensure none of the already-existing IDs were re-run
                self.assertTrue(all(sid not in {"fd_000000", "fd_000001", "fd_000002"} for sid in seen_new))

        asyncio.run(_run())

    def test_supervisor_initializes_runtime_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                llm_gpu=2,
                tts_gpus=[2, 3],
                llm_port=18000,
                tts_base_port=19001,
                aligner_model="/models/Qwen3-ForcedAligner-0.6B",
                aligner_gpu=2,
                aligner_port=19100,
                tts_batch_size=8,
            )
            self.assertIsNone(sup._llm_proc)
            self.assertIsNone(sup._aligner_proc)
            self.assertEqual(sup._tts_workers, [])
            self.assertEqual(sup.llm_port, 18000)
            self.assertEqual(sup.llm_base_url, "http://127.0.0.1:18000/v1")
            self.assertEqual(sup.aligner_url, "http://127.0.0.1:19100")
            self.assertEqual(sup.tts_batch_size, 8)
            self.assertEqual(sup._next_port, 19001)
            self.assertEqual(sup._log_files, [])
            self.assertEqual(sup._active_counts_by_gpu(), {2: 0, 3: 0})
            sup.shutdown_all()

    def test_supervisor_shutdown_kills_parent_and_grandchild_processes(self) -> None:
        import os
        import subprocess
        import time

        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/models/Qwen3-TTS-12Hz-1.7B-Base",
                llm_gpu=3,
                tts_gpus=[2],
            )
            # Simulate vllm serve spawning a detached/slow grandchild (like VLLM::EngineCore)
            helper_code = (
                "import subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(gc.pid))\n"
                "time.sleep(60)\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", helper_code],
                preexec_fn=sup._make_child_preexec(),
            )
            sup._llm_proc = proc

            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pid_file.exists(), "Grandchild PID file not created")
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            self.assertTrue(sup._pid_alive(gc_pid))

            sup.shutdown_all()
            time.sleep(0.2)
            self.assertIsNotNone(proc.poll())
            self.assertFalse(sup._pid_alive(gc_pid), f"Grandchild pid {gc_pid} survived shutdown_all!")

    def test_default_reserve_gb_and_tts_port_reuse_checks_port_free(self) -> None:
        import socket

        self.assertEqual(DEFAULT_RESERVE_GB, 15.0)

        class _FakeProc:
            def __init__(self, alive: bool = True) -> None:
                self._alive = alive

            def poll(self):
                return None if self._alive else 0

        # Pick a guaranteed free high base port range for testing
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            base = probe.getsockname()[1]
        # Ensure we test from an even range not colliding near 65535
        if base > 65000:
            base = 42000

        with tempfile.TemporaryDirectory() as td:
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/models/Qwen3-TTS-12Hz-1.7B-Base",
                llm_port=base + 10,
                tts_base_port=base,
                aligner_model="/models/Qwen3-ForcedAligner-0.6B",
                aligner_port=base + 2,  # Deliberately inside TTS range to verify skip
            )
            self.assertEqual(sup.reserve_gb, 15.0)

            # Allocate first 2 workers -> base and base+1
            p1 = sup._allocate_free_tts_port()
            sup._tts_workers.append(ManagedTTSWorker(gpu_id=2, port=p1, url=f"http://127.0.0.1:{p1}", proc=_FakeProc()))  # type: ignore[arg-type]
            p2 = sup._allocate_free_tts_port()
            sup._tts_workers.append(ManagedTTSWorker(gpu_id=2, port=p2, url=f"http://127.0.0.1:{p2}", proc=_FakeProc()))  # type: ignore[arg-type]
            # Third worker must skip base+2 (aligner_port)
            p3 = sup._allocate_free_tts_port()
            sup._tts_workers.append(ManagedTTSWorker(gpu_id=2, port=p3, url=f"http://127.0.0.1:{p3}", proc=_FakeProc()))  # type: ignore[arg-type]
            self.assertNotEqual(p3, base + 2)

            # Stop worker on p2 (remove from active workers) -> when free, next allocation must reuse p2
            sup._tts_workers = [w for w in sup._tts_workers if w.port != p2]
            self.assertEqual(sup._allocate_free_tts_port(), p2)

            # If p2 is currently occupied by another socket, must skip p2 and pick a different free port
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                blocker.bind(("127.0.0.1", p2))
                blocker.listen(1)
                p_next = sup._allocate_free_tts_port()
                self.assertNotEqual(p_next, p2)
            finally:
                blocker.close()

            # Once blocker releases p2, allocation reuses p2 again
            self.assertEqual(sup._allocate_free_tts_port(), p2)
            sup._tts_workers.clear()
            sup.shutdown_all()

    def test_multi_tts_elastic_planning_scale_down_protection_and_yaml_loading(self) -> None:
        from datagen.providers.tts import resolve_qwen3_custom_voice_speaker
        from datagen.runtime.supervisor import TTSBackendSpec
        from run_elastic import load_tts_backends_yaml

        class _FakeProc:
            def poll(self):
                return None

        backends = [
            TTSBackendSpec(
                name="qwen3-clone",
                kind="qwen3_tts",
                model_path="/models/Qwen3-TTS-Base",
                mode="voice_clone",
                python_bin="/envs/datagen/bin/python",
                weight=0.50,
                worker_vram_gb=7.0,
                batch_size=6,
                min_workers=1,
                gpus=[2, 3],
            ),
            TTSBackendSpec(
                name="cosyvoice2",
                kind="cosyvoice",
                model_path="/models/CosyVoice2-0.5B",
                mode="instruct_clone",
                python_bin="/envs/cosyvoice/bin/python",
                weight=0.35,
                worker_vram_gb=5.5,
                batch_size=2,
                min_workers=1,
                gpus=[2, 3],
                extra_server_args=["--cosyvoice-repo", "/repos/CosyVoice"],
            ),
            TTSBackendSpec(
                name="indextts2",
                kind="indextts",
                model_path="/models/IndexTTS-2",
                mode="instruct_clone",
                python_bin="/envs/indextts/bin/python",
                weight=0.15,
                worker_vram_gb=8.5,
                batch_size=1,
                min_workers=1,
                gpus=[2, 3],
            ),
        ]

        with tempfile.TemporaryDirectory() as td:
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/models/Qwen3-TTS-Base",
                tts_gpus=[2, 3],
                reserve_gb=15.0,
                max_tts_per_gpu=6,
                max_total_tts=10,
                tts_backends=backends,
            )

            # 1) Initial heterogeneous VRAM planning respects reserve_gb & covers every backend's min_workers
            statuses = {
                2: GPUStatus(gpu_id=2, total_gb=141.0, used_gb=86.0, free_gb=55.0),  # 40 GiB usable
                3: GPUStatus(gpu_id=3, total_gb=141.0, used_gb=96.0, free_gb=45.0),  # 30 GiB usable
            }
            planned = sup._plan_initial_multi_backend_slots(statuses)
            self.assertEqual(len(planned), 10)
            by_backend: dict[str, int] = {}
            vram_by_gpu: dict[int, float] = {2: 0.0, 3: 0.0}
            for gid, spec in planned:
                by_backend[spec.name] = by_backend.get(spec.name, 0) + 1
                vram_by_gpu[gid] += spec.worker_vram_gb
            # Every backend has >= min_workers=1, weighted ordering qwen3 >= cosyvoice >= indextts
            self.assertGreaterEqual(by_backend.get("qwen3-clone", 0), 4)
            self.assertGreaterEqual(by_backend.get("cosyvoice2", 0), 3)
            self.assertGreaterEqual(by_backend.get("indextts2", 0), 1)
            self.assertLessEqual(vram_by_gpu[2], 40.0 + 1e-6)
            self.assertLessEqual(vram_by_gpu[3], 30.0 + 1e-6)

            # 2) Command builders route to the right script & isolated python venv
            cmd_q = sup._build_tts_worker_cmd(backends[0], 9001)
            self.assertEqual(cmd_q[0], "/envs/datagen/bin/python")
            self.assertIn("scripts/serve_qwen3_tts.py", cmd_q)
            self.assertIn("--max-batch-size", cmd_q)

            cmd_c = sup._build_tts_worker_cmd(backends[1], 9002)
            self.assertEqual(cmd_c[0], "/envs/cosyvoice/bin/python")
            self.assertIn("scripts/serve_cosyvoice.py", cmd_c)
            self.assertIn("--cosyvoice-repo", cmd_c)

            cmd_i = sup._build_tts_worker_cmd(backends[2], 9003)
            self.assertEqual(cmd_i[0], "/envs/indextts/bin/python")
            self.assertIn("scripts/serve_indextts.py", cmd_i)

            # 3) Scale-down protects the sole worker of a backend (min_workers=1) when surplus workers exist
            sup._tts_workers = [
                ManagedTTSWorker(gpu_id=2, port=9001, url="http://127.0.0.1:9001", proc=_FakeProc(), backend_name="qwen3-clone"),  # type: ignore[arg-type]
                ManagedTTSWorker(gpu_id=2, port=9002, url="http://127.0.0.1:9002", proc=_FakeProc(), backend_name="qwen3-clone"),  # type: ignore[arg-type]
                ManagedTTSWorker(gpu_id=2, port=9003, url="http://127.0.0.1:9003", proc=_FakeProc(), backend_name="qwen3-clone"),  # type: ignore[arg-type]
                ManagedTTSWorker(gpu_id=2, port=9004, url="http://127.0.0.1:9004", proc=_FakeProc(), backend_name="cosyvoice2"),  # type: ignore[arg-type]
            ]
            victims = sup._select_scale_down_victims(gpu_id=2, n_rem=2)
            self.assertEqual(len(victims), 2)
            self.assertTrue(all(v.backend_name == "qwen3-clone" for v in victims))
            sup._tts_workers.clear()
            sup.shutdown_all()

        # 4) YAML template parses cleanly into managed backends
        example_yaml = Path(__file__).resolve().parents[1] / "configs" / "tts_backends.example.yaml"
        managed, external = load_tts_backends_yaml(
            path=example_yaml,
            default_gpus=[2, 3],
            default_worker_vram_gb=7.0,
            default_batch_size=6,
            default_python=None,
        )
        self.assertGreaterEqual(len(managed), 3)
        self.assertEqual(external, [])
        self.assertIn("cosyvoice", {b.kind for b in managed})
        self.assertIn("indextts", {b.kind for b in managed})

        # 5) CustomVoice deterministic speaker resolution maps gender/voice_id cleanly
        spk_m = resolve_qwen3_custom_voice_speaker(
            speaker="zh_user_01", voice_id="zh_user_01", gender="male", language="Chinese"
        )
        spk_f = resolve_qwen3_custom_voice_speaker(
            speaker="zh_user_02", voice_id="zh_user_02", gender="female", language="Chinese"
        )
        self.assertIn(spk_m, {"Uncle_Fu", "Dylan", "Eric", "Ryan"})
        self.assertIn(spk_f, {"Vivian", "Serena"})

    def test_parallel_projection_and_fast_start_seed_planning(self) -> None:
        from datagen.runtime.supervisor import ALIGNER_VRAM_GB, TTSBackendSpec
        from datagen.runtime.vram import plan_llm

        backends = [
            TTSBackendSpec(name="qwen3-clone", kind="qwen3_tts", model_path="/m/q", weight=0.35, worker_vram_gb=28.0, min_workers=1, gpus=[2, 3]),
            TTSBackendSpec(name="cosyvoice3", kind="cosyvoice", model_path="/m/c", weight=0.35, worker_vram_gb=12.0, min_workers=1, gpus=[2, 3]),
            TTSBackendSpec(name="indextts25", kind="indextts", model_path="/m/i", weight=0.30, worker_vram_gb=14.0, min_workers=1, gpus=[2, 3]),
        ]
        raw_statuses = {
            2: GPUStatus(gpu_id=2, total_gb=140.4, used_gb=0.0, free_gb=140.4),
            3: GPUStatus(gpu_id=3, total_gb=140.4, used_gb=0.0, free_gb=140.4),
        }
        with tempfile.TemporaryDirectory() as td:
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/m/q",
                llm_gpu=3,
                tts_gpus=[2, 3],
                aligner_model="/models/Qwen3-ForcedAligner-0.6B",
                aligner_gpu=2,
                reserve_gb=12.0,
                max_tts_per_gpu=8,
                max_total_tts=14,
                tts_backends=backends,
                fast_start=True,
            )
            llm_plan = plan_llm(raw_statuses[3], "/models/Qwen3-8B", reserve_gb=12.0, shared_with_tts=True)
            proj = sup._project_post_launch_statuses(raw_statuses, llm_plan=llm_plan, need_aligner=True)
            self.assertAlmostEqual(proj[3].free_gb, 140.4 - llm_plan.usable_gb, places=1)
            self.assertAlmostEqual(proj[2].free_gb, 140.4 - ALIGNER_VRAM_GB, places=1)

            # Fast-start picks exactly 1 seed worker per backend (3 total instead of 11 slamming NFS at once)
            seeds = sup._plan_seed_tts_slots(proj)
            self.assertEqual(len(seeds), 3)
            self.assertEqual({spec.name for _, spec in seeds}, {"qwen3-clone", "cosyvoice3", "indextts25"})

            # With fast_start=False, plans full initial capacity
            sup.fast_start = False
            full = sup._plan_seed_tts_slots(proj)
            self.assertGreater(len(full), 6)
            sup.shutdown_all()

    def test_external_llm_backends_yaml_lowercase_env_and_role_routing(self) -> None:
        import os
        from unittest.mock import patch

        from datagen.core.task import TaskContext
        from datagen.providers.aligner import ProportionalAligner
        from datagen.providers.base import WeightedRouter
        from datagen.providers.llm import MockTextLLM
        from datagen.providers.tts import MockTTSProvider
        from run_elastic import _build_llm_role_routers, load_llm_backends_yaml

        example_yaml = Path(__file__).resolve().parents[1] / "configs" / "llm_backends.example.yaml"

        # 1) Missing lowercase env var fails loudly with clear guidance
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("lan_api_key", None)
            with self.assertRaises(ValueError) as cm:
                load_llm_backends_yaml(example_yaml, default_local_model="/models/Qwen3-8B")
            self.assertIn("api_key", str(cm.exception))

        # 2) Lowercase ${lan_api_key} expands properly; local_vllm with weight=0 is skipped
        with patch.dict(os.environ, {"lan_api_key": "test-secret-token-xyz"}, clear=False):
            external, local_specs = load_llm_backends_yaml(example_yaml, default_local_model="/models/Qwen3-8B")
            self.assertEqual(len(external), 1)
            self.assertEqual(local_specs, [])
            self.assertEqual(external[0].name, "volc-deepseek-v41-flash")
            self.assertEqual(external[0].model, "volcengine/deepseek-v4.1-flash")
            self.assertEqual(external[0].api_key, "test-secret-token-xyz")
            self.assertEqual(external[0].roles, ["script", "qc"])

        # 3) Role-based routing separates script vs qc routers cleanly
        p_script = MockTextLLM()
        p_script.name = "ext-script"
        p_qc = MockTextLLM()
        p_qc.name = "local-qc"
        script_router, qc_router = _build_llm_role_routers(
            [(p_script, 1.0, ["script"]), (p_qc, 1.0, ["qc"])]
        )
        self.assertEqual(script_router.pick().name, "ext-script")
        self.assertEqual(qc_router.pick().name, "local-qc")

        ctx = TaskContext(
            output_dir=Path("/tmp"),
            llm_router=script_router,
            qc_llm_router=qc_router,
            tts_router=WeightedRouter([(MockTTSProvider(), 1.0)]),
            aligner=ProportionalAligner(),
        )
        self.assertIs(ctx.effective_qc_llm_router, qc_router)

    def test_openai_compat_llm_retries_429_fallback_json_mode_and_fails_fast_401(self) -> None:
        import json

        import httpx

        from datagen.core.config import LLMEndpointConfig
        from datagen.providers.llm import OpenAICompatLLM

        async def _run() -> None:
            # Case A: 429 -> Retry -> 200 with usage accounting
            calls_a = 0

            def _handler_a(request: httpx.Request) -> httpx.Response:
                nonlocal calls_a
                calls_a += 1
                if calls_a == 1:
                    return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": '{"ok": true}'}}],
                        "usage": {
                            "prompt_tokens": 40,
                            "completion_tokens": 12,
                            "prompt_tokens_details": {"cached_tokens": 10},
                        },
                    },
                )

            cfg_a = LLMEndpointConfig(
                name="ext-a",
                base_url="https://mock.gateway/v1",
                api_key="k",
                model="volcengine/deepseek-v4.1-flash",
                max_retries=3,
            )
            llm_a = OpenAICompatLLM(cfg_a)
            llm_a._client = httpx.AsyncClient(
                base_url="https://mock.gateway/v1",
                transport=httpx.MockTransport(_handler_a),
            )
            out = await llm_a.generate([{"role": "user", "content": "hi"}], json_mode=True)
            self.assertEqual(out, '{"ok": true}')
            self.assertEqual(calls_a, 2)
            self.assertEqual(llm_a.stats.rate_limited, 1)
            self.assertEqual(llm_a.stats.prompt_tokens, 40)
            self.assertEqual(llm_a.stats.completion_tokens, 12)
            self.assertEqual(llm_a.stats.cached_tokens, 10)
            lat = await llm_a.probe()
            self.assertGreaterEqual(lat, 0.0)
            await llm_a.close()

            # Case B: 400 rejecting response_format=json_object automatically downgrades & retries
            seen_payloads: list[dict] = []

            def _handler_b(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                seen_payloads.append(body)
                if "response_format" in body:
                    return httpx.Response(400, text="response_format json_object is not supported")
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"turns": []}'}}]})

            llm_b = OpenAICompatLLM(cfg_a)
            llm_b._client = httpx.AsyncClient(
                base_url="https://mock.gateway/v1",
                transport=httpx.MockTransport(_handler_b),
            )
            out_b = await llm_b.generate([{"role": "user", "content": "hi"}], json_mode=True)
            self.assertEqual(out_b, '{"turns": []}')
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("response_format", seen_payloads[0])
            self.assertNotIn("response_format", seen_payloads[1])
            self.assertFalse(llm_b._supports_json_mode)
            await llm_b.close()

            # Case C: 401 fails fast without burning retries
            calls_c = 0

            def _handler_c(request: httpx.Request) -> httpx.Response:
                nonlocal calls_c
                calls_c += 1
                return httpx.Response(401, text="invalid api key")

            llm_c = OpenAICompatLLM(cfg_a)
            llm_c._client = httpx.AsyncClient(
                base_url="https://mock.gateway/v1",
                transport=httpx.MockTransport(_handler_c),
            )
            with self.assertRaises(RuntimeError) as cm:
                await llm_c.generate([{"role": "user", "content": "hi"}])
            self.assertIn("401", str(cm.exception))
            self.assertEqual(calls_c, 1)
            await llm_c.close()

        asyncio.run(_run())

    def test_decoupled_3stage_pipeline_prefetches_and_stops_cleanly(self) -> None:
        from datagen.core.runner import AsyncBatchRunner

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "dataset.jsonl"
                runner = AsyncBatchRunner(concurrency=4, log_every=100, log_interval_s=60.0)

                s1_started = 0
                s2_active = 0
                s2_peak = 0
                s3_seen: list[str] = []

                async def _s1(sid: str, payload: tuple[int, None]) -> str:
                    nonlocal s1_started
                    s1_started += 1
                    await asyncio.sleep(0.005)
                    return f"script:{sid}"

                async def _s2(sid: str, script: str) -> dict:
                    nonlocal s2_active, s2_peak
                    s2_active += 1
                    s2_peak = max(s2_peak, s2_active)
                    await asyncio.sleep(0.02)
                    s2_active -= 1
                    return {"sample_id": sid, "script": script, "duration_ms": 5000}

                async def _s3(sid: str, sample: dict) -> dict | None:
                    await asyncio.sleep(0.005)
                    s3_seen.append(sid)
                    if sid.endswith("03"):
                        return None  # filtered out
                    return sample

                items = [(f"fd_{i:02d}", (i, None)) for i in range(10)]
                stats = await runner.run_staged_pipeline(
                    stage1_fn=_s1,
                    stage2_fn=_s2,
                    stage3_fn=_s3,
                    output_jsonl=out,
                    items=items,
                    stage1_concurrency=6,
                    stage2_concurrency=4,
                    stage3_concurrency=4,
                    script_buffer_size=12,
                )
                self.assertEqual(stats.succeeded, 9)
                self.assertEqual(stats.filtered, 1)
                self.assertEqual(stats.failed, 0)
                self.assertEqual(stats.total_duration_ms, 9 * 5000)
                self.assertGreaterEqual(s2_peak, 3)

                # Continuous mode stops cleanly on stop_event without losing in-flight rendered items
                stop_ev = asyncio.Event()
                cont_out = Path(td) / "cont.jsonl"

                async def _s3_stop(sid: str, sample: dict) -> dict:
                    if len(s3_seen) >= 14:
                        stop_ev.set()
                    s3_seen.append(sid)
                    return sample

                c_stats = await runner.run_staged_pipeline(
                    stage1_fn=_s1,
                    stage2_fn=_s2,
                    stage3_fn=_s3_stop,
                    output_jsonl=cont_out,
                    items=None,
                    stop_event=stop_ev,
                    stage1_concurrency=4,
                    stage2_concurrency=3,
                    stage3_concurrency=3,
                    script_buffer_size=8,
                )
                self.assertTrue(c_stats.interrupted)
                self.assertGreaterEqual(c_stats.succeeded, 4)

        asyncio.run(_run())

    def test_per_gpu_mps_env_mapping_and_cleanup(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            sup = ElasticServiceSupervisor(
                root_dir=Path(td),
                llm_model="/models/Qwen3-8B",
                tts_model="/models/Qwen3-TTS",
                tts_gpus=[2, 3],
                enable_mps=True,
            )
            pipe2 = Path(td) / "mps_gpu2" / "pipe"
            log2 = Path(td) / "mps_gpu2" / "log"
            pipe2.mkdir(parents=True)
            log2.mkdir(parents=True)
            sup._mps_dirs[2] = (pipe2, log2)

            # GPU 2 with MPS maps logical CUDA_VISIBLE_DEVICES="0" + isolated pipe dir
            env2: dict[str, str] = {}
            sup._apply_gpu_env(env2, 2)
            self.assertEqual(env2["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env2["CUDA_MPS_PIPE_DIRECTORY"], str(pipe2))
            self.assertEqual(env2["CUDA_MPS_LOG_DIRECTORY"], str(log2))

            # GPU 3 without MPS falls back cleanly to physical ordinal "3"
            env3: dict[str, str] = {}
            sup._apply_gpu_env(env3, 3)
            self.assertEqual(env3["CUDA_VISIBLE_DEVICES"], "3")
            self.assertNotIn("CUDA_MPS_PIPE_DIRECTORY", env3)

            # Shutdown sends `quit\n` to MPS control and deletes temp dir
            sent_inputs: list[bytes] = []

            def _fake_run(cmd, **kwargs):
                sent_inputs.append(kwargs.get("input", b""))
                return None

            with patch("shutil.which", return_value="/usr/bin/nvidia-cuda-mps-control"), patch(
                "subprocess.run", side_effect=_fake_run
            ):
                sup.shutdown_all()
            self.assertEqual(sent_inputs, [b"quit\n"])
            self.assertEqual(sup._mps_dirs, {})
            self.assertFalse(pipe2.parent.exists())


if __name__ == "__main__":
    unittest.main()
