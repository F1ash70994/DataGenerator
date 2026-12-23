from __future__ import annotations

import asyncio
import atexit
import ctypes
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import httpx

from datagen.providers.tts import Qwen3TTSProvider
from datagen.runtime.vram import (
    DEFAULT_RESERVE_GB,
    TTS_WORKER_VRAM_GB,
    LLMPlan,
    plan_llm,
    plan_tts,
    plan_tts_delta,
    query_gpu_statuses,
)

logger = logging.getLogger(__name__)

ALIGNER_VRAM_GB = 11.0  # Real measured footprint of Qwen3-ForcedAligner-0.6B on H200/L20X (~10.4 GiB)


@dataclass
class TTSBackendSpec:
    """Configuration for one managed local TTS backend inside ElasticServiceSupervisor."""

    name: str
    kind: Literal["qwen3_tts", "cosyvoice", "indextts", "openai_speech", "generic_http"] = "qwen3_tts"
    model_path: str = ""
    mode: str = "voice_clone"
    python_bin: Optional[str] = None
    server_script: Optional[str] = None
    weight: float = 1.0
    worker_vram_gb: float = TTS_WORKER_VRAM_GB
    batch_size: int = 6
    api_format: Literal["custom", "openai"] = "custom"
    min_workers: int = 1
    max_workers: Optional[int] = None
    gpus: Optional[list[int]] = None
    supports_emotion_instruct: Optional[bool] = None
    requires_ref_audio: Optional[bool] = None
    extra_server_args: list[str] = field(default_factory=list)
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManagedTTSWorker:
    gpu_id: int
    port: int
    url: str
    proc: subprocess.Popen[bytes]
    log_fp: Optional[object] = None
    backend_name: str = "local-qwen3-tts"


class ElasticServiceSupervisor:
    """Supervises local vLLM + Qwen3-TTS child processes with live VRAM OOM guard & elastic scaling.

    Lifecycle:
      1. Startup: queries live GPU `free = total - used`, reserves `reserve_gb` (default 15 GiB),
         launches vLLM on `llm_gpu` and initial Qwen3-TTS workers on `tts_gpus`.
      2. Monitor loop (runs concurrently during data production):
         - Periodically inspects GPU VRAM every `poll_interval_s`.
         - When external training releases VRAM (e.g. 100 GiB freed on GPU 0/1), spawns additional
           Qwen3-TTS workers, waits for `/health`, and hot-adds them into `Qwen3TTSProvider`.
         - When external VRAM spikes encroach on `reserve_gb`, drains excess TTS workers safely
           (`inflight == 0`) and terminates them to prevent OOM.
      3. Shutdown (`Ctrl+C` / completion): cleanly terminates all child processes it spawned.
    """

    def __init__(
        self,
        root_dir: Path,
        llm_model: str,
        tts_model: str,
        tts_mode: str = "voice_design",
        llm_gpu: int = 0,
        tts_gpus: list[int] | None = None,
        reserve_gb: float = DEFAULT_RESERVE_GB,
        worker_vram_gb: float = TTS_WORKER_VRAM_GB,
        max_tts_per_gpu: int = 6,
        max_total_tts: int = 12,
        poll_interval_s: float = 15.0,
        vllm_bin: str | None = None,
        tts_python: str | None = None,
        log_dir: Path | None = None,
        llm_port: int = 8000,
        tts_base_port: int = 9001,
        startup_timeout_s: float = 600.0,
        aligner_model: str | None = None,
        aligner_gpu: int | None = None,
        aligner_port: int = 9100,
        aligner_python: str | None = None,
        tts_batch_size: int = 6,
        tts_backends: Optional[list[TTSBackendSpec]] = None,
        llm_max_gb: Optional[float] = None,
        llm_enforce_eager: Optional[bool] = None,
        fast_start: bool = True,
        scale_up_batch_limit: int = 4,
        enable_mps: bool = False,
        mps_thread_pct: Optional[int] = None,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.llm_model = llm_model
        self.tts_model = tts_model
        self.tts_mode = tts_mode
        self.llm_gpu = llm_gpu
        self.tts_gpus = tts_gpus if tts_gpus is not None else [0, 1]
        self.reserve_gb = reserve_gb
        self.worker_vram_gb = worker_vram_gb
        self.max_tts_per_gpu = max_tts_per_gpu
        self.max_total_tts = max_total_tts
        self.poll_interval_s = poll_interval_s
        self.llm_port = llm_port
        self.tts_base_port = tts_base_port
        self.startup_timeout_s = startup_timeout_s
        self.aligner_model = aligner_model
        self.aligner_gpu = aligner_gpu if aligner_gpu is not None else (self.tts_gpus[0] if self.tts_gpus else self.llm_gpu)
        self.aligner_port = aligner_port
        self.tts_batch_size = max(1, tts_batch_size)
        self.llm_max_gb = llm_max_gb
        self.llm_enforce_eager = llm_enforce_eager
        self.fast_start = bool(fast_start)
        self.scale_up_batch_limit = max(1, int(scale_up_batch_limit))
        self.enable_mps = bool(enable_mps)
        self.mps_thread_pct = max(5, min(100, int(mps_thread_pct))) if mps_thread_pct is not None else None
        self.vllm_bin = self._resolve_bin(
            vllm_bin,
            [self.root_dir / "envs/vllm/bin/vllm"],
            fallback=shutil.which("vllm") or "vllm",
        )
        self.tts_python = self._resolve_bin(
            tts_python,
            [self.root_dir / "envs/datagen/bin/python", self.root_dir / "envs/datagen/bin/python3"],
            fallback=sys.executable,
        )
        self.aligner_python = self._resolve_bin(
            aligner_python,
            [
                self.root_dir / "envs/aligner/bin/python",
                self.root_dir / "envs/aligner/bin/python3",
                self.root_dir / "envs/datagen/bin/python",
            ],
            fallback=sys.executable,
        )
        self.log_dir = log_dir or (self.root_dir / "logs/services")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._llm_proc: Optional[subprocess.Popen[bytes]] = None
        self._aligner_proc: Optional[subprocess.Popen[bytes]] = None
        self._tts_workers: list[ManagedTTSWorker] = []
        self._next_port = tts_base_port
        self._warned_busy_ports: set[int] = set()
        self._log_files: list[object] = []
        self._mps_dirs: dict[int, tuple[Path, Path]] = {}
        self._cleaned_up = False
        self.ready_urls_by_backend: dict[str, list[str]] = {}

        if tts_backends:
            active_specs: list[TTSBackendSpec] = []
            for spec in tts_backends:
                if spec.weight <= 0:
                    continue
                resolved_gpus = list(spec.gpus) if spec.gpus is not None else list(self.tts_gpus)
                active_specs.append(
                    TTSBackendSpec(
                        name=spec.name,
                        kind=spec.kind,
                        model_path=spec.model_path,
                        mode=spec.mode,
                        python_bin=spec.python_bin or self.tts_python,
                        server_script=spec.server_script,
                        weight=float(spec.weight),
                        worker_vram_gb=max(0.5, float(spec.worker_vram_gb)),
                        batch_size=max(1, int(spec.batch_size)),
                        api_format=spec.api_format,
                        min_workers=max(0, int(spec.min_workers)),
                        max_workers=spec.max_workers,
                        gpus=resolved_gpus,
                        supports_emotion_instruct=spec.supports_emotion_instruct,
                        requires_ref_audio=spec.requires_ref_audio,
                        extra_server_args=list(spec.extra_server_args),
                        extra_params=dict(spec.extra_params),
                    )
                )
            if not active_specs:
                raise ValueError("`tts_backends` must include at least one backend with weight > 0.")
            self.tts_backends = active_specs
            all_backend_gpus = sorted(set(self.tts_gpus) | {g for b in self.tts_backends for g in (b.gpus or [])})
            self.tts_gpus = all_backend_gpus
        else:
            self.tts_backends = [
                TTSBackendSpec(
                    name="local-qwen3-tts",
                    kind="qwen3_tts",
                    model_path=self.tts_model,
                    mode=self.tts_mode,
                    python_bin=self.tts_python,
                    weight=1.0,
                    worker_vram_gb=self.worker_vram_gb,
                    batch_size=self.tts_batch_size,
                    gpus=list(self.tts_gpus),
                )
            ]
        self._backend_map: dict[str, TTSBackendSpec] = {b.name: b for b in self.tts_backends}
        atexit.register(self.shutdown_all)

    @staticmethod
    def _make_child_preexec():
        """Start child in its own process group AND bind Linux PR_SET_PDEATHSIG so parent death kills children."""
        def _preexec() -> None:
            os.setsid()
            if sys.platform.startswith("linux"):
                try:
                    libc = ctypes.CDLL("libc.so.6")
                    PR_SET_PDEATHSIG = 1
                    libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
                except Exception:
                    pass

        return _preexec

    @property
    def llm_base_url(self) -> str:
        return f"http://127.0.0.1:{self.llm_port}/v1"

    @property
    def aligner_url(self) -> str | None:
        return f"http://127.0.0.1:{self.aligner_port}" if self.aligner_model else None

    @staticmethod
    def _resolve_bin(explicit: str | None, candidates: list[Path], fallback: str) -> str:
        if explicit:
            return explicit
        for cand in candidates:
            if cand.exists() and os.access(cand, os.X_OK):
                return str(cand)
        return fallback

    @staticmethod
    def _is_port_free(port: int, host: str = "127.0.0.1") -> bool:
        # 1) Active connect check catches live listeners on 0.0.0.0, ::, or 127.0.0.1
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            if probe.connect_ex((host, port)) == 0:
                return False
        # 2) Bind check with SO_REUSEADDR (matching uvicorn/vLLM): allows immediate restart
        #    and TTS port reuse even when recently closed connections remain in Linux TIME_WAIT,
        #    while still failing if another live socket owns the port.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return True
            except OSError:
                return False

    @classmethod
    def _wait_port_free(cls, port: int, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            if cls._is_port_free(port):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)

    def _allocate_free_tts_port(self) -> int:
        active_ports = {w.port for w in self._tts_workers if w.proc.poll() is None}
        reserved_ports = {self.llm_port}
        if self.aligner_model:
            reserved_ports.add(self.aligner_port)

        port = self.tts_base_port
        while True:
            if port in active_ports or port in reserved_ports:
                port += 1
                continue
            if self._is_port_free(port):
                self._warned_busy_ports.discard(port)
                reused = port < self._next_port
                if port >= self._next_port:
                    self._next_port = port + 1
                if reused:
                    logger.info("Reusing freed TTS port %d", port)
                return port
            if port not in self._warned_busy_ports:
                logger.warning("TTS port %d is already in use; skipping", port)
                self._warned_busy_ports.add(port)
            port += 1

    def _close_worker_log(self, worker: ManagedTTSWorker) -> None:
        if worker.log_fp is not None:
            try:
                worker.log_fp.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            if worker.log_fp in self._log_files:
                self._log_files.remove(worker.log_fp)
            worker.log_fp = None

    def _spawn_vllm(self, plan: LLMPlan) -> None:
        if not self._wait_port_free(self.llm_port, timeout_s=3.0):
            suggested = 18000 if self.llm_port == 8000 else self.llm_port + 1
            raise RuntimeError(
                f"LLM port {self.llm_port} is already in use by another process! "
                f"Pass a free port via --llm-port (e.g. --llm-port {suggested})."
            )
        log_fp = (self.log_dir / f"vllm_{self.llm_port}.log").open("wb")
        self._log_files.append(log_fp)

        cmd = [
            self.vllm_bin,
            "serve",
            self.llm_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.llm_port),
            "--gpu-memory-utilization",
            str(plan.gpu_memory_utilization),
            "--max-model-len",
            str(plan.max_model_len),
        ]
        if plan.enforce_eager:
            cmd.append("--enforce-eager")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(plan.gpu_id)
        logger.info(
            "Launching vLLM on GPU %d port %d (free=%.1fGiB, reserve=%.1fGiB, usable=%.1fGiB, util=%.3f, eager=%s)",
            plan.gpu_id,
            self.llm_port,
            plan.free_gb,
            plan.reserve_gb,
            plan.usable_gb,
            plan.gpu_memory_utilization,
            plan.enforce_eager,
        )
        self._cleaned_up = False
        self._llm_proc = subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            preexec_fn=self._make_child_preexec(),
        )

    def _apply_gpu_env(self, env: dict[str, str], gpu_id: int) -> None:
        """Bind a child worker to physical `gpu_id`, routing through its isolated per-GPU MPS daemon if active."""
        mps_pair = self._mps_dirs.get(gpu_id)
        if mps_pair is not None:
            pipe_dir, log_dir = mps_pair
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
            env["CUDA_MPS_LOG_DIRECTORY"] = str(log_dir)
            # Inside a per-GPU MPS daemon launched with CUDA_VISIBLE_DEVICES=<gpu_id>,
            # that sole physical GPU is re-indexed to logical ordinal 0.
            env["CUDA_VISIBLE_DEVICES"] = "0"
            if self.mps_thread_pct is not None:
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(self.mps_thread_pct)
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    def _start_mps_for_gpus(self, gpu_ids: list[int]) -> None:
        """Start one isolated NVIDIA MPS daemon per managed TTS GPU (zero impact on other GPUs)."""
        mps_bin = shutil.which("nvidia-cuda-mps-control")
        if not mps_bin:
            logger.warning("[MPS] `nvidia-cuda-mps-control` not found in PATH; continuing without MPS.")
            return

        for gid in sorted(set(gpu_ids)):
            if gid in self._mps_dirs:
                continue
            base_dir = Path(f"/tmp/datagen_mps_{os.getpid()}_gpu{gid}")
            pipe_dir = base_dir / "pipe"
            log_dir = base_dir / "log"
            pipe_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
            env["CUDA_MPS_LOG_DIRECTORY"] = str(log_dir)
            try:
                subprocess.run(
                    [mps_bin, "-d"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=15,
                    check=True,
                )
                # Confirm the control pipe responds cleanly before attaching workers
                ctrl_path = pipe_dir / "control"
                deadline = time.monotonic() + 3.0
                while not ctrl_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not ctrl_path.exists():
                    raise RuntimeError(f"MPS control pipe did not appear at {ctrl_path}")
                self._mps_dirs[gid] = (pipe_dir, log_dir)
                logger.info(
                    "[MPS] Started isolated NVIDIA MPS daemon for GPU %d (pipe=%s) — "
                    "multi-worker TTS CUDA kernels will execute in true parallel!",
                    gid,
                    pipe_dir,
                )
            except Exception as exc:
                logger.warning(
                    "[MPS] Failed to start MPS daemon on GPU %d (%s); falling back to standard CUDA mode for GPU %d.",
                    gid,
                    exc,
                    gid,
                )
                shutil.rmtree(base_dir, ignore_errors=True)

    def _stop_mps_daemons(self) -> None:
        """Gracefully shut down all per-GPU MPS daemons created by this supervisor."""
        if not self._mps_dirs:
            return
        mps_bin = shutil.which("nvidia-cuda-mps-control")
        for gid, (pipe_dir, log_dir) in list(self._mps_dirs.items()):
            base_dir = pipe_dir.parent
            if mps_bin:
                env = os.environ.copy()
                env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
                env["CUDA_MPS_LOG_DIRECTORY"] = str(log_dir)
                try:
                    subprocess.run(
                        [mps_bin],
                        input=b"quit\n",
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=10,
                        check=False,
                    )
                except Exception:
                    pass
            shutil.rmtree(base_dir, ignore_errors=True)
            logger.info("[MPS] Stopped isolated NVIDIA MPS daemon for GPU %d.", gid)
        self._mps_dirs.clear()

    def _spawn_aligner(self) -> None:
        assert self.aligner_model is not None
        if not self._wait_port_free(self.aligner_port, timeout_s=3.0):
            suggested = self.aligner_port + 1
            raise RuntimeError(
                f"Aligner port {self.aligner_port} is already in use by another process! "
                f"Pass a free port via --aligner-port (e.g. --aligner-port {suggested})."
            )
        log_fp = (self.log_dir / f"aligner_{self.aligner_port}.log").open("wb")
        self._log_files.append(log_fp)

        cmd = [
            self.aligner_python,
            "scripts/serve_aligner.py",
            "--model-path",
            self.aligner_model,
            "--device",
            "cuda:0",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.aligner_port),
        ]
        env = os.environ.copy()
        self._apply_gpu_env(env, self.aligner_gpu)
        logger.info(
            "Launching Qwen3-ForcedAligner on GPU %d port %d (%s)",
            self.aligner_gpu,
            self.aligner_port,
            self.aligner_model,
        )
        self._cleaned_up = False
        self._aligner_proc = subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            preexec_fn=self._make_child_preexec(),
        )

    def _build_tts_worker_cmd(self, backend: TTSBackendSpec, port: int) -> list[str]:
        py_bin = backend.python_bin or self.tts_python
        default_scripts = {
            "qwen3_tts": "scripts/serve_qwen3_tts.py",
            "cosyvoice": "scripts/serve_cosyvoice.py",
            "indextts": "scripts/serve_indextts.py",
        }
        script = backend.server_script or default_scripts.get(backend.kind, "scripts/serve_qwen3_tts.py")
        cmd = [
            py_bin,
            script,
            "--model-path",
            backend.model_path,
            "--mode",
            backend.mode,
            "--device",
            "cuda:0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if backend.kind == "qwen3_tts" and not backend.server_script:
            cmd.extend(["--max-batch-size", str(backend.batch_size)])
        if backend.extra_server_args:
            cmd.extend(backend.extra_server_args)
        return cmd

    def _spawn_tts_worker(
        self,
        gpu_id: int,
        backend: Optional[TTSBackendSpec] = None,
    ) -> ManagedTTSWorker:
        spec = backend or self.tts_backends[0]
        port = self._allocate_free_tts_port()
        log_name = f"tts_{port}.log" if len(self.tts_backends) == 1 else f"tts_{spec.name}_{port}.log"
        log_fp = (self.log_dir / log_name).open("ab")
        try:
            banner = f"\n=== Spawned [{spec.name}] gpu={gpu_id} port={port} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            log_fp.write(banner.encode("utf-8"))
            log_fp.flush()
        except Exception:
            pass
        self._log_files.append(log_fp)

        cmd = self._build_tts_worker_cmd(spec, port)
        env = os.environ.copy()
        self._apply_gpu_env(env, gpu_id)
        env["PYTHONUNBUFFERED"] = "1"
        self._cleaned_up = False
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            preexec_fn=self._make_child_preexec(),
        )
        worker = ManagedTTSWorker(
            gpu_id=gpu_id,
            port=port,
            url=f"http://127.0.0.1:{port}",
            proc=proc,
            log_fp=log_fp,
            backend_name=spec.name,
        )
        self._tts_workers.append(worker)
        logger.info(
            "Spawned TTS worker [%s] (kind=%s, mode=%s) on GPU %d port %d (pid=%d)",
            spec.name,
            spec.kind,
            spec.mode,
            gpu_id,
            port,
            proc.pid,
        )
        return worker

    async def _wait_for_health(
        self,
        url: str,
        proc: subprocess.Popen[bytes],
        timeout_s: float = 180.0,
        label: Optional[str] = None,
    ) -> bool:
        started = time.monotonic()
        deadline = started + timeout_s
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    logger.error("Service %s exited unexpectedly with code %s", label or url, proc.returncode)
                    return False
                try:
                    resp = await client.get(url)
                    if resp.status_code < 500:
                        if label:
                            logger.info("%s ready in %.1fs (%s)", label, time.monotonic() - started, url)
                        return True
                except Exception:
                    pass
                await asyncio.sleep(1.5)
        logger.error("Timed out waiting for %s", label or url)
        return False

    def _project_post_launch_statuses(
        self,
        statuses: dict[int, Any],
        llm_plan: Optional[LLMPlan],
        need_aligner: bool,
    ) -> dict[int, Any]:
        """Return a projected copy of GPU statuses deducting upfront LLM & Aligner VRAM so all 3 launch in parallel."""
        from datagen.runtime.vram import GPUStatus

        projected: dict[int, GPUStatus] = {}
        for gid, st in statuses.items():
            deduct = 0.0
            if llm_plan is not None and gid == llm_plan.gpu_id:
                deduct += llm_plan.usable_gb
            if need_aligner and gid == self.aligner_gpu:
                deduct += ALIGNER_VRAM_GB
            new_used = min(st.total_gb, round(st.used_gb + deduct, 2))
            new_free = max(0.0, round(st.free_gb - deduct, 2))
            projected[gid] = GPUStatus(
                gpu_id=gid,
                total_gb=st.total_gb,
                used_gb=new_used,
                free_gb=new_free,
            )
        return projected

    def _plan_seed_tts_slots(
        self,
        projected_statuses: dict[int, Any],
    ) -> list[tuple[int, TTSBackendSpec]]:
        """Plan minimal fast-start seed workers (1 per backend / up to 2 for single-backend) to avoid NFS I/O storms."""
        full_slots = self._plan_initial_multi_backend_slots(projected_statuses)
        if not full_slots or not self.fast_start:
            return full_slots

        if len(self.tts_backends) == 1:
            # Start with up to 1 worker per eligible GPU (capped at 2) so pipeline begins immediately
            target_seed = min(len(full_slots), max(1, min(2, len(self.tts_gpus))))
            return full_slots[:target_seed]

        # Multi-backend: guarantee each backend gets its `min_workers` (at least 1) right away;
        # monitor_loop ramps up the rest in staggered background waves while data is already streaming!
        seed_need = {b.name: max(1, b.min_workers) for b in self.tts_backends}
        picked: list[tuple[int, TTSBackendSpec]] = []
        picked_counts: dict[str, int] = {b.name: 0 for b in self.tts_backends}
        for gid, spec in full_slots:
            if picked_counts.get(spec.name, 0) < seed_need.get(spec.name, 1):
                picked.append((gid, spec))
                picked_counts[spec.name] = picked_counts.get(spec.name, 0) + 1
        return picked or full_slots[:1]

    async def start_initial(self, need_llm: bool = True, need_tts: bool = True) -> tuple[Optional[LLMPlan], list[str]]:
        """Inspect live GPUs and launch LLM + Aligner + initial TTS workers IN PARALLEL respecting `reserve_gb`."""
        t0 = time.monotonic()
        need_aligner = bool(need_tts and self.aligner_model)
        all_gpus = sorted(
            set(
                ([self.llm_gpu] if need_llm else [])
                + (self.tts_gpus if need_tts else [])
                + ([self.aligner_gpu] if need_aligner else [])
            )
        )
        statuses = query_gpu_statuses(all_gpus)

        # 1. Plan all 3 upfront using projected post-launch VRAM so we don't wait serially between stages
        llm_plan: Optional[LLMPlan] = None
        if need_llm:
            llm_shared_with_tts = bool(need_tts and self.llm_gpu in self.tts_gpus)
            llm_plan = plan_llm(
                statuses[self.llm_gpu],
                self.llm_model,
                self.reserve_gb,
                max_vram_gb=self.llm_max_gb,
                shared_with_tts=llm_shared_with_tts,
                enforce_eager=self.llm_enforce_eager,
            )

        projected_statuses = self._project_post_launch_statuses(
            statuses=statuses,
            llm_plan=llm_plan,
            need_aligner=need_aligner,
        )

        planned_tts_slots: list[tuple[int, TTSBackendSpec]] = []
        if need_tts:
            if len(self.tts_backends) == 1 and not self.fast_start:
                only_spec = self.tts_backends[0]
                eff_vram = only_spec.worker_vram_gb
                candidate_gpus = only_spec.gpus if only_spec.gpus is not None else self.tts_gpus
                candidate_statuses = [
                    projected_statuses[gid]
                    for gid in candidate_gpus
                    if projected_statuses[gid].free_gb >= self.reserve_gb + eff_vram
                ]
                if not candidate_statuses:
                    candidate_statuses = [projected_statuses[gid] for gid in candidate_gpus]
                max_total = self.max_total_tts
                if only_spec.max_workers is not None:
                    max_total = min(max_total, only_spec.max_workers)
                tts_plan = plan_tts(
                    candidate_statuses,
                    reserve_gb=self.reserve_gb,
                    worker_vram_gb=eff_vram,
                    max_workers_per_gpu=self.max_tts_per_gpu,
                    explicit_total_workers=min(max_total, self.max_tts_per_gpu * len(candidate_statuses)),
                )
                planned_tts_slots = [(slot.gpu_id, only_spec) for slot in tts_plan.workers]
            else:
                planned_tts_slots = self._plan_seed_tts_slots(projected_statuses)
                if not planned_tts_slots:
                    detail = "; ".join(
                        f"GPU {gid}: projected_free={projected_statuses[gid].free_gb:.1f}GiB, reserve={self.reserve_gb:.1f}GiB"
                        for gid in self.tts_gpus
                    )
                    raise RuntimeError(
                        f"留出 {self.reserve_gb:.1f}GiB 防 OOM 缓冲（及 LLM/Aligner 显存）后，剩余可用显存不足以启动任何 TTS worker。\n"
                        f"当前显存详情：{detail}"
                    )

        # 1.5 Optional per-GPU NVIDIA MPS for true spatial parallelism across co-located TTS workers
        if self.enable_mps and need_tts:
            mps_gpus = sorted(set(self.tts_gpus + ([self.aligner_gpu] if need_aligner else [])))
            self._start_mps_for_gpus(mps_gpus)

        # 2. Spawn vLLM + Aligner + initial TTS workers concurrently in the same second!
        health_tasks: list[Any] = []
        health_labels: list[str] = []

        if need_llm:
            assert llm_plan is not None
            self._spawn_vllm(llm_plan)
            assert self._llm_proc is not None
            health_tasks.append(
                self._wait_for_health(
                    f"{self.llm_base_url}/models",
                    self._llm_proc,
                    timeout_s=self.startup_timeout_s,
                    label="vLLM",
                )
            )
            health_labels.append("llm")

        if need_aligner:
            self._spawn_aligner()
            assert self._aligner_proc is not None and self.aligner_url is not None
            health_tasks.append(
                self._wait_for_health(
                    f"{self.aligner_url}/health",
                    self._aligner_proc,
                    timeout_s=self.startup_timeout_s,
                    label="Qwen3-ForcedAligner",
                )
            )
            health_labels.append("aligner")

        spawned_tts: list[ManagedTTSWorker] = []
        if need_tts:
            if self.fast_start:
                logger.info(
                    "[Fast-Start] Launching %d seed TTS worker(s) in parallel with LLM/Aligner (remaining workers will ramp up in background): %s",
                    len(planned_tts_slots),
                    [(gid, spec.name) for gid, spec in planned_tts_slots],
                )
            spawned_tts = [self._spawn_tts_worker(gid, backend=spec) for gid, spec in planned_tts_slots]
            for idx, w in enumerate(spawned_tts):
                health_tasks.append(
                    self._wait_for_health(
                        f"{w.url}/health",
                        w.proc,
                        timeout_s=self.startup_timeout_s,
                        label=f"TTS [{w.backend_name}] GPU{w.gpu_id}:{w.port}",
                    )
                )
                health_labels.append(f"tts:{idx}")

        # 3. Wait for all health checks simultaneously
        results = await asyncio.gather(*health_tasks) if health_tasks else []
        res_map = dict(zip(health_labels, results))

        if need_llm:
            if not res_map.get("llm"):
                raise RuntimeError(
                    f"vLLM failed to become ready. Check {self.log_dir / f'vllm_{self.llm_port}.log'}"
                )
            logger.info("vLLM is ready on %s", self.llm_base_url)

        if need_aligner:
            if not res_map.get("aligner"):
                raise RuntimeError(
                    f"ForcedAligner failed to become ready. Check {self.log_dir / f'aligner_{self.aligner_port}.log'}"
                )
            logger.info("Qwen3-ForcedAligner is ready on %s", self.aligner_url)

        if need_tts:
            tts_ok_flags = [bool(res_map.get(f"tts:{idx}")) for idx in range(len(spawned_tts))]
            ready_workers = [w for w, ok in zip(spawned_tts, tts_ok_flags) if ok]
            for w, ok in zip(spawned_tts, tts_ok_flags):
                if not ok:
                    self._stop_proc(w.proc)
                    self._close_worker_log(w)
                    if w in self._tts_workers:
                        self._tts_workers.remove(w)

            ready_urls = [w.url for w in ready_workers]
            self.ready_urls_by_backend = {b.name: [] for b in self.tts_backends}
            for w in ready_workers:
                self.ready_urls_by_backend.setdefault(w.backend_name, []).append(w.url)

            if not ready_urls:
                raise RuntimeError(f"No TTS workers became healthy. Check logs in {self.log_dir}")
            elapsed = time.monotonic() - t0
            if len(self.tts_backends) == 1:
                logger.info(
                    "Initial Qwen3-TTS pool ready in %.1fs with %d worker(s): %s",
                    elapsed,
                    len(ready_urls),
                    ready_urls,
                )
            else:
                summary = ", ".join(
                    f"{name}={len(urls)}" for name, urls in self.ready_urls_by_backend.items()
                )
                logger.info(
                    "Initial multi-TTS pool ready in %.1fs with %d worker(s) (%s): %s",
                    elapsed,
                    len(ready_urls),
                    summary,
                    ready_urls,
                )
            return llm_plan, ready_urls

        return llm_plan, []

    def _active_counts_by_gpu(self) -> dict[int, int]:
        counts = {gid: 0 for gid in self.tts_gpus}
        for w in self._tts_workers:
            if w.proc.poll() is None:
                counts[w.gpu_id] = counts.get(w.gpu_id, 0) + 1
        return counts

    def _active_counts_by_backend(self) -> dict[str, int]:
        counts = {b.name: 0 for b in self.tts_backends}
        for w in self._tts_workers:
            if w.proc.poll() is None:
                counts[w.backend_name] = counts.get(w.backend_name, 0) + 1
        return counts

    def _urls_by_backend(self) -> dict[str, list[str]]:
        by_backend: dict[str, list[str]] = {b.name: [] for b in self.tts_backends}
        for w in self._tts_workers:
            if w.proc.poll() is None:
                by_backend.setdefault(w.backend_name, []).append(w.url)
        return by_backend

    def _choose_backend_for_gpu(
        self,
        gpu_id: int,
        free_headroom_gb: Optional[float] = None,
        pending_counts: Optional[dict[str, int]] = None,
    ) -> Optional[TTSBackendSpec]:
        """Choose the next TTS backend to spawn on `gpu_id`, honoring min_workers, weights, max_workers & VRAM."""
        base_counts = self._active_counts_by_backend()
        effective_counts = {
            b.name: base_counts.get(b.name, 0) + (pending_counts.get(b.name, 0) if pending_counts else 0)
            for b in self.tts_backends
        }

        eligible: list[TTSBackendSpec] = []
        for b in self.tts_backends:
            if b.gpus is not None and gpu_id not in b.gpus:
                continue
            cur = effective_counts.get(b.name, 0)
            if b.max_workers is not None and cur >= b.max_workers:
                continue
            if free_headroom_gb is not None and b.worker_vram_gb > free_headroom_gb + 1e-6:
                continue
            eligible.append(b)

        if not eligible:
            return None

        # Phase 1: Guarantee minimum coverage (`min_workers`) for every configured backend first
        under_min = [b for b in eligible if effective_counts.get(b.name, 0) < b.min_workers]
        if under_min:
            return min(under_min, key=lambda b: (effective_counts.get(b.name, 0), -b.weight, b.name))

        # Phase 2: Balance remaining capacity proportionally to configured `weight`
        return min(
            eligible,
            key=lambda b: (
                effective_counts.get(b.name, 0) / max(b.weight, 1e-6),
                effective_counts.get(b.name, 0),
                -b.weight,
                b.name,
            ),
        )

    def _plan_initial_multi_backend_slots(
        self,
        statuses: dict[int, Any],
    ) -> list[tuple[int, TTSBackendSpec]]:
        """Plan initial heterogeneous TTS workers across GPUs while strictly respecting `reserve_gb`."""
        remaining_vram: dict[int, float] = {
            gid: max(0.0, round(statuses[gid].free_gb - self.reserve_gb, 2))
            for gid in self.tts_gpus
            if gid in statuses
        }
        gpu_counts: dict[int, int] = {gid: 0 for gid in remaining_vram}
        pending_backend_counts: dict[str, int] = {b.name: 0 for b in self.tts_backends}
        planned: list[tuple[int, TTSBackendSpec]] = []

        while len(planned) < self.max_total_tts:
            # Prefer GPUs with the most remaining usable VRAM (tie-break by fewest assigned workers)
            candidate_gpus = sorted(
                (gid for gid in remaining_vram if gpu_counts[gid] < self.max_tts_per_gpu),
                key=lambda g: (-remaining_vram[g], gpu_counts[g], g),
            )
            picked_slot: Optional[tuple[int, TTSBackendSpec]] = None
            for gid in candidate_gpus:
                spec = self._choose_backend_for_gpu(
                    gpu_id=gid,
                    free_headroom_gb=remaining_vram[gid],
                    pending_counts=pending_backend_counts,
                )
                if spec is not None:
                    picked_slot = (gid, spec)
                    break
            if picked_slot is None:
                break
            gid, spec = picked_slot
            planned.append((gid, spec))
            gpu_counts[gid] += 1
            remaining_vram[gid] = max(0.0, round(remaining_vram[gid] - spec.worker_vram_gb, 2))
            pending_backend_counts[spec.name] = pending_backend_counts.get(spec.name, 0) + 1

        return planned

    def _select_scale_down_victims(self, gpu_id: int, n_rem: int) -> list[ManagedTTSWorker]:
        """Select `n_rem` workers on `gpu_id` to drain, protecting each backend's last worker when possible."""
        on_gpu = [w for w in self._tts_workers if w.gpu_id == gpu_id and w.proc.poll() is None]
        if not on_gpu or n_rem <= 0:
            return []
        if len(self.tts_backends) == 1:
            return on_gpu[-n_rem:]

        global_counts = self._active_counts_by_backend()
        victims: list[ManagedTTSWorker] = []
        remaining = list(on_gpu)

        for _ in range(min(n_rem, len(remaining))):
            # Prefer shedding from backends currently above their `min_workers`, most over-represented first
            def _victim_priority(idx_and_w: tuple[int, ManagedTTSWorker]) -> tuple[int, float, int]:
                idx, w = idx_and_w
                spec = self._backend_map.get(w.backend_name)
                min_w = spec.min_workers if spec is not None else 1
                weight = spec.weight if spec is not None else 1.0
                g_cnt = global_counts.get(w.backend_name, 1)
                above_min = 1 if g_cnt > min_w else 0
                ratio = g_cnt / max(weight, 1e-6)
                return (above_min, ratio, idx)

            best_idx, victim = max(enumerate(remaining), key=_victim_priority)
            victims.append(victim)
            remaining.pop(best_idx)
            global_counts[victim.backend_name] = max(0, global_counts.get(victim.backend_name, 1) - 1)

        return victims

    def _sync_providers(self, provider_map: dict[str, Qwen3TTSProvider]) -> None:
        by_backend = self._urls_by_backend()
        if len(provider_map) == 1:
            only_name, only_prov = next(iter(provider_map.items()))
            all_urls = [w.url for w in self._tts_workers if w.proc.poll() is None]
            if all_urls:
                only_prov.set_endpoints(all_urls)
            return

        any_active = any(urls for urls in by_backend.values())
        for bname, prov in provider_map.items():
            urls = by_backend.get(bname, [])
            if urls:
                prov.set_endpoints(urls)
            elif any_active:
                prov.set_endpoints([], allow_empty=True)

    async def _terminate_worker_gracefully(self, worker: ManagedTTSWorker, tts_provider: Qwen3TTSProvider) -> None:
        # Wait up to 30s for in-flight synthesis request to finish before terminating
        deadline = time.monotonic() + 30.0
        while tts_provider.inflight_count(worker.url) > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.5)
        self._stop_proc(worker.proc)
        self._close_worker_log(worker)
        if worker in self._tts_workers:
            self._tts_workers.remove(worker)
        logger.info("Drained and stopped TTS worker [%s] on GPU %d port %d", worker.backend_name, worker.gpu_id, worker.port)

    async def monitor_loop(
        self,
        tts_provider: Optional[Qwen3TTSProvider] = None,
        stop_event: Optional[asyncio.Event] = None,
        tts_providers: Optional[dict[str, Qwen3TTSProvider]] = None,
    ) -> None:
        """Periodically check VRAM; scale TTS workers up when VRAM frees or down to prevent OOM."""
        if stop_event is None:
            return
        provider_map: dict[str, Qwen3TTSProvider] = {}
        if tts_providers:
            provider_map.update(tts_providers)
        elif tts_provider is not None:
            provider_map[self.tts_backends[0].name] = tts_provider
        if not provider_map:
            return

        min_backend_vram = min(b.worker_vram_gb for b in self.tts_backends)
        low_vram_strikes: dict[int, int] = {}
        last_vram_log_t = 0.0
        last_logged_counts: dict[int, int] | None = None
        last_logged_free: dict[int, float] = {}
        vram_heartbeat_s = 300.0
        next_sleep_s = min(3.0, self.poll_interval_s) if self.fast_start else self.poll_interval_s
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=next_sleep_s)
                break
            except asyncio.TimeoutError:
                pass
            next_sleep_s = self.poll_interval_s

            try:
                # Reap any crashed workers
                alive: list[ManagedTTSWorker] = []
                for w in self._tts_workers:
                    if w.proc.poll() is None:
                        alive.append(w)
                    else:
                        logger.warning(
                            "TTS worker [%s] port %d exited unexpectedly (code=%s)",
                            w.backend_name,
                            w.port,
                            w.proc.returncode,
                        )
                        self._close_worker_log(w)
                if len(alive) != len(self._tts_workers):
                    self._tts_workers = alive
                    self._sync_providers(provider_map)

                statuses = query_gpu_statuses(self.tts_gpus)
                counts = self._active_counts_by_gpu()
                delta = plan_tts_delta(
                    statuses=statuses,
                    active_counts_by_gpu=counts,
                    reserve_gb=self.reserve_gb,
                    worker_vram_gb=min_backend_vram if len(self.tts_backends) > 1 else self.worker_vram_gb,
                    max_workers_per_gpu=self.max_tts_per_gpu,
                    max_total_workers=self.max_total_tts,
                )

                now = time.monotonic()
                vram_changed = (
                    last_logged_counts != counts
                    or any(abs(statuses[gid].free_gb - last_logged_free.get(gid, -999.0)) >= 5.0 for gid in self.tts_gpus)
                )
                scaling_event = bool(delta.remove_gpu_counts or delta.add_gpus)
                if scaling_event or vram_changed or (now - last_vram_log_t) >= vram_heartbeat_s:
                    vram_summary = " | ".join(
                        f"GPU{gid}: free={statuses[gid].free_gb:.1f}GiB/{statuses[gid].total_gb:.0f}GiB (tts={counts.get(gid, 0)})"
                        for gid in self.tts_gpus
                    )
                    if len(self.tts_backends) > 1:
                        b_counts = self._active_counts_by_backend()
                        b_summary = ", ".join(f"{k}={v}" for k, v in b_counts.items())
                        logger.info("[VRAM Monitor] %s | backends: %s", vram_summary, b_summary)
                    else:
                        logger.info("[VRAM Monitor] %s", vram_summary)
                    last_vram_log_t = now
                    last_logged_counts = dict(counts)
                    last_logged_free = {gid: statuses[gid].free_gb for gid in self.tts_gpus}

                # 1. Scale DOWN if free VRAM encroached on reserve (require 2 consecutive checks unless critical)
                if delta.remove_gpu_counts:
                    victims: list[ManagedTTSWorker] = []
                    for gid, n_rem in delta.remove_gpu_counts.items():
                        low_vram_strikes[gid] = low_vram_strikes.get(gid, 0) + 1
                        critical = statuses[gid].free_gb < max(8.0, self.reserve_gb - 5.0)
                        if critical or low_vram_strikes[gid] >= 2:
                            victims.extend(self._select_scale_down_victims(gid, n_rem))
                    if victims:
                        victim_urls = {v.url for v in victims}
                        if len(provider_map) == 1:
                            only_prov = next(iter(provider_map.values()))
                            keep_urls = [w.url for w in self._tts_workers if w.url not in victim_urls]
                            if keep_urls:
                                only_prov.set_endpoints(keep_urls)
                            await asyncio.gather(*[self._terminate_worker_gracefully(v, only_prov) for v in victims])
                        else:
                            # Remove victims from active routing before draining each against its own provider
                            keep_by_backend: dict[str, list[str]] = {b.name: [] for b in self.tts_backends}
                            for w in self._tts_workers:
                                if w.proc.poll() is None and w.url not in victim_urls:
                                    keep_by_backend.setdefault(w.backend_name, []).append(w.url)
                            any_keep = any(urls for urls in keep_by_backend.values())
                            for bname, prov in provider_map.items():
                                urls = keep_by_backend.get(bname, [])
                                if urls:
                                    prov.set_endpoints(urls)
                                elif any_keep:
                                    prov.set_endpoints([], allow_empty=True)
                            await asyncio.gather(
                                *[
                                    self._terminate_worker_gracefully(
                                        v,
                                        provider_map.get(v.backend_name, next(iter(provider_map.values()))),
                                    )
                                    for v in victims
                                ]
                            )
                    continue
                else:
                    low_vram_strikes.clear()

                # 2. Scale UP if external training freed significant VRAM (e.g. 100GB released)
                if delta.add_gpus:
                    spawn_plan: list[tuple[int, TTSBackendSpec]] = []
                    if len(self.tts_backends) == 1:
                        only_spec = self.tts_backends[0]
                        cur_total = sum(counts.values())
                        cap = only_spec.max_workers if only_spec.max_workers is not None else self.max_total_tts
                        for gid in delta.add_gpus:
                            if only_spec.gpus is not None and gid not in only_spec.gpus:
                                continue
                            if cur_total + len(spawn_plan) >= cap:
                                break
                            spawn_plan.append((gid, only_spec))
                    else:
                        headroom_by_gpu = {
                            gid: max(0.0, statuses[gid].free_gb - self.reserve_gb)
                            for gid in self.tts_gpus
                        }
                        gpu_planned = dict(counts)
                        total_cur = sum(counts.values())
                        pending_b: dict[str, int] = {b.name: 0 for b in self.tts_backends}
                        ordered_gids = sorted(self.tts_gpus, key=lambda g: headroom_by_gpu[g], reverse=True)
                        while total_cur + len(spawn_plan) < self.max_total_tts:
                            added = False
                            for gid in ordered_gids:
                                if total_cur + len(spawn_plan) >= self.max_total_tts:
                                    break
                                if gpu_planned.get(gid, 0) >= self.max_tts_per_gpu:
                                    continue
                                spec = self._choose_backend_for_gpu(
                                    gpu_id=gid,
                                    free_headroom_gb=headroom_by_gpu[gid],
                                    pending_counts=pending_b,
                                )
                                if spec is not None:
                                    spawn_plan.append((gid, spec))
                                    gpu_planned[gid] = gpu_planned.get(gid, 0) + 1
                                    headroom_by_gpu[gid] = max(0.0, headroom_by_gpu[gid] - spec.worker_vram_gb)
                                    pending_b[spec.name] = pending_b.get(spec.name, 0) + 1
                                    added = True
                            if not added:
                                break

                    if spawn_plan:
                        # Stagger background scale-up in waves (`scale_up_batch_limit`) to avoid NFS disk I/O storms
                        has_more_waves = len(spawn_plan) > self.scale_up_batch_limit
                        wave_plan = spawn_plan[: self.scale_up_batch_limit]
                        logger.info(
                            "[Elastic Scale-Up] Detected free VRAM! Spawning wave of %d/%d additional TTS worker(s): %s...",
                            len(wave_plan),
                            len(spawn_plan),
                            [(gid, spec.name) for gid, spec in wave_plan],
                        )
                        new_workers = [self._spawn_tts_worker(gid, backend=spec) for gid, spec in wave_plan]
                        health = await asyncio.gather(
                            *[
                                self._wait_for_health(f"{w.url}/health", w.proc, timeout_s=self.startup_timeout_s)
                                for w in new_workers
                            ]
                        )
                        healthy_new = [w for w, ok in zip(new_workers, health) if ok]
                        for w, ok in zip(new_workers, health):
                            if not ok:
                                self._stop_proc(w.proc)
                                self._close_worker_log(w)
                                if w in self._tts_workers:
                                    self._tts_workers.remove(w)
                        if healthy_new:
                            self._sync_providers(provider_map)
                            total_alive = sum(1 for w in self._tts_workers if w.proc.poll() is None)
                            logger.info(
                                "[Elastic Scale-Up] Hot-added %d worker(s)! Active TTS pool size is now %d.",
                                len(healthy_new),
                                total_alive,
                            )
                            if has_more_waves:
                                next_sleep_s = min(3.0, self.poll_interval_s)
            except Exception as exc:
                logger.warning("[VRAM Monitor] Check failed: %s", exc)

    @staticmethod
    def _collect_descendant_pids(root_pid: int) -> list[int]:
        """Recursively discover child/grandchild PIDs (e.g. VLLM::EngineCore) via /proc or pgrep."""
        found: set[int] = set()
        stack = [root_pid]
        while stack:
            pid = stack.pop()
            children: list[int] = []
            proc_task_dir = Path(f"/proc/{pid}/task")
            if proc_task_dir.is_dir():
                for child_file in proc_task_dir.glob("*/children"):
                    try:
                        for tok in child_file.read_text(encoding="utf-8").split():
                            if tok.isdigit():
                                children.append(int(tok))
                    except Exception:
                        pass
            else:
                try:
                    out = subprocess.check_output(
                        ["pgrep", "-P", str(pid)], text=True, stderr=subprocess.DEVNULL
                    )
                    for tok in out.split():
                        if tok.isdigit():
                            children.append(int(tok))
                except Exception:
                    pass
            for cid in children:
                if cid not in found and cid != root_pid:
                    found.add(cid)
                    stack.append(cid)
        return list(found)

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except Exception:
            return False

    @classmethod
    def _stop_procs_parallel(cls, procs: list[subprocess.Popen[bytes]], term_timeout_s: float = 6.0) -> None:
        """Stop all managed processes AND their entire process groups / descendants (e.g. VLLM::EngineCore)."""
        targets = [p for p in procs if p is not None]
        if not targets:
            return

        # Snapshot process groups & all descendant PIDs BEFORE sending SIGTERM
        pgids: set[int] = set()
        all_pids: set[int] = set()
        for p in targets:
            all_pids.add(p.pid)
            for dpid in cls._collect_descendant_pids(p.pid):
                all_pids.add(dpid)
            try:
                pgids.add(os.getpgid(p.pid))
            except Exception:
                pass

        # Phase 1: Send SIGTERM simultaneously to every process group and descendant
        for pgid in pgids:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                pass
        for pid in all_pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass

        # Wait until BOTH direct procs and all descendants (like VLLM::EngineCore) have exited
        deadline = time.monotonic() + term_timeout_s
        while time.monotonic() < deadline:
            for p in targets:
                if p.poll() is None:
                    try:
                        p.wait(timeout=0.05)
                    except subprocess.TimeoutExpired:
                        pass
            still_alive = [pid for pid in all_pids if cls._pid_alive(pid)]
            if not still_alive and all(p.poll() is not None for p in targets):
                return
            time.sleep(0.15)

        # Phase 2: Force SIGKILL on any surviving process group or stubborn descendant
        for pgid in pgids:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except Exception:
                pass
        for pid in all_pids:
            if cls._pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
        for p in targets:
            try:
                p.wait(timeout=3)
            except Exception:
                pass

    @classmethod
    def _stop_proc(cls, proc: Optional[subprocess.Popen[bytes]]) -> None:
        if proc is None:
            return
        cls._stop_procs_parallel([proc])

    def shutdown_all(self) -> None:
        procs: list[subprocess.Popen[bytes]] = []
        for w in list(self._tts_workers):
            procs.append(w.proc)
        self._tts_workers.clear()
        if self._aligner_proc is not None:
            procs.append(self._aligner_proc)
            self._aligner_proc = None
        if self._llm_proc is not None:
            procs.append(self._llm_proc)
            self._llm_proc = None

        if procs:
            logger.info("[停机中] 正在并行停止 %d 个受管模型进程 (LLM/Aligner/TTS 及其子孙进程)...", len(procs))
            # Temporarily ignore SIGINT so a second Ctrl+C cannot abort GPU cleanup halfway
            prev_sigint = None
            try:
                prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            except Exception:
                pass
            try:
                self._stop_procs_parallel(procs, term_timeout_s=6.0)
                logger.info("[已退出] 所有受管 GPU 模型进程已全部清理完毕。")
            finally:
                if prev_sigint is not None:
                    try:
                        signal.signal(signal.SIGINT, prev_sigint)
                    except Exception:
                        pass

        self._stop_mps_daemons()
        self._cleaned_up = True
        for fp in self._log_files:
            try:
                fp.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._log_files.clear()
