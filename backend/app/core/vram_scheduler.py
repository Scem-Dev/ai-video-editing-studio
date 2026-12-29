"""VRAM Stage Scheduler: coordinates GPU memory across Whisper, Local Ollama LLM, Matting, and Renderers.

- On 6-12 GB GPUs (`vram_mode == "staged"`): evicts the previous GPU stage's model before loading the next
  (e.g., sends Ollama `keep_alive: 0` before starting Whisper CUDA or Remotion ANGLE + NVENC) so VRAM
  never spills to slow system RAM or triggers OOM errors.
- On 16 GB+ GPUs (`vram_mode == "resident"`): keeps Ollama warm in VRAM across stages for instant switching.
- On CPU-only hosts (`vram_mode == "cpu"`): acts as a lightweight stage tracker with zero GPU overhead.
"""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import httpx

GpuStageName = Literal["idle", "whisper", "local_llm", "matting", "render"]


@dataclass
class VramSchedulerState:
    active_stage: GpuStageName = "idle"
    vram_mode: str = "cpu"
    last_transition_ts: float = 0.0
    evictions_count: int = 0
    last_evicted_stage: str | None = None
    active_ollama_model: str | None = None


class VramStageScheduler:
    """Thread-safe GPU stage coordinator ensuring peak hardware utilization without VRAM thrashing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = VramSchedulerState()
        self._release_hooks: dict[str, list[Callable[[], None]]] = {}

    def register_release_hook(self, stage: GpuStageName, callback: Callable[[], None]) -> None:
        with self._lock:
            hooks = self._release_hooks.setdefault(stage, [])
            if callback not in hooks:
                hooks.append(callback)

    def _evict_ollama_vram(self, model_name: str | None = None) -> None:
        """Ask local Ollama daemon to unload the active model from VRAM (`keep_alive: 0`). Never raises."""
        from app.config import get_settings

        settings = get_settings()
        target_model = model_name or self._state.active_ollama_model
        if not target_model:
            return
        base_url = settings.ollama_base_url.rstrip("/")
        try:
            with httpx.Client(timeout=3.0) as client:
                client.post(
                    f"{base_url}/api/generate",
                    json={"model": target_model, "prompt": "", "keep_alive": 0},
                )
        except Exception:  # noqa: BLE001
            pass
        self._state.active_ollama_model = None

    def mark_ollama_model_loaded(self, model_name: str) -> None:
        with self._lock:
            self._state.active_ollama_model = model_name

    def acquire_stage(
        self,
        stage: GpuStageName,
        *,
        vram_mode: str | None = None,
    ) -> dict[str, Any]:
        """Prepare GPU VRAM for `stage`, evicting conflicting occupants when running in `staged` mode."""
        from app.core.hardware_profile import get_hardware_profile

        mode = vram_mode or get_hardware_profile().vram_mode
        hooks_to_run: list[Callable[[], None]] = []
        evict_ollama = False
        prev_stage: GpuStageName = "idle"

        with self._lock:
            self._state.vram_mode = mode
            prev_stage = self._state.active_stage
            if mode == "staged" and prev_stage not in ("idle", stage):
                hooks_to_run = list(self._release_hooks.get(prev_stage, []))
                if prev_stage == "local_llm" and self._state.active_ollama_model:
                    evict_ollama = True
                self._state.evictions_count += 1
                self._state.last_evicted_stage = prev_stage
            self._state.active_stage = stage
            self._state.last_transition_ts = time.time()

        if evict_ollama:
            self._evict_ollama_vram()

        for cb in hooks_to_run:
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass

        if evict_ollama or hooks_to_run:
            gc.collect()

        return self.snapshot()

    def release_stage(self, stage: GpuStageName) -> None:
        with self._lock:
            if self._state.active_stage == stage:
                self._state.active_stage = "idle"
                self._state.last_transition_ts = time.time()

    def ollama_keep_alive_for_host(self, *, vram_mode: str | None = None) -> str | int:
        """Return optimal Ollama `keep_alive` policy for this machine's VRAM tier."""
        from app.core.hardware_profile import get_hardware_profile

        mode = vram_mode or get_hardware_profile().vram_mode
        if mode == "resident":
            return "15m"
        if mode == "staged":
            return "90s"
        return "2m"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self._state)


vram_scheduler = VramStageScheduler()
