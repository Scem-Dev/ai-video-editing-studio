"""Hardware- & Disk-Aware Local LLM (Ollama) Auto-Installer & Streaming Model Provisioner.

Automatically inspects GPU VRAM, system RAM, CPU cores, and free disk space on the Ollama models
drive, chooses the optimal quantized local model for this exact machine, installs Ollama if missing,
wakes the daemon, and streams model downloads with live progress — skipping safely if RAM/disk is low.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from app.config import get_settings
from app.core.hardware_profile import (
    HardwareProfile,
    detect_ollama_status,
    get_hardware_profile,
    reset_hardware_profile_cache,
)

InstallState = Literal[
    "idle",
    "checking",
    "installing_ollama",
    "starting_daemon",
    "pulling_model",
    "verifying",
    "ready",
    "skipped",
    "failed",
]


@dataclass(frozen=True)
class LocalLlmInstallPlan:
    eligible: bool
    already_ready: bool
    needs_ollama_install: bool
    needs_daemon_start: bool
    needs_model_pull: bool
    target_model: str | None
    estimated_download_gb: float
    required_free_disk_gb: float
    available_free_disk_gb: float
    models_drive: str
    gpu_tier: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ollama_models_root() -> Path:
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.exists():
            return p
        if p.parent.exists():
            return p.parent
    home_ollama = Path.home() / ".ollama"
    return home_ollama if home_ollama.exists() else Path.home()


def detect_ollama_free_disk_gb() -> tuple[float, str]:
    """Return `(free_gb, drive_label)` on the volume where Ollama stores downloaded models."""
    root = _ollama_models_root()
    try:
        usage = shutil.disk_usage(root)
        free_gb = round(usage.free / (1024**3), 1)
        drive_label = root.drive or str(root)
        return free_gb, drive_label
    except OSError:
        return 0.0, str(root)


def compute_local_llm_install_plan(
    profile: HardwareProfile | None = None,
    *,
    free_disk_gb: float | None = None,
    models_drive: str | None = None,
) -> LocalLlmInstallPlan:
    """Deterministically plan whether/what local LLM to install based on exact VRAM, RAM, and free disk space."""
    hw = profile or get_hardware_profile()
    if free_disk_gb is None or models_drive is None:
        disk_gb, drv = detect_ollama_free_disk_gb()
        avail_disk = disk_gb if free_disk_gb is None else float(free_disk_gb)
        drv_label = drv if models_drive is None else models_drive
    else:
        avail_disk = float(free_disk_gb)
        drv_label = models_drive

    has_nvidia = hw.gpu_vendor == "nvidia"
    vram = float(hw.gpu_vram_gb or 0.0) if has_nvidia else 0.0
    ram = float(hw.total_ram_gb or 0.0)

    # Candidate ladder ordered best-to-smallest for this exact host spec
    candidates: list[tuple[str, float]] = []
    if has_nvidia and vram >= 22.0:
        candidates = [("qwen3:32b", 20.0), ("qwen3:14b", 9.3), ("qwen3:8b", 5.2)]
    elif has_nvidia and vram >= 12.0:
        candidates = [("qwen3:14b", 9.3), ("qwen3:8b", 5.2), ("qwen3:4b", 2.6)]
    elif has_nvidia and vram >= 6.0:
        candidates = [("qwen3.5:9b", 6.6), ("qwen3:8b", 5.2), ("qwen3:4b", 2.6)]
    elif (has_nvidia and vram >= 4.0) or ram >= 12.0:
        candidates = [("qwen3:4b", 2.6)]
    else:
        return LocalLlmInstallPlan(
            eligible=False,
            already_ready=False,
            needs_ollama_install=not hw.ollama_installed,
            needs_daemon_start=False,
            needs_model_pull=False,
            target_model=None,
            estimated_download_gb=0.0,
            required_free_disk_gb=8.0,
            available_free_disk_gb=avail_disk,
            models_drive=drv_label,
            gpu_tier=hw.gpu_tier,
            reason=f"Host has {ram:.1f} GB RAM and no >=4 GB GPU; staying in cloud_only mode to protect system responsiveness.",
        )

    # Already has a suitable local model installed? Zero bytes to download!
    if hw.active_local_llm and hw.ollama_installed:
        return LocalLlmInstallPlan(
            eligible=True,
            already_ready=bool(hw.ollama_running),
            needs_ollama_install=False,
            needs_daemon_start=not hw.ollama_running,
            needs_model_pull=False,
            target_model=hw.active_local_llm,
            estimated_download_gb=0.0,
            required_free_disk_gb=0.0,
            available_free_disk_gb=avail_disk,
            models_drive=drv_label,
            gpu_tier=hw.gpu_tier,
            reason=(
                f"Local GPU model '{hw.active_local_llm}' is already installed for tier '{hw.gpu_tier}'"
                + (" and running." if hw.ollama_running else "; only needs daemon wake-up.")
            ),
        )

    # Pick the highest-quality candidate that safely fits in free disk space (require 2x size + 4 GB buffer)
    chosen_model: str | None = None
    chosen_size = 0.0
    required_disk = 0.0
    for mdl, sz_gb in candidates:
        req = round(sz_gb * 2.0 + 4.0, 1)
        if avail_disk >= req:
            chosen_model = mdl
            chosen_size = sz_gb
            required_disk = req
            break

    if chosen_model is None:
        smallest_mdl, smallest_sz = candidates[-1]
        min_req = round(smallest_sz * 2.0 + 4.0, 1)
        return LocalLlmInstallPlan(
            eligible=False,
            already_ready=False,
            needs_ollama_install=not hw.ollama_installed,
            needs_daemon_start=False,
            needs_model_pull=False,
            target_model=smallest_mdl,
            estimated_download_gb=smallest_sz,
            required_free_disk_gb=min_req,
            available_free_disk_gb=avail_disk,
            models_drive=drv_label,
            gpu_tier=hw.gpu_tier,
            reason=(
                f"Insufficient free disk space on {drv_label} ({avail_disk:.1f} GB free; "
                f"need >= {min_req:.1f} GB for '{smallest_mdl}'). Staying in cloud_only mode."
            ),
        )

    return LocalLlmInstallPlan(
        eligible=True,
        already_ready=False,
        needs_ollama_install=not hw.ollama_installed,
        needs_daemon_start=not hw.ollama_running,
        needs_model_pull=True,
        target_model=chosen_model,
        estimated_download_gb=chosen_size,
        required_free_disk_gb=required_disk,
        available_free_disk_gb=avail_disk,
        models_drive=drv_label,
        gpu_tier=hw.gpu_tier,
        reason=(
            f"Selected '{chosen_model}' (~{chosen_size:.1f} GB) for tier '{hw.gpu_tier}' "
            f"({vram:.1f} GB VRAM, {ram:.1f} GB RAM, {avail_disk:.1f} GB free on {drv_label})."
        ),
    )


class LocalLlmAutoInstaller:
    """Thread-safe background installer & model puller with live progress reporting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "state": "idle",
            "progress_pct": 0.0,
            "message": "Idle",
            "target_model": None,
            "downloaded_mb": 0.0,
            "total_mb": 0.0,
            "error": None,
            "updated_at": 0.0,
        }

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["updated_at"] = time.time()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
        snap["plan"] = compute_local_llm_install_plan().to_dict()
        return snap

    def _find_or_refresh_ollama_binary(self) -> str | None:
        found = shutil.which("ollama")
        if found:
            return found
        if sys.platform == "win32":
            cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
            if cand.is_file():
                os.environ["PATH"] = str(cand.parent) + os.pathsep + os.environ.get("PATH", "")
                return str(cand)
        return None

    def _install_ollama_binary(self) -> tuple[bool, str]:
        if self._find_or_refresh_ollama_binary():
            return True, "Ollama already installed."

        if sys.platform == "win32":
            if not shutil.which("winget"):
                return False, "Windows `winget` not available — please install Ollama from https://ollama.com/download."
            self._update(
                state="installing_ollama",
                progress_pct=10.0,
                message="Installing Ollama via winget (official package)...",
            )
            proc = subprocess.run(
                [
                    "winget",
                    "install",
                    "-e",
                    "--id",
                    "Ollama.Ollama",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                    "--silent",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if proc.returncode != 0 and not self._find_or_refresh_ollama_binary():
                err = (proc.stderr or proc.stdout or "").strip()[:240]
                return False, f"winget install Ollama failed (rc={proc.returncode}): {err}"
            if self._find_or_refresh_ollama_binary():
                return True, "Installed Ollama successfully."
            return False, "Ollama installation finished but binary not yet on PATH — restart terminal/backend."

        if sys.platform == "darwin" and shutil.which("brew"):
            self._update(state="installing_ollama", progress_pct=10.0, message="Installing Ollama via Homebrew...")
            proc = subprocess.run(
                ["brew", "install", "ollama"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if proc.returncode == 0 and self._find_or_refresh_ollama_binary():
                return True, "Installed Ollama via Homebrew."
            return False, f"brew install ollama failed: {(proc.stderr or '')[:200]}"

        return False, "Automatic Ollama binary install is supported via winget (Windows) / brew (macOS); install from https://ollama.com/download."

    def _ensure_daemon_running(self, base_url: str) -> bool:
        _, running, _ = detect_ollama_status(base_url)
        if running:
            return True
        binary = self._find_or_refresh_ollama_binary()
        if not binary:
            return False
        self._update(state="starting_daemon", progress_pct=20.0, message="Starting local Ollama GPU daemon...")
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            subprocess.Popen(
                [binary, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            for _ in range(15):
                time.sleep(0.5)
                _, running, _ = detect_ollama_status(base_url)
                if running:
                    return True
        except Exception:  # noqa: BLE001
            return False
        return False

    def _pull_model_streaming(self, base_url: str, model_name: str) -> tuple[bool, str]:
        self._update(
            state="pulling_model",
            progress_pct=25.0,
            target_model=model_name,
            message=f"Downloading local GPU model '{model_name}'...",
        )
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=600.0, write=30.0, pool=15.0)) as client:
                with client.stream(
                    "POST",
                    f"{base_url.rstrip('/')}/api/pull",
                    json={"name": model_name, "stream": True},
                ) as resp:
                    if resp.status_code != 200:
                        return False, f"Ollama pull failed with HTTP {resp.status_code}"
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        try:
                            evt = json.loads(raw_line)
                        except json.JSONDecodeError:
                            continue
                        if evt.get("error"):
                            return False, str(evt["error"])
                        status_txt = str(evt.get("status") or "downloading")
                        completed = float(evt.get("completed") or 0)
                        total = float(evt.get("total") or 0)
                        if total > 0:
                            frac = min(1.0, completed / total)
                            pct = round(25.0 + 70.0 * frac, 1)
                            dl_mb = round(completed / (1024**2), 1)
                            tot_mb = round(total / (1024**2), 1)
                            self._update(
                                progress_pct=pct,
                                downloaded_mb=dl_mb,
                                total_mb=tot_mb,
                                message=f"Downloading '{model_name}': {dl_mb:.0f} / {tot_mb:.0f} MB ({int(frac * 100)}%)...",
                            )
                        else:
                            self._update(message=f"Ollama ({model_name}): {status_txt}...")
            return True, f"Model '{model_name}' downloaded successfully."
        except Exception as exc:  # noqa: BLE001
            return False, f"Model download error: {exc}"

    def _run_worker(self, *, allow_binary_install: bool) -> None:
        settings = get_settings()
        base_url = settings.ollama_base_url or "http://127.0.0.1:11434"
        try:
            self._update(state="checking", progress_pct=5.0, error=None, message="Checking GPU VRAM, RAM, and free disk space...")
            reset_hardware_profile_cache()
            plan = compute_local_llm_install_plan()
            if not plan.eligible:
                self._update(
                    state="skipped",
                    progress_pct=100.0,
                    target_model=plan.target_model,
                    message=plan.reason,
                )
                return

            if plan.needs_ollama_install:
                if not allow_binary_install:
                    self._update(
                        state="skipped",
                        progress_pct=100.0,
                        target_model=plan.target_model,
                        message="Ollama is not installed yet (enable auto-install to install via winget/brew).",
                    )
                    return
                ok_bin, msg_bin = self._install_ollama_binary()
                if not ok_bin:
                    self._update(state="failed", error=msg_bin, message=msg_bin)
                    return

            if not self._ensure_daemon_running(base_url):
                msg = "Could not start local Ollama daemon on http://127.0.0.1:11434."
                self._update(state="failed", error=msg, message=msg)
                return

            if plan.needs_model_pull and plan.target_model:
                ok_pull, msg_pull = self._pull_model_streaming(base_url, plan.target_model)
                if not ok_pull:
                    self._update(state="failed", error=msg_pull, message=msg_pull)
                    return

            self._update(state="verifying", progress_pct=96.0, message="Verifying local GPU model readiness...")
            reset_hardware_profile_cache()
            hw = get_hardware_profile()
            self._update(
                state="ready",
                progress_pct=100.0,
                target_model=hw.active_local_llm or plan.target_model,
                message=f"Local GPU LLM '{hw.active_local_llm or plan.target_model}' ready ({hw.gpu_tier}, {hw.vram_mode} VRAM)!",
            )
        except Exception as exc:  # noqa: BLE001
            self._update(state="failed", error=str(exc), message=f"Local LLM auto-setup failed: {exc}")

    def start_background_install(self, *, allow_binary_install: bool = True) -> dict[str, Any]:
        """Start hardware-aware Ollama + model auto-setup in a background thread (idempotent if already running)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.snapshot()
            self._thread = threading.Thread(
                target=self._run_worker,
                kwargs={"allow_binary_install": allow_binary_install},
                daemon=True,
                name="local-llm-auto-installer",
            )
            self._thread.start()
        time.sleep(0.05)
        return self.snapshot()


local_llm_installer = LocalLlmAutoInstaller()
