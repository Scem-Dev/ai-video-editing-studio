"""Automatic host hardware detection & adaptive encoding/concurrency profiles.

Probes CPU cores, RAM, NVIDIA GPU / VRAM, live FFmpeg `h264_nvenc` availability,
and CUDA support for Faster-Whisper (`ctranslate2` / `torch`) so the studio
automatically scales from low-RAM laptops up to high-core NVIDIA GPU workstations
with zero manual configuration and automatic CPU fallback.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

EncoderQuality = Literal["ultrafast", "superfast", "veryfast", "balanced", "high"]
GpuTier = Literal["cpu_only", "gpu_8gb", "gpu_16gb", "gpu_24gb_plus"]
VramMode = Literal["cpu", "staged", "resident"]
MattingBackend = Literal["onnx_cuda", "onnx_dml", "onnx_cpu", "grabcut"]
CreativeEngineMode = Literal["cloud_only", "hybrid_local_gpu", "workstation_max"]


@dataclass(frozen=True)
class HardwareProfile:
    cpu_count: int
    total_ram_gb: float
    gpu_vendor: Literal["nvidia", "amd", "intel", "none"]
    gpu_name: str | None
    gpu_vram_gb: float | None
    nvenc_available: bool
    cuda_available: bool
    video_encoder: Literal["h264_nvenc", "libx264"]
    whisper_device: Literal["cuda", "cpu"]
    whisper_compute_type: str
    whisper_cpu_threads: int
    remotion_concurrency: int
    remotion_gl: str | None
    clip_intel_workers: int
    performance_tier: Literal["compact", "medium", "high"]
    # Extended hardware-adaptive creative & GPU capability fields (backwards-compatible defaults)
    gpu_tier: GpuTier = "cpu_only"
    vram_mode: VramMode = "cpu"
    ollama_installed: bool = False
    ollama_running: bool = False
    ollama_models: tuple[str, ...] = ()
    recommended_local_llm: str | None = None
    active_local_llm: str | None = None
    active_local_vision_llm: str | None = None
    local_llm_context_len: int = 8192
    onnx_providers: tuple[str, ...] = ()
    onnx_gpu_available: bool = False
    matting_backend: MattingBackend = "grabcut"
    supports_3d_shaders: bool = False
    supports_local_generative: bool = False
    creative_engine_mode: CreativeEngineMode = "cloud_only"
    batch_render_workers: int = 1

    def ffmpeg_threads_for_resolution(self, long_edge: int = 1920, *, using_nvenc: bool | None = None) -> int:
        """Compute optimal FFmpeg `-threads` count for this machine & target resolution."""
        is_gpu = (self.video_encoder == "h264_nvenc") if using_nvenc is None else bool(using_nvenc)
        if is_gpu:
            # NVENC encodes on dedicated GPU silicon; reserve moderate CPU threads for decode & filters
            return max(2, min(8, self.cpu_count // 2))

        # CPU x264 encoding scales cleanly with cores while keeping RAM safe on low-memory laptops
        if self.total_ram_gb < 12.0:
            if long_edge > 2000:
                return max(2, min(6, self.cpu_count - 1 if self.cpu_count > 2 else 2))
            return max(2, min(4, self.cpu_count // 2))

        if self.total_ram_gb < 24.0:
            cap = 10 if long_edge > 2000 else 8
            return max(2, min(cap, self.cpu_count - 2 if self.cpu_count > 4 else self.cpu_count))

        # High-RAM workstation (>=24 GB): unlock up to 16 threads while leaving headroom for OS/UI
        return max(4, min(16, self.cpu_count - 2 if self.cpu_count > 6 else self.cpu_count))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_total_ram_gb() -> float:
    """Detect total physical system RAM in GiB without external dependencies."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        except OSError:
            pass
    return 16.0


def detect_nvidia_gpu() -> tuple[str | None, float | None]:
    """Query `nvidia-smi` for the primary NVIDIA GPU name and VRAM (in GB). Never raises."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0] if parts and parts[0] else None
        vram_gb: float | None = None
        if len(parts) >= 2:
            try:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                vram_gb = None
        return name, vram_gb
    except Exception:  # noqa: BLE001
        return None, None


def probe_ffmpeg_nvenc() -> bool:
    """Run a live 2-frame 256x256 `h264_nvenc` self-test (256x256 satisfies NVENC's >=145px min-width hardware spec)."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.08",
                "-r",
                "25",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p2",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


_NVIDIA_DLL_HANDLES: list[Any] = []
_NVIDIA_DLL_REGISTERED = False


def register_venv_nvidia_dll_dirs() -> list[str]:
    """Register pip-installed `nvidia/*/bin` CUDA 12 DLL dirs (cuBLAS/cuDNN) on Windows so ctranslate2 finds them."""
    global _NVIDIA_DLL_REGISTERED
    if sys.platform != "win32":
        return []
    from pathlib import Path

    added: list[str] = []
    search_roots = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
        Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia",
    ]
    seen_dirs: set[str] = set()
    cur_path = os.environ.get("PATH", "")
    path_parts = [p.lower() for p in cur_path.split(os.pathsep) if p]

    for root in search_roots:
        if not root.is_dir():
            continue
        for bin_dir in sorted(root.glob("*/bin")):
            if not bin_dir.is_dir():
                continue
            d_str = str(bin_dir.resolve())
            if d_str.lower() in seen_dirs:
                continue
            seen_dirs.add(d_str.lower())
            if not _NVIDIA_DLL_REGISTERED and hasattr(os, "add_dll_directory"):
                try:
                    _NVIDIA_DLL_HANDLES.append(os.add_dll_directory(d_str))
                except OSError:
                    pass
            if d_str.lower() not in path_parts:
                os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
                path_parts.insert(0, d_str.lower())
            added.append(d_str)

    _NVIDIA_DLL_REGISTERED = True
    return added


def detect_cuda_for_whisper() -> bool:
    """Detect usable CUDA GPU + cuBLAS runtime for `faster-whisper` (`ctranslate2` or `torch`)."""
    register_venv_nvidia_dll_dirs()
    try:
        import ctranslate2  # type: ignore[import-not-found]

        if hasattr(ctranslate2, "get_cuda_device_count") and int(ctranslate2.get_cuda_device_count()) > 0:
            # On Windows, ctranslate2 requires CUDA 12 `cublas64_12.dll` at inference time; verify it loads cleanly
            if sys.platform == "win32":
                try:
                    ctypes.WinDLL("cublas64_12.dll")
                    return True
                except OSError:
                    pass
            else:
                try:
                    ctypes.CDLL("libcublas.so.12")
                    return True
                except OSError:
                    pass
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # type: ignore[import-not-found]

        if bool(torch.cuda.is_available()):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def detect_ollama_status(base_url: str | None = None) -> tuple[bool, bool, list[str]]:
    """Detect Ollama binary, live daemon status, and locally installed models without blocking startup."""
    from app.config import get_settings

    settings = get_settings()
    url = (base_url or getattr(settings, "ollama_base_url", "http://127.0.0.1:11434") or "http://127.0.0.1:11434").rstrip("/")
    installed = bool(shutil.which("ollama"))
    running = False
    models: list[str] = []

    try:
        import httpx

        with httpx.Client(timeout=1.2) as client:
            resp = client.get(f"{url}/api/tags")
            if resp.status_code == 200:
                running = True
                data = resp.json()
                for item in data.get("models") or []:
                    name = str(item.get("name") or "").strip()
                    if name:
                        models.append(name)
                installed = True
    except Exception:  # noqa: BLE001
        pass

    if installed and not models:
        try:
            proc = subprocess.run(
                ["ollama", "list"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines()[1:]:
                    parts = line.strip().split()
                    if parts and ":" in parts[0]:
                        models.append(parts[0])
        except Exception:  # noqa: BLE001
            pass

    return installed, running, sorted(dict.fromkeys(models))


def _estimate_model_billions(model_name: str) -> float:
    low = model_name.lower()
    # Edge multimodal variants (e.g. gemma4:e4b, e2b)
    m_e = re.search(r"[:\-_]e(\d+(?:\.\d+)?)b", low)
    if m_e:
        return float(m_e.group(1)) + 1.5
    m = re.search(r"(\d+(?:\.\d+)?)b", low)
    if m:
        return float(m.group(1))
    return 7.0


def _is_vision_capable_ollama_model(model_name: str) -> bool:
    low = model_name.lower()
    return any(
        tok in low
        for tok in (
            "vl",
            "vision",
            "llava",
            "minicpm-v",
            "moondream",
            "gemma4:e",
            "gemma3:",
            "pixtral",
            "bakllava",
        )
    )


def select_best_local_models(
    vram_gb: float | None,
    installed_models: list[str],
    *,
    preferred_override: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Select (recommended_model, active_text_model, active_vision_model) sized optimally for this GPU's VRAM."""
    vram = float(vram_gb or 0.0)
    if vram >= 22.0:
        recommended = "qwen3:32b"
        ideal_max_b = 34.0
    elif vram >= 12.0:
        recommended = "qwen3:14b"
        ideal_max_b = 16.0
    elif vram >= 6.0:
        recommended = "qwen3.5:9b"
        ideal_max_b = 10.0
    elif vram >= 3.5:
        recommended = "qwen3:4b"
        ideal_max_b = 5.0
    else:
        recommended = None
        ideal_max_b = 4.0

    override = (preferred_override or "").strip()
    if override and override.lower() != "auto":
        active_text: str | None = override
    elif not installed_models:
        active_text = None
    else:
        # Score installed models: strongly prefer models that fit cleanly inside VRAM without spilling to system RAM,
        # favoring Qwen3 / Qwen2.5-Coder / Gemma4 / Llama3 families for structured JSON & Remotion code quality.
        def _rank_text(name: str) -> tuple[int, float, int]:
            b = _estimate_model_billions(name)
            fits_vram = 1 if b <= ideal_max_b else 0
            low = name.lower()
            family_bonus = 0
            if "qwen3.5" in low or "qwen3:" in low:
                family_bonus = 40
            elif "qwen2.5-coder" in low or "qwen2.5" in low:
                family_bonus = 35
            elif "gemma4" in low or "gemma3" in low:
                family_bonus = 30
            elif "deepseek" in low or "mistral" in low or "llama3" in low:
                family_bonus = 20
            # Prefer largest fitting model; if none fit strictly, prefer smallest model to minimize RAM spill
            size_score = b if fits_vram else -b
            return (fits_vram, size_score, family_bonus)

        active_text = max(installed_models, key=_rank_text)

    vision_candidates = [m for m in installed_models if _is_vision_capable_ollama_model(m)]
    if vision_candidates:
        active_vision: str | None = max(
            vision_candidates,
            key=lambda m: (
                1 if _estimate_model_billions(m) <= (ideal_max_b + 2.0) else 0,
                _estimate_model_billions(m),
            ),
        )
    else:
        active_vision = None

    return recommended, active_text, active_vision


def detect_onnx_runtime_capabilities() -> tuple[tuple[str, ...], bool, MattingBackend]:
    """Inspect ONNX Runtime execution providers and local neural matting weights on disk."""
    register_venv_nvidia_dll_dirs()
    providers: tuple[str, ...] = ()
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        providers = tuple(str(p) for p in ort.get_available_providers())
    except Exception:  # noqa: BLE001
        providers = ()

    has_cuda_ort = "CUDAExecutionProvider" in providers
    has_dml_ort = "DmlExecutionProvider" in providers
    onnx_gpu = bool(has_cuda_ort or has_dml_ort)

    base = Path(__file__).resolve().parent.parent / "assets"
    matte_candidates = (
        base / "matting" / "birefnet-lite.onnx",
        base / "matting" / "birefnet.onnx",
        base / "matting" / "isnet.onnx",
        base / "eclipse" / "isnet.onnx",
        Path.home() / ".eclipse" / "models" / "birefnet-lite.onnx",
        Path.home() / ".eclipse" / "models" / "isnet.onnx",
    )
    has_matte_model = any(p.is_file() for p in matte_candidates)
    if has_matte_model and providers:
        if has_cuda_ort:
            matting_backend: MattingBackend = "onnx_cuda"
        elif has_dml_ort:
            matting_backend = "onnx_dml"
        else:
            matting_backend = "onnx_cpu"
    else:
        matting_backend = "grabcut"

    return providers, onnx_gpu, matting_backend


def compute_hardware_profile(
    *,
    cpu_count: int | None = None,
    total_ram_gb: float | None = None,
    nvidia_gpu: tuple[str | None, float | None] | None = None,
    nvenc_ok: bool | None = None,
    cuda_ok: bool | None = None,
    encoder_mode: str | None = None,
    ollama_status: tuple[bool, bool, list[str]] | None = None,
    onnx_caps: tuple[tuple[str, ...], bool, MattingBackend] | None = None,
    local_llm_override: str | None = None,
) -> HardwareProfile:
    """Build a `HardwareProfile` from real system probes (or injected values for deterministic tests)."""
    from app.config import get_settings

    settings = get_settings()
    cores = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 4)))
    ram_gb = float(total_ram_gb if total_ram_gb is not None else detect_total_ram_gb())

    if nvidia_gpu is None:
        gpu_name, gpu_vram = detect_nvidia_gpu()
    else:
        gpu_name, gpu_vram = nvidia_gpu

    has_nvidia = bool(gpu_name)
    gpu_vendor: Literal["nvidia", "amd", "intel", "none"] = "nvidia" if has_nvidia else "none"
    vram_f = float(gpu_vram or 0.0) if has_nvidia else 0.0

    mode = (encoder_mode or getattr(settings, "video_encoder_mode", "auto") or "auto").strip().lower()
    if mode == "cpu":
        nvenc_available = False
    elif nvenc_ok is not None:
        nvenc_available = bool(nvenc_ok)
    else:
        # Only run the FFmpeg NVENC self-test when an NVIDIA GPU is present or user explicitly forced nvenc
        nvenc_available = probe_ffmpeg_nvenc() if (has_nvidia or mode == "nvenc") else False

    video_encoder: Literal["h264_nvenc", "libx264"] = "h264_nvenc" if nvenc_available else "libx264"

    cuda_available = bool(cuda_ok) if cuda_ok is not None else (detect_cuda_for_whisper() if has_nvidia else False)
    whisper_device: Literal["cuda", "cpu"] = "cuda" if cuda_available else "cpu"
    whisper_compute_type = "float16" if cuda_available else "int8"
    whisper_cpu_threads = max(2, min(12, cores - 2 if cores > 4 else cores))

    # 4-tier GPU capability classification & VRAM orchestration mode
    if not has_nvidia or vram_f < 4.0:
        gpu_tier: GpuTier = "cpu_only"
        vram_mode: VramMode = "cpu"
        local_ctx = 4096
    elif vram_f < 12.0:
        gpu_tier = "gpu_8gb"
        vram_mode = "staged"
        local_ctx = 8192
    elif vram_f < 22.0:
        gpu_tier = "gpu_16gb"
        vram_mode = "resident"
        local_ctx = 16384
    else:
        gpu_tier = "gpu_24gb_plus"
        vram_mode = "resident"
        local_ctx = 32768

    # Performance tier
    if (has_nvidia and vram_f >= 6.0) or (cores >= 12 and ram_gb >= 24.0):
        tier: Literal["compact", "medium", "high"] = "high"
    elif (cores >= 8 and ram_gb >= 12.0) or (has_nvidia and vram_f >= 4.0):
        tier = "medium"
    else:
        tier = "compact"

    # Remotion spawns one Chromium renderer tab per concurrency slot (~450-600 MB RAM each)
    if ram_gb < 10.0 or cores <= 4:
        remotion_concurrency = 1
    elif ram_gb < 20.0:
        remotion_concurrency = max(2, min(4, cores // 3))
    else:
        remotion_concurrency = max(3, min(8, cores // 2))

    # Enable ANGLE GPU WebGL in Remotion when NVIDIA GPU is present (accelerates 3D Three.js & shader plugins)
    remotion_gl = "angle" if has_nvidia else None
    supports_3d_shaders = bool(has_nvidia and vram_f >= 4.0)
    supports_local_generative = bool(has_nvidia and vram_f >= 12.0)

    if tier == "high":
        clip_intel_workers = max(4, min(6, cores // 3))
    elif tier == "medium":
        clip_intel_workers = max(3, min(4, cores // 2))
    else:
        clip_intel_workers = 2

    # Concurrent video render workers (feeds multiple parallel NVENC GPU encode streams without RAM pressure!)
    if nvenc_available and vram_f >= 22.0 and ram_gb >= 32.0 and cores >= 16:
        batch_render_workers = 4
    elif nvenc_available and vram_f >= 12.0 and ram_gb >= 24.0 and cores >= 12:
        batch_render_workers = 3
    elif nvenc_available and vram_f >= 6.0 and ram_gb >= 14.0 and cores >= 8:
        batch_render_workers = 2
    elif (not nvenc_available) and ram_gb >= 24.0 and cores >= 12:
        batch_render_workers = 2
    else:
        batch_render_workers = 1

    if ollama_status is None:
        ol_installed, ol_running, ol_models = detect_ollama_status()
    else:
        ol_installed, ol_running, ol_models = ollama_status

    override_model = local_llm_override if local_llm_override is not None else getattr(settings, "local_llm_model", "auto")
    rec_llm, act_llm, act_vlm = select_best_local_models(
        vram_f if has_nvidia else None,
        list(ol_models),
        preferred_override=override_model,
    )

    if onnx_caps is None:
        ort_providers, ort_gpu, matte_backend = detect_onnx_runtime_capabilities()
    else:
        ort_providers, ort_gpu, matte_backend = onnx_caps

    if has_nvidia and act_llm and vram_f >= 22.0:
        creative_mode: CreativeEngineMode = "workstation_max"
    elif has_nvidia and act_llm and getattr(settings, "local_llm_enabled", True):
        creative_mode = "hybrid_local_gpu"
    else:
        creative_mode = "cloud_only"

    return HardwareProfile(
        cpu_count=cores,
        total_ram_gb=ram_gb,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        nvenc_available=nvenc_available,
        cuda_available=cuda_available,
        video_encoder=video_encoder,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        whisper_cpu_threads=whisper_cpu_threads,
        remotion_concurrency=remotion_concurrency,
        remotion_gl=remotion_gl,
        clip_intel_workers=clip_intel_workers,
        performance_tier=tier,
        gpu_tier=gpu_tier,
        vram_mode=vram_mode,
        ollama_installed=ol_installed,
        ollama_running=ol_running,
        ollama_models=tuple(ol_models),
        recommended_local_llm=rec_llm,
        active_local_llm=act_llm,
        active_local_vision_llm=act_vlm,
        local_llm_context_len=local_ctx,
        onnx_providers=tuple(ort_providers),
        onnx_gpu_available=ort_gpu,
        matting_backend=matte_backend,
        supports_3d_shaders=supports_3d_shaders,
        supports_local_generative=supports_local_generative,
        creative_engine_mode=creative_mode,
        batch_render_workers=batch_render_workers,
    )


def run_hardware_auto_setup(
    *,
    storage_root: Path | None = None,
    start_ollama: bool = True,
) -> dict[str, Any]:
    """Auto-detect this host's hardware, wake local Ollama if installed, and persist optimal tuning config."""
    import time
    from app.config import get_settings

    settings = get_settings()
    root = (storage_root or settings.storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)

    actions_taken: list[str] = []
    recommendations: list[str] = []

    reset_hardware_profile_cache()
    hw = get_hardware_profile()

    # If Ollama is installed but daemon is asleep, start it quietly in the background
    if start_ollama and hw.ollama_installed and not hw.ollama_running:
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            subprocess.Popen(
                ["ollama", "serve"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            for _ in range(8):
                time.sleep(0.4)
                _, running, _ = detect_ollama_status()
                if running:
                    actions_taken.append("Started local Ollama GPU daemon automatically")
                    break
            reset_hardware_profile_cache()
            hw = get_hardware_profile()
        except Exception:  # noqa: BLE001
            pass

    if hw.gpu_vendor == "nvidia":
        actions_taken.append(
            f"Configured {hw.gpu_name} ({hw.gpu_vram_gb} GB VRAM) -> tier '{hw.gpu_tier}', "
            f"VRAM mode '{hw.vram_mode}', encoder '{hw.video_encoder}', Whisper '{hw.whisper_device}/{hw.whisper_compute_type}'"
        )
        if hw.active_local_llm:
            actions_taken.append(
                f"Auto-selected local GPU LLM '{hw.active_local_llm}' (ctx={hw.local_llm_context_len})"
                + (f" + Vision '{hw.active_local_vision_llm}'" if hw.active_local_vision_llm else "")
            )
        elif hw.ollama_installed and hw.recommended_local_llm:
            recommendations.append(
                f"Run `ollama pull {hw.recommended_local_llm}` to unlock $0 local GPU creative refinement & coding."
            )
        elif not hw.ollama_installed and hw.recommended_local_llm:
            recommendations.append(
                f"Install Ollama and pull `{hw.recommended_local_llm}` to enable hybrid local GPU creative direction."
            )

        if not hw.onnx_gpu_available:
            recommendations.append(
                "Optional: install `onnxruntime-gpu` + drop `birefnet-lite.onnx` in `backend/app/assets/matting/` "
                "for 30fps CUDA hair-level neural subject matting."
            )
    else:
        actions_taken.append(
            f"Configured CPU workstation ({hw.cpu_count} threads, {hw.total_ram_gb} GB RAM) -> "
            f"multi-core libx264, Whisper CPU int8, Remotion concurrency={hw.remotion_concurrency}"
        )

    config_payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw.to_dict(),
        "actions_taken": actions_taken,
        "recommendations": recommendations,
    }
    config_file = root / "hardware_auto_config.json"
    try:
        config_file.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    except OSError:
        pass
    return config_payload


@lru_cache(maxsize=1)
def get_available_cuvid_decoders() -> frozenset[str]:
    """Return the set of NVIDIA `*_cuvid` decoders supported by the installed FFmpeg binary."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-decoders"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return frozenset()
        found: set[str] = set()
        for line in (proc.stdout or "").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].endswith("_cuvid"):
                found.add(parts[1])
        return frozenset(found)
    except Exception:  # noqa: BLE001
        return frozenset()


_CODEC_TO_CUVID: dict[str, str] = {
    "hevc": "hevc_cuvid",
    "h264": "h264_cuvid",
    "av1": "av1_cuvid",
    "vp9": "vp9_cuvid",
    "vp8": "vp8_cuvid",
    "mpeg4": "mpeg4_cuvid",
    "mpeg2video": "mpeg2_cuvid",
    "mjpeg": "mjpeg_cuvid",
}


def get_cuvid_decoder(
    video_codec: str | None,
    pix_fmt: str | None = None,
    *,
    profile: HardwareProfile | None = None,
) -> str | None:
    """Return the NVIDIA NVDEC `*_cuvid` decoder name if supported for this codec/pixel format, else None."""
    if not video_codec:
        return None
    hw = profile or get_hardware_profile()
    if not (hw.gpu_vendor == "nvidia" and hw.nvenc_available):
        return None

    codec = video_codec.strip().lower()
    cuvid = _CODEC_TO_CUVID.get(codec)
    if not cuvid or cuvid not in get_available_cuvid_decoders():
        return None

    pf = (pix_fmt or "").strip().lower()
    # NVDEC H.264 hardware decoder supports 8-bit 4:2:0 only (skip Hi10P / 4:2:2 / 4:4:4)
    if codec == "h264" and any(tok in pf for tok in ("10", "12", "422", "444")):
        return None
    # NVDEC HEVC/AV1/VP9 supports 8-bit and 10-bit 4:2:0 (skip 4:2:2)
    if "422" in pf:
        return None
    return cuvid


@lru_cache(maxsize=1)
def get_hardware_profile() -> HardwareProfile:
    """Return the cached hardware profile for the current host machine."""
    return compute_hardware_profile()


def reset_hardware_profile_cache() -> None:
    get_hardware_profile.cache_clear()
    get_available_cuvid_decoders.cache_clear()


def build_h264_encoder_args(
    *,
    quality: EncoderQuality = "veryfast",
    crf: int = 21,
    bitrate: str | None = None,
    maxrate: str | None = None,
    bufsize: str | None = None,
    long_edge: int = 1920,
    force_cpu: bool = False,
    include_pix_fmt: bool = True,
    profile: HardwareProfile | None = None,
) -> list[str]:
    """Build H.264 FFmpeg encoder args tailored to this host (`h264_nvenc` on NVIDIA GPUs, multi-core `libx264` on CPU).

    Automatically falls back to `libx264` if `force_cpu=True` or if `long_edge > 4096` (NVENC H.264 max dimension).
    """
    hw = profile or get_hardware_profile()
    use_nvenc = (not force_cpu) and hw.video_encoder == "h264_nvenc" and 256 <= long_edge <= 4096

    if use_nvenc:
        nv_preset_map: dict[EncoderQuality, str] = {
            "ultrafast": "p1",
            "superfast": "p2",
            "veryfast": "p4",
            "balanced": "p4",
            "high": "p5",
        }
        nv_preset = nv_preset_map.get(quality, "p4")
        args = ["-c:v", "h264_nvenc", "-preset", nv_preset, "-tune", "hq"]
        if bitrate:
            args.extend(["-rc", "vbr", "-b:v", bitrate])
        else:
            # Constant-quality VBR (`-cq`) mirrors x264 `-crf` closely on NVIDIA Turing/Ampere/Ada/Blackwell
            args.extend(["-rc", "vbr", "-cq", str(int(crf)), "-b:v", "0"])
        if maxrate:
            args.extend(["-maxrate", maxrate])
        if bufsize:
            args.extend(["-bufsize", bufsize])
        threads = hw.ffmpeg_threads_for_resolution(long_edge, using_nvenc=True)
        args.extend(["-threads", str(threads)])
    else:
        x264_preset_map: dict[EncoderQuality, str] = {
            "ultrafast": "ultrafast",
            "superfast": "superfast",
            "veryfast": "veryfast",
            "balanced": "veryfast",
            "high": "medium",
        }
        x264_preset = x264_preset_map.get(quality, "veryfast")
        args = ["-c:v", "libx264", "-preset", x264_preset]
        if bitrate:
            args.extend(["-b:v", bitrate])
        else:
            args.extend(["-crf", str(int(crf))])
        if maxrate:
            args.extend(["-maxrate", maxrate])
        if bufsize:
            args.extend(["-bufsize", bufsize])
        threads = hw.ffmpeg_threads_for_resolution(long_edge, using_nvenc=False)
        args.extend(["-threads", str(threads)])

    if include_pix_fmt:
        args.extend(["-pix_fmt", "yuv420p"])
    return args
