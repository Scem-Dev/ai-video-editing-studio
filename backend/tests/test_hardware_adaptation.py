"""Tests for automatic host hardware adaptation (NVIDIA NVENC, CUDA Whisper, dynamic threads & concurrency)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.core import ffmpeg_utils, hardware_profile
from app.core.hardware_profile import (
    build_h264_encoder_args,
    compute_hardware_profile,
    get_hardware_profile,
)
from app.main import create_app


def test_hardware_profile_adapts_across_laptop_and_nvidia_workstation() -> None:
    laptop = compute_hardware_profile(
        cpu_count=4,
        total_ram_gb=8.0,
        nvidia_gpu=(None, None),
        nvenc_ok=False,
        cuda_ok=False,
    )
    assert laptop.performance_tier == "compact"
    assert laptop.video_encoder == "libx264"
    assert laptop.nvenc_available is False
    assert laptop.whisper_device == "cpu"
    assert laptop.whisper_compute_type == "int8"
    assert laptop.remotion_concurrency == 1
    assert laptop.remotion_gl is None
    assert laptop.clip_intel_workers == 2
    assert laptop.ffmpeg_threads_for_resolution(1920) == 2

    workstation = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4070", 12.0),
        nvenc_ok=True,
        cuda_ok=True,
    )
    assert workstation.performance_tier == "high"
    assert workstation.gpu_vendor == "nvidia"
    assert workstation.video_encoder == "h264_nvenc"
    assert workstation.nvenc_available is True
    assert workstation.whisper_device == "cuda"
    assert workstation.whisper_compute_type == "float16"
    assert workstation.remotion_concurrency == 8
    assert workstation.remotion_gl == "angle"
    assert workstation.clip_intel_workers == 5
    # High-RAM CPU fallback threads scale up cleanly when CPU encoding is needed
    assert workstation.ffmpeg_threads_for_resolution(1920, using_nvenc=False) == 14


def test_build_h264_encoder_args_switches_nvenc_and_guards_8k_and_cpu_override() -> None:
    rtx = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4080", 16.0),
        nvenc_ok=True,
        cuda_ok=True,
    )

    nv_args = build_h264_encoder_args(quality="veryfast", crf=20, maxrate="8000k", bufsize="16000k", long_edge=1920, profile=rtx)
    assert "h264_nvenc" in nv_args
    assert "-cq" in nv_args and "20" in nv_args
    assert "-maxrate" in nv_args and "8000k" in nv_args

    # 8K (> 4096px) exceeds H.264 NVENC dimension cap -> automatically falls back to multi-core libx264
    args_8k = build_h264_encoder_args(quality="veryfast", crf=20, long_edge=7680, profile=rtx)
    assert "libx264" in args_8k
    assert "h264_nvenc" not in args_8k

    # Explicit CPU mode override works even when NVIDIA GPU is present
    forced_cpu = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4080", 16.0),
        nvenc_ok=True,
        cuda_ok=True,
        encoder_mode="cpu",
    )
    assert forced_cpu.video_encoder == "libx264"
    assert forced_cpu.nvenc_available is False


def test_run_ffmpeg_adaptive_encode_falls_back_to_cpu_if_nvenc_fails(monkeypatch) -> None:
    rtx = compute_hardware_profile(
        cpu_count=12,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4060", 8.0),
        nvenc_ok=True,
        cuda_ok=True,
    )
    monkeypatch.setattr(hardware_profile, "get_hardware_profile", lambda: rtx)

    calls: list[list[str]] = []

    def _fake_run_ffmpeg(args: list[str], **_kwargs):
        calls.append(list(args))
        if "h264_nvenc" in args:
            raise ffmpeg_utils.FFmpegError("OpenEncodeSessionEx failed: incompatible client key")
        return subprocess.CompletedProcess(args=["ffmpeg", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg_utils, "run_ffmpeg", _fake_run_ffmpeg)

    res = ffmpeg_utils.run_ffmpeg_adaptive_encode(
        ["-y", "-i", "in.mp4"],
        ["out.mp4"],
        quality="veryfast",
        crf=21,
        long_edge=1920,
    )
    assert res.returncode == 0
    assert len(calls) == 2
    assert "h264_nvenc" in calls[0]
    assert "libx264" in calls[1]


def test_health_endpoint_reports_detected_hardware_profile() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "hardware" in body
    hw = body["hardware"]
    assert hw["cpu_count"] >= 1
    assert hw["total_ram_gb"] > 0
    assert hw["video_encoder"] in ("h264_nvenc", "libx264")
    assert hw["performance_tier"] in ("compact", "medium", "high")
    assert hw["remotion_concurrency"] >= 1
    assert hw["clip_intel_workers"] >= 2

    live = get_hardware_profile()
    assert live.video_encoder == hw["video_encoder"]


def test_cuvid_decoder_selection_and_hwaccel_flag(monkeypatch) -> None:
    rtx = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 3070 Ti", 8.0),
        nvenc_ok=True,
        cuda_ok=True,
    )
    cpu_only = compute_hardware_profile(
        cpu_count=8,
        total_ram_gb=16.0,
        nvidia_gpu=(None, None),
        nvenc_ok=False,
        cuda_ok=False,
    )
    monkeypatch.setattr(
        hardware_profile,
        "get_available_cuvid_decoders",
        lambda: frozenset({"hevc_cuvid", "h264_cuvid", "av1_cuvid"}),
    )

    assert hardware_profile.get_cuvid_decoder("hevc", "yuv420p10le", profile=rtx) == "hevc_cuvid"
    assert hardware_profile.get_cuvid_decoder("h264", "yuv420p", profile=rtx) == "h264_cuvid"
    # Hi10P H.264 is unsupported by NVDEC -> must return None
    assert hardware_profile.get_cuvid_decoder("h264", "yuv420p10le", profile=rtx) is None
    # 4:2:2 HEVC is unsupported by Ampere NVDEC -> must return None
    assert hardware_profile.get_cuvid_decoder("hevc", "yuv422p10le", profile=rtx) is None
    # Non-NVIDIA host -> None
    assert hardware_profile.get_cuvid_decoder("hevc", "yuv420p", profile=cpu_only) is None

    # run_ffmpeg_hwaccel uses `-hwaccel cuda` on NVIDIA hosts (avoiding broken Windows dxva2_vld)
    seen: list[list[str]] = []
    monkeypatch.setattr(hardware_profile, "get_hardware_profile", lambda: rtx)
    monkeypatch.setattr(
        ffmpeg_utils,
        "run_ffmpeg",
        lambda args, **_kw: (seen.append(list(args)) or subprocess.CompletedProcess(args, 0, "", "")),
    )
    ffmpeg_utils.run_ffmpeg_hwaccel(["-y", "-i", "in.mp4", "out.mp4"])
    assert seen[0][:2] == ["-hwaccel", "cuda"]


def test_generate_video_proxy_cuvid_rotated_portrait_and_fallback(tmp_path: Path, monkeypatch) -> None:
    from app.services.ingestion import generate_video_proxy

    # 1. Live end-to-end test: 1080p HEVC 10-bit coded landscape with 90-deg portrait displaymatrix -> 720x1280 proxy
    raw_base = tmp_path / "base_1080.mp4"
    src_rot = tmp_path / "portrait_rot90.mp4"
    proxy_out = tmp_path / "proxy_720.mp4"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=1920x1080:r=25:d=0.4",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p10le",
            str(raw_base),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-display_rotation:v:0",
            "90",
            "-i",
            str(raw_base),
            "-c",
            "copy",
            str(src_rot),
        ],
        check=True,
    )

    p_src = ffmpeg_utils.probe_media(src_rot)
    assert p_src.width == 1080 and p_src.height == 1920
    assert p_src.coded_width == 1920 and p_src.coded_height == 1080
    assert p_src.video_codec == "hevc"

    generate_video_proxy(src_rot, proxy_out, max_height=720)
    assert proxy_out.is_file() and proxy_out.stat().st_size > 1024
    p_out = ffmpeg_utils.probe_media(proxy_out)
    assert p_out.width == 720 and p_out.height == 1280
    assert p_out.coded_width == 720 and p_out.coded_height == 1280

    # 2. Fallback test: if CUVID `-resize` errors out, generate_video_proxy seamlessly falls back to scale filter
    proxy_fb = tmp_path / "proxy_720_fb.mp4"
    real_encode = ffmpeg_utils.run_ffmpeg_adaptive_encode
    calls: list[list[str]] = []

    def _fail_cuvid_then_fallback(prefix_args, suffix_args, **kwargs):
        calls.append(list(prefix_args))
        if "-resize" in prefix_args:
            raise ffmpeg_utils.FFmpegError("simulated cuvid resize failure")
        return real_encode(prefix_args, suffix_args, **kwargs)

    from app.services import ingestion

    monkeypatch.setattr(ingestion, "run_ffmpeg_adaptive_encode", _fail_cuvid_then_fallback)
    generate_video_proxy(src_rot, proxy_fb, max_height=720)
    assert proxy_fb.is_file() and proxy_fb.stat().st_size > 1024
    p_fb = ffmpeg_utils.probe_media(proxy_fb)
    assert p_fb.width == 720 and p_fb.height == 1280
    if hardware_profile.get_cuvid_decoder("hevc", p_src.pix_fmt):
        assert len(calls) == 2
        assert "-resize" in calls[0]
        assert "-resize" not in calls[1]


def test_dirty_rect_alpha_composite_and_batch_render_workers_scaling() -> None:
    import numpy as np
    from PIL import Image, ImageDraw
    from app.core.agency_styles import apply_agency_color_grade
    from app.core.render_primitives import alpha_composite_bgr_over_rgba

    # 1. Verify dirty-rect uint16 alpha composite matches float32 reference within +/-1 LSB
    rng = np.random.default_rng(42)
    base = rng.integers(20, 220, size=(360, 640, 3), dtype=np.uint8)
    ov_img = Image.new("RGBA", (640, 360), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov_img, "RGBA")
    draw.rounded_rectangle((120, 80, 480, 180), radius=16, fill=(240, 180, 30, 190))

    fast_out = alpha_composite_bgr_over_rgba(base, ov_img)
    ov = np.asarray(ov_img, dtype=np.uint8)
    alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
    ref_out = np.clip(base.astype(np.float32) * (1.0 - alpha) + ov[:, :, [2, 1, 0]].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    assert int(np.max(np.abs(fast_out.astype(np.int16) - ref_out.astype(np.int16)))) <= 1

    # Transparent overlay returns immediately with identical pixels
    empty_ov = Image.new("RGBA", (640, 360), (0, 0, 0, 0))
    assert np.array_equal(alpha_composite_bgr_over_rgba(base, empty_ov), base)

    # Color grade returns same shape/dtype cleanly
    graded = apply_agency_color_grade(base, strength=0.76)
    assert graded.shape == base.shape and graded.dtype == np.uint8

    # 2. Verify batch_render_workers scales cleanly by hardware tier
    laptop = compute_hardware_profile(cpu_count=4, total_ram_gb=8.0, nvidia_gpu=(None, None), nvenc_ok=False, cuda_ok=False)
    gpu8 = compute_hardware_profile(cpu_count=20, total_ram_gb=15.7, nvidia_gpu=("RTX 3070 Ti", 8.0), nvenc_ok=True, cuda_ok=True)
    gpu16 = compute_hardware_profile(cpu_count=16, total_ram_gb=32.0, nvidia_gpu=("RTX 4080", 16.0), nvenc_ok=True, cuda_ok=True)
    gpu24 = compute_hardware_profile(cpu_count=24, total_ram_gb=64.0, nvidia_gpu=("RTX 4090", 24.0), nvenc_ok=True, cuda_ok=True)
    assert laptop.batch_render_workers == 1
    assert gpu8.batch_render_workers == 2
    assert gpu16.batch_render_workers == 3
    assert gpu24.batch_render_workers == 4
