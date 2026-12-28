#!/usr/bin/env python3
"""Verify local system dependencies and workspace readiness for AI Video Studio."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_version(cmd: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        output = (proc.stdout or proc.stderr or "").strip().splitlines()
        first_line = output[0] if output else "(no output)"
        return proc.returncode == 0, first_line
    except FileNotFoundError:
        return False, "NOT FOUND"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"ERROR: {exc}"


def parse_semver(text: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\.(\d+)", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def main() -> int:
    print("=== AI-Driven Automatic Video Editing Studio: Dependency Check ===")
    failures: list[str] = []

    # 1. Python >= 3.11
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    print(f"[{'OK' if py_ok else 'FAIL'}] Python: {py_ver} (requires >= 3.11)")
    if not py_ok:
        failures.append("Python >= 3.11 is required.")

    # 2. FFmpeg & FFprobe
    for binary in ("ffmpeg", "ffprobe"):
        ok, line = run_version([binary, "-version"])
        print(f"[{'OK' if ok else 'FAIL'}] {binary}: {line}")
        if not ok:
            failures.append(f"{binary} is missing from PATH.")

    # 3. Node >= 18 & npm
    node_ok, node_line = run_version(["node", "--version"])
    node_ver = parse_semver(node_line) if node_ok else None
    node_valid = bool(node_ok and node_ver and node_ver[0] >= 18)
    print(f"[{'OK' if node_valid else 'FAIL'}] Node.js: {node_line} (requires >= 18)")
    if not node_valid:
        failures.append("Node.js >= 18 is required.")

    npm_cmd = shutil.which("npm") or shutil.which("npm.cmd")
    if npm_cmd:
        npm_ok, npm_line = run_version([npm_cmd, "--version"])
    else:
        npm_ok, npm_line = False, "NOT FOUND"
    print(f"[{'OK' if npm_ok else 'FAIL'}] npm: {npm_line}")
    if not npm_ok:
        failures.append("npm is missing from PATH.")

    # 4. uv (recommended)
    uv_ok, uv_line = run_version(["uv", "--version"])
    print(f"[{'OK' if uv_ok else 'WARN'}] uv: {uv_line}")

    # 5. Workspace structure & env
    arch_ok = (ROOT / "ARCHITECTURE_RULES.md").is_file()
    env_example_ok = (ROOT / ".env.example").is_file()
    env_exists = (ROOT / ".env").is_file()
    print(f"[{'OK' if arch_ok else 'FAIL'}] ARCHITECTURE_RULES.md present")
    print(f"[{'OK' if env_example_ok else 'WARN'}] .env.example present")
    print(f"[{'OK' if env_exists else 'INFO'}] .env present: {env_exists} (copy .env.example -> .env to enable live AI keys)")
    if not arch_ok or (not env_example_ok and not env_exists):
        failures.append("Core repository files missing.")

    # 6. Storage directories
    for rel in ("storage/projects", "storage/local_stock", "storage/stock_cache", "storage/sfx_music", "storage/3d_assets"):
        p = ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
    print("[OK] Storage directories verified")

    # 7. AI key advisory
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    print(f"[INFO] GEMINI_API_KEY in current shell env: {'set' if has_gemini else 'not set (will read from .env or run mock mode)'}")

    if failures:
        print("\nDependency check FAILED:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nAll required system dependencies are healthy!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
