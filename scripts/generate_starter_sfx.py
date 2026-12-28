#!/usr/bin/env python3
"""Generate royalty-free procedural starter SFX and music bed into storage/sfx_music/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.services.audio_mixer import ensure_starter_sfx_library  # noqa: E402


def main() -> int:
    catalog = ensure_starter_sfx_library(ROOT / "storage" / "sfx_music")
    print(f"Generated/verified {len(catalog)} starter audio assets:")
    for key, path in sorted(catalog.items()):
        print(f"  - {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
