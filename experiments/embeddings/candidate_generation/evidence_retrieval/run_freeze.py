#!/usr/bin/env python3
"""Write config.json and freeze_manifest.json. No scoring."""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT))

from src.freeze import write_amendment_record, write_config, write_freeze_manifest  # noqa: E402


if __name__ == "__main__":
    write_amendment_record()
    write_config()
    manifest = write_freeze_manifest()
    print("config_hash", manifest["config_hash"])
    for key, digest in manifest["hashes"].items():
        print(key, digest)
