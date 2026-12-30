from __future__ import annotations

import hashlib


def norm_addr(s: str) -> str:
    return (s or "").strip().lower()


def stable_id(prefix: str, value: str) -> str:
    return prefix + hashlib.blake2b(value.encode(), digest_size=8).hexdigest()
