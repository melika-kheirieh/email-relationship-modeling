"""Corpus-scoped input path resolution shared by validators and runtime."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


def resolve_corpus_path(input_root: Path, eml_path: str) -> Path:
    """Resolve a manifest path and reject escapes from ``input_root/corpus``.

    The lexical checks catch malformed or portable traversal forms before the
    resolved containment check also accounts for symlink escapes.
    """
    if not isinstance(eml_path, str) or not eml_path:
        raise ValueError("eml_path must be a non-empty relative path under corpus/")

    portable = eml_path.replace("\\", "/")
    path = PurePosixPath(portable)
    if (
        path.is_absolute()
        or PureWindowsPath(eml_path).is_absolute()
        or not path.parts
        or path.parts[0] != "corpus"
    ):
        raise ValueError(
            f"eml_path {eml_path!r} must be a relative path beginning with corpus/"
        )
    if ".." in path.parts:
        raise ValueError(
            f"eml_path {eml_path!r} contains lexical traversal; use a path inside corpus/"
        )

    root = Path(input_root).resolve()
    corpus = (root / "corpus").resolve()
    candidate = (root / Path(*path.parts)).resolve()
    try:
        candidate.relative_to(corpus)
    except ValueError as exc:
        raise ValueError(
            f"eml_path {eml_path!r} resolves outside the allowed corpus directory "
            f"{corpus}; use a file under corpus/"
        ) from exc
    return candidate
