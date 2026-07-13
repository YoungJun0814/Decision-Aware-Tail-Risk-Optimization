"""Immutable file-snapshot hashing helpers for Track 2 datasets and runs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Mapping


def sha256_file(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_snapshot_manifest(
    paths: Iterable[Path],
    *,
    root: Path,
    provider: str,
    provider_version: str,
    query: Mapping[str, object],
    retrieved_at: str,
) -> dict[str, object]:
    root = Path(root).resolve()
    if not provider.strip() or not provider_version.strip() or not retrieved_at.strip():
        raise ValueError("provider, provider_version, and retrieved_at are required.")
    files = []
    for candidate in sorted((Path(path).resolve() for path in paths), key=str):
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Snapshot file is outside root: {candidate}") from exc
        files.append(
            {
                "path": relative.as_posix(),
                "bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    if not files:
        raise ValueError("At least one snapshot file is required.")
    return {
        "schema_version": "1.0.0",
        "provider": provider,
        "provider_version": provider_version,
        "query": dict(query),
        "retrieved_at": retrieved_at,
        "files": files,
    }


def verify_snapshot_manifest(manifest: Mapping[str, object], *, root: Path) -> None:
    root = Path(root).resolve()
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Snapshot manifest must contain a non-empty file list.")
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Snapshot file entries must be mappings.")
        path = (root / str(entry["path"])).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Snapshot path escapes root: {path}") from exc
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"Snapshot size mismatch: {entry['path']}")
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Snapshot hash mismatch: {entry['path']}")
