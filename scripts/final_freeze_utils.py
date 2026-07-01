"""Utilities for final frozen Phase 19 evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest for a file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_git(args: list[str], cwd: Path = ROOT) -> str:
    """Run a git command and return stripped stdout."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        return result.stderr.strip()
    return result.stdout.strip()


def collect_git_state(root: Path = ROOT) -> Dict[str, Any]:
    """Collect lightweight git provenance for result manifests."""
    status = run_git(["status", "--short"], root)
    return {
        "branch": run_git(["branch", "--show-current"], root),
        "commit": run_git(["rev-parse", "HEAD"], root),
        "remote_origin": run_git(["remote", "get-url", "origin"], root),
        "is_dirty": bool(status),
        "status_short": status.splitlines(),
    }


def collect_python_env() -> Dict[str, Any]:
    """Collect minimal Python/runtime provenance."""
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
    }


def json_default(value: Any) -> Any:
    """JSON serializer for common scientific Python scalar/date objects."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    """Write stable, human-readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, default=json_default)
        handle.write("\n")

