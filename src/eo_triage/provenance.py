# Copied from basal-omni-inference-opt src/basal_opt/common/provenance.py (commit e292235), Apache-2.0.  # noqa: E501
"""Run provenance helpers: portable command lines, git revision and file digests."""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

_HASH_BLOCK_BYTES = 1024 * 1024


def portable(text: str) -> str:
    """Replace the home folder with ``~`` so recorded paths do not leak the user name."""
    home = os.path.expanduser("~")
    if home in {"", "/", "~"}:
        return text
    return text.replace(home + "/", "~/").replace(home, "~")


def command_line(argv: Sequence[str] | None = None) -> str:
    """Reproduction command: the interpreter plus ``argv`` (default ``sys.argv``), home-relative."""
    args = list(sys.argv if argv is None else argv)
    return portable(shlex.join([sys.executable, *args]))


def git_commit(repo: Path) -> str:
    """``git rev-parse HEAD`` for ``repo``, suffixed with ``-dirty`` when the tree has changes."""
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return f"{head}-dirty" if status.strip() else head


def read_committed(path: Path) -> bytes:
    """Read the exact tracked file once and verify its bytes against the blob at HEAD."""
    try:
        root = Path(
            subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).rstrip("\n")
        )
        resolved = path.resolve()
        relative = resolved.relative_to(root).as_posix()
        git = ["git", "-C", str(root)]
        subprocess.run(
            [*git, "ls-files", "--error-unmatch", "--", f":(literal){relative}"],
            capture_output=True,
            check=True,
        )
        head = subprocess.run(
            [*git, "rev-parse", "--verify", f"HEAD:{relative}"], capture_output=True, check=True
        ).stdout.strip()
        contents = resolved.read_bytes()
        # Hash the bytes being consumed, without reopening the file or applying worktree filters.
        actual = subprocess.run(
            [*git, "hash-object", "--stdin"], input=contents, capture_output=True, check=True
        ).stdout.strip()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"{path} must be committed and unmodified") from exc
    if actual != head:
        raise SystemExit(f"{path} must be committed and unmodified")
    return contents


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, streamed in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()
