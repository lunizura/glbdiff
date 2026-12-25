"""Load assets straight from Git, e.g. ``HEAD~1:models/hero.glb``."""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
from pathlib import Path

from glbdiff.errors import GitSourceError, LfsNotDownloadedError, MissingInRevisionError
from glbdiff.lfs import LfsPointer, parse_lfs_pointer
from glbdiff.models import AssetSummary
from glbdiff.parser import (
    MAX_EXTERNAL_BYTES,
    MAX_FILE_BYTES,
    parse_asset,
    parse_asset_bytes,
    relative_external_path,
)

# REV:path, :path (staged) or :N:path (merge stage), as in gitrevisions(7).
_GIT_SPEC = re.compile(r"(?P<prefix>:[0-3]:|[^:]*:)(?P<path>.+)", re.DOTALL)
_WINDOWS_DRIVE = re.compile(r"[A-Za-z]:[\\/]")


def split_git_spec(spec: str) -> tuple[str, str] | None:
    """("HEAD:", "a.glb") for a Git spec, or None for a plain file path.

    A file that exists on disk always wins over the Git reading.
    """
    try:
        if Path(spec).exists():
            return None
    except (OSError, ValueError):
        pass
    if _WINDOWS_DRIVE.match(spec):
        return None
    match = _GIT_SPEC.fullmatch(spec)
    if match is None:
        return None
    path = match["path"]
    return match["prefix"], path.replace("\\", "/") if os.name == "nt" else path


def git(*args: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(["git", *args], input=stdin, capture_output=True, check=False)
    except (OSError, ValueError) as exc:
        raise GitSourceError(f"Cannot run git: {exc}") from exc


def _git_text(*args: str) -> str | None:
    result = git(*args)
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", "replace").strip()


def _object_id(name: str) -> str | None:
    return _git_text("rev-parse", "--verify", "--quiet", name) or None


def _check_revision(prefix: str, spec: str) -> None:
    """Explain a failed lookup that is not simply a missing file."""
    if _git_text("rev-parse", "--git-dir") is None:
        raise GitSourceError(f"Cannot read '{spec}': not inside a Git repository")
    revision = prefix[:-1]
    if not prefix.startswith(":") and _object_id(f"{revision}^{{tree}}") is None:
        raise GitSourceError(
            f"Git revision '{revision}' was not found. "
            "In CI, check that the checkout fetched it (shallow clones often do not)"
        )


def read_blob(prefix: str, path: str, cap: int) -> bytes:
    """Contents of one committed file, with LFS pointers resolved."""
    spec = prefix + path
    oid = _object_id(spec)
    if oid is None:
        _check_revision(prefix, spec)
        if not path.startswith(("./", "../")) and _object_id(f"{prefix}./{path}"):
            raise GitSourceError(
                f"'{spec}' was not found: Git paths start at the repository root. "
                f"For a path relative to this folder use '{prefix}./{path}'"
            )
        raise MissingInRevisionError(f"'{spec}' does not exist in Git")
    # Prints "<oid> <type> <size>".
    info = git("cat-file", "--batch-check", stdin=oid.encode() + b"\n").stdout.split()
    if len(info) != 3 or info[1] != b"blob":
        raise GitSourceError(f"'{spec}' is not a file")
    size = int(info[2])
    if size > cap:
        raise GitSourceError(f"'{spec}' is {size} bytes, over the {cap}-byte cap")
    result = git("cat-file", "blob", oid)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise GitSourceError(f"Cannot read '{spec}' from Git: {detail}")
    pointer = parse_lfs_pointer(result.stdout)
    if pointer is None:
        return result.stdout
    return _read_lfs_object(pointer, spec, prefix, cap)


def _read_lfs_object(pointer: LfsPointer, spec: str, prefix: str, cap: int) -> bytes:
    """Read from the local LFS cache only; glbdiff never downloads."""
    if pointer.size > cap:
        raise GitSourceError(f"'{spec}' is {pointer.size} bytes, over the {cap}-byte cap")
    common = Path(os.path.abspath(_git_text("rev-parse", "--git-common-dir") or ".git"))
    storage = common / (_git_text("config", "--get", "lfs.storage") or "lfs")
    target = storage / "objects" / pointer.oid[:2] / pointer.oid[2:4] / pointer.oid
    try:
        data = target.read_bytes()
    except OSError:
        data = b""
    if len(data) != pointer.size:
        fetch = "git lfs fetch" if prefix.startswith(":") else f"git lfs fetch origin {prefix[:-1]}"
        raise LfsNotDownloadedError(
            f"'{spec}' is stored in Git LFS and has not been downloaded. Run: {fetch}"
        )
    return data


def load_asset(spec: str) -> AssetSummary:
    """Parse a file on disk or a Git spec such as ``main:models/hero.glb``.

    A .gltf read from Git takes its external buffers and images from the
    same revision. Raises MissingInRevisionError when the revision is valid
    but does not contain the file.
    """
    parts = split_git_spec(spec)
    if parts is None:
        return parse_asset(spec)
    prefix, path = parts
    if prefix.startswith("-"):
        raise GitSourceError(f"Invalid Git revision in '{spec}'")
    raw = read_blob(prefix, path, MAX_FILE_BYTES)

    def read_external(uri: str, limit: int | None, what: str) -> bytes:
        relative = relative_external_path(uri)
        # Plain concatenation keeps a leading "./", which Git needs.
        folder = posixpath.dirname(path)
        sibling = f"{folder}/{relative}" if folder else relative
        try:
            return read_blob(prefix, sibling, MAX_EXTERNAL_BYTES)
        except MissingInRevisionError as exc:
            raise GitSourceError(f"External {what} '{uri}' of '{spec}': {exc}") from exc

    return parse_asset_bytes(raw, spec, read_external=read_external)


def empty_baseline(spec: str, new: AssetSummary) -> AssetSummary:
    """Stand-in for the old side of an asset that is new in this change."""
    return AssetSummary(
        path=f"{spec} (new file)",
        container_format=new.container_format,
        file_size_bytes=0,
        generator=new.generator,
        extensions_used=[],
        node_count=0,
        mesh_count=0,
        total_primitives=0,
        total_vertices=0,
        total_triangles=0,
        total_texture_bytes=0,
        world_aabb=None,
        meshes=[],
        materials=[],
        textures=[],
        skins=[],
        animations=[],
    )
