"""Git LFS pointer recognition (https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_MAX_POINTER_BYTES = 1024
_OID = re.compile(rb"^oid sha256:([0-9a-f]{64})\r?$", re.MULTILINE)
_SIZE = re.compile(rb"^size (\d{1,19})\r?$", re.MULTILINE)


@dataclass(frozen=True)
class LfsPointer:
    oid: str
    size: int

    def to_textconv(self) -> str:
        return (
            "format: git-lfs-pointer (model not downloaded; run 'git lfs pull')\n"
            f"oid: sha256:{self.oid}\n"
            f"size: {self.size}\n"
        )


def parse_lfs_pointer(raw: bytes) -> LfsPointer | None:
    """The pointer in *raw*, or None when it is ordinary file content."""
    if len(raw) >= _MAX_POINTER_BYTES or not raw.startswith(_POINTER_PREFIX):
        return None
    oid, size = _OID.search(raw), _SIZE.search(raw)
    if oid is None or size is None:
        return None
    return LfsPointer(oid=oid.group(1).decode(), size=int(size.group(1)))
