from __future__ import annotations


class GlbDiffError(Exception):
    """Base error for all glbdiff failures."""


class GlbParseError(GlbDiffError):
    """Raised on malformed, truncated, or unsafe .glb/.gltf files."""


class GitLfsPointerError(GlbParseError):
    """Raised when a file is a Git LFS pointer instead of the real content."""


class GitSourceError(GlbDiffError):
    """Raised when an asset cannot be read from a Git revision."""


class LfsNotDownloadedError(GitSourceError):
    """Raised when a revision's Git LFS content is not in the local cache."""


class MissingInRevisionError(GitSourceError):
    """Raised when a valid Git revision does not contain the file."""


class PolicyConfigError(GlbDiffError):
    """Raised on invalid CI budget threshold parameters."""


class LLMClientError(GlbDiffError):
    """Raised when a BYOK LLM provider request or response fails."""
