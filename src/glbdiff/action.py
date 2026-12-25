"""Entry point of the GitHub Action (see action.yml).

Finds the models changed by a pull request or push, checks each against its
base version, and reports in the job summary and one pull request comment.
Both sides are read from Git, never from the working tree, so a symlink in a
pull request cannot point the parser at other files on the runner.
"""

from __future__ import annotations

import json
import os
import posixpath
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from glbdiff.diff import diff_assets
from glbdiff.errors import (
    GitSourceError,
    GlbDiffError,
    LfsNotDownloadedError,
    MissingInRevisionError,
    PolicyConfigError,
)
from glbdiff.gitsource import empty_baseline, git, load_asset, read_blob
from glbdiff.models import AssetSummary, DiffReport
from glbdiff.parser import MAX_FILE_BYTES, relative_external_path
from glbdiff.policy import PolicyConfig, evaluate_policy
from glbdiff.sanitize import clean_text, md_code

MARKER = "<!-- glbdiff-action -->"
MAX_COMMENT_CHARS = 60_000  # GitHub rejects comments over 65,536.
MAX_TABLE_ROWS = 200
_MODEL_SUFFIXES = (".glb", ".gltf")


@dataclass
class ModelResult:
    path: str
    status: str  # "passed", "failed", "error" or "removed"
    report: DiffReport | None = None
    problems: list[str] = field(default_factory=list)
    is_new: bool = False


# --- Inputs ---------------------------------------------------------------


def _number(name: str, kind: type[int] | type[float]) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return kind(raw)
    except ValueError as exc:
        raise PolicyConfigError(f"Input {name[8:]} is not a valid number: '{raw}'") from exc


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw not in ("", "true", "false"):
        raise PolicyConfigError(f"Input {name[8:]} must be true or false")
    return raw == "true" if raw else default


def _policy_from_env() -> PolicyConfig:
    return PolicyConfig(
        fail_on_breaking=not _flag("GLBDIFF_ALLOW_BREAKING", False),
        fail_on_warning=_flag("GLBDIFF_FAIL_ON_WARNING", False),
        max_tri_increase_pct=_number("GLBDIFF_MAX_TRI_PCT", float),
        max_file_size_increase_pct=_number("GLBDIFF_MAX_SIZE_PCT", float),
        max_triangles_abs=_number("GLBDIFF_MAX_TRIS", int),
        max_file_size_bytes_abs=_number("GLBDIFF_MAX_BYTES", int),
        max_texture_bytes_abs=_number("GLBDIFF_MAX_TEXTURE_BYTES", int),
        max_texture_vram_bytes_abs=_number("GLBDIFF_MAX_VRAM_BYTES", int),
        max_vertices_abs=_number("GLBDIFF_MAX_VERTICES", int),
    )


def _read_event() -> dict[str, Any]:
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError):
        return {}
    return event if isinstance(event, dict) else {}


# --- Git ------------------------------------------------------------------


def _git_out(*args: str) -> bytes:
    result = git(*args)
    if result.returncode != 0:
        detail = clean_text(result.stderr.decode("utf-8", "replace").strip())
        raise GitSourceError(f"git {args[0]} failed: {detail}")
    return result.stdout


def _head_parents() -> list[str]:
    # The raw commit lists its parents even in a shallow clone.
    header = _git_out("cat-file", "commit", "HEAD").split(b"\n\n", 1)[0]
    return [
        line[7:].decode() for line in header.splitlines() if line.startswith(b"parent ")
    ]


def _have_commit(revision: str) -> bool:
    return git("rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}").returncode == 0


def _find_base(event: dict[str, Any]) -> str | None:
    """Commit to compare against, or None when there is nothing before HEAD."""
    explicit = os.environ.get("GLBDIFF_BASE", "").strip()
    if explicit.startswith("-"):
        raise PolicyConfigError("Input BASE is not a valid Git revision")
    parents = _head_parents()
    pull = event.get("pull_request")
    if explicit:
        base = explicit
    elif isinstance(pull, dict):
        if len(parents) == 2 and _git_out("rev-parse", "HEAD").decode().strip() == os.environ.get(
            "GITHUB_SHA"
        ):
            # GitHub's test merge: its first parent is the base branch, so
            # this is exactly what the pull request changes.
            base = parents[0]
        else:
            base = str(pull["base"]["sha"])
    else:
        before = str(event.get("before") or "")
        if before.strip("0"):
            base = before
        elif parents:
            base = parents[0]
        else:
            return None
    if not _have_commit(base):
        fetched = git("fetch", "--quiet", "--no-tags", "--depth=1", "origin", base)
        if fetched.returncode != 0:
            raise GitSourceError(
                f"Base commit '{base}' is not available. "
                "Set 'fetch-depth: 0' on actions/checkout"
            )
        if not _have_commit(base):
            base = "FETCH_HEAD"
    sha = _git_out("rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()
    if isinstance(pull, dict):
        # On a branch that is behind its base, ignore what others changed.
        merge_base = git("merge-base", sha, "HEAD")
        if merge_base.returncode == 0:
            return merge_base.stdout.decode().strip()
    return sha


def _external_paths(path: str) -> set[str]:
    """Repository paths of the buffers and images a committed .gltf uses."""
    try:
        doc = json.loads(read_blob("HEAD:", path, MAX_FILE_BYTES))
        entries = [*doc.get("buffers", []), *doc.get("images", [])]
        uris = [entry.get("uri") for entry in entries]
    except (GlbDiffError, ValueError, AttributeError, TypeError, RecursionError):
        return set()  # Broken or missing: reported if the file itself changed.
    found = set()
    for uri in uris:
        if isinstance(uri, str) and not uri.startswith("data:"):
            try:
                relative = relative_external_path(uri)
            except GlbDiffError:
                continue
            found.add(posixpath.join(posixpath.dirname(path), relative))
    return found


def changed_models(base: str) -> list[tuple[str, str | None, str | None]]:
    """(label, old path, new path) per changed model; None marks a missing side."""
    fields = _git_out(
        "diff", "--name-status", "-z", "--no-ext-diff", "--find-renames", base, "HEAD"
    ).decode("utf-8", "surrogateescape").split("\0")
    models: list[tuple[str, str | None, str | None]] = []
    others: set[str] = set()
    pos = 0
    while pos + 1 < len(fields):
        status = fields[pos][:1]
        old = new = fields[pos + 1]
        pos += 2
        if status in "RC":
            new = fields[pos]
            pos += 1
        if not new.lower().endswith(_MODEL_SUFFIXES):
            others.update((old, new))
            if status == "R" and old.lower().endswith(_MODEL_SUFFIXES):
                models.append((old, old, None))
        elif status == "D":
            models.append((old, old, None))
        elif status == "A" or not old.lower().endswith(_MODEL_SUFFIXES):
            models.append((new, None, new))
        else:
            models.append((new, old, new))
    if others:
        # A .gltf also changes when only its .bin or an image does.
        listed = {label for label, _old, _new in models}
        tree = _git_out("ls-tree", "-r", "-z", "--name-only", "--full-tree", "HEAD")
        for path in tree.decode("utf-8", "surrogateescape").split("\0"):
            if path.lower().endswith(".gltf") and path not in listed:
                if _external_paths(path) & others:
                    models.append((path, path, path))
    return sorted(models, key=lambda item: item[0])


def _load(revision: str, path: str) -> AssetSummary:
    spec = f"{revision}:{path}"
    try:
        return load_asset(spec)
    except LfsNotDownloadedError:
        # A .gltf keeps its data beside or below it.
        include = path
        if path.lower().endswith(".gltf"):
            folder = posixpath.dirname(path)
            include = f"{folder}/**" if folder else "*"
        commit = _git_out("rev-parse", revision).decode().strip()
        git("lfs", "fetch", "origin", commit, "--include", include, "--exclude", "")
        return load_asset(spec)


# --- Checking and reporting -------------------------------------------------


def check_model(
    label: str, old: str | None, new: str | None, base: str, policy: PolicyConfig, profile: str
) -> ModelResult:
    if new is None:
        return ModelResult(label, "removed")
    try:
        new_asset = _load("HEAD", new)
        old_asset = None
        if old is not None:
            try:
                old_asset = _load(base, old)
            except MissingInRevisionError:
                pass
        is_new = old_asset is None
        if old_asset is None:
            old_asset = empty_baseline(f"{base[:12]}:{new}", new_asset)
            # Nothing to grow from: only the absolute caps can apply.
            policy = replace(
                policy, max_tri_increase_pct=None, max_file_size_increase_pct=None
            )
        else:
            old_asset.path = f"{base[:12]}:{old}"
        report = diff_assets(old_asset, new_asset, profile=profile)
        problems = evaluate_policy(report, policy)
    except (GlbDiffError, OSError) as exc:
        return ModelResult(label, "error", problems=[str(exc)])
    return ModelResult(label, "failed" if problems else "passed", report, problems, is_new)


def _change(report: DiffReport, key: str) -> str:
    metric = report.metrics[key]
    if metric.old_val == metric.new_val:
        return f"{metric.new_val:,}"
    pct = "" if metric.pct_change is None else f" ({metric.pct_change:+.1f}%)"
    return f"{metric.old_val:,} → {metric.new_val:,}{pct}"


def render(results: list[ModelResult]) -> str:
    bad = sum(r.status in ("failed", "error") for r in results)
    if not results:
        return f"{MARKER}\n## glbdiff\n\nNo 3D models changed.\n"
    plural = "" if len(results) == 1 else "s"
    verdict = f"{bad} failed" if bad else "all passed"
    lines = [
        MARKER,
        f"## glbdiff: {len(results)} model{plural} changed, {verdict}",
        "",
        "| Model | Result | Triangles drawn | Size (bytes) | Findings |",
        "| --- | --- | --- | --- | --- |",
    ]
    names = {"passed": "Passed", "failed": "**Failed**", "error": "**Error**", "removed": "Removed"}
    for r in results[:MAX_TABLE_ROWS]:
        cells = ["–", "–", "–"]
        if r.report is not None:
            cells = [
                _change(r.report, "drawn_triangles"),
                _change(r.report, "file_size_bytes"),
                str(len(r.report.findings)),
            ]
        name = md_code(r.path).replace("|", "\\|") + (" (new)" if r.is_new else "")
        lines.append(f"| {name} | {names[r.status]} | {' | '.join(cells)} |")
    if len(results) > MAX_TABLE_ROWS:
        lines.append(f"\n{len(results) - MAX_TABLE_ROWS} more models are not listed.")
    text = "\n".join(lines) + "\n"

    # Problems first, so truncation never hides why the check failed.
    skipped = 0
    ordered = sorted(results, key=lambda r: r.status not in ("failed", "error"))
    for r in ordered:
        if r.report is None and not r.problems:
            continue
        # Model names come from the pull request. In a fenced block, where
        # clean_text() has removed newlines and backticks, they stay inert.
        body = [f"  - {clean_text(p)}" for p in r.problems]
        if r.report is not None:
            body += ["", r.report.to_terminal_text()] if body else [r.report.to_terminal_text()]
        section = "\n".join(["", f"### {md_code(r.path)}", "", "```text", *body, "```", ""])
        if len(text) + len(section) > MAX_COMMENT_CHARS:
            skipped += 1
            continue
        text += section
    if skipped:
        text += f"\nDetails of {skipped} model{'' if skipped == 1 else 's'} did not fit here.\n"
    return text


def _api(method: str, path: str, token: str, payload: dict[str, Any] | None = None) -> Any:
    root = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{root}{path}",
        method=method,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "glbdiff-action",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def post_comment(event: dict[str, Any], text: str, has_models: bool) -> None:
    """Create the pull request comment, or update the one from an earlier run."""
    token = os.environ.get("GLBDIFF_TOKEN", "")
    pull = event.get("pull_request")
    if not isinstance(pull, dict) or not token:
        return
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    issue = f"/repos/{repo}/issues/{int(pull['number'])}/comments"
    try:
        for page in range(1, 11):
            comments = _api("GET", f"{issue}?per_page=100&page={page}", token)
            for comment in comments:
                if (
                    str(comment.get("body") or "").startswith(MARKER)
                    and (comment.get("user") or {}).get("type") == "Bot"
                ):
                    _api(
                        "PATCH", f"/repos/{repo}/issues/comments/{int(comment['id'])}",
                        token, {"body": text},
                    )
                    return
            if len(comments) < 100:
                break
        if has_models:
            _api("POST", issue, token, {"body": text})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        # Pull requests from forks get a read-only token. The job summary
        # still has the report, and the result must not depend on this.
        print(
            f"::warning::glbdiff could not comment on the pull request ({clean_text(exc)}). "
            "The job needs 'pull-requests: write'; pull requests from forks never have it."
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        policy = _policy_from_env()
        comment = _flag("GLBDIFF_COMMENT", True)
        profile = os.environ.get("GLBDIFF_PROFILE", "").strip() or "default"
        if profile not in ("default", "strict"):
            raise PolicyConfigError("Input PROFILE must be default or strict")
        os.chdir(_git_out("rev-parse", "--show-toplevel").decode().rstrip("\r\n"))
        event = _read_event()
        base = _find_base(event)
        models = changed_models(base) if base else []
        results = [check_model(*m, base or "", policy, profile) for m in models]
    except (GlbDiffError, OSError) as exc:
        print(f"::error::glbdiff: {clean_text(exc)}")
        return 2

    text = render(results)
    print(text.replace(MARKER, "").strip())
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    if comment:
        post_comment(event, text, bool(results))
    for r in results:
        for problem in r.problems:
            print(f"::error::{clean_text(r.path)}: {clean_text(problem)}")
    if any(r.status == "error" for r in results):
        return 2
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
