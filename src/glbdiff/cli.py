from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from glbdiff import __version__
from glbdiff.diff import diff_assets
from glbdiff.errors import (
    GitLfsPointerError,
    GitSourceError,
    GlbDiffError,
    MissingInRevisionError,
)
from glbdiff.gitsource import empty_baseline, load_asset, split_git_spec
from glbdiff.lfs import parse_lfs_pointer
from glbdiff.llm_client import generate_pr_summary
from glbdiff.models import AssetSummary
from glbdiff.parser import parse_asset
from glbdiff.policy import PolicyConfig, evaluate_policy
from glbdiff.report_html import generate_html_diff
from glbdiff.sanitize import clean_text


def _write_output(path_str: str, content: str, inputs: tuple[str, ...] = ()) -> None:
    out_path = Path(path_str)
    resolved = out_path.resolve()
    for input_path in inputs:
        if split_git_spec(input_path) is None and resolved == Path(input_path).resolve():
            raise GlbDiffError(
                f"Refusing to overwrite input asset '{input_path}' with report output"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")


def _add_assets(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "old", help="Baseline .glb/.gltf: a file, or a Git version like HEAD~1:models/hero.glb."
    )
    parser.add_argument(
        "new", help="Updated .glb/.gltf: a file, or a Git version like HEAD:models/hero.glb."
    )
    parser.add_argument(
        "--allow-new",
        action="store_true",
        help="If OLD is a Git version that lacks the file, treat NEW as a newly added asset.",
    )


def _load_pair(args: argparse.Namespace) -> tuple[AssetSummary, AssetSummary, bool]:
    """(old, new, is_new_file) for the commands that compare two assets."""
    new_asset = load_asset(args.new)
    try:
        return load_asset(args.old), new_asset, False
    except MissingInRevisionError as exc:
        if not args.allow_new:
            raise GitSourceError(f"{exc}. If it is a new asset, add --allow-new") from exc
        return empty_baseline(args.old, new_asset), new_asset, True


def _add_profile(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        choices=["strict", "default", "lenient"],
        default="default",
        help="Tolerance profile (default: default).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glbdiff",
        description="Zero-dependency semantic diff, CI budget gate, and 3D inspector for glTF 2.0.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. diff
    p_diff = sub.add_parser("diff", help="Show semantic diff between two .glb/.gltf assets.")
    _add_assets(p_diff)
    p_diff.add_argument(
        "--format",
        choices=["text", "markdown", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_diff.add_argument("-o", "--output", default=None, help="Optional output file path.")
    p_diff.add_argument(
        "--fail-on",
        choices=["never", "breaking", "warning", "any"],
        default="never",
        help="Exit 1 when findings/changes at or above this level exist "
        "(default: never, like a plain diff report).",
    )
    _add_profile(p_diff)

    # 2. check
    p_check = sub.add_parser("check", help="Evaluate CI budgets and breaking-change policy gate.")
    _add_assets(p_check)
    p_check.add_argument("--max-tri-pct", type=float, default=None, help="Max stored or drawn triangle increase %%.")
    p_check.add_argument("--max-size-pct", type=float, default=None, help="Max file size increase %%.")
    p_check.add_argument("--max-tris", type=int, default=None, help="Max absolute stored or drawn triangle count.")
    p_check.add_argument("--max-bytes", type=int, default=None, help="Max absolute file size bytes.")
    p_check.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Fail CI gate on WARNING diagnostics.",
    )
    p_check.add_argument(
        "--allow-breaking",
        action="store_true",
        help="Do not fail CI gate on BREAKING diagnostics.",
    )
    p_check.add_argument("--max-texture-bytes", type=int, default=None,
                         help="Max absolute embedded texture payload bytes.")
    p_check.add_argument("--max-vram-bytes", type=int, default=None,
                         help="Max absolute estimated texture VRAM bytes.")
    p_check.add_argument("--max-vertices", type=int, default=None,
                         help="Max absolute vertex count.")
    p_check.add_argument("--json", action="store_true", help="Print machine-readable JSON result.")
    _add_profile(p_check)

    # 3. textconv
    p_tc = sub.add_parser("textconv", help="Print canonical deterministic text summary for Git.")
    p_tc.add_argument("asset", help="Path to .glb/.gltf file.")

    # 4. git-setup
    p_git = sub.add_parser(
        "git-setup",
        help="Configure .gitattributes and git diff.glb.textconv in the current repo.",
    )
    p_git.add_argument(
        "--print-only",
        action="store_true",
        help="Print configuration snippet without modifying git files.",
    )

    # 5. html
    p_html = sub.add_parser(
        "html",
        help="Generate standalone dual-canvas 3D HTML diff inspector.",
    )
    _add_assets(p_html)
    p_html.add_argument("-o", "--output", required=True, help="Output HTML report path.")
    _add_profile(p_html)

    # 6. summary
    p_sum = sub.add_parser("summary", help="Generate Markdown PR review summary.")
    _add_assets(p_sum)
    p_sum.add_argument(
        "--provider",
        choices=["heuristic", "gemini", "openai", "ollama"],
        default="heuristic",
        help="Summary provider (default: heuristic).",
    )
    p_sum.add_argument("--model", default=None, help="Override provider model name.")
    p_sum.add_argument("-o", "--output", default=None, help="Optional output Markdown path.")
    _add_profile(p_sum)

    return parser


def _cmd_diff(args: argparse.Namespace) -> int:
    old_asset, new_asset, _ = _load_pair(args)
    report = diff_assets(old_asset, new_asset, profile=args.profile)

    if args.format == "json":
        rendered = json.dumps(report.to_dict(), indent=2, allow_nan=False)
    elif args.format == "markdown":
        rendered = report.to_markdown()
    else:
        rendered = report.to_terminal_text()

    if args.output:
        _write_output(args.output, rendered + "\n", inputs=(args.old, args.new))
    else:
        print(rendered)
    if args.fail_on == "breaking" and report.has_breaking:
        return 1
    if args.fail_on == "warning" and (report.has_breaking or report.has_warnings):
        return 1
    if args.fail_on == "any" and report.has_changes:
        return 1
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    policy = PolicyConfig(
        fail_on_breaking=not args.allow_breaking,
        fail_on_warning=args.fail_on_warning,
        max_tri_increase_pct=args.max_tri_pct,
        max_file_size_increase_pct=args.max_size_pct,
        max_triangles_abs=args.max_tris,
        max_file_size_bytes_abs=args.max_bytes,
        max_texture_bytes_abs=args.max_texture_bytes,
        max_texture_vram_bytes_abs=args.max_vram_bytes,
        max_vertices_abs=args.max_vertices,
    )
    old_asset, new_asset, is_new = _load_pair(args)
    if is_new:
        # Nothing to grow from: only the absolute caps can apply.
        policy.max_tri_increase_pct = None
        policy.max_file_size_increase_pct = None
    report = diff_assets(old_asset, new_asset, profile=args.profile)
    violations = evaluate_policy(report, policy)

    if args.json:
        payload = {
            "passed": len(violations) == 0,
            "violations": violations,
            "report": report.to_dict(),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(report.to_terminal_text())
        if violations:
            print("\nPolicy Check: FAILED")
            for v in violations:
                print(f"  - {clean_text(v)}")
        else:
            print("\nPolicy Check: PASSED")

    return 1 if violations else 0


def _cmd_textconv(args: argparse.Namespace) -> int:
    # Git hands textconv a lone temporary copy of a committed .gltf, without
    # its .bin or images. Never load those, so both sides of a git diff are
    # described the same way and a missing file cannot abort the diff.
    try:
        asset = parse_asset(args.asset, load_external=False)
    except GitLfsPointerError:
        # Failing here would abort the whole git diff, so show the pointer.
        pointer = parse_lfs_pointer(Path(args.asset).read_bytes())
        if pointer is None:
            raise
        sys.stdout.write(pointer.to_textconv())
        return 0
    sys.stdout.write(asset.to_textconv())
    return 0


def _cmd_git_setup(args: argparse.Namespace) -> int:
    attr_lines = ["*.glb diff=glb", "*.gltf diff=glb"]
    if args.print_only:
        print("# Add to .gitattributes:")
        for line in attr_lines:
            print(line)
        print("\n# Run in your repository:")
        print('git config diff.glb.textconv "glbdiff textconv"')
        return 0

    try:
        res = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as exc:
        print(f"Error running git: {clean_text(exc)}", file=sys.stderr)
        return 2

    if res.returncode != 0 or not res.stdout.strip():
        print("Error: current directory is not inside a git repository.", file=sys.stderr)
        return 2

    repo_root = Path(res.stdout.strip())
    gitattributes = repo_root / ".gitattributes"
    if gitattributes.is_symlink():
        print(
            "Error: .gitattributes is a symlink; refusing to write through it.",
            file=sys.stderr,
        )
        return 2
    existing_text = (
        gitattributes.read_text(encoding="utf-8") if gitattributes.exists() else ""
    )
    existing_lines = {ln.strip() for ln in existing_text.splitlines() if ln.strip()}
    to_add = [ln for ln in attr_lines if ln not in existing_lines]
    if to_add:
        prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
        new_text = existing_text + prefix + "\n".join(to_add) + "\n"
        gitattributes.write_text(new_text, encoding="utf-8")

    cfg = subprocess.run(
        ["git", "config", "diff.glb.textconv", "glbdiff textconv"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if cfg.returncode != 0:
        print(f"Error setting git config: {clean_text(cfg.stderr.strip())}", file=sys.stderr)
        return 2

    print(f"Configured {clean_text(gitattributes)} and git diff.glb.textconv='glbdiff textconv'.")
    return 0


def _cmd_html(args: argparse.Namespace) -> int:
    old_asset, new_asset, _ = _load_pair(args)
    report = diff_assets(old_asset, new_asset, profile=args.profile)
    html_doc = generate_html_diff(report)
    _write_output(args.output, html_doc, inputs=(args.old, args.new))
    print(f"Wrote 3D HTML diff report to {clean_text(args.output)}")
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    old_asset, new_asset, _ = _load_pair(args)
    report = diff_assets(old_asset, new_asset, profile=args.profile)
    md = generate_pr_summary(report, provider_name=args.provider, model=args.model)
    if args.output:
        _write_output(args.output, md + "\n", inputs=(args.old, args.new))
    else:
        print(md)
    return 0


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure) and isinstance(enc, str) and enc.lower() not in ("utf-8", "utf8"):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "diff":
            return _cmd_diff(args)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "textconv":
            return _cmd_textconv(args)
        if args.command == "git-setup":
            return _cmd_git_setup(args)
        if args.command == "html":
            return _cmd_html(args)
        if args.command == "summary":
            return _cmd_summary(args)
        parser.print_help()
        return 2
    except (GlbDiffError, OSError) as exc:
        print(f"Error: {clean_text(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
