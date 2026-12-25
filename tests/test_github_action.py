from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from glbdiff import action
from tests.glb_builder import GltfSceneBuilder

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit(repo: Path) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    return _git(repo, "rev-parse", "HEAD")


def _scene(triangles: int = 1, size: float = 1.0) -> GltfSceneBuilder:
    b = GltfSceneBuilder()
    points = [(0.0, 0.0, 0.0), (size, 0.0, 0.0), (0.0, size, 0.0)]
    b.add_node("N", b.add_mesh("M", points, [0, 1, 2] * triangles), add_to_scene=True)
    return b


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GITHUB_SHA", "GITHUB_EVENT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    monkeypatch.chdir(root)
    return root


def _event(repo: Path, monkeypatch: pytest.MonkeyPatch, event: dict[str, Any]) -> None:
    path = repo.parent / "event.json"
    path.write_text(json.dumps(event), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))


def _summary(repo: Path) -> str:
    return (repo.parent / "summary.md").read_text(encoding="utf-8")


def test_push_reports_every_kind_of_change(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = repo / "models"
    for name in ("same", "edited", "gone", "moved"):
        _scene(size=float(len(name))).write_glb(models / f"{name}.glb")
    for name, size in (("bin_only", 1.0), ("untouched", 2.0)):
        _scene(size=size).write_gltf_external(models / f"{name}.gltf", f"{name}.bin")
    before = _commit(repo)
    _event(repo, monkeypatch, {"before": before})
    _scene(5).write_glb(models / "edited.glb")
    _scene(3).write_glb(models / "nëw file.glb")
    (models / "gone.glb").unlink()
    (models / "moved.glb").rename(repo / "moved here.GLB")
    data = bytearray((models / "bin_only.bin").read_bytes())
    data[12:16] = b"\0\0\0\x3f"
    (models / "bin_only.bin").write_bytes(data)
    _commit(repo)

    assert action.changed_models(before) == [
        ("models/bin_only.gltf", "models/bin_only.gltf", "models/bin_only.gltf"),
        ("models/edited.glb", "models/edited.glb", "models/edited.glb"),
        ("models/gone.glb", "models/gone.glb", None),
        ("models/nëw file.glb", None, "models/nëw file.glb"),
        ("moved here.GLB", "models/moved.glb", "moved here.GLB"),
    ]
    monkeypatch.setenv("GLBDIFF_MAX_TRI_PCT", "50")
    assert action.main() == 1
    text = _summary(repo)
    assert "5 models changed, 1 failed" in text
    assert "| `models/edited.glb` | **Failed** | 1 → 5 (+400.0%) |" in text
    # A new file has nothing to grow from, but absolute caps still apply.
    assert "| `models/nëw file.glb` (new) | Passed |" in text
    monkeypatch.setenv("GLBDIFF_MAX_TRI_PCT", "")
    monkeypatch.setenv("GLBDIFF_MAX_TRIS", "2")
    assert action.main() == 1
    assert "| `models/nëw file.glb` (new) | **Failed** |" in _summary(repo)


def test_pull_request_ignores_changes_made_on_the_base_branch(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scene(1).write_glb(repo / "a.glb")
    _scene(1).write_glb(repo / "b.glb")
    old_base = _commit(repo)
    _git(repo, "switch", "-q", "-c", "topic")
    _scene(2).write_glb(repo / "a.glb")
    topic = _commit(repo)
    _git(repo, "switch", "-q", "main")
    _scene(9).write_glb(repo / "b.glb")
    base = _commit(repo)
    _git(repo, "merge", "-q", "--no-ff", "-m", "m", "topic")
    merge = _git(repo, "rev-parse", "HEAD")

    # GitHub's test merge, with an event that is older than the base branch.
    event = {"pull_request": {"number": 7, "base": {"sha": old_base}}}
    monkeypatch.setenv("GITHUB_SHA", merge)
    assert action._find_base(event) == base
    assert [m[0] for m in action.changed_models(base)] == ["a.glb"]

    # The pull request's own head checked out instead.
    _git(repo, "checkout", "-q", topic)
    event["pull_request"]["base"]["sha"] = base
    assert action._find_base(event) == old_base


def test_shallow_checkout_fetches_the_base(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _scene(1).write_glb(repo / "a.glb")
    before = _commit(repo)
    _scene(2).write_glb(repo / "a.glb")
    _commit(repo)
    clone = repo.parent / "clone"
    _git(repo.parent, "clone", "-q", "--depth=1", repo.as_uri(), str(clone))
    monkeypatch.chdir(clone)
    _event(repo, monkeypatch, {"before": before})
    assert action.main() == 0
    assert "1 → 2 (+100.0%)" in _summary(repo)

    _event(repo, monkeypatch, {"before": "1" * 40})
    assert action.main() == 2


def test_first_push_and_no_models(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "readme.txt").write_text("x", encoding="utf-8")
    _commit(repo)
    _event(repo, monkeypatch, {"before": "0" * 40})
    assert action.main() == 0
    assert "No 3D models changed" in _summary(repo)


def test_broken_model_is_an_error_and_others_are_still_checked(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _commit(repo)
    (repo / "bad.glb").write_bytes(b"nope")
    _scene().write_glb(repo / "good.glb")
    _commit(repo)
    _event(repo, monkeypatch, {"before": before})
    assert action.main() == 2
    text = _summary(repo)
    assert "`bad.glb` | **Error**" in text and "`good.glb` (new) | Passed" in text


@pytest.mark.parametrize(
    ("name", "value"),
    [("MAX_TRIS", "many"), ("MAX_TRI_PCT", "nan"), ("COMMENT", "yes"), ("PROFILE", "x"),
     ("BASE", "--output=x")],
)
def test_invalid_inputs_fail(
    repo: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    _commit(repo)
    monkeypatch.setenv(f"GLBDIFF_{name}", value)
    assert action.main() == 2
    assert not (repo / "x").exists()


def _fake_api(monkeypatch: pytest.MonkeyPatch, comments: list[dict[str, Any]]) -> list[tuple]:
    calls: list[tuple] = []

    def api(method: str, path: str, token: str, payload: dict[str, Any] | None = None) -> Any:
        calls.append((method, path.split("?")[0]))
        return comments if method == "GET" else {}

    monkeypatch.setattr(action, "_api", api)
    monkeypatch.setenv("GLBDIFF_TOKEN", "t")
    return calls


def test_comment_is_created_once_then_updated(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = {"pull_request": {"number": 7}}
    issue = "/repos/o/r/issues/7/comments"
    # Someone quoting the marker must not get their comment overwritten.
    human = {"id": 1, "body": action.MARKER, "user": {"type": "User"}}
    calls = _fake_api(monkeypatch, [human])
    action.post_comment(event, "text", True)
    assert calls == [("GET", issue), ("POST", issue)]

    bot = {"id": 2, "body": action.MARKER + "\nold", "user": {"type": "Bot"}}
    calls = _fake_api(monkeypatch, [human, bot])
    action.post_comment(event, "text", False)
    assert calls == [("GET", issue), ("PATCH", "/repos/o/r/issues/comments/2")]

    calls = _fake_api(monkeypatch, [human])
    action.post_comment(event, "text", False)
    assert calls == [("GET", issue)]


def test_read_only_token_only_warns(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def denied(*_args: object, **_kwargs: object) -> None:
        raise action.urllib.error.HTTPError("u", 403, "Forbidden", None, None)  # type: ignore[arg-type]

    monkeypatch.setenv("GLBDIFF_TOKEN", "t")
    monkeypatch.setattr(action, "_api", denied)
    action.post_comment({"pull_request": {"number": 7}}, "text", True)
    assert "::warning::" in capsys.readouterr().out


def test_report_is_bounded_and_names_stay_inert() -> None:
    evil = "a|b`\n```\n@everyone <img src=x>.glb"
    failed = action.ModelResult(evil, "error", problems=["boom\n```\n# heading"])
    big = [action.ModelResult(f"{i}.glb", "error", problems=["x" * 500]) for i in range(400)]
    text = action.render([*big, failed])
    assert len(text) < 65_000
    assert "more models are not listed" in text and "did not fit" in text

    text = action.render([failed])
    assert text.count("\n```") == 2
    assert not any(line.startswith(("# ", "@")) for line in text.splitlines())
    assert "\\|b" in text
