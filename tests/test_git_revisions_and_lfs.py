from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from glbdiff.cli import main
from glbdiff.gitsource import split_git_spec
from glbdiff.lfs import parse_lfs_pointer
from tests.glb_builder import GltfSceneBuilder, make_png_bytes

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
Capture = pytest.CaptureFixture[str]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )


def _commit(repo: Path) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "x")


def _scene(size: float, triangles: int = 1) -> GltfSceneBuilder:
    b = GltfSceneBuilder()
    texture = b.add_embedded_texture("Tex", make_png_bytes(int(size) * 8, 8))
    mesh = b.add_mesh(
        "M", [(0.0, 0.0, 0.0), (size, 0.0, 0.0), (0.0, size, 0.0)], [0, 1, 2] * triangles,
        material_idx=b.add_material("Mat", base_color_tex=texture),
    )
    b.add_node("N", mesh, add_to_scene=True)
    return b


def _write_gltf(folder: Path, size: float) -> None:
    b = _scene(size)
    b.images[0] = {"name": "Tex", "uri": "tex/a%20b.png"}
    (folder / "tex").mkdir(parents=True, exist_ok=True)
    (folder / "tex" / "a b.png").write_bytes(make_png_bytes(int(size) * 8, 8))
    b.write_gltf_external(folder / "s.gltf")


def _pointer(data: bytes) -> bytes:
    oid = hashlib.sha256(data).hexdigest()
    return (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n"
    ).encode()


def _cache(storage: Path, data: bytes) -> None:
    oid = hashlib.sha256(data).hexdigest()
    target = storage / "objects" / oid[:2] / oid[2:4] / oid
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    monkeypatch.chdir(root)
    return root


def _scale(capsys: Capture, *args: str) -> float:
    capsys.readouterr()
    assert main(["diff", *args, "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)["scale_ratio"]


@needs_git
def test_compare_revision_index_and_working_copy(repo: Path, capsys: Capture) -> None:
    path = repo / "models" / "hero.glb"
    for size in (1.0, 2.0):
        _scene(size).write_glb(path)
        _commit(repo)
    _scene(4.0).write_glb(path)
    _git(repo, "add", "-A")
    _scene(8.0).write_glb(path)
    old = "HEAD~1:models/hero.glb"
    assert _scale(capsys, old, "HEAD:models/hero.glb") == pytest.approx(2.0)
    assert _scale(capsys, old, ":models/hero.glb") == pytest.approx(4.0)
    assert _scale(capsys, old, "models/hero.glb") == pytest.approx(8.0)
    assert main(["html", old, "models/hero.glb", "-o", "r.html"]) == 0
    assert main(["summary", old, "models/hero.glb"]) == 0


@needs_git
def test_gltf_takes_external_files_from_the_same_revision(
    repo: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = repo / "models"
    for size in (1.0, 3.0):
        _write_gltf(folder, size)
        _commit(repo)
    capsys.readouterr()
    assert main(["diff", "HEAD~1:models/s.gltf", "models/s.gltf", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["scale_ratio"] == pytest.approx(3.0)
    assert report["old_asset"]["path"] == "HEAD~1:models/s.gltf"
    assert [report[k]["textures"][0]["width"] for k in ("old_asset", "new_asset")] == [8, 24]
    monkeypatch.chdir(folder)
    assert _scale(capsys, "HEAD~1:./s.gltf", "s.gltf") == pytest.approx(3.0)

    (folder / "scene.bin").unlink()
    monkeypatch.chdir(repo)
    _commit(repo)
    assert main(["diff", "HEAD:models/s.gltf", "HEAD~1:models/s.gltf", "--allow-new"]) == 2
    assert "External buffer 'scene.bin'" in capsys.readouterr().err


@needs_git
def test_new_file_needs_allow_new_and_keeps_absolute_caps(repo: Path, capsys: Capture) -> None:
    (repo / "readme.txt").write_text("x", encoding="utf-8")
    _commit(repo)
    _scene(1.0, triangles=10).write_glb(repo / "new.glb")
    pair = ["HEAD:new.glb", "new.glb"]
    assert main(["check", *pair]) == 2
    assert "add --allow-new" in capsys.readouterr().err
    percent = ["--max-tri-pct", "5", "--max-size-pct", "5"]
    assert main(["check", *pair, "--allow-new", *percent, "--max-tris", "10"]) == 0
    assert main(["check", *pair, "--allow-new", *percent, "--max-tris", "9"]) == 1
    for command in (["diff"], ["summary"], ["html", "-o", "r.html"]):
        assert main([command[0], *pair, "--allow-new", *command[1:]]) == 0
    # Only OLD may be missing.
    assert main(["check", "new.glb", "HEAD:new.glb", "--allow-new"]) == 2


@needs_git
def test_allow_new_does_not_hide_mistakes(
    repo: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scene(1.0).write_glb(repo / "models" / "hero.glb")
    _commit(repo)
    monkeypatch.chdir(repo / "models")
    for spec, expected in (
        ("nope:models/hero.glb", "revision 'nope' was not found"),
        ("HEAD:hero.glb", "use 'HEAD:./hero.glb'"),
        ("HEAD:models", "is not a file"),
        ("--output=x:hero.glb", "Invalid Git revision"),
    ):
        assert main(["check", "--allow-new", "--", spec, "hero.glb"]) == 2
        assert expected in capsys.readouterr().err


@needs_git
def test_outside_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.chdir(tmp_path)
    path = _scene(1.0).write_glb(tmp_path / "a.glb")
    assert main(["diff", "HEAD:a.glb", str(path)]) == 2
    assert "not inside a Git repository" in capsys.readouterr().err


def test_split_git_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert split_git_spec("HEAD:a/b.glb") == ("HEAD:", "a/b.glb")
    assert split_git_spec(":a.glb") == (":", "a.glb")
    assert split_git_spec(":2:a.glb") == (":2:", "a.glb")
    for plain in ("missing.glb", "C:\\models\\a.glb", "C:/models/a.glb", str(tmp_path / "a.glb")):
        assert split_git_spec(plain) is None


def test_undownloaded_lfs_file_is_explained(tmp_path: Path, capsys: Capture) -> None:
    good = _scene(1.0).write_glb(tmp_path / "good.glb")
    pointer = tmp_path / "hero.glb"
    pointer.write_bytes(_pointer(b"x" * 5000))
    assert main(["diff", str(pointer), str(good)]) == 2
    err = capsys.readouterr().err
    assert "Git LFS pointer" in err and "5000 bytes" in err and "git lfs pull" in err
    # git diff aborts when textconv fails, so it must succeed.
    assert main(["textconv", str(pointer)]) == 0
    out = capsys.readouterr().out
    assert "git-lfs-pointer" in out and "size: 5000" in out


@pytest.mark.parametrize("name", ["scene.bin", "tex/a b.png"])
def test_undownloaded_lfs_dependency_is_explained(
    tmp_path: Path, capsys: Capture, name: str
) -> None:
    _write_gltf(tmp_path, 1.0)
    (tmp_path / name).write_bytes(_pointer(b"x" * 5000))
    assert main(["diff", str(tmp_path / "s.gltf"), str(tmp_path / "s.gltf")]) == 2
    assert "Git LFS pointer" in capsys.readouterr().err


@needs_git
@pytest.mark.parametrize("custom_storage", [False, True])
def test_lfs_revision_uses_local_cache(
    repo: Path, capsys: Capture, custom_storage: bool
) -> None:
    old = _scene(1.0).build_glb_bytes()
    (repo / "hero.glb").write_bytes(_pointer(old))
    _commit(repo)
    _scene(2.0).write_glb(repo / "hero.glb")
    # An LFS file that is not downloaded is an error, never a "new" asset.
    assert main(["check", "HEAD:hero.glb", "hero.glb", "--allow-new"]) == 2
    assert "Run: git lfs fetch origin HEAD" in capsys.readouterr().err
    storage = repo / ".git" / "lfs"
    if custom_storage:
        storage = repo.parent / "shared"
        _git(repo, "config", "lfs.storage", storage.as_posix())
    _cache(storage, old)
    assert _scale(capsys, "HEAD:hero.glb", "hero.glb") == pytest.approx(2.0)


def test_only_real_pointers_match() -> None:
    pointer = _pointer(b"abc")
    assert parse_lfs_pointer(pointer) is not None
    assert parse_lfs_pointer(pointer.replace(b"\n", b"\r\n")) is not None
    for other in (b"", b"glTF", pointer[:60], pointer + b" " * 1024, b"x" + pointer):
        assert parse_lfs_pointer(other) is None
