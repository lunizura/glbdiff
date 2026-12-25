from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from glbdiff.cli import main
from glbdiff.diff import diff_assets
from glbdiff.parser import parse_asset
from tests.glb_builder import GltfSceneBuilder, make_png_bytes

SQUARE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.5, 0.5, 0.0)]
INDICES = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]
UVS = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)]
BASE: dict[str, Any] = {
    "positions": SQUARE,
    "indices": INDICES,
    "uvs": UVS,
    "normals": [(0.0, 0.0, 1.0)] * 5,
    "colors": [(1.0, 0.0, 0.0)] * 5,
    "weights": [(1.0, 0.0, 0.0, 0.0)] * 5,
    "morph_normals": [(0.0, 0.0, 0.0)] * 5,
}


def _floats(rows: list[tuple[float, ...]]) -> bytes:
    return b"".join(struct.pack(f"<{len(r)}f", *r) for r in rows)


def _square(path: Path, nodes: int = 1, **changes: Any) -> Path:
    data = {**BASE, **changes}
    b = GltfSceneBuilder()
    mesh = b.add_mesh("M", data["positions"], data["indices"], data["uvs"], data["normals"])
    prim = b.meshes[mesh]["primitives"][0]
    for name, key, kind in (("COLOR_0", "colors", "VEC3"), ("WEIGHTS_0", "weights", "VEC4")):
        prim["attributes"][name] = b.add_accessor(b.append_bytes(_floats(data[key])), 5126, 5, kind)
    prim["targets"] = [
        {"NORMAL": b.add_accessor(b.append_bytes(_floats(data["morph_normals"])), 5126, 5, "VEC3")}
    ]
    for i in range(nodes):
        b.add_node(f"N{i}", mesh, add_to_scene=True)
    return b.write_glb(path)


def _textconv(path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert main(["textconv", str(path)]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"positions": SQUARE[:4] + [(0.2, 0.7, 0.0)]}, "POSITION"),
        ({"uvs": UVS[::-1]}, "TEXCOORD_0"),
        ({"normals": [(0.0, 0.0, -1.0)] * 5}, "NORMAL"),
        ({"colors": [(0.0, 0.0, 1.0)] * 5}, "COLOR_0"),
        ({"weights": [(0.0, 1.0, 0.0, 0.0)] * 5}, "WEIGHTS_0"),
        ({"indices": INDICES[::-1]}, "INDICES"),
        ({"morph_normals": [(0.0, 1.0, 0.0)] * 5}, "morph 0 NORMAL"),
    ],
)
def test_same_count_edits_are_reported_and_visible_to_git(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], expected: str
) -> None:
    old = _square(tmp_path / "old.glb")
    new = _square(tmp_path / "new.glb", **changes)
    report = diff_assets(parse_asset(old), parse_asset(new))
    found = [f for f in report.findings if f.code == "MESH_DATA_CHANGED"]
    assert [f.severity for f in found] == ["INFO"]
    assert found[0].message.endswith(f"counts: {expected}.")
    assert report.modified_meshes == ["M"]
    assert main(["diff", str(old), str(new), "--fail-on", "warning", "--profile", "strict"]) == 1
    assert _textconv(old, capsys) != _textconv(new, capsys)


def test_identical_assets_still_report_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = _square(tmp_path / "old.glb"), _square(tmp_path / "new.glb")
    assert not diff_assets(parse_asset(old), parse_asset(new)).has_changes
    assert _textconv(old, capsys) == _textconv(new, capsys)


def test_interleaved_layout_hashes_every_vertex_and_ignores_layout(tmp_path: Path) -> None:
    count = 10_000
    positions = [(float(i % 100), float(i // 100), 0.0) for i in range(count)]
    uvs = [(0.0, 0.0)] * count

    def build(name: str, uv: list[tuple[float, float]], interleaved: bool) -> Path:
        b = GltfSceneBuilder()
        mesh = b.add_mesh(
            "M", positions, uvs=uv, normals=[(0.0, 1.0, 0.0)] * count, interleaved=interleaved
        )
        b.add_node("N", mesh, add_to_scene=True)
        return b.write_glb(tmp_path / name)

    base = parse_asset(build("base.glb", uvs, True))
    for edited in (1, 5001, count - 1):
        changed = list(uvs)
        changed[edited] = (0.5, 0.5)
        report = diff_assets(base, parse_asset(build("new.glb", changed, True)))
        assert "MESH_DATA_CHANGED" in {f.code for f in report.findings}
    packed = parse_asset(build("packed.glb", uvs, False))
    assert packed.meshes[0].data_hashes == base.meshes[0].data_hashes


def _rig(path: Path, edit: str = "") -> Path:
    b = GltfSceneBuilder()
    material = b.add_material("Mat")
    b.materials[0]["emissiveFactor"] = [1.0, 0.0, 0.0] if edit == "emissive" else [0.0] * 3
    mesh = b.add_mesh("M", SQUARE, INDICES, material_idx=material)
    left, right = b.add_node("Left"), b.add_node("Right")
    turned = (0.0, 0.0, 0.7071068, 0.7071068) if edit == "rotation" else (0.0, 0.0, 0.0, 1.0)
    b.add_node("Root", mesh, rotation=turned, children=[left, right], add_to_scene=True)
    b.add_skin("Skin", [right, left] if edit == "joint_order" else [left, right])
    clip_start = len(b.bin_buf)
    b.add_animation("Clip", left, 1.0)
    if edit == "keyframes":
        struct.pack_into("<4f", b.bin_buf, clip_start + 8, 1.0, 0.0, 0.0, 0.0)
    if edit == "bind_pose":
        view = b.buffer_views[b.accessors[b.skins[0]["inverseBindMatrices"]]["bufferView"]]
        struct.pack_into("<f", b.bin_buf, view["byteOffset"] + 48, 2.0)
    return b.write_glb(path)


@pytest.mark.parametrize(
    "edit", ["emissive", "rotation", "joint_order", "keyframes", "bind_pose"]
)
def test_textconv_shows_other_edits_the_diff_detects(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], edit: str
) -> None:
    old, new = _rig(tmp_path / "old.glb"), _rig(tmp_path / "new.glb", edit)
    assert diff_assets(parse_asset(old), parse_asset(new)).has_changes
    assert _textconv(old, capsys) != _textconv(new, capsys)


def test_textconv_shows_edits_past_the_row_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def build(name: str, uvs: list[tuple[float, float]]) -> Path:
        b = GltfSceneBuilder()
        for i in range(502):
            b.add_mesh(f"M{i:04}", SQUARE, uvs=uvs if i == 501 else UVS)
        return b.write_glb(tmp_path / name)

    old = _textconv(build("old.glb", UVS), capsys)
    assert "more meshes omitted, data=" in old
    assert old != _textconv(build("new.glb", UVS[::-1]), capsys)


def _external_scene(folder: Path, size: float) -> Path:
    b = GltfSceneBuilder()
    texture = b.add_embedded_texture("Tex", make_png_bytes())
    b.images[0] = {"name": "Tex", "uri": "tex.png"}
    (folder / "tex.png").write_bytes(make_png_bytes())
    mesh = b.add_mesh(
        "M", [(0.0, 0.0, 0.0), (size, 0.0, 0.0), (0.0, size, 0.0)], [0, 1, 2],
        material_idx=b.add_material("Mat", base_color_tex=texture), morph_targets=1,
    )
    joint = b.add_node("Joint", add_to_scene=True)
    b.add_node("N", mesh, skin_idx=b.add_skin("Skin", [joint]), add_to_scene=True)
    b.add_animation("Clip", joint, 1.0)
    return b.write_gltf_external(folder / "scene.gltf")


def test_textconv_does_not_need_external_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _external_scene(tmp_path, 2.0)
    with_files = _textconv(path, capsys)
    (tmp_path / "scene.bin").unlink()
    (tmp_path / "tex.png").unlink()
    # Same text either way, or git diff would invent changes.
    assert _textconv(path, capsys) == with_files
    assert "External buffer 'scene.bin' not loaded" in with_files
    assert "External image 'tex.png' not loaded" in with_files
    assert "max=(2.0000, 2.0000, 0.0000)" in with_files
    # Real comparisons must still refuse missing data.
    assert main(["diff", str(path), str(path)]) == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_real_git_diff_on_gltf_with_external_bin(tmp_path: Path) -> None:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        )

    if git("init", "-q").returncode != 0:
        pytest.skip("git init unavailable")
    src = (Path(__file__).parent.parent / "src").as_posix()
    driver = tmp_path / "driver.py"
    driver.write_text(
        f"import sys\nsys.path.insert(0, {src!r})\n"
        "from glbdiff.cli import main\nsys.exit(main(['textconv', sys.argv[1]]))\n",
        encoding="utf-8",
    )
    (tmp_path / ".gitattributes").write_text("*.gltf diff=glb\n", encoding="utf-8")
    command = f'"{Path(sys.executable).as_posix()}" "{driver.as_posix()}"'
    git("config", "diff.glb.textconv", command)
    _external_scene(tmp_path, 1.0)
    git("add", "-A")
    assert git("commit", "-q", "-m", "one").returncode == 0
    _external_scene(tmp_path, 2.0)
    result = git("--no-pager", "diff", "--", "scene.gltf")
    assert result.returncode == 0, result.stderr
    assert "+world_aabb: min=(0.0000, 0.0000, 0.0000) max=(2.0000" in result.stdout


def test_budgets_count_every_drawn_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one, many = _square(tmp_path / "one.glb"), _square(tmp_path / "many.glb", nodes=500)
    asset = parse_asset(many)
    assert (asset.total_triangles, asset.drawn_triangles) == (4, 2000)
    assert main(["check", str(one), str(many), "--max-tris", "1999"]) == 1
    assert "Drawn triangles 2000 exceeds" in capsys.readouterr().out
    assert main(["check", str(one), str(many), "--max-tris", "2000"]) == 0
    assert main(["check", str(one), str(many), "--max-tri-pct", "10"]) == 1
    spikes = [
        f.subject for f in diff_assets(parse_asset(one), asset).findings
        if f.code == "TRIANGLE_SPIKE"
    ]
    assert spikes == ["drawn_triangles"]


def test_drawn_triangles_handles_gpu_instances_and_unused_meshes(tmp_path: Path) -> None:
    b = GltfSceneBuilder()
    used = b.add_mesh("Used", SQUARE, INDICES)
    b.add_mesh("Unused", SQUARE, INDICES)
    offsets = b.add_accessor(b.append_bytes(bytes(12 * 7)), 5126, 7, "VEC3")
    node = b.add_node("N", used, add_to_scene=True)
    b.nodes[node]["extensions"] = {
        "EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": offsets}}
    }
    asset = parse_asset(b.write_glb(tmp_path / "a.glb"))
    assert (asset.total_triangles, asset.drawn_triangles) == (8, 28)
    assert json.loads(json.dumps(asset.to_dict()))["drawn_triangles"] == 28
