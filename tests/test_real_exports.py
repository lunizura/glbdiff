"""Behaviour first seen on models re-exported from Blender."""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path

import pytest

from glbdiff.diff import diff_assets
from glbdiff.models import DiffReport
from glbdiff.parser import parse_asset
from glbdiff.textures import _decode_png_gray, perceptual_hash
from tests.glb_builder import GltfSceneBuilder

QUAD = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
UVS = [(0.0, 0.0), (0.7, 0.0), (0.7, 1.0), (0.0, 1.0)]
FACES = [0, 1, 2, 0, 2, 3]


def _asset(
    path: Path,
    *,
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
    split: bool = False,
    flip_uv: bool = False,
    name: str = "Body",
    stride_pad: bool = False,
) -> Path:
    """A quad; *split* duplicates a vertex as exporters do at seams."""
    points, uvs, faces = list(QUAD), list(UVS), list(FACES)
    if split:
        points.append(points[0])
        uvs.append(uvs[0])
        faces[3] = 4
    if flip_uv:
        uvs = [(1 - u, v) for u, v in uvs]
    b = GltfSceneBuilder()
    mesh = b.add_mesh(name, points, faces, material_idx=b.add_material("Mat"))
    attributes = b.meshes[mesh]["primitives"][0]["attributes"]
    pad = b"\0" * 4 if stride_pad else b""
    normals = b"".join(struct.pack("<3f", *normal) + pad for _ in points)
    view = b.append_bytes(normals, byte_stride=16 if stride_pad else None)
    attributes["NORMAL"] = b.add_accessor(view, 5126, len(points), "VEC3")
    view = b.append_bytes(b"".join(struct.pack("<2f", *uv) for uv in uvs))
    attributes["TEXCOORD_0"] = b.add_accessor(view, 5126, len(points), "VEC2")
    b.add_node("Node", mesh, add_to_scene=True)
    return b.write_glb(path)


def _diff(tmp_path: Path, old: dict, new: dict) -> DiffReport:
    return diff_assets(
        parse_asset(_asset(tmp_path / "old.glb", **old)),
        parse_asset(_asset(tmp_path / "new.glb", **new)),
    )


def test_normal_rounding_is_not_a_change(tmp_path: Path) -> None:
    report = _diff(tmp_path, {}, {"normal": (0.0005, 0.0, 0.9999), "stride_pad": True})
    assert not report.has_changes


@pytest.mark.parametrize("normal", [(0.0, 0.0, -1.0), (0.05, 0.0, 0.9987), (float("nan"), 0, 1)])
def test_real_normal_edit_is_reported(tmp_path: Path, normal: tuple[float, float, float]) -> None:
    report = _diff(tmp_path, {}, {"normal": normal})
    assert [f.code for f in report.findings] == ["MESH_DATA_CHANGED"]
    assert "NORMAL" in report.findings[0].message


def test_vertex_split_alone_is_not_an_edit(tmp_path: Path) -> None:
    report = _diff(tmp_path, {}, {"split": True})
    assert report.findings == []
    assert report.modified_meshes == ["Body"]


def test_uv_edit_is_reported_despite_vertex_split(tmp_path: Path) -> None:
    report = _diff(tmp_path, {}, {"split": True, "flip_uv": True})
    assert [f.code for f in report.findings] == ["MESH_DATA_CHANGED"]
    assert report.findings[0].message.endswith("same triangle count: TEXCOORD_0.")


def test_rename_is_recognised_despite_vertex_split(tmp_path: Path) -> None:
    report = _diff(tmp_path, {}, {"split": True, "name": "Renamed"})
    codes = {f.code for f in report.findings}
    assert "MESH_RENAMED" in codes and "MESH_REMOVED" not in codes


def test_gltf_size_includes_external_files(tmp_path: Path) -> None:
    b = GltfSceneBuilder()
    b.add_node("N", b.add_mesh("M", QUAD, FACES), add_to_scene=True)
    path = tmp_path / "a.gltf"
    b.write_gltf_external(path, "a.bin")
    expected = path.stat().st_size + (tmp_path / "a.bin").stat().st_size
    assert parse_asset(path).file_size_bytes == expected


def _png(color_type: int, channels: int, depth: int, rows: list[bytes]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + b"\0\0\0\0"

    width = (len(rows[0]) - 1) // (channels * depth // 8)
    header = struct.pack(">IIBBBBB", width, len(rows), depth, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("depth", [8, 16])
@pytest.mark.parametrize("filter_type", [1, 2, 3, 4])
def test_png_filters_decode_to_the_same_pixels(filter_type: int, depth: int) -> None:
    """Filter random RGBA pixels as an encoder would, then decode them."""
    rng = random.Random(filter_type * depth)
    bpp = 4 * depth // 8
    pixels = [rng.randbytes(9 * bpp) for _ in range(7)]
    plain, filtered = [], []
    prev = bytes(9 * bpp)
    for row in pixels:
        out = bytearray([filter_type])
        for i, value in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b, c = prev[i], prev[i - bpp] if i >= bpp else 0
            paeth = min((a, b, c), key=lambda v: abs(a + b - c - v))
            out.append((value - {1: a, 2: b, 3: (a + b) // 2, 4: paeth}[filter_type]) & 0xFF)
        filtered.append(bytes(out))
        plain.append(b"\0" + row)
        prev = row
    expected = _decode_png_gray(_png(6, 4, depth, plain))
    assert expected is not None and expected[:2] == (9, 7)
    assert _decode_png_gray(_png(6, 4, depth, filtered)) == expected


def test_textures_are_not_decoded_while_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    png = _png(6, 4, 8, [b"\0" + bytes(range(16))] * 4)
    b = GltfSceneBuilder()
    b.add_embedded_texture("T", png)
    path = b.write_glb(tmp_path / "t.glb")

    def fail(*_args: object) -> None:
        raise AssertionError("decoded a texture that did not change")

    monkeypatch.setattr("glbdiff.diff.perceptual_hash", fail)
    assert not diff_assets(parse_asset(path), parse_asset(path)).has_changes
    assert perceptual_hash(png, "image/png") is not None
