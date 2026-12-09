"""Audit regression + v0.2 feature tests (see AUDIT.md)."""

from __future__ import annotations

import copy
import json
import random
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import pytest

from glbdiff.cli import main
from glbdiff.diff import DiffOptions, diff_assets
from glbdiff.errors import GlbParseError, LLMClientError
from glbdiff.llm_client import generate_pr_summary
from glbdiff.parser import parse_asset
from glbdiff.policy import PolicyConfig, evaluate_policy
from glbdiff.report_html import generate_html_diff
from tests.glb_builder import GltfSceneBuilder, make_png_bytes, pack_glb


def _base_builder() -> GltfSceneBuilder:
    b = GltfSceneBuilder()
    b.add_mesh(
        "Body",
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [0, 1, 2],
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
    )
    b.add_node("Root", mesh_idx=0, add_to_scene=True)
    return b


def _write_doc(tmp_path: Path, doc: dict[str, Any], bin_data: bytes, name: str = "case.glb") -> Path:
    path = tmp_path / name
    path.write_bytes(pack_glb(doc, bin_data))
    return path


def _mutated(tmp_path: Path, fn: Any, name: str = "case.glb") -> Path:
    b = _base_builder()
    doc = b.to_doc()
    fn(doc, b)
    return _write_doc(tmp_path, doc, bytes(b.bin_buf), name)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d, b: d["accessors"][0].update(count="abc"),
        lambda d, b: d["accessors"][0].update(count=2.9),
        lambda d, b: d["accessors"][0].update(count=True),
        lambda d, b: d["accessors"][0].update(count=10**12),
        lambda d, b: d["accessors"][0].update(type="VEC2"),
        lambda d, b: d["buffers"][0].update(byteLength="x"),
        lambda d, b: d.update(scene="x"),
        lambda d, b: d["nodes"][0].update(translation=5),
        lambda d, b: d["nodes"][0].update(translation="abc"),
        lambda d, b: d["nodes"][0].update(children=[True]),
        lambda d, b: d["nodes"][0].update(mesh=999),
        lambda d, b: d["meshes"][0]["primitives"][0].update(mode=99),
        lambda d, b: d["meshes"][0]["primitives"][0]["attributes"].update(NORMAL=999),
        lambda d, b: d["meshes"][0]["primitives"][0].update(targets=[{"POSITION": 999}]),
        lambda d, b: d["meshes"][0]["primitives"][0].update(material=999),
        lambda d, b: d["bufferViews"][0].update(byteLength=4),
        lambda d, b: d["bufferViews"][0].update(byteStride=13),
        lambda d, b: d.update(skins=[{"name": "S", "joints": [0, 0]}]),
        lambda d, b: d.update(skins=[{"name": "S", "joints": ["x"]}]),
        lambda d, b: d.update(
            skins=[{"name": "S", "joints": [0], "skeleton": 999}]
        ),
        lambda d, b: d.update(
            materials=[{"name": "M", "pbrMetallicRoughness": {"baseColorFactor": ["x", 0, 0, 1]}}]
        ),
        lambda d, b: d.update(materials=[{"name": "M", "alphaMode": "GLOW"}]),
        lambda d, b: d.update(
            animations=[
                {
                    "name": "A",
                    "samplers": [{"input": 0, "output": 0}],
                    "channels": [{"sampler": 0, "target": {"node": 0, "path": "bogus"}}],
                }
            ]
        ),
        lambda d, b: d.update(
            animations=[
                {
                    "name": "A",
                    "samplers": [{"input": 0, "output": 0}],
                    "channels": [{"sampler": 99, "target": {"node": 0, "path": "rotation"}}],
                }
            ]
        ),
    ],
)
def test_malformed_documents_raise_typed_errors(tmp_path: Path, mutate: Any) -> None:
    with pytest.raises(GlbParseError):
        parse_asset(_mutated(tmp_path, mutate))


def test_nan_json_constant_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nan.gltf"
    path.write_text('{"asset": {"version": "2.0"}, "extras": NaN}', encoding="utf-8")
    with pytest.raises(GlbParseError, match="constant"):
        parse_asset(path)


def test_sparse_accessor_overrides_applied(tmp_path: Path) -> None:
    def add_sparse(doc: dict[str, Any], b: GltfSceneBuilder) -> None:
        offset = len(b.bin_buf)
        b.bin_buf.extend(struct.pack("<H", 0) + b"\x00\x00" + struct.pack("<fff", 9.0, 9.0, 9.0))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": 2})
        doc["bufferViews"].append({"buffer": 0, "byteOffset": offset + 4, "byteLength": 12})
        doc["buffers"][0]["byteLength"] = len(b.bin_buf)
        doc["accessors"][0]["sparse"] = {
            "count": 1,
            "indices": {"bufferView": len(doc["bufferViews"]) - 2, "componentType": 5123},
            "values": {"bufferView": len(doc["bufferViews"]) - 1},
        }

    asset = parse_asset(_mutated(tmp_path, add_sparse))
    assert asset.world_aabb is not None
    assert asset.world_aabb.max_pt == (9.0, 9.0, 9.0)


def test_meshopt_detected_not_misread(tmp_path: Path) -> None:
    def add_meshopt(doc: dict[str, Any], b: GltfSceneBuilder) -> None:
        doc["bufferViews"][0]["extensions"] = {
            "EXT_meshopt_compression": {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": 36,
                "byteStride": 12,
                "count": 3,
                "mode": "ATTRIBUTES",
            }
        }
        doc["extensionsUsed"] = ["EXT_meshopt_compression"]
        doc["extensionsRequired"] = ["EXT_meshopt_compression"]

    asset = parse_asset(_mutated(tmp_path, add_meshopt))
    assert asset.meshes[0].is_meshopt_compressed is True
    assert asset.total_vertices == 3
    # Bounds come from the declared accessor min/max, not compressed bytes.
    assert asset.world_aabb is not None
    assert asset.world_aabb.max_pt == (1.0, 1.0, 0.0)
    assert any("Meshopt" in w for w in asset.warnings)


def test_unsupported_required_extension_warned(tmp_path: Path) -> None:
    asset = parse_asset(
        _mutated(
            tmp_path,
            lambda d, b: d.update(
                extensionsUsed=["FOO_bar"], extensionsRequired=["FOO_bar"]
            ),
        )
    )
    assert asset.unsupported_extensions == ["FOO_bar"]
    assert any("FOO_bar" in w for w in asset.warnings)


def test_deep_hierarchy_and_bufferless_huge_count(tmp_path: Path) -> None:
    n = 20000
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": f"n{i}", "children": [i + 1]} if i < n - 1 else {"name": f"n{i}"}
            for i in range(n)
        ],
    }
    asset = parse_asset(_write_doc(tmp_path, doc, b"", "deep.glb"))
    assert asset.node_count == n

    def bufferless(d: dict[str, Any], b: GltfSceneBuilder) -> None:
        d["accessors"][0].pop("bufferView", None)
        d["accessors"][0]["count"] = 5_000_000

    start = time.perf_counter()
    asset = parse_asset(_mutated(tmp_path, bufferless, "bufferless.glb"))
    assert asset.total_vertices == 5_000_000
    assert time.perf_counter() - start < 2.0  # was ~9.6s of zero-tuple allocation


def test_terminal_and_markdown_injection_stripped(tmp_path: Path) -> None:
    evil = "\x1b]8;;http://evil.example\x07click\x1b]8;;\x07```\n# PWN [x](javascript:alert(1))"
    b1 = GltfSceneBuilder()
    b1.add_mesh(evil, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
    b1.add_node("Root", mesh_idx=0, add_to_scene=True)
    old = parse_asset(b1.write_glb(tmp_path / "evil.glb"))
    new = parse_asset(_base_builder().write_glb(tmp_path / "clean.glb"))
    report = diff_assets(old, new)
    for rendered in (old.to_textconv(), report.to_terminal_text(), report.to_markdown()):
        assert "\x1b" not in rendered
        assert "```" not in rendered
    html_doc = generate_html_diff(report)
    assert "\x1b" not in html_doc
    assert "Content-Security-Policy" in html_doc


def test_policy_percentage_budget_from_zero_baseline(tmp_path: Path) -> None:
    empty = GltfSceneBuilder()
    empty.add_node("R", add_to_scene=True)
    old = parse_asset(empty.write_glb(tmp_path / "empty.glb"))
    new = parse_asset(_base_builder().write_glb(tmp_path / "body.glb"))
    report = diff_assets(old, new)
    violations = evaluate_policy(report, PolicyConfig(max_tri_increase_pct=10.0))
    assert len(violations) == 1 and "grew from 0" in violations[0]


def _hero(tmp_path: Path, name: str, **kwargs: Any) -> Path:
    b = GltfSceneBuilder()
    tex = b.add_embedded_texture("Albedo", kwargs.get("tex", make_png_bytes(64, 64)))
    mat = b.add_material("HeroMat", base_color_tex=tex)
    mesh = b.add_mesh(
        kwargs.get("mesh_name", "Hero"),
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [0, 1, 2],
        uvs=[(0, 0), (1, 0), (0, 1)],
        material_idx=mat,
    )
    b.add_node(
        kwargs.get("node_name", "HeroNode"),
        mesh_idx=mesh,
        translation=kwargs.get("translation", (0.0, 0.0, 0.0)),
        scale=kwargs.get("scale", (1.0, 1.0, 1.0)),
        add_to_scene=True,
    )
    b.add_animation(kwargs.get("clip_name", "Idle"), 0, duration_sec=1.0)
    return b.write_glb(tmp_path / name)


def test_rename_detection_mesh_clip_node(tmp_path: Path) -> None:
    old = parse_asset(_hero(tmp_path, "v1.glb"))
    new = parse_asset(
        _hero(tmp_path, "v2.glb", mesh_name="HeroV2", clip_name="IdleV2", node_name="HeroNodeV2")
    )
    report = diff_assets(old, new)
    assert report.renamed_meshes == [("Hero", "HeroV2")]
    assert report.renamed_animations == [("Idle", "IdleV2")]
    assert report.renamed_nodes == [("HeroNode", "HeroNodeV2")]
    assert not report.has_breaking
    codes = {f.code for f in report.findings}
    assert "MESH_REMOVED" not in codes and "ANIMATION_CLIP_REMOVED" not in codes
    assert any("renamed" in entry for entry in report.semantic_summary)
    # Strict profile: renames are breaking (names are an API).
    strict = diff_assets(old, new, profile="strict")
    assert strict.has_breaking


def test_moved_and_scaled_node_semantics(tmp_path: Path) -> None:
    old = parse_asset(_hero(tmp_path, "v1.glb"))
    new = parse_asset(
        _hero(tmp_path, "v2.glb", translation=(3.0, 0.0, 0.0), scale=(2.0, 2.0, 2.0))
    )
    report = diff_assets(old, new)
    codes = {f.code: f.severity for f in report.findings}
    assert codes["NODE_MOVED"] == "WARNING"
    assert codes["NODE_SCALED"] == "INFO"  # 2x is at, not over, the default ratio
    assert any("moved 3.000" in entry for entry in report.semantic_summary)
    assert "HeroNode" in report.modified_nodes


def test_animation_keyframe_edit_and_channel_removal(tmp_path: Path) -> None:
    def build(path: Path, values: list[float], extra_channel: bool) -> Path:
        b = GltfSceneBuilder()
        b.add_node("Root", add_to_scene=True)
        b.add_node("Arm", add_to_scene=True)
        times_bv = b.append_bytes(struct.pack("<2f", 0.0, 1.0))
        in_acc = b.add_accessor(times_bv, 5126, 2, "SCALAR", 0, [0.0], [1.0])
        vals_bv = b.append_bytes(struct.pack("<8f", *values))
        out_acc = b.add_accessor(vals_bv, 5126, 2, "VEC4")
        channels = [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]
        samplers = [{"input": in_acc, "output": out_acc, "interpolation": "LINEAR"}]
        if extra_channel:
            channels.append({"sampler": 0, "target": {"node": 1, "path": "rotation"}})
        b.animations.append({"name": "Wave", "samplers": samplers, "channels": channels})
        return b.write_glb(path)

    identity = [0, 0, 0, 1, 0, 0, 0, 1]
    rotated = [0, 0, 0, 1, 0, 0.7071, 0, 0.7071]
    old = parse_asset(build(tmp_path / "a.glb", identity, extra_channel=True))
    new = parse_asset(build(tmp_path / "b.glb", rotated, extra_channel=False))
    report = diff_assets(old, new)
    codes = {f.code for f in report.findings}
    assert "ANIMATION_KEYFRAMES_EDITED" in codes
    assert "ANIMATION_CHANNEL_REMOVED" in codes
    assert "Wave" in report.modified_animations


def _real_png(width: int, height: int, pixels: list[tuple[int, int, int]]) -> bytes:
    raw = b"".join(
        b"\x00" + bytes(v for px in pixels[y * width : (y + 1) * width] for v in px)
        for y in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_texture_perceptual_hash_reencode_vs_change(tmp_path: Path) -> None:
    left_white = [(255, 255, 255) if x < 8 else (0, 0, 0) for y in range(16) for x in range(16)]
    inverted = [(0, 0, 0) if x < 8 else (255, 255, 255) for y in range(16) for x in range(16)]
    png_a = _real_png(16, 16, left_white)
    # Same image, different compression level -> different bytes, same pixels.
    png_a2 = png_a + b""  # placeholder replaced below
    raw = b"".join(
        b"\x00" + bytes(v for px in left_white[y * 16 : (y + 1) * 16] for v in px)
        for y in range(16)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png_a2 = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=0))
        + chunk(b"IEND", b"")
    )
    assert png_a != png_a2
    old = parse_asset(_hero(tmp_path, "v1.glb", tex=png_a))
    reencoded = parse_asset(_hero(tmp_path, "v2.glb", tex=png_a2))
    changed = parse_asset(_hero(tmp_path, "v3.glb", tex=_real_png(16, 16, inverted)))
    assert old.textures[0].perceptual_hash is not None
    assert old.textures[0].vram_bytes == (16 * 16 * 4 * 4) // 3
    codes = {f.code for f in diff_assets(old, reencoded).findings}
    assert "TEXTURE_REENCODED" in codes and "TEXTURE_CHANGED" not in codes
    codes = {f.code for f in diff_assets(old, changed).findings}
    assert "TEXTURE_CHANGED" in codes


def test_skin_order_and_bind_pose_diff(tmp_path: Path) -> None:
    def build(path: Path, joint_order: list[int], ibm_shift: float) -> Path:
        b = GltfSceneBuilder()
        child = b.add_node("Spine", translation=(0, 1, 0))
        root = b.add_node("Root", children=[child], add_to_scene=True)
        joints = [root, child] if joint_order == [0, 1] else [child, root]
        ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ibm_shift, 0, 0, 1]
        raw = b"".join(struct.pack("<16f", *ident) for _ in joints)
        bv = b.append_bytes(raw)
        ibm = b.add_accessor(bv, 5126, len(joints), "MAT4")
        b.skins.append(
            {"name": "Rig", "joints": joints, "skeleton": root, "inverseBindMatrices": ibm}
        )
        return b.write_glb(path)

    old = parse_asset(build(tmp_path / "a.glb", [0, 1], 0.0))
    new = parse_asset(build(tmp_path / "b.glb", [1, 0], 0.5))
    codes = {f.code for f in diff_assets(old, new).findings}
    assert "SKELETON_JOINT_ORDER_CHANGED" in codes
    assert "SKELETON_BIND_POSE_CHANGED" in codes


def test_morph_target_rename_and_edit(tmp_path: Path) -> None:
    def build(path: Path, target_name: str, delta: float) -> Path:
        b = GltfSceneBuilder()
        mesh = b.add_mesh(
            "Face", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], morph_targets=0
        )
        morph_bv = b.append_bytes(
            struct.pack("<9f", 0, delta, 0, 0, delta, 0, 0, delta, 0)
        )
        morph_acc = b.add_accessor(morph_bv, 5126, 3, "VEC3")
        b.meshes[mesh]["primitives"][0]["targets"] = [{"POSITION": morph_acc}]
        b.meshes[mesh]["extras"] = {"targetNames": [target_name]}
        b.add_node("FaceNode", mesh_idx=mesh, add_to_scene=True)
        return b.write_glb(path)

    old = parse_asset(build(tmp_path / "a.glb", "smile", 0.1))
    renamed = parse_asset(build(tmp_path / "b.glb", "grin", 0.1))
    edited = parse_asset(build(tmp_path / "c.glb", "smile", 0.9))
    assert "MORPH_TARGET_RENAMED" in {f.code for f in diff_assets(old, renamed).findings}
    assert "MORPH_TARGET_EDITED" in {f.code for f in diff_assets(old, edited).findings}
    assert old.meshes[0].morph_targets[0].name == "smile"


def test_profiles_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old_path = _hero(tmp_path, "v1.glb")
    new_path = _hero(tmp_path, "v2.glb", mesh_name="HeroV2")
    assert main(["diff", str(old_path), str(new_path), "--fail-on", "breaking"]) == 0
    assert main(["diff", str(old_path), str(new_path), "--fail-on", "warning"]) == 1
    assert (
        main(
            [
                "diff", str(old_path), str(new_path),
                "--profile", "strict", "--fail-on", "breaking",
            ]
        )
        == 1
    )
    assert main(["diff", str(old_path), str(old_path), "--fail-on", "any"]) == 0
    capsys.readouterr()
    # Refusing to overwrite an input asset with the report.
    assert main(["html", str(old_path), str(new_path), "-o", str(old_path)]) == 2
    with pytest.raises(ValueError, match="Unknown diff profile"):
        DiffOptions.from_profile("paranoid")


def test_llm_endpoint_must_be_https(tmp_path: Path) -> None:
    old = parse_asset(_hero(tmp_path, "v1.glb"))
    report = diff_assets(old, old)
    with pytest.raises(LLMClientError, match="non-HTTPS"):
        generate_pr_summary(
            report,
            provider_name="openai",
            api_key="test-key",
            base_url="http://evil.example/v1/chat/completions",
        )


def test_seeded_fuzz_never_crashes_untyped(tmp_path: Path) -> None:
    b = _base_builder()
    b.add_animation("Idle", 0, duration_sec=1.0)
    base_doc, base_bin = b.to_doc(), bytes(b.bin_buf)
    base_asset = parse_asset(b.write_glb(tmp_path / "base.glb"))
    rng = random.Random(20261212)
    case = tmp_path / "case.glb"

    def mutate(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return obj
        if isinstance(obj, dict):
            out = dict(obj)
            for key in list(out):
                if rng.random() < 0.15:
                    out[key] = mutate(out[key], depth + 1)
                if rng.random() < 0.03:
                    del out[key]
            return out
        if isinstance(obj, list):
            return [mutate(v, depth + 1) if rng.random() < 0.3 else v for v in obj]
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            return rng.choice([obj, -1, 0, 2**40, 1e300, 0.5, "x", None, True])
        if isinstance(obj, str):
            return rng.choice([obj, "", "\x1b[31m", "</script>", None, 5])
        return obj

    for _ in range(600):
        doc = mutate(copy.deepcopy(base_doc))
        case.write_bytes(pack_glb(doc, base_bin))
        try:
            asset = parse_asset(case)
        except GlbParseError:
            continue
        report = diff_assets(base_asset, asset)
        report.to_terminal_text()
        report.to_markdown()
        json.dumps(report.to_dict(), allow_nan=False)
        generate_html_diff(report)


def test_cross_check_pygltflib(tmp_path: Path) -> None:
    pygltflib = pytest.importorskip("pygltflib")
    path = _hero(tmp_path, "hero.glb")
    reference = pygltflib.GLTF2().load(str(path))
    asset = parse_asset(path)
    assert asset.mesh_count == len(reference.meshes)
    assert asset.node_count == len(reference.nodes)
    assert len(asset.animations) == len(reference.animations)
    assert len(asset.materials) == len(reference.materials)
    pos_accessor = reference.accessors[
        reference.meshes[0].primitives[0].attributes.POSITION
    ]
    assert asset.total_vertices == pos_accessor.count


def test_cli_error_terminal_escape_sanitized(tmp_path, capsys) -> None:
    rc = main(["diff", str(tmp_path / "nope\x1b[31m.glb"),
               str(tmp_path / "also-nope.glb")])
    assert rc == 2
    assert "\x1b" not in capsys.readouterr().err
