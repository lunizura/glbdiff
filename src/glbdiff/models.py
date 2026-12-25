from __future__ import annotations

import hashlib
from collections.abc import Callable
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

from glbdiff.sanitize import clean_text, md_code

Severity = Literal["BREAKING", "WARNING", "INFO"]
Vec3 = tuple[float, float, float]

_MAX_RENDER_ROWS = 500


def _finite(v: float) -> float:
    return v if math.isfinite(v) else 0.0


@dataclass
class AABB:
    min_pt: Vec3
    max_pt: Vec3

    @property
    def size(self) -> Vec3:
        return (
            self.max_pt[0] - self.min_pt[0],
            self.max_pt[1] - self.min_pt[1],
            self.max_pt[2] - self.min_pt[2],
        )

    @property
    def diagonal(self) -> float:
        sx, sy, sz = self.size
        # hypot avoids overflow to inf for very large (but finite) extents.
        return math.hypot(sx, sy, sz)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_pt": [_finite(v) for v in self.min_pt],
            "max_pt": [_finite(v) for v in self.max_pt],
            "size": [_finite(v) for v in self.size],
            "diagonal": round(_finite(self.diagonal), 6),
        }


@dataclass
class MorphTargetSummary:
    name: str
    attributes: list[str]
    position_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "attributes": list(self.attributes),
            "position_hash": self.position_hash,
        }


@dataclass
class PackedData:
    """Raw little-endian elements of one accessor, without padding."""

    raw: bytes
    element_size: int
    is_float: bool


@dataclass
class MeshSummary:
    name: str
    primitive_count: int
    vertex_count: int
    triangle_count: int
    attributes: list[str]
    morph_target_count: int
    material_names: list[str]
    is_draco_compressed: bool = False
    local_aabb: AABB | None = None
    is_meshopt_compressed: bool = False
    morph_targets: list[MorphTargetSummary] = field(default_factory=list)
    primitive_modes: list[int] = field(default_factory=list)
    # Geometry fingerprint (counts + attributes + rounded AABB +
    # position/index hashes). Lets the differ recognise a renamed mesh
    # instead of reporting a breaking removal plus an unrelated addition.
    fingerprint: str = ""
    # Content hash per vertex attribute, plus INDICES and morph deltas that
    # MorphTargetSummary.position_hash does not cover. Data that cannot be
    # decoded (Draco/meshopt, skipped external buffers) has no entry.
    data_hashes: dict[str, str] = field(default_factory=dict)
    # Reads one data_hashes entry back for a closer look at what changed:
    # one PackedData per primitive, or None if it cannot be read plainly.
    read_data: Callable[[str], list[PackedData] | None] | None = field(
        default=None, repr=False, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "primitive_count": self.primitive_count,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "attributes": list(self.attributes),
            "morph_target_count": self.morph_target_count,
            "morph_targets": [t.to_dict() for t in self.morph_targets],
            "material_names": list(self.material_names),
            "is_draco_compressed": self.is_draco_compressed,
            "is_meshopt_compressed": self.is_meshopt_compressed,
            "primitive_modes": list(self.primitive_modes),
            "fingerprint": self.fingerprint,
            "data_hashes": dict(self.data_hashes),
            "local_aabb": self.local_aabb.to_dict() if self.local_aabb is not None else None,
        }


@dataclass
class MaterialSummary:
    name: str
    alpha_mode: str
    double_sided: bool
    metallic_factor: float
    roughness_factor: float
    base_color: tuple[float, float, float, float]
    texture_count: int
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_cutoff: float = 0.5
    # slot name -> texture name (baseColor, metallicRoughness, normal, ...)
    texture_slots: dict[str, str] = field(default_factory=dict)
    # slot name -> sha256 of the referenced image bytes (None if unknown)
    texture_hashes: dict[str, str | None] = field(default_factory=dict)
    extensions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alpha_mode": self.alpha_mode,
            "double_sided": self.double_sided,
            "metallic_factor": _finite(self.metallic_factor),
            "roughness_factor": _finite(self.roughness_factor),
            "base_color": [_finite(c) for c in self.base_color],
            "emissive_factor": [_finite(c) for c in self.emissive_factor],
            "alpha_cutoff": _finite(self.alpha_cutoff),
            "texture_count": self.texture_count,
            "texture_slots": dict(self.texture_slots),
            "texture_hashes": dict(self.texture_hashes),
            "extensions": list(self.extensions),
        }


@dataclass
class TextureSummary:
    index: int
    name: str
    mime_type: str
    byte_length: int
    width: int | None
    height: int | None
    sha256: str | None = None
    # 64-bit average (perceptual) hash as 16 hex chars. Decoding pixels in
    # pure Python takes seconds, so the differ fills this in only for
    # textures whose bytes changed.
    perceptual_hash: str | None = None
    # Estimated GPU footprint: RGBA8 + full mip chain (4/3x), if dims known.
    vram_bytes: int | None = None
    # Source bytes of a PNG, kept for that deferred comparison.
    png_data: bytes = field(default=b"", repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "mime_type": self.mime_type,
            "byte_length": self.byte_length,
            "width": self.width,
            "height": self.height,
            "sha256": self.sha256,
            "perceptual_hash": self.perceptual_hash,
            "vram_bytes": self.vram_bytes,
        }


@dataclass
class JointInfo:
    node_index: int
    name: str
    parent_name: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_index": self.node_index,
            "name": self.name,
            "parent_name": self.parent_name,
        }


@dataclass
class SkinSummary:
    name: str
    joint_count: int
    joints: list[JointInfo]
    has_inverse_bind_matrices: bool
    skeleton_name: str | None = None
    inverse_bind_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint_count": self.joint_count,
            "joints": [j.to_dict() for j in self.joints],
            "has_inverse_bind_matrices": self.has_inverse_bind_matrices,
            "skeleton_name": self.skeleton_name,
            "inverse_bind_hash": self.inverse_bind_hash,
        }


@dataclass
class AnimationChannelSummary:
    target_node: str | None
    path: str
    interpolation: str
    keyframe_count: int
    duration_sec: float
    # Hash of the sampler output values; catches keyframe edits that keep
    # the same clip name, duration and keyframe count.
    value_hash: str | None = None

    @property
    def key(self) -> tuple[str | None, str]:
        return (self.target_node, self.path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_node": self.target_node,
            "path": self.path,
            "interpolation": self.interpolation,
            "keyframe_count": self.keyframe_count,
            "duration_sec": round(_finite(self.duration_sec), 6),
            "value_hash": self.value_hash,
        }


@dataclass
class AnimationSummary:
    name: str
    channel_count: int
    sampler_count: int
    duration_sec: float
    target_paths: list[str]
    channels: list[AnimationChannelSummary] = field(default_factory=list)
    keyframe_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "channel_count": self.channel_count,
            "sampler_count": self.sampler_count,
            "duration_sec": round(_finite(self.duration_sec), 6),
            "target_paths": list(self.target_paths),
            "keyframe_count": self.keyframe_count,
            "channels": [c.to_dict() for c in self.channels],
        }


@dataclass
class NodeSummary:
    name: str
    parent_name: str | None
    mesh_name: str | None
    skin_name: str | None
    translation: Vec3
    rotation: tuple[float, float, float, float]
    scale: Vec3
    world_translation: Vec3
    world_scale: Vec3
    children: list[str] = field(default_factory=list)
    in_scene: bool = True
    has_matrix: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parent_name": self.parent_name,
            "mesh_name": self.mesh_name,
            "skin_name": self.skin_name,
            "translation": [_finite(v) for v in self.translation],
            "rotation": [_finite(v) for v in self.rotation],
            "scale": [_finite(v) for v in self.scale],
            "world_translation": [_finite(v) for v in self.world_translation],
            "world_scale": [_finite(v) for v in self.world_scale],
            "children": list(self.children),
            "in_scene": self.in_scene,
            "has_matrix": self.has_matrix,
        }


@dataclass
class WireframePreview:
    mesh_segments: list[dict[str, Any]]
    bone_segments: list[tuple[Vec3, Vec3]]
    world_aabb: AABB | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh_segments": [
                {
                    "name": seg["name"],
                    "edges": [
                        [[_finite(p0[i]) for i in range(3)], [_finite(p1[i]) for i in range(3)]]
                        for p0, p1 in seg.get("edges", [])
                    ],
                }
                for seg in self.mesh_segments
            ],
            "bone_segments": [
                [[_finite(p0[i]) for i in range(3)], [_finite(p1[i]) for i in range(3)]]
                for p0, p1 in self.bone_segments
            ],
            "world_aabb": self.world_aabb.to_dict() if self.world_aabb is not None else None,
        }


@dataclass
class AssetSummary:
    path: str
    container_format: Literal["glb", "gltf"]
    file_size_bytes: int
    generator: str
    extensions_used: list[str]
    node_count: int
    mesh_count: int
    total_primitives: int
    total_vertices: int
    total_triangles: int
    total_texture_bytes: int
    world_aabb: AABB | None
    meshes: list[MeshSummary]
    materials: list[MaterialSummary]
    textures: list[TextureSummary]
    skins: list[SkinSummary]
    animations: list[AnimationSummary]
    preview: WireframePreview = field(default_factory=lambda: WireframePreview([], [], None))
    extensions_required: list[str] = field(default_factory=list)
    unsupported_extensions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    nodes: list[NodeSummary] = field(default_factory=list)
    total_texture_vram_bytes: int = 0
    camera_count: int = 0
    # Triangles drawn by the default scene: a mesh counts once per node (and
    # per GPU instance) using it. total_triangles counts stored geometry.
    drawn_triangles: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "container_format": self.container_format,
            "file_size_bytes": self.file_size_bytes,
            "generator": self.generator,
            "extensions_used": list(self.extensions_used),
            "extensions_required": list(self.extensions_required),
            "unsupported_extensions": list(self.unsupported_extensions),
            "warnings": list(self.warnings),
            "node_count": self.node_count,
            "mesh_count": self.mesh_count,
            "camera_count": self.camera_count,
            "total_primitives": self.total_primitives,
            "total_vertices": self.total_vertices,
            "total_triangles": self.total_triangles,
            "drawn_triangles": self.drawn_triangles,
            "total_texture_bytes": self.total_texture_bytes,
            "total_texture_vram_bytes": self.total_texture_vram_bytes,
            "world_aabb": self.world_aabb.to_dict() if self.world_aabb is not None else None,
            "nodes": [n.to_dict() for n in self.nodes],
            "meshes": [m.to_dict() for m in self.meshes],
            "materials": [m.to_dict() for m in self.materials],
            "textures": [t.to_dict() for t in self.textures],
            "skins": [s.to_dict() for s in self.skins],
            "animations": [a.to_dict() for a in self.animations],
        }

    def to_textconv(self) -> str:
        lines: list[str] = [
            f"format: {self.container_format}",
            f"file_size_bytes: {self.file_size_bytes}",
            f"generator: {clean_text(self.generator)}",
            "extensions_used: "
            + (", ".join(clean_text(e) for e in self.extensions_used) or "(none)"),
            "extensions_required: "
            + (", ".join(clean_text(e) for e in self.extensions_required) or "(none)"),
            f"nodes: {self.node_count}",
            f"meshes: {self.mesh_count}",
            f"cameras: {self.camera_count}",
            f"primitives: {self.total_primitives}",
            f"vertices: {self.total_vertices}",
            f"triangles: {self.total_triangles}",
            f"drawn_triangles: {self.drawn_triangles}",
            f"texture_bytes: {self.total_texture_bytes}",
            f"texture_vram_bytes: {self.total_texture_vram_bytes}",
        ]
        for warning in self.warnings[:50]:
            lines.append(f"warning: {clean_text(warning)}")
        if self.world_aabb is not None:
            mn = ", ".join(f"{v:.4f}" for v in self.world_aabb.min_pt)
            mx = ", ".join(f"{v:.4f}" for v in self.world_aabb.max_pt)
            sz = ", ".join(f"{v:.4f}" for v in self.world_aabb.size)
            lines.append(
                f"world_aabb: min=({mn}) max=({mx}) size=({sz}) diag={self.world_aabb.diagonal:.4f}"
            )
        else:
            lines.append("world_aabb: (none)")

        def capped(items: list[Any]) -> tuple[list[Any], str]:
            """Rows to show, plus a note whose digest still changes when an
            omitted row does (otherwise git diff would hide that edit)."""
            rest = items[_MAX_RENDER_ROWS:]
            if not rest:
                return items, ""
            digest = hashlib.sha256(
                json.dumps([item.to_dict() for item in rest], sort_keys=True).encode()
            ).hexdigest()
            return items[:_MAX_RENDER_ROWS], f"omitted, data={digest[:12]}"

        lines.append(f"[nodes ({len(self.nodes)})]")
        shown, hidden = capped(sorted(self.nodes, key=lambda item: item.name))
        for node in shown:
            wt = ",".join(f"{v:.4f}" for v in node.world_translation)
            ws = ",".join(f"{v:.4f}" for v in node.world_scale)
            rot = ",".join(f"{v:.4f}" for v in node.rotation)
            lines.append(
                f"  - {clean_text(node.name)}: parent={clean_text(node.parent_name or '<root>')} "
                f"mesh={clean_text(node.mesh_name or '-')} skin={clean_text(node.skin_name or '-')} "
                f"world_pos=({wt}) world_scale=({ws}) rotation=({rot})"
            )
        if hidden:
            lines.append(f"  ... (more nodes {hidden})")

        lines.append(f"[meshes ({len(self.meshes)})]")
        shown, hidden = capped(sorted(self.meshes, key=lambda item: item.name))
        for m in shown:
            attrs = ",".join(clean_text(a) for a in m.attributes) or "(none)"
            mats = ",".join(clean_text(x) for x in m.material_names) or "(default)"
            morph_names = ",".join(clean_text(t.name) for t in m.morph_targets)
            lines.append(
                f"  - {clean_text(m.name)}: prims={m.primitive_count} verts={m.vertex_count} "
                f"tris={m.triangle_count} attrs=[{attrs}] morphs={m.morph_target_count}"
                + (f" morph_names=[{morph_names}]" if morph_names else "")
                + f" mats=[{mats}] draco={m.is_draco_compressed} meshopt={m.is_meshopt_compressed}"
            )
            hashes = [f"{clean_text(k)}={v[:12]}" for k, v in sorted(m.data_hashes.items())]
            if hashes:
                lines.append(f"      data {' '.join(hashes)}")
            for target in m.morph_targets[:_MAX_RENDER_ROWS]:
                if target.position_hash:
                    lines.append(
                        f"      morph {clean_text(target.name)} data={target.position_hash[:12]}"
                    )
        if hidden:
            lines.append(f"  ... (more meshes {hidden})")

        lines.append(f"[materials ({len(self.materials)})]")
        shown, hidden = capped(sorted(self.materials, key=lambda item: item.name))
        for mat in shown:
            bc = ",".join(f"{c:.3f}" for c in mat.base_color)
            em = ",".join(f"{c:.3f}" for c in mat.emissive_factor)
            exts = ",".join(clean_text(e) for e in mat.extensions)
            slots = ",".join(
                f"{clean_text(slot)}={clean_text(tex)}"
                for slot, tex in sorted(mat.texture_slots.items())
            )
            lines.append(
                f"  - {clean_text(mat.name)}: alpha={clean_text(mat.alpha_mode)} "
                f"double_sided={mat.double_sided} metallic={mat.metallic_factor:.3f} "
                f"roughness={mat.roughness_factor:.3f} base_color=({bc}) "
                f"emissive=({em}) alpha_cutoff={mat.alpha_cutoff:.3f} "
                f"textures={mat.texture_count}" + (f" slots=[{slots}]" if slots else "")
                + (f" extensions=[{exts}]" if exts else "")
            )
        if hidden:
            lines.append(f"  ... (more materials {hidden})")

        lines.append(f"[textures ({len(self.textures)})]")
        shown, hidden = capped(sorted(self.textures, key=lambda item: item.index))
        for tex in shown:
            dims = f"{tex.width}x{tex.height}" if tex.width and tex.height else "unknown"
            sha = f" sha256={tex.sha256[:12]}" if tex.sha256 else ""
            lines.append(
                f"  - #{tex.index} {clean_text(tex.name)}: mime={clean_text(tex.mime_type)} "
                f"dims={dims} bytes={tex.byte_length}{sha}"
            )
        if hidden:
            lines.append(f"  ... (more textures {hidden})")

        lines.append(f"[skins ({len(self.skins)})]")
        shown, hidden = capped(sorted(self.skins, key=lambda item: item.name))
        for skin in shown:
            lines.append(
                f"  - {clean_text(skin.name)}: joints={skin.joint_count} "
                f"ibm={skin.has_inverse_bind_matrices} "
                f"skeleton={clean_text(skin.skeleton_name or '-')}"
                + (f" ibm_data={skin.inverse_bind_hash[:12]}" if skin.inverse_bind_hash else "")
            )
            # Skin order, not name order: JOINTS_0 indexes into this list.
            joints_shown, joints_hidden = capped(skin.joints)
            for j in joints_shown:
                parent = j.parent_name if j.parent_name is not None else "<root>"
                lines.append(f"      joint {clean_text(j.name)} <- {clean_text(parent)}")
            if joints_hidden:
                lines.append(f"      ... (more joints {joints_hidden})")
        if hidden:
            lines.append(f"  ... (more skins {hidden})")

        lines.append(f"[animations ({len(self.animations)})]")
        shown, hidden = capped(sorted(self.animations, key=lambda item: item.name))
        for anim in shown:
            paths = ",".join(clean_text(p) for p in anim.target_paths) or "(none)"
            lines.append(
                f"  - {clean_text(anim.name)}: duration={anim.duration_sec:.4f}s "
                f"channels={anim.channel_count} samplers={anim.sampler_count} "
                f"keyframes={anim.keyframe_count} paths=[{paths}]"
            )
            chans_shown, chans_hidden = capped(anim.channels)
            for ch in chans_shown:
                lines.append(
                    f"      channel {clean_text(ch.target_node or '?')}.{clean_text(ch.path)} "
                    f"{clean_text(ch.interpolation)} keys={ch.keyframe_count}"
                    + (f" data={ch.value_hash[:12]}" if ch.value_hash else "")
                )
            if chans_hidden:
                lines.append(f"      ... (more channels {chans_hidden})")
        if hidden:
            lines.append(f"  ... (more animations {hidden})")

        return "\n".join(lines) + "\n"


@dataclass
class DiagnosticFinding:
    code: str
    severity: Severity
    subject: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass
class MetricDelta:
    old_val: int | float
    new_val: int | float
    delta: int | float
    pct_change: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_val": self.old_val,
            "new_val": self.new_val,
            "delta": self.delta,
            "pct_change": round(self.pct_change, 4) if self.pct_change is not None else None,
        }


def _fmt_pct(pct: float | None) -> str:
    if pct is None:
        return "new"
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.2f}%"


def _fmt_delta(delta: int | float) -> str:
    if isinstance(delta, float):
        sign = "+" if delta > 0 else ""
        return f"{sign}{delta:.3f}"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta}"


@dataclass
class DiffReport:
    old_asset: AssetSummary
    new_asset: AssetSummary
    metrics: dict[str, MetricDelta]
    scale_ratio: float | None
    added_meshes: list[str]
    removed_meshes: list[str]
    modified_meshes: list[str]
    added_materials: list[str]
    removed_materials: list[str]
    modified_materials: list[str]
    added_animations: list[str]
    removed_animations: list[str]
    modified_animations: list[str]
    findings: list[DiagnosticFinding]
    renamed_meshes: list[tuple[str, str]] = field(default_factory=list)
    renamed_materials: list[tuple[str, str]] = field(default_factory=list)
    renamed_animations: list[tuple[str, str]] = field(default_factory=list)
    added_nodes: list[str] = field(default_factory=list)
    removed_nodes: list[str] = field(default_factory=list)
    modified_nodes: list[str] = field(default_factory=list)
    renamed_nodes: list[tuple[str, str]] = field(default_factory=list)
    added_textures: list[str] = field(default_factory=list)
    removed_textures: list[str] = field(default_factory=list)
    modified_textures: list[str] = field(default_factory=list)
    # Plain-language semantic summary: renamed vs moved vs scaled vs edited.
    semantic_summary: list[str] = field(default_factory=list)
    profile: str = "default"

    @property
    def has_breaking(self) -> bool:
        return any(f.severity == "BREAKING" for f in self.findings)

    @property
    def has_warnings(self) -> bool:
        return any(f.severity == "WARNING" for f in self.findings)

    @property
    def has_changes(self) -> bool:
        return bool(
            self.findings
            or self.added_meshes
            or self.removed_meshes
            or self.modified_meshes
            or self.added_materials
            or self.removed_materials
            or self.modified_materials
            or self.added_animations
            or self.removed_animations
            or self.modified_animations
            or self.added_nodes
            or self.removed_nodes
            or self.modified_nodes
            or self.renamed_meshes
            or self.renamed_nodes
            or self.added_textures
            or self.removed_textures
            or self.modified_textures
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_asset": self.old_asset.to_dict(),
            "new_asset": self.new_asset.to_dict(),
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "scale_ratio": round(self.scale_ratio, 6) if self.scale_ratio is not None else None,
            "profile": self.profile,
            "added_meshes": list(self.added_meshes),
            "removed_meshes": list(self.removed_meshes),
            "modified_meshes": list(self.modified_meshes),
            "renamed_meshes": [list(pair) for pair in self.renamed_meshes],
            "added_materials": list(self.added_materials),
            "removed_materials": list(self.removed_materials),
            "modified_materials": list(self.modified_materials),
            "renamed_materials": [list(pair) for pair in self.renamed_materials],
            "added_animations": list(self.added_animations),
            "removed_animations": list(self.removed_animations),
            "modified_animations": list(self.modified_animations),
            "renamed_animations": [list(pair) for pair in self.renamed_animations],
            "added_nodes": list(self.added_nodes),
            "removed_nodes": list(self.removed_nodes),
            "modified_nodes": list(self.modified_nodes),
            "renamed_nodes": [list(pair) for pair in self.renamed_nodes],
            "added_textures": list(self.added_textures),
            "removed_textures": list(self.removed_textures),
            "modified_textures": list(self.modified_textures),
            "semantic_summary": list(self.semantic_summary),
            "has_breaking": self.has_breaking,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_terminal_text(self) -> str:
        lines: list[str] = [
            f"glbdiff: {clean_text(self.old_asset.path)} -> {clean_text(self.new_asset.path)}",
            f"  format: {self.old_asset.container_format} -> {self.new_asset.container_format}",
        ]
        if self.scale_ratio is not None:
            lines.append(f"  world_scale_ratio: {self.scale_ratio:.4f}x")
        else:
            lines.append("  world_scale_ratio: n/a")

        lines.append("Metrics:")
        for key, m in self.metrics.items():
            lines.append(
                f"  {key:<26} {m.old_val} -> {m.new_val} "
                f"({_fmt_delta(m.delta)}, {_fmt_pct(m.pct_change)})"
            )

        if self.semantic_summary:
            lines.append("Semantic summary:")
            for entry in self.semantic_summary[:_MAX_RENDER_ROWS]:
                lines.append(f"  - {clean_text(entry)}")
            hidden = len(self.semantic_summary) - _MAX_RENDER_ROWS
            if hidden > 0:
                lines.append(f"  ... ({hidden} more entries omitted)")

        if self.findings:
            lines.append(f"Diagnostics ({len(self.findings)}):")
            for f in self.findings[:_MAX_RENDER_ROWS]:
                lines.append(
                    f"  [{f.severity}] {f.code} ({clean_text(f.subject)}): {clean_text(f.message)}"
                )
            hidden = len(self.findings) - _MAX_RENDER_ROWS
            if hidden > 0:
                lines.append(f"  ... ({hidden} more findings omitted)")
        else:
            lines.append("Diagnostics (0): none")

        def _append_group(
            label: str,
            added: list[str],
            removed: list[str],
            modified: list[str],
            renamed: list[tuple[str, str]] | None = None,
        ) -> None:
            if added or removed or modified or renamed:
                lines.append(f"{label}:")
                if renamed:
                    pairs = ", ".join(
                        f"{clean_text(old)} -> {clean_text(new)}"
                        for old, new in renamed[:_MAX_RENDER_ROWS]
                    )
                    lines.append(f"  ~ renamed: {pairs}")
                if added:
                    lines.append(
                        "  + added: "
                        + ", ".join(clean_text(x) for x in added[:_MAX_RENDER_ROWS])
                    )
                if removed:
                    lines.append(
                        "  - removed: "
                        + ", ".join(clean_text(x) for x in removed[:_MAX_RENDER_ROWS])
                    )
                if modified:
                    lines.append(
                        "  ~ modified: "
                        + ", ".join(clean_text(x) for x in modified[:_MAX_RENDER_ROWS])
                    )

        _append_group(
            "Meshes", self.added_meshes, self.removed_meshes, self.modified_meshes,
            self.renamed_meshes,
        )
        _append_group(
            "Materials", self.added_materials, self.removed_materials, self.modified_materials,
            self.renamed_materials,
        )
        _append_group(
            "Animations", self.added_animations, self.removed_animations,
            self.modified_animations, self.renamed_animations,
        )
        _append_group(
            "Nodes", self.added_nodes, self.removed_nodes, self.modified_nodes,
            self.renamed_nodes,
        )
        _append_group(
            "Textures", self.added_textures, self.removed_textures, self.modified_textures
        )
        return "\n".join(lines)

    def to_markdown(self) -> str:
        breaking_cnt = sum(1 for f in self.findings if f.severity == "BREAKING")
        warn_cnt = sum(1 for f in self.findings if f.severity == "WARNING")
        info_cnt = sum(1 for f in self.findings if f.severity == "INFO")

        lines: list[str] = [
            "## glbdiff Report",
            "",
            f"- **Old:** {md_code(self.old_asset.path)} ({self.old_asset.container_format})",
            f"- **New:** {md_code(self.new_asset.path)} ({self.new_asset.container_format})",
            f"- **Findings:** {breaking_cnt} BREAKING, {warn_cnt} WARNING, {info_cnt} INFO",
        ]
        if self.scale_ratio is not None:
            lines.append(f"- **World Scale Ratio:** `{self.scale_ratio:.4f}x`")

        if self.semantic_summary:
            lines.extend(["", "### Semantic Summary", ""])
            for entry in self.semantic_summary[:_MAX_RENDER_ROWS]:
                lines.append(f"- {clean_text(entry).replace('`', chr(39))}")
            hidden = len(self.semantic_summary) - _MAX_RENDER_ROWS
            if hidden > 0:
                lines.append(f"- ... ({hidden} more entries omitted)")

        lines.extend(
            [
                "",
                "| Metric | Old | New | Delta | Change |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, m in self.metrics.items():
            lines.append(
                f"| `{key}` | {m.old_val} | {m.new_val} | {_fmt_delta(m.delta)} | {_fmt_pct(m.pct_change)} |"
            )

        if self.findings:
            lines.extend(["", "### Diagnostics", ""])
            for f in self.findings[:_MAX_RENDER_ROWS]:
                lines.append(
                    f"- **[{f.severity}] `{f.code}`** ({md_code(f.subject)}): "
                    f"{clean_text(f.message).replace('`', chr(39))}"
                )
            hidden = len(self.findings) - _MAX_RENDER_ROWS
            if hidden > 0:
                lines.append(f"- ... ({hidden} more findings omitted)")

        sections = [
            ("Meshes", self.added_meshes, self.removed_meshes, self.modified_meshes,
             self.renamed_meshes),
            ("Materials", self.added_materials, self.removed_materials,
             self.modified_materials, self.renamed_materials),
            ("Animations", self.added_animations, self.removed_animations,
             self.modified_animations, self.renamed_animations),
            ("Nodes", self.added_nodes, self.removed_nodes, self.modified_nodes,
             self.renamed_nodes),
            ("Textures", self.added_textures, self.removed_textures,
             self.modified_textures, []),
        ]
        for title, added, removed, modified, renamed in sections:
            if added or removed or modified or renamed:
                lines.extend(["", f"### {title}", ""])
                if renamed:
                    lines.append(
                        "- Renamed: "
                        + ", ".join(
                            f"{md_code(old)} -> {md_code(new)}"
                            for old, new in renamed[:_MAX_RENDER_ROWS]
                        )
                    )
                if added:
                    lines.append(
                        "- Added: "
                        + ", ".join(md_code(x) for x in added[:_MAX_RENDER_ROWS])
                    )
                if removed:
                    lines.append(
                        "- Removed: "
                        + ", ".join(md_code(x) for x in removed[:_MAX_RENDER_ROWS])
                    )
                if modified:
                    lines.append(
                        "- Modified: "
                        + ", ".join(md_code(x) for x in modified[:_MAX_RENDER_ROWS])
                    )

        return "\n".join(lines)
