from __future__ import annotations

import array
import math
import sys
from dataclasses import dataclass

from glbdiff.models import (
    AABB,
    AnimationSummary,
    AssetSummary,
    DiagnosticFinding,
    DiffReport,
    MaterialSummary,
    MeshSummary,
    MetricDelta,
    NodeSummary,
    Severity,
    TextureSummary,
)
from glbdiff.textures import hash_distance, perceptual_hash, same_png_pixels

MAX_FINDINGS = 5000
MAX_SUMMARY = 500
# Largest per-component difference in NORMAL/TANGENT treated as rounding.
# Re-exporting an unchanged model from Blender moves them by up to 0.0005.
DIRECTION_TOLERANCE = 0.002
# Pixels decoded per diff to judge changed PNGs visually (one 2048x2048 pair);
# past it, changed textures are still reported, without a visual score.
MAX_VISUAL_PIXELS = 2 * 2048 * 2048


@dataclass
class DiffOptions:
    """Tolerance profile for semantic diffing.

    ``strict`` treats renames as breaking (names are an API for engine code)
    and flags small drifts; ``lenient`` only surfaces large changes.
    """

    profile: str = "default"
    position_tol: float = 1e-4
    move_warning_distance: float = 1.0
    scale_warning_ratio: float = 2.0
    duration_tol_sec: float = 0.05
    triangle_spike_pct: float = 20.0
    texture_spike_pct: float = 25.0
    rename_severity: Severity = "WARNING"
    keyframe_edit_severity: Severity = "INFO"
    texture_change_severity: Severity = "WARNING"
    mesh_data_severity: Severity = "INFO"

    @classmethod
    def from_profile(cls, profile: str) -> DiffOptions:
        name = profile.lower().strip()
        if name == "default":
            return cls(profile="default")
        if name == "strict":
            return cls(
                profile="strict",
                position_tol=1e-5,
                move_warning_distance=0.1,
                scale_warning_ratio=1.5,
                duration_tol_sec=0.01,
                triangle_spike_pct=10.0,
                texture_spike_pct=10.0,
                rename_severity="BREAKING",
                keyframe_edit_severity="WARNING",
                texture_change_severity="WARNING",
                mesh_data_severity="WARNING",
            )
        if name == "lenient":
            return cls(
                profile="lenient",
                position_tol=1e-3,
                move_warning_distance=5.0,
                scale_warning_ratio=4.0,
                duration_tol_sec=0.25,
                triangle_spike_pct=50.0,
                texture_spike_pct=50.0,
                rename_severity="INFO",
                keyframe_edit_severity="INFO",
                texture_change_severity="INFO",
            )
        raise ValueError(f"Unknown diff profile: {profile!r} (use strict/default/lenient)")


def _metric_delta(old_val: int | float, new_val: int | float) -> MetricDelta:
    delta = new_val - old_val
    if old_val == 0:
        pct_change: float | None = 0.0 if new_val == 0 else None
    else:
        pct_change = ((new_val - old_val) / old_val) * 100.0
    return MetricDelta(old_val=old_val, new_val=new_val, delta=delta, pct_change=pct_change)


def _aabb_differs(a: AABB | None, b: AABB | None, tol: float = 1e-5) -> bool:
    if a is None and b is None:
        return False
    if a is None or b is None:
        return True
    return any(
        abs(a.min_pt[i] - b.min_pt[i]) > tol or abs(a.max_pt[i] - b.max_pt[i]) > tol
        for i in range(3)
    )


def _same_directions(old_m: MeshSummary, new_m: MeshSummary, name: str) -> bool:
    """True when two sets of unit vectors differ by exporter rounding only."""
    if old_m.read_data is None or new_m.read_data is None:
        return False
    old_data, new_data = old_m.read_data(name), new_m.read_data(name)
    if old_data is None or new_data is None or len(old_data) != len(new_data):
        return False
    for old_part, new_part in zip(old_data, new_data):
        if not (old_part.is_float and new_part.is_float):
            return False
        if len(old_part.raw) != len(new_part.raw):
            return False
        a, b = array.array("f", old_part.raw), array.array("f", new_part.raw)
        if sys.byteorder == "big":
            a.byteswap()
            b.byteswap()
        if not all(abs(x - y) <= DIRECTION_TOLERANCE for x, y in zip(a, b)):
            return False
    return True


def _edited_data(old_m: MeshSummary, new_m: MeshSummary) -> list[str]:
    """Names of the vertex data whose content changed."""
    shared = sorted(old_m.data_hashes.keys() & new_m.data_hashes.keys())
    changed = [n for n in shared if old_m.data_hashes[n] != new_m.data_hashes[n]]
    if old_m.vertex_count == new_m.vertex_count:
        return [
            n for n in changed
            if n not in ("NORMAL", "TANGENT") or not _same_directions(old_m, new_m, n)
        ]
    if old_m.triangle_count != new_m.triangle_count:
        return []  # Remodelled: the counts already say so.
    # Exporters split or merge vertices at seams, which shifts every row.
    # Compare the distinct values, so only new or lost values count.
    if old_m.read_data is None or new_m.read_data is None:
        return []
    edited = []
    for name in changed:
        if name in ("NORMAL", "TANGENT", "INDICES"):
            continue  # Follow from the split itself.
        old_data, new_data = old_m.read_data(name), new_m.read_data(name)
        if old_data is None or new_data is None:
            continue
        values = [
            {
                (part.element_size, part.raw[i : i + part.element_size])
                for part in data
                for i in range(0, len(part.raw), part.element_size)
            }
            for data in (old_data, new_data)
        ]
        if values[0] != values[1]:
            edited.append(name)
    return edited


def _shape_key(mesh: MeshSummary) -> str:
    """Fingerprint without the vertex count, which re-exports can change."""
    counts = mesh.fingerprint.split("|")[0]
    return counts.split("/", 1)[-1] if mesh.triangle_count else counts


def _mesh_modified(old_m: MeshSummary, new_m: MeshSummary, edited: list[str]) -> bool:
    return (
        old_m.primitive_count != new_m.primitive_count
        or old_m.vertex_count != new_m.vertex_count
        or old_m.triangle_count != new_m.triangle_count
        or old_m.attributes != new_m.attributes
        or old_m.morph_target_count != new_m.morph_target_count
        or [t.name for t in old_m.morph_targets] != [t.name for t in new_m.morph_targets]
        or [t.position_hash for t in old_m.morph_targets]
        != [t.position_hash for t in new_m.morph_targets]
        or old_m.material_names != new_m.material_names
        or old_m.is_draco_compressed != new_m.is_draco_compressed
        or old_m.is_meshopt_compressed != new_m.is_meshopt_compressed
        or old_m.fingerprint != new_m.fingerprint
        or old_m.data_hashes.keys() != new_m.data_hashes.keys()
        or bool(edited)
        or _aabb_differs(old_m.local_aabb, new_m.local_aabb)
    )


def _material_modified(old_mat: MaterialSummary, new_mat: MaterialSummary) -> bool:
    if (
        old_mat.alpha_mode != new_mat.alpha_mode
        or old_mat.double_sided != new_mat.double_sided
        or old_mat.texture_count != new_mat.texture_count
        or old_mat.texture_slots != new_mat.texture_slots
        or old_mat.texture_hashes != new_mat.texture_hashes
        or old_mat.extensions != new_mat.extensions
        or abs(old_mat.metallic_factor - new_mat.metallic_factor) > 1e-5
        or abs(old_mat.roughness_factor - new_mat.roughness_factor) > 1e-5
        or abs(old_mat.alpha_cutoff - new_mat.alpha_cutoff) > 1e-5
    ):
        return True
    if any(abs(old_mat.base_color[i] - new_mat.base_color[i]) > 1e-5 for i in range(4)):
        return True
    return any(
        abs(old_mat.emissive_factor[i] - new_mat.emissive_factor[i]) > 1e-5 for i in range(3)
    )


def _animation_modified(old_a: AnimationSummary, new_a: AnimationSummary) -> bool:
    if (
        old_a.channel_count != new_a.channel_count
        or old_a.sampler_count != new_a.sampler_count
        or old_a.target_paths != new_a.target_paths
        or old_a.keyframe_count != new_a.keyframe_count
        or abs(old_a.duration_sec - new_a.duration_sec) > 1e-4
    ):
        return True
    old_channels = sorted(
        (c.target_node or "", c.path, c.interpolation, c.keyframe_count, c.value_hash or "")
        for c in old_a.channels
    )
    new_channels = sorted(
        (c.target_node or "", c.path, c.interpolation, c.keyframe_count, c.value_hash or "")
        for c in new_a.channels
    )
    return old_channels != new_channels


def _visual_distance(
    old: TextureSummary, new: TextureSummary, budget: int
) -> tuple[int | None, int]:
    """(perceptual distance or None if unknown, remaining pixel budget)."""
    if not old.png_data or not new.png_data:
        return None, budget
    if (old.width, old.height) != (new.width, new.height):
        return None, budget
    if same_png_pixels(old.png_data, new.png_data):
        return 0, budget
    cost = 2 * (old.width or 0) * (old.height or 0)
    if cost > budget:
        return None, budget
    for tex in (old, new):
        if tex.perceptual_hash is None:
            tex.perceptual_hash = perceptual_hash(tex.png_data, tex.mime_type)
    return hash_distance(old.perceptual_hash, new.perceptual_hash), budget - cost


def _match_renames(
    removed: list[str],
    added: list[str],
    key_of_old: dict[str, str],
    key_of_new: dict[str, str],
) -> list[tuple[str, str]]:
    """Greedily pair removed/added items sharing an identity key."""
    pairs: list[tuple[str, str]] = []
    available = list(added)
    for old_name in removed:
        key = key_of_old.get(old_name)
        if not key:
            continue
        for candidate in available:
            if key_of_new.get(candidate) == key:
                pairs.append((old_name, candidate))
                available.remove(candidate)
                break
    return pairs


def diff_assets(
    old: AssetSummary,
    new: AssetSummary,
    options: DiffOptions | None = None,
    profile: str | None = None,
) -> DiffReport:
    if options is None:
        options = DiffOptions.from_profile(profile or "default")
    elif profile is not None:
        options = DiffOptions.from_profile(profile)

    findings: list[DiagnosticFinding] = []
    summary: list[str] = []
    truncated = 0

    def add(code: str, severity: Severity, subject: str, message: str) -> None:
        nonlocal truncated
        if len(findings) >= MAX_FINDINGS:
            truncated += 1
            return
        findings.append(
            DiagnosticFinding(code=code, severity=severity, subject=subject, message=message)
        )

    def note(entry: str) -> None:
        if len(summary) < MAX_SUMMARY:
            summary.append(entry)

    old_joint_count = sum(s.joint_count for s in old.skins)
    new_joint_count = sum(s.joint_count for s in new.skins)
    metrics: dict[str, MetricDelta] = {
        "file_size_bytes": _metric_delta(old.file_size_bytes, new.file_size_bytes),
        "total_vertices": _metric_delta(old.total_vertices, new.total_vertices),
        "total_triangles": _metric_delta(old.total_triangles, new.total_triangles),
        "drawn_triangles": _metric_delta(old.drawn_triangles, new.drawn_triangles),
        "total_primitives": _metric_delta(old.total_primitives, new.total_primitives),
        "total_texture_bytes": _metric_delta(old.total_texture_bytes, new.total_texture_bytes),
        "total_texture_vram_bytes": _metric_delta(
            old.total_texture_vram_bytes, new.total_texture_vram_bytes
        ),
        "node_count": _metric_delta(old.node_count, new.node_count),
        "mesh_count": _metric_delta(old.mesh_count, new.mesh_count),
        "material_count": _metric_delta(len(old.materials), len(new.materials)),
        "texture_count": _metric_delta(len(old.textures), len(new.textures)),
        "animation_count": _metric_delta(len(old.animations), len(new.animations)),
        "keyframe_count": _metric_delta(
            sum(a.keyframe_count for a in old.animations),
            sum(a.keyframe_count for a in new.animations),
        ),
        "joint_count": _metric_delta(old_joint_count, new_joint_count),
    }

    scale_ratio: float | None = None
    if (
        old.world_aabb is not None
        and new.world_aabb is not None
        and old.world_aabb.diagonal > 1e-6
        and new.world_aabb.diagonal > 1e-6
    ):
        scale_ratio = new.world_aabb.diagonal / old.world_aabb.diagonal
        if not math.isfinite(scale_ratio):
            scale_ratio = None

    # Name-independent node identity, so a renamed node/mesh does not break
    # rename detection for the animations and nodes that reference it.
    def node_identity(asset: AssetSummary, node: NodeSummary) -> str:
        mesh_key = node.mesh_name
        if node.mesh_name is not None:
            for mesh in asset.meshes:
                if mesh.name == node.mesh_name:
                    mesh_key = _shape_key(mesh)
                    break
        return repr(
            (
                mesh_key,
                node.skin_name,
                len(node.children),
                tuple(round(v, 3) for v in node.world_translation),
                tuple(round(v, 3) for v in node.world_scale),
            )
        )

    old_node_identity = {n.name: node_identity(old, n) for n in old.nodes}
    new_node_identity = {n.name: node_identity(new, n) for n in new.nodes}

    # --- Meshes (+ rename detection) ---
    old_meshes = {m.name: m for m in old.meshes}
    new_meshes = {m.name: m for m in new.meshes}
    added_meshes = sorted(new_meshes.keys() - old_meshes.keys())
    removed_meshes = sorted(old_meshes.keys() - new_meshes.keys())
    renamed_meshes = _match_renames(
        removed_meshes,
        added_meshes,
        {n: old_meshes[n].fingerprint.split("|")[0] for n in removed_meshes},
        {n: new_meshes[n].fingerprint.split("|")[0] for n in added_meshes},
    )
    # Second pass: a re-export may also have split or merged vertices.
    matched = {name for pair in renamed_meshes for name in pair}
    renamed_meshes += _match_renames(
        [n for n in removed_meshes if n not in matched],
        [n for n in added_meshes if n not in matched],
        {n: _shape_key(old_meshes[n]) for n in removed_meshes},
        {n: _shape_key(new_meshes[n]) for n in added_meshes},
    )
    renamed_old = {pair[0] for pair in renamed_meshes}
    renamed_new = {pair[1] for pair in renamed_meshes}
    added_meshes = [n for n in added_meshes if n not in renamed_new]
    removed_meshes = [n for n in removed_meshes if n not in renamed_old]
    mesh_pairs: list[tuple[str, str]] = [
        (n, n) for n in sorted(old_meshes.keys() & new_meshes.keys())
    ] + renamed_meshes
    edited_data = {
        new_name: _edited_data(old_meshes[old_name], new_meshes[new_name])
        for old_name, new_name in mesh_pairs
    }
    modified_meshes = sorted(
        new_name
        for old_name, new_name in mesh_pairs
        if _mesh_modified(old_meshes[old_name], new_meshes[new_name], edited_data[new_name])
    )
    for old_name, new_name in renamed_meshes:
        add(
            "MESH_RENAMED", options.rename_severity, new_name,
            f"Mesh '{old_name}' was renamed to '{new_name}' (same geometry fingerprint).",
        )
        same_data = (
            not edited_data[new_name]
            and old_meshes[old_name].vertex_count == new_meshes[new_name].vertex_count
        )
        note(
            f"Mesh '{old_name}' renamed to '{new_name}' "
            + ("(geometry unchanged)" if same_data else "(same structure, data edited)")
        )

    # --- Materials (+ rename detection) ---
    old_mats = {m.name: m for m in old.materials}
    new_mats = {m.name: m for m in new.materials}

    def material_key(mat: MaterialSummary) -> str:
        return repr(
            (
                mat.alpha_mode, mat.double_sided,
                round(mat.metallic_factor, 5), round(mat.roughness_factor, 5),
                tuple(round(c, 5) for c in mat.base_color),
                tuple(round(c, 5) for c in mat.emissive_factor),
                sorted(mat.texture_hashes.items()),
            )
        )

    added_materials = sorted(new_mats.keys() - old_mats.keys())
    removed_materials = sorted(old_mats.keys() - new_mats.keys())
    renamed_materials = _match_renames(
        removed_materials, added_materials,
        {n: material_key(old_mats[n]) for n in removed_materials},
        {n: material_key(new_mats[n]) for n in added_materials},
    )
    added_materials = [n for n in added_materials if n not in {p[1] for p in renamed_materials}]
    removed_materials = [n for n in removed_materials if n not in {p[0] for p in renamed_materials}]
    material_pairs = [
        (n, n) for n in sorted(old_mats.keys() & new_mats.keys())
    ] + renamed_materials
    modified_materials = sorted(
        new_name
        for old_name, new_name in material_pairs
        if _material_modified(old_mats[old_name], new_mats[new_name])
    )
    for old_name, new_name in renamed_materials:
        add(
            "MATERIAL_RENAMED", options.rename_severity, new_name,
            f"Material '{old_name}' was renamed to '{new_name}' (same properties/textures).",
        )
        note(f"Material '{old_name}' renamed to '{new_name}'")

    # --- Animations (+ rename detection) ---
    old_anims = {a.name: a for a in old.animations}
    new_anims = {a.name: a for a in new.animations}

    def animation_key(anim: AnimationSummary, identity: dict[str, str]) -> str:
        return repr(
            (
                round(anim.duration_sec, 4),
                sorted(
                    (
                        # Resolve the target through node identity so a
                        # renamed target node still matches.
                        identity.get(c.target_node or "", c.target_node or ""),
                        c.path, c.keyframe_count, c.value_hash or "",
                    )
                    for c in anim.channels
                ),
            )
        )

    added_animations = sorted(new_anims.keys() - old_anims.keys())
    removed_animations = sorted(old_anims.keys() - new_anims.keys())
    renamed_animations = _match_renames(
        removed_animations, added_animations,
        {n: animation_key(old_anims[n], old_node_identity) for n in removed_animations},
        {n: animation_key(new_anims[n], new_node_identity) for n in added_animations},
    )
    added_animations = [n for n in added_animations if n not in {p[1] for p in renamed_animations}]
    removed_animations = [
        n for n in removed_animations if n not in {p[0] for p in renamed_animations}
    ]
    animation_pairs = [
        (n, n) for n in sorted(old_anims.keys() & new_anims.keys())
    ] + renamed_animations
    modified_animations = sorted(
        new_name
        for old_name, new_name in animation_pairs
        if _animation_modified(old_anims[old_name], new_anims[new_name])
    )
    for old_name, new_name in renamed_animations:
        add(
            "ANIMATION_CLIP_RENAMED", options.rename_severity, new_name,
            f"Animation clip '{old_name}' was renamed to '{new_name}' "
            "(same channels/keyframes). Code referencing the old name will break.",
        )
        note(f"Animation clip '{old_name}' renamed to '{new_name}'")

    # --- Nodes (+ rename / moved / scaled) ---
    old_nodes = {n.name: n for n in old.nodes}
    new_nodes = {n.name: n for n in new.nodes}
    joint_names = {j.name for s in old.skins for j in s.joints} | {
        j.name for s in new.skins for j in s.joints
    }

    def node_key(node: NodeSummary, identity: dict[str, str]) -> str:
        return repr((identity.get(node.name), node.parent_name))

    added_nodes = sorted(new_nodes.keys() - old_nodes.keys())
    removed_nodes = sorted(old_nodes.keys() - new_nodes.keys())
    renamed_nodes = _match_renames(
        removed_nodes, added_nodes,
        {n: node_key(old_nodes[n], old_node_identity) for n in removed_nodes},
        {n: node_key(new_nodes[n], new_node_identity) for n in added_nodes},
    )
    added_nodes = [n for n in added_nodes if n not in {p[1] for p in renamed_nodes}]
    removed_nodes = [n for n in removed_nodes if n not in {p[0] for p in renamed_nodes}]
    for old_name, new_name in renamed_nodes:
        note(f"Node '{old_name}' renamed to '{new_name}' (same transform/children)")
        if old_name not in joint_names:
            add(
                "NODE_RENAMED", options.rename_severity, new_name,
                f"Node '{old_name}' was renamed to '{new_name}'.",
            )
    node_pairs = [(n, n) for n in sorted(old_nodes.keys() & new_nodes.keys())] + renamed_nodes
    modified_nodes: list[str] = []
    for old_name, new_name in node_pairs:
        old_node, new_node = old_nodes[old_name], new_nodes[new_name]
        changed = False
        if old_node.parent_name != new_node.parent_name:
            changed = True
            if new_name not in joint_names:
                add(
                    "NODE_REPARENTED", "WARNING", new_name,
                    f"Node '{new_name}' reparented from '{old_node.parent_name}' "
                    f"to '{new_node.parent_name}'.",
                )
            note(
                f"Node '{new_name}' reparented "
                f"{old_node.parent_name or '<root>'} -> {new_node.parent_name or '<root>'}"
            )
        if old_node.mesh_name != new_node.mesh_name:
            changed = True
            add(
                "NODE_MESH_CHANGED", "WARNING", new_name,
                f"Node '{new_name}' mesh changed from '{old_node.mesh_name}' "
                f"to '{new_node.mesh_name}'.",
            )
        if old_node.skin_name != new_node.skin_name:
            changed = True
            add(
                "NODE_SKIN_CHANGED", "WARNING", new_name,
                f"Node '{new_name}' skin changed from '{old_node.skin_name}' "
                f"to '{new_node.skin_name}'.",
            )
        move = math.dist(old_node.world_translation, new_node.world_translation)
        if move > options.position_tol:
            changed = True
            severity: Severity = (
                "WARNING" if move >= options.move_warning_distance else "INFO"
            )
            add(
                "NODE_MOVED", severity, new_name,
                f"Node '{new_name}' moved {move:.4f} units in world space "
                f"({old_node.world_translation} -> {new_node.world_translation}).",
            )
            note(f"Node '{new_name}' moved {move:.3f} units")
        scale_ratios = [
            (new_node.world_scale[i] / old_node.world_scale[i])
            if old_node.world_scale[i] > 1e-9
            else 1.0
            for i in range(3)
        ]
        worst_scale = max(scale_ratios, key=lambda r: abs(math.log(r)) if r > 0 else 0.0)
        if abs(worst_scale - 1.0) > 0.01:
            changed = True
            severity = (
                "WARNING"
                if worst_scale > options.scale_warning_ratio
                or worst_scale < 1.0 / options.scale_warning_ratio
                else "INFO"
            )
            add(
                "NODE_SCALED", severity, new_name,
                f"Node '{new_name}' world scale changed "
                f"{old_node.world_scale} -> {new_node.world_scale} "
                f"(worst axis {worst_scale:.3f}x).",
            )
            note(f"Node '{new_name}' scaled {worst_scale:.3f}x (worst axis)")
        if not old_node.has_matrix and not new_node.has_matrix:
            dot = abs(sum(old_node.rotation[i] * new_node.rotation[i] for i in range(4)))
            if dot < 0.9999:
                changed = True
                angle = math.degrees(2.0 * math.acos(min(1.0, dot)))
                add(
                    "NODE_ROTATED", "INFO", new_name,
                    f"Node '{new_name}' local rotation changed by ~{angle:.1f} degrees.",
                )
                note(f"Node '{new_name}' rotated ~{angle:.1f} degrees")
        if changed:
            modified_nodes.append(new_name)
    modified_nodes = sorted(set(modified_nodes))
    for name in removed_nodes:
        node = old_nodes[name]
        if node.mesh_name or node.skin_name:
            add(
                "NODE_REMOVED", "WARNING", name,
                f"Node '{name}' (mesh={node.mesh_name}, skin={node.skin_name}) was removed.",
            )
            note(f"Node '{name}' removed")
    for name in added_nodes:
        note(f"Node '{name}' added")

    # --- Textures ---
    old_textures = {t.name: t for t in old.textures}
    new_textures = {t.name: t for t in new.textures}
    added_textures = sorted(new_textures.keys() - old_textures.keys())
    removed_textures = sorted(old_textures.keys() - new_textures.keys())
    # Same image bytes under a new name is a rename, not a change.
    renamed_textures = _match_renames(
        removed_textures, added_textures,
        {n: old_textures[n].sha256 or "" for n in removed_textures},
        {n: new_textures[n].sha256 or "" for n in added_textures},
    )
    for old_name, new_name in renamed_textures:
        note(f"Texture '{old_name}' renamed to '{new_name}' (identical bytes)")
    added_textures = [n for n in added_textures if n not in {p[1] for p in renamed_textures}]
    removed_textures = [n for n in removed_textures if n not in {p[0] for p in renamed_textures}]
    modified_textures: list[str] = []
    pixel_budget = MAX_VISUAL_PIXELS
    for name in sorted(old_textures.keys() & new_textures.keys()):
        old_tex, new_tex = old_textures[name], new_textures[name]
        if (
            old_tex.sha256 != new_tex.sha256
            or old_tex.width != new_tex.width
            or old_tex.height != new_tex.height
            or old_tex.mime_type != new_tex.mime_type
        ):
            modified_textures.append(name)
            distance, pixel_budget = _visual_distance(old_tex, new_tex, pixel_budget)
            dims_changed = (old_tex.width, old_tex.height) != (new_tex.width, new_tex.height)
            if distance is not None and distance <= 8 and not dims_changed:
                add(
                    "TEXTURE_REENCODED", "INFO", name,
                    f"Texture '{name}' bytes changed but the image is visually "
                    f"near-identical (perceptual distance {distance}/64); "
                    "likely a re-encode.",
                )
                note(f"Texture '{name}' re-encoded (visually unchanged)")
            else:
                detail = (
                    f"perceptual distance {distance}/64" if distance is not None
                    else "size changed" if dims_changed
                    else "not compared visually"
                )
                add(
                    "TEXTURE_CHANGED", options.texture_change_severity, name,
                    f"Texture '{name}' image changed "
                    f"({old_tex.width}x{old_tex.height} {old_tex.mime_type} -> "
                    f"{new_tex.width}x{new_tex.height} {new_tex.mime_type}, {detail}).",
                )
                note(f"Texture '{name}' image changed ({detail})")
    for name in removed_textures:
        note(f"Texture '{name}' removed")
    for name in added_textures:
        note(f"Texture '{name}' added")

    # 1 & 2: Scale checks
    if scale_ratio is not None:
        if (90.0 <= scale_ratio <= 110.0) or (0.009 <= scale_ratio <= 0.011):
            add(
                "UNIT_SCALE_100X_SHIFT", "BREAKING", "world_aabb",
                f"World bounding diagonal shifted by {scale_ratio:.4f}x "
                "(likely meters/centimeters export unit mismatch).",
            )
            note(f"World scale shifted {scale_ratio:.2f}x (unit mismatch?)")
        elif scale_ratio > options.scale_warning_ratio or scale_ratio < 1.0 / options.scale_warning_ratio:
            add(
                "LARGE_SCALE_DRIFT", "WARNING", "world_aabb",
                f"World bounding diagonal drifted by {scale_ratio:.4f}x.",
            )
            note(f"World scale drifted {scale_ratio:.2f}x")

    # 3 & 4: Skeleton joints, reparenting, order, IBM
    old_skins = {s.name: s for s in old.skins}
    new_skins = {s.name: s for s in new.skins}
    for s_name in sorted(old_skins.keys()):
        old_skin = old_skins[s_name]
        if s_name not in new_skins:
            add(
                "SKELETON_JOINT_REMOVED", "BREAKING", s_name,
                f"Entire skin '{s_name}' ({old_skin.joint_count} joints) was removed.",
            )
            note(f"Skin '{s_name}' removed ({old_skin.joint_count} joints)")
            continue
        new_skin = new_skins[s_name]
        old_joints = {j.name: j for j in old_skin.joints}
        new_joints = {j.name: j for j in new_skin.joints}
        for j_name in sorted(old_joints.keys() - new_joints.keys()):
            add(
                "SKELETON_JOINT_REMOVED", "BREAKING", j_name,
                f"Joint '{j_name}' was removed from skin '{s_name}'.",
            )
            note(f"Joint '{j_name}' removed from skin '{s_name}'")
        for j_name in sorted(new_joints.keys() - old_joints.keys()):
            add(
                "SKELETON_JOINT_ADDED", "INFO", j_name,
                f"Joint '{j_name}' was added to skin '{s_name}'.",
            )
            note(f"Joint '{j_name}' added to skin '{s_name}'")
        for j_name in sorted(old_joints.keys() & new_joints.keys()):
            if old_joints[j_name].parent_name != new_joints[j_name].parent_name:
                add(
                    "SKELETON_JOINT_REPARENTED", "BREAKING", j_name,
                    f"Joint '{j_name}' in skin '{s_name}' reparented from "
                    f"'{old_joints[j_name].parent_name}' to "
                    f"'{new_joints[j_name].parent_name}'.",
                )
        old_order = [j.name for j in old_skin.joints]
        new_order = [j.name for j in new_skin.joints]
        if old_order != new_order and set(old_order) == set(new_order):
            add(
                "SKELETON_JOINT_ORDER_CHANGED", "WARNING", s_name,
                f"Joint order in skin '{s_name}' changed; index-based skinning "
                "bindings will point at different joints.",
            )
            note(f"Skin '{s_name}' joint order changed")
        if (
            old_skin.inverse_bind_hash
            and new_skin.inverse_bind_hash
            and old_skin.inverse_bind_hash != new_skin.inverse_bind_hash
        ):
            add(
                "SKELETON_BIND_POSE_CHANGED", "WARNING", s_name,
                f"Inverse bind matrices of skin '{s_name}' changed (bind pose edited).",
            )
            note(f"Skin '{s_name}' bind pose changed")
        if old_skin.skeleton_name != new_skin.skeleton_name:
            add(
                "SKELETON_ROOT_CHANGED", "WARNING", s_name,
                f"Skin '{s_name}' skeleton root changed from "
                f"'{old_skin.skeleton_name}' to '{new_skin.skeleton_name}'.",
            )

    # 5 & 6: Animations (clips, duration, channels, keyframes)
    for a_name in removed_animations:
        add(
            "ANIMATION_CLIP_REMOVED", "BREAKING", a_name,
            f"Animation clip '{a_name}' was removed.",
        )
        note(f"Animation clip '{a_name}' removed")
    for a_name in added_animations:
        note(f"Animation clip '{a_name}' added")
    for old_name, new_name in animation_pairs:
        old_anim, new_anim = old_anims[old_name], new_anims[new_name]
        if abs(new_anim.duration_sec - old_anim.duration_sec) > options.duration_tol_sec:
            add(
                "ANIMATION_DURATION_CHANGED", "WARNING", new_name,
                f"Animation clip '{new_name}' duration changed from "
                f"{old_anim.duration_sec:.3f}s to {new_anim.duration_sec:.3f}s.",
            )
            note(
                f"Clip '{new_name}' duration {old_anim.duration_sec:.2f}s -> "
                f"{new_anim.duration_sec:.2f}s"
            )
        old_channels = {c.key: c for c in old_anim.channels}
        new_channels = {c.key: c for c in new_anim.channels}
        removed_channels = sorted(
            old_channels.keys() - new_channels.keys(), key=lambda k: (k[0] or "", k[1])
        )
        added_channels = sorted(
            new_channels.keys() - old_channels.keys(), key=lambda k: (k[0] or "", k[1])
        )
        # Pair a removed+added channel with the same path as a retarget.
        retargeted: list[tuple[tuple[str | None, str], tuple[str | None, str]]] = []
        remaining_added = list(added_channels)
        remaining_removed: list[tuple[str | None, str]] = []
        for key in removed_channels:
            match = next((k for k in remaining_added if k[1] == key[1]), None)
            if match is not None:
                retargeted.append((key, match))
                remaining_added.remove(match)
            else:
                remaining_removed.append(key)
        for (old_node, path), (new_node, _p) in retargeted:
            add(
                "ANIMATION_CHANNEL_RETARGETED", "WARNING", new_name,
                f"Clip '{new_name}' {path} channel retargeted from node "
                f"'{old_node}' to '{new_node}'.",
            )
            note(f"Clip '{new_name}' {path} channel retargeted {old_node} -> {new_node}")
        for node_name, path in remaining_removed:
            add(
                "ANIMATION_CHANNEL_REMOVED", "WARNING", new_name,
                f"Clip '{new_name}' lost its {path} channel on node '{node_name}'.",
            )
            note(f"Clip '{new_name}' lost {path} channel on '{node_name}'")
        for node_name, path in remaining_added:
            add(
                "ANIMATION_CHANNEL_ADDED", "INFO", new_name,
                f"Clip '{new_name}' gained a {path} channel on node '{node_name}'.",
            )
        for key in sorted(old_channels.keys() & new_channels.keys(), key=lambda k: (k[0] or "", k[1])):
            old_ch, new_ch = old_channels[key], new_channels[key]
            label = f"{key[0]}.{key[1]}"
            if old_ch.interpolation != new_ch.interpolation:
                add(
                    "ANIMATION_INTERPOLATION_CHANGED", "INFO", new_name,
                    f"Clip '{new_name}' channel {label} interpolation changed "
                    f"{old_ch.interpolation} -> {new_ch.interpolation}.",
                )
            if old_ch.keyframe_count != new_ch.keyframe_count:
                add(
                    "ANIMATION_KEYFRAME_COUNT_CHANGED", "INFO", new_name,
                    f"Clip '{new_name}' channel {label} keyframes "
                    f"{old_ch.keyframe_count} -> {new_ch.keyframe_count}.",
                )
                note(
                    f"Clip '{new_name}' {label} keyframes "
                    f"{old_ch.keyframe_count} -> {new_ch.keyframe_count}"
                )
            elif (
                old_ch.value_hash
                and new_ch.value_hash
                and old_ch.value_hash != new_ch.value_hash
            ):
                add(
                    "ANIMATION_KEYFRAMES_EDITED", options.keyframe_edit_severity, new_name,
                    f"Clip '{new_name}' channel {label} keyframe values were "
                    "edited (same count and duration).",
                )
                note(f"Clip '{new_name}' {label} keyframe values edited")

    # 7, 8 & 9: Meshes (UVs, morph targets, removals, compression)
    for old_name, new_name in mesh_pairs:
        old_m, new_m = old_meshes[old_name], new_meshes[new_name]
        old_uvs = {a for a in old_m.attributes if a.startswith("TEXCOORD_")}
        new_uvs = {a for a in new_m.attributes if a.startswith("TEXCOORD_")}
        for uv in sorted(old_uvs - new_uvs):
            add(
                "UV_CHANNEL_DROPPED", "BREAKING", new_name,
                f"UV channel '{uv}' was dropped from mesh '{new_name}'.",
            )
            note(f"Mesh '{new_name}' dropped {uv}")
        for attr in sorted(set(old_m.attributes) - set(new_m.attributes) - old_uvs):
            add(
                "ATTRIBUTE_DROPPED", "WARNING", new_name,
                f"Attribute '{attr}' was dropped from mesh '{new_name}'.",
            )
        if old_m.morph_target_count > new_m.morph_target_count:
            add(
                "MORPH_TARGETS_DROPPED", "BREAKING", new_name,
                f"Mesh '{new_name}' morph targets dropped from "
                f"{old_m.morph_target_count} to {new_m.morph_target_count}.",
            )
            note(
                f"Mesh '{new_name}' morph targets "
                f"{old_m.morph_target_count} -> {new_m.morph_target_count}"
            )
        old_morphs = {t.name: t for t in old_m.morph_targets}
        new_morphs = {t.name: t for t in new_m.morph_targets}
        named = lambda n: not (n.startswith("target_") and n[7:].isdigit())  # noqa: E731
        for t_name in sorted(old_morphs.keys() - new_morphs.keys()):
            if named(t_name):
                # A same-hash target under a new name is a rename.
                match = next(
                    (
                        n for n in new_morphs.keys() - old_morphs.keys()
                        if old_morphs[t_name].position_hash
                        and old_morphs[t_name].position_hash == new_morphs[n].position_hash
                    ),
                    None,
                )
                if match is not None:
                    add(
                        "MORPH_TARGET_RENAMED", options.rename_severity, new_name,
                        f"Morph target '{t_name}' on mesh '{new_name}' was "
                        f"renamed to '{match}'.",
                    )
                    note(f"Morph target '{t_name}' renamed to '{match}' on '{new_name}'")
                elif old_m.morph_target_count <= new_m.morph_target_count:
                    add(
                        "MORPH_TARGET_REMOVED", "BREAKING", new_name,
                        f"Morph target '{t_name}' was removed from mesh '{new_name}'.",
                    )
                    note(f"Morph target '{t_name}' removed from '{new_name}'")
        for t_name in sorted(old_morphs.keys() & new_morphs.keys()):
            old_t, new_t = old_morphs[t_name], new_morphs[t_name]
            if (
                old_t.position_hash
                and new_t.position_hash
                and old_t.position_hash != new_t.position_hash
            ):
                add(
                    "MORPH_TARGET_EDITED", "INFO", new_name,
                    f"Morph target '{t_name}' on mesh '{new_name}' was edited.",
                )
                note(f"Morph target '{t_name}' on '{new_name}' edited")
        if old_m.is_draco_compressed != new_m.is_draco_compressed or (
            old_m.is_meshopt_compressed != new_m.is_meshopt_compressed
        ):
            add(
                "COMPRESSION_CHANGED", "INFO", new_name,
                f"Mesh '{new_name}' compression changed "
                f"(draco {old_m.is_draco_compressed}->{new_m.is_draco_compressed}, "
                f"meshopt {old_m.is_meshopt_compressed}->{new_m.is_meshopt_compressed}).",
            )
            note(f"Mesh '{new_name}' compression changed")
        if (
            old_m.vertex_count != new_m.vertex_count
            or old_m.triangle_count != new_m.triangle_count
        ):
            note(
                f"Mesh '{new_name}' verts {old_m.vertex_count} -> {new_m.vertex_count}, "
                f"tris {old_m.triangle_count} -> {new_m.triangle_count}"
            )
        edited = edited_data[new_name]
        if edited:
            same = (
                "vertex/triangle counts"
                if old_m.vertex_count == new_m.vertex_count
                else "triangle count"
            )
            add(
                "MESH_DATA_CHANGED", options.mesh_data_severity, new_name,
                f"Mesh '{new_name}' data edited with the same {same}: {', '.join(edited)}.",
            )
            note(f"Mesh '{new_name}' data edited (same {same}): {', '.join(edited)}")
        elif (
            old_m.vertex_count == new_m.vertex_count
            and old_m.triangle_count == new_m.triangle_count
            and old_m.fingerprint != new_m.fingerprint
            and old_name == new_name
        ):
            note(f"Mesh '{new_name}' geometry edited (same counts)")
    for m_name in removed_meshes:
        add("MESH_REMOVED", "BREAKING", m_name, f"Mesh '{m_name}' was removed.")
        note(f"Mesh '{m_name}' removed")
    for m_name in added_meshes:
        note(f"Mesh '{m_name}' added")

    # 10: Materials (alpha mode, slots, properties, removal)
    for old_name, new_name in material_pairs:
        old_mat, new_mat = old_mats[old_name], new_mats[new_name]
        if old_mat.alpha_mode != new_mat.alpha_mode:
            add(
                "MATERIAL_ALPHA_MODE_CHANGED", "WARNING", new_name,
                f"Material '{new_name}' alphaMode changed from "
                f"'{old_mat.alpha_mode}' to '{new_mat.alpha_mode}'.",
            )
            note(f"Material '{new_name}' alphaMode {old_mat.alpha_mode} -> {new_mat.alpha_mode}")
        for slot in sorted(set(old_mat.texture_hashes) | set(new_mat.texture_hashes)):
            old_hash = old_mat.texture_hashes.get(slot)
            new_hash = new_mat.texture_hashes.get(slot)
            if slot not in new_mat.texture_hashes:
                add(
                    "MATERIAL_TEXTURE_REMOVED", "WARNING", new_name,
                    f"Material '{new_name}' lost its {slot} texture "
                    f"('{old_mat.texture_slots.get(slot)}').",
                )
                note(f"Material '{new_name}' lost {slot} texture")
            elif slot not in old_mat.texture_hashes:
                add(
                    "MATERIAL_TEXTURE_ADDED", "INFO", new_name,
                    f"Material '{new_name}' gained a {slot} texture "
                    f"('{new_mat.texture_slots.get(slot)}').",
                )
                note(f"Material '{new_name}' gained {slot} texture")
            elif old_hash and new_hash and old_hash != new_hash:
                add(
                    "MATERIAL_TEXTURE_CHANGED", "INFO", new_name,
                    f"Material '{new_name}' {slot} texture image changed "
                    f"('{old_mat.texture_slots.get(slot)}' -> "
                    f"'{new_mat.texture_slots.get(slot)}').",
                )
                note(f"Material '{new_name}' {slot} texture swapped")
        property_changes: list[str] = []
        if old_mat.double_sided != new_mat.double_sided:
            property_changes.append(
                f"doubleSided {old_mat.double_sided}->{new_mat.double_sided}"
            )
        if abs(old_mat.metallic_factor - new_mat.metallic_factor) > 1e-5:
            property_changes.append(
                f"metallic {old_mat.metallic_factor:.3f}->{new_mat.metallic_factor:.3f}"
            )
        if abs(old_mat.roughness_factor - new_mat.roughness_factor) > 1e-5:
            property_changes.append(
                f"roughness {old_mat.roughness_factor:.3f}->{new_mat.roughness_factor:.3f}"
            )
        if abs(old_mat.alpha_cutoff - new_mat.alpha_cutoff) > 1e-5:
            property_changes.append(
                f"alphaCutoff {old_mat.alpha_cutoff:.3f}->{new_mat.alpha_cutoff:.3f}"
            )
        if any(abs(old_mat.base_color[i] - new_mat.base_color[i]) > 1e-5 for i in range(4)):
            property_changes.append("baseColorFactor changed")
        if any(
            abs(old_mat.emissive_factor[i] - new_mat.emissive_factor[i]) > 1e-5
            for i in range(3)
        ):
            property_changes.append("emissiveFactor changed")
        if property_changes:
            add(
                "MATERIAL_PROPERTY_CHANGED", "INFO", new_name,
                f"Material '{new_name}' properties changed: "
                + ", ".join(property_changes)
                + ".",
            )
            note(f"Material '{new_name}' properties changed ({', '.join(property_changes)})")
    for mat_name in removed_materials:
        add(
            "MATERIAL_REMOVED", "WARNING", mat_name,
            f"Material '{mat_name}' was removed.",
        )
        note(f"Material '{mat_name}' removed")
    for mat_name in added_materials:
        note(f"Material '{mat_name}' added")

    # Extensions / generator
    for ext in sorted(set(new.extensions_required) - set(old.extensions_required)):
        severity: Severity = "WARNING" if ext in new.unsupported_extensions else "INFO"
        add(
            "EXTENSION_REQUIRED_ADDED", severity, ext,
            f"New asset requires extension {ext}"
            + (" which glbdiff does not understand." if severity == "WARNING" else "."),
        )
        note(f"Extension {ext} now required")
    for ext in sorted(set(old.extensions_used) - set(new.extensions_used)):
        note(f"Extension {ext} no longer used")
    if old.generator != new.generator:
        note(f"Generator changed: {old.generator} -> {new.generator}")

    # 11: Triangle spike
    tri_pct = metrics["total_triangles"].pct_change
    if old.total_triangles > 0 and tri_pct is not None and tri_pct > options.triangle_spike_pct:
        add(
            "TRIANGLE_SPIKE", "WARNING", "total_triangles",
            f"Triangle count increased by {tri_pct:.2f}% "
            f"({old.total_triangles} -> {new.total_triangles}).",
        )
    drawn_pct = metrics["drawn_triangles"].pct_change
    if (
        drawn_pct is not None
        and drawn_pct > options.triangle_spike_pct
        and not (tri_pct is not None and tri_pct > options.triangle_spike_pct)
    ):
        add(
            "TRIANGLE_SPIKE", "WARNING", "drawn_triangles",
            f"Drawn triangle count increased by {drawn_pct:.2f}% "
            f"({old.drawn_triangles} -> {new.drawn_triangles}).",
        )

    # 12: Texture memory spike (payload and estimated VRAM)
    tex_pct = metrics["total_texture_bytes"].pct_change
    if old.total_texture_bytes > 0 and tex_pct is not None and tex_pct > options.texture_spike_pct:
        add(
            "TEXTURE_MEMORY_SPIKE", "WARNING", "total_texture_bytes",
            f"Texture payload increased by {tex_pct:.2f}% "
            f"({old.total_texture_bytes} -> {new.total_texture_bytes} bytes).",
        )
    vram_pct = metrics["total_texture_vram_bytes"].pct_change
    if (
        old.total_texture_vram_bytes > 0
        and vram_pct is not None
        and vram_pct > options.texture_spike_pct
        and not (tex_pct is not None and tex_pct > options.texture_spike_pct)
    ):
        add(
            "TEXTURE_VRAM_SPIKE", "WARNING", "total_texture_vram_bytes",
            f"Estimated texture VRAM increased by {vram_pct:.2f}% "
            f"({old.total_texture_vram_bytes} -> {new.total_texture_vram_bytes} bytes).",
        )

    # 13: Asset optimized (only when no breaking changes or budget spike warnings exist)
    size_pct = metrics["file_size_bytes"].pct_change
    has_breaking = any(f.severity == "BREAKING" for f in findings)
    has_budget_spike = any(
        f.code in ("TRIANGLE_SPIKE", "TEXTURE_MEMORY_SPIKE", "TEXTURE_VRAM_SPIKE")
        for f in findings
    )
    if not has_breaking and not has_budget_spike and (
        (tri_pct is not None and tri_pct <= -5.0)
        or (size_pct is not None and size_pct <= -5.0)
    ):
        parts: list[str] = []
        if tri_pct is not None and tri_pct <= -5.0:
            parts.append(f"triangles {tri_pct:.2f}%")
        if size_pct is not None and size_pct <= -5.0:
            parts.append(f"file size {size_pct:.2f}%")
        add(
            "ASSET_OPTIMIZED", "INFO", "asset",
            f"Asset optimized with zero breaking changes ({', '.join(parts)}).",
        )

    if truncated:
        findings.append(
            DiagnosticFinding(
                code="FINDINGS_TRUNCATED",
                severity="INFO",
                subject="asset",
                message=f"{truncated} further findings omitted (cap {MAX_FINDINGS}).",
            )
        )
    if not summary:
        note("No semantic changes detected")

    return DiffReport(
        old_asset=old,
        new_asset=new,
        metrics=metrics,
        scale_ratio=scale_ratio,
        added_meshes=added_meshes,
        removed_meshes=removed_meshes,
        modified_meshes=modified_meshes,
        added_materials=added_materials,
        removed_materials=removed_materials,
        modified_materials=modified_materials,
        added_animations=added_animations,
        removed_animations=removed_animations,
        modified_animations=modified_animations,
        findings=findings,
        renamed_meshes=renamed_meshes,
        renamed_materials=renamed_materials,
        renamed_animations=renamed_animations,
        added_nodes=added_nodes,
        removed_nodes=removed_nodes,
        modified_nodes=modified_nodes,
        renamed_nodes=renamed_nodes,
        added_textures=added_textures,
        removed_textures=removed_textures,
        modified_textures=modified_textures,
        semantic_summary=summary,
        profile=options.profile,
    )
