from __future__ import annotations

import array
import base64
import hashlib
import json
import math
import struct
import sys
import urllib.parse
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

from glbdiff.errors import GitLfsPointerError, GlbParseError
from glbdiff.lfs import parse_lfs_pointer
from glbdiff.math3d import (
    IDENTITY_MAT4,
    mat4_from_trs,
    mat4_mul,
    mat4_transform_point,
    merge_aabbs,
    transform_aabb,
)
from glbdiff.models import (
    AABB,
    AnimationChannelSummary,
    AnimationSummary,
    AssetSummary,
    JointInfo,
    MaterialSummary,
    MeshSummary,
    MorphTargetSummary,
    NodeSummary,
    PackedData,
    SkinSummary,
    TextureSummary,
    Vec3,
    WireframePreview,
)
from glbdiff.textures import estimate_vram_bytes, sniff_image_header

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_GLB_CHUNK_BIN = 0x004E4942  # b"BIN\x00"

# Resource caps: a diff tool runs in CI on untrusted-ish exports, so a crafted
# header must not be able to force multi-GB allocations or unbounded output.
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_EXTERNAL_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BUFFER_BYTES = 1024 * 1024 * 1024
MAX_IMAGE_BYTES = 256 * 1024 * 1024
MAX_ITEMS = 1_000_000  # per top-level array (nodes, meshes, accessors, ...)
MAX_ACCESSOR_COUNT = 268_435_456  # 256M elements; beyond any real asset
MAX_TOTAL_WIREFRAME_EDGES = 250_000
MAX_BONE_SEGMENTS = 100_000
MAX_WARNINGS = 100

_COMP_FORMATS: dict[int, tuple[str, int]] = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Extensions whose presence we understand well enough to diff degraded data
# (counts / declared bounds) instead of silently misreading compressed bytes.
_SUPPORTED_REQUIRED = {
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_texture_basisu",
    "KHR_mesh_quantization",
    "KHR_materials_unlit",
    "KHR_materials_emissive_strength",
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_sheen",
    "KHR_materials_clearcoat",
    "KHR_materials_iridescence",
    "KHR_materials_anisotropy",
    "KHR_texture_transform",
    "KHR_lights_punctual",
    "EXT_mesh_gpu_instancing",
    "KHR_animation_pointer",
}


def _fail(message: str) -> GlbParseError:
    return GlbParseError(message)


def _as_dict(val: Any, what: str = "value") -> dict[str, Any]:
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise _fail(f"glTF {what} must be an object")
    return val


def _as_list(val: Any, what: str = "value") -> list[Any]:
    if val is None:
        return []
    if not isinstance(val, list):
        raise _fail(f"glTF {what} must be an array")
    if len(val) > MAX_ITEMS:
        raise _fail(f"glTF {what} has {len(val)} entries, over the {MAX_ITEMS} cap")
    return val


def _dict_list(val: Any, what: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in _as_list(val, what):
        if not isinstance(item, dict):
            raise _fail(f"glTF {what} entries must be objects")
        out.append(item)
    return out


def _int(val: Any, what: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _fail(f"glTF {what} must be an integer, got {type(val).__name__}")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise _fail(f"glTF {what} must be a finite integer, got {val!r}")
        val = int(val)
    if minimum is not None and val < minimum:
        raise _fail(f"glTF {what} must be >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise _fail(f"glTF {what} must be <= {maximum}, got {val}")
    return val


def _float(val: Any, what: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _fail(f"glTF {what} must be a number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise _fail(f"glTF {what} must be finite, got {val!r}")
    return out


def _vec(val: Any, size: int, what: str, default: tuple[float, ...]) -> tuple[float, ...]:
    if val is None:
        return default
    if not isinstance(val, list) or len(val) != size:
        raise _fail(f"glTF {what} must be an array of {size} numbers")
    return tuple(_float(v, what) for v in val)


def _index(val: Any, length: int, what: str) -> int:
    idx = _int(val, what)
    if not (0 <= idx < length):
        raise _fail(f"glTF {what} index out of range: {idx} (have {length})")
    return idx


def _bool(val: Any, what: str, default: bool = False) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise _fail(f"glTF {what} must be a boolean")
    return val


def _str_list(val: Any, what: str) -> list[str]:
    out: list[str] = []
    for item in _as_list(val, what):
        if not isinstance(item, str):
            raise _fail(f"glTF {what} entries must be strings")
        out.append(item)
    return out


def _disambiguate_names(items: list[dict[str, Any]], kind: str) -> list[str]:
    counts: dict[str, int] = {}
    used: set[str] = set()
    names: list[str] = []
    for idx, item in enumerate(items):
        raw = item.get("name") if isinstance(item, dict) else None
        base = raw.strip() if isinstance(raw, str) and raw.strip() else f"<unnamed_{kind}_{idx}>"
        occ = counts.get(base, 0)
        counts[base] = occ + 1
        candidate = base if occ == 0 else f"{base}#{idx}"
        while candidate in used:
            candidate = f"{candidate}_{idx}"
        used.add(candidate)
        names.append(candidate)
    return names


def _decode_data_uri(uri: str, max_bytes: int) -> bytes:
    if "," not in uri:
        raise _fail("Malformed data URI without comma separator")
    header, payload = uri.split(",", 1)
    if ";base64" in header.lower():
        # Reject by encoded size first so decoding cannot expand unboundedly.
        if len(payload) > (max_bytes * 4) // 3 + 8:
            raise _fail("Data URI payload exceeds size cap")
        try:
            return base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise _fail(f"Invalid base64 data URI: {exc}") from exc
    if len(payload) > max_bytes * 3:
        raise _fail("Data URI payload exceeds size cap")
    return urllib.parse.unquote_to_bytes(payload)


def _resolve_external_path(base_dir: Path, uri: str) -> Path:
    if not uri or not uri.strip():
        raise _fail("Empty external resource URI")
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme or uri.startswith("/") or uri.startswith("\\"):
        raise _fail(f"Unsafe external buffer URI scheme or absolute path: {uri}")
    rel_uri = urllib.parse.unquote(uri)
    rel_parsed = urllib.parse.urlsplit(rel_uri)
    rel_path = Path(rel_uri)
    win_path = PureWindowsPath(rel_uri)
    if (
        not rel_uri.strip()
        or "\x00" in rel_uri
        or bool(rel_parsed.scheme)
        or rel_path.is_absolute()
        or win_path.is_absolute()
        or bool(rel_path.drive)
        or bool(win_path.drive)
        or rel_uri.startswith("/")
        or rel_uri.startswith("\\")
    ):
        raise _fail(f"Unsafe external buffer URI traversal: {uri}")
    resolved_base = base_dir.resolve()
    target = (resolved_base / rel_uri).resolve()
    if target == resolved_base or not target.is_relative_to(resolved_base):
        raise _fail(f"Unsafe external buffer URI traversal: {uri}")
    return target


def relative_external_path(uri: str) -> str:
    """Validated POSIX path of *uri* relative to its .gltf, without
    touching the file system."""
    base = Path("/__glbdiff_no_such_folder__")
    return _resolve_external_path(base, uri).relative_to(base.resolve()).as_posix()


def _reject_lfs_pointer(raw: bytes, name: str) -> None:
    pointer = parse_lfs_pointer(raw)
    if pointer is not None:
        raise GitLfsPointerError(
            f"'{name}' is a Git LFS pointer, not the real file "
            f"({pointer.size} bytes, not downloaded). Run: git lfs pull"
        )


def _read_external(base_dir: Path, uri: str, *, limit: int | None, what: str) -> bytes:
    """Read an external resource, at most *limit* bytes (never the whole
    file when only a declared prefix is needed)."""
    target = _resolve_external_path(base_dir, uri)
    cap = MAX_EXTERNAL_BYTES if limit is None else min(limit, MAX_EXTERNAL_BYTES)
    try:
        with target.open("rb") as fh:
            _reject_lfs_pointer(fh.read(1024), uri)
            fh.seek(0)
            data = fh.read(cap + 1)
    except OSError as exc:
        raise _fail(f"Failed to read external resource '{uri}': {exc}") from exc
    if limit is None and len(data) > cap:
        raise _fail(f"External {what} '{uri}' exceeds the {cap}-byte cap")
    return data


def _normalize_int(val: int, comp_type: int) -> float:
    if comp_type == 5120:
        return max(val / 127.0, -1.0)
    if comp_type == 5121:
        return val / 255.0
    if comp_type == 5122:
        return max(val / 32767.0, -1.0)
    if comp_type == 5123:
        return val / 65535.0
    if comp_type == 5125:
        return val / 4294967295.0
    return float(val)


def _norm_scale(comp_type: int) -> tuple[float, float]:
    """(scale, floor) mapping normalized ints to floats monotonically."""
    return {
        5120: (1.0 / 127.0, -1.0),
        5121: (1.0 / 255.0, 0.0),
        5122: (1.0 / 32767.0, -1.0),
        5123: (1.0 / 65535.0, 0.0),
        5125: (1.0 / 4294967295.0, 0.0),
    }[comp_type]


class _AccessorReader:
    """Validated accessor/bufferView access with array-based fast paths.

    The previous implementation materialised every position/index as Python
    tuples (a 72 MB GLB took ~30 s and ~2 GB). Here AABBs and hashes run on
    ``array`` slices in C, and the wireframe only fetches the vertices its
    sampled triangles reference.
    """

    def __init__(
        self,
        doc: dict[str, Any],
        buffers: list[bytes],
        warnings: list[str],
        unloaded_buffers: frozenset[int] = frozenset(),
    ) -> None:
        self.buffers = buffers
        self._unloaded_buffers = unloaded_buffers
        self._hash_cache: dict[int, str] = {}
        self.warnings = warnings
        self.buffer_views = _dict_list(doc.get("bufferViews"), "bufferViews")
        self.accessors = _dict_list(doc.get("accessors"), "accessors")
        self._bv_meshopt: list[bool] = []
        for idx, bv in enumerate(self.buffer_views):
            buf_idx = _index(bv.get("buffer"), len(buffers), f"bufferViews[{idx}].buffer")
            byte_offset = _int(bv.get("byteOffset", 0), f"bufferViews[{idx}].byteOffset", minimum=0)
            if "byteLength" not in bv:
                raise _fail(f"bufferViews[{idx}] is missing required byteLength")
            byte_length = _int(bv["byteLength"], f"bufferViews[{idx}].byteLength", minimum=0)
            bv["_buffer"] = buf_idx
            bv["_offset"] = byte_offset
            bv["_length"] = byte_length
            exts = _as_dict(bv.get("extensions"), f"bufferViews[{idx}].extensions")
            meshopt = isinstance(exts.get("EXT_meshopt_compression"), dict)
            self._bv_meshopt.append(meshopt)
            stride = bv.get("byteStride")
            if stride is not None:
                stride = _int(stride, f"bufferViews[{idx}].byteStride", minimum=4)
                if stride % 4 != 0:
                    raise _fail(
                        f"bufferViews[{idx}].byteStride {stride} is not a multiple of 4"
                    )
                if stride > 252:
                    self._warn(
                        f"bufferViews[{idx}].byteStride {stride} exceeds the glTF "
                        "maximum of 252"
                    )
                bv["_stride"] = stride
            # For EXT_meshopt_compression the view's byteLength is the
            # *decoded* length and may exceed the fallback buffer; the
            # compressed payload is never read as if it were raw vertices.
            if (
                not meshopt
                and buf_idx not in unloaded_buffers
                and byte_offset + byte_length > len(buffers[buf_idx])
            ):
                raise _fail(
                    f"bufferViews[{idx}] (offset {byte_offset}, length {byte_length}) "
                    f"exceeds buffer {buf_idx} ({len(buffers[buf_idx])} bytes)"
                )
        for idx, acc in enumerate(self.accessors):
            comp_type = _int(acc.get("componentType"), f"accessors[{idx}].componentType")
            if comp_type not in _COMP_FORMATS:
                raise _fail(f"Unsupported accessor componentType: {comp_type}")
            acc_type = acc.get("type")
            if acc_type not in _TYPE_COUNTS:
                raise _fail(f"Unsupported accessor type: {acc_type!r}")
            count = _int(
                acc.get("count"), f"accessors[{idx}].count",
                minimum=0, maximum=MAX_ACCESSOR_COUNT,
            )
            acc["_comp"] = comp_type
            acc["_ncomp"] = _TYPE_COUNTS[acc_type]
            acc["_count"] = count
            acc["_normalized"] = _bool(acc.get("normalized"), f"accessors[{idx}].normalized")
            if acc["_normalized"] and comp_type == 5126:
                raise _fail(f"accessors[{idx}]: normalized float accessor is invalid")
            acc["_offset"] = _int(
                acc.get("byteOffset", 0), f"accessors[{idx}].byteOffset", minimum=0
            )
            bv_idx = acc.get("bufferView")
            if bv_idx is not None:
                acc["_bv"] = _index(bv_idx, len(self.buffer_views), f"accessors[{idx}].bufferView")
            else:
                acc["_bv"] = None
            for bound in ("min", "max"):
                raw = acc.get(bound)
                if raw is not None:
                    if not isinstance(raw, list) or not raw:
                        raise _fail(f"accessors[{idx}].{bound} must be a non-empty array")
                    acc[f"_{bound}"] = [
                        _float(v, f"accessors[{idx}].{bound}") for v in raw
                    ]
                else:
                    acc[f"_{bound}"] = None
            sparse = acc.get("sparse")
            if sparse is not None:
                sparse = _as_dict(sparse, f"accessors[{idx}].sparse")
                s_count = _int(
                    sparse.get("count"), f"accessors[{idx}].sparse.count",
                    minimum=0, maximum=MAX_ACCESSOR_COUNT,
                )
                if s_count > count:
                    raise _fail(f"accessors[{idx}].sparse.count exceeds accessor count")
                s_indices = _as_dict(sparse.get("indices"), f"accessors[{idx}].sparse.indices")
                s_values = _as_dict(sparse.get("values"), f"accessors[{idx}].sparse.values")
                s_comp = _int(
                    s_indices.get("componentType"),
                    f"accessors[{idx}].sparse.indices.componentType",
                )
                if s_comp not in (5121, 5123, 5125):
                    raise _fail(
                        f"accessors[{idx}].sparse.indices.componentType {s_comp} "
                        "must be an unsigned integer type"
                    )
                acc["_sparse"] = {
                    "count": s_count,
                    "indices_bv": _index(
                        s_indices.get("bufferView"), len(self.buffer_views),
                        f"accessors[{idx}].sparse.indices.bufferView",
                    ),
                    "indices_offset": _int(
                        s_indices.get("byteOffset", 0),
                        f"accessors[{idx}].sparse.indices.byteOffset", minimum=0,
                    ),
                    "indices_comp": s_comp,
                    "values_bv": _index(
                        s_values.get("bufferView"), len(self.buffer_views),
                        f"accessors[{idx}].sparse.values.bufferView",
                    ),
                    "values_offset": _int(
                        s_values.get("byteOffset", 0),
                        f"accessors[{idx}].sparse.values.byteOffset", minimum=0,
                    ),
                }
            else:
                acc["_sparse"] = None

    def _warn(self, message: str) -> None:
        if len(self.warnings) < MAX_WARNINGS and message not in self.warnings:
            self.warnings.append(message)

    def __len__(self) -> int:
        return len(self.accessors)

    def info(self, idx: int) -> dict[str, Any]:
        return self.accessors[idx]

    def is_meshopt(self, idx: int) -> bool:
        bv_idx = self.accessors[idx]["_bv"]
        return bv_idx is not None and self._bv_meshopt[bv_idx]

    def is_unloaded(self, idx: int) -> bool:
        """True when any data the accessor needs is in a skipped buffer."""
        if not self._unloaded_buffers:
            return False
        acc = self.accessors[idx]
        views = [acc["_bv"]]
        if acc["_sparse"]:
            views += [acc["_sparse"]["indices_bv"], acc["_sparse"]["values_bv"]]
        return any(
            bv is not None and self.buffer_views[bv]["_buffer"] in self._unloaded_buffers
            for bv in views
        )

    def is_unreadable(self, idx: int) -> bool:
        """True when element values cannot be decoded (compressed/skipped)."""
        return self.is_meshopt(idx) or self.is_unloaded(idx)

    def _span(self, idx: int) -> tuple[bytes, int, int, int] | None:
        """(buffer, start, stride, elem_size) or None for bufferless."""
        acc = self.accessors[idx]
        bv_idx = acc["_bv"]
        if bv_idx is None:
            return None
        bv = self.buffer_views[bv_idx]
        fmt_char, comp_size = _COMP_FORMATS[acc["_comp"]]
        elem_size = comp_size * acc["_ncomp"]
        stride = bv.get("_stride", elem_size)
        if stride < elem_size:
            raise _fail(
                f"accessors[{idx}]: byteStride {stride} < element size {elem_size}"
            )
        count = acc["_count"]
        needed = acc["_offset"] + ((count - 1) * stride + elem_size if count else 0)
        if needed > bv["_length"]:
            raise _fail(
                f"accessors[{idx}] reads {needed} bytes but its bufferView "
                f"is only {bv['_length']} bytes"
            )
        return self.buffers[bv["_buffer"]], bv["_offset"] + acc["_offset"], stride, elem_size

    def _component_array(self, idx: int) -> array.array | None:
        """Whole accessor as a flat component array, or None if the layout
        (odd stride/offset) does not allow a C-speed cast."""
        acc = self.accessors[idx]
        span = self._span(idx)
        if span is None:
            return None
        buf, start, stride, elem_size = span
        fmt_char, comp_size = _COMP_FORMATS[acc["_comp"]]
        if stride % comp_size != 0 or start % comp_size != 0:
            return None
        count = acc["_count"]
        if count == 0:
            return array.array(fmt_char)
        total_bytes = (count - 1) * stride + elem_size
        arr = array.array(fmt_char)
        arr.frombytes(buf[start : start + total_bytes])
        if sys.byteorder == "big":
            arr.byteswap()
        return arr

    def _component_view(self, idx: int) -> Any | None:
        """Zero-copy flat component view (memoryview cast) when layout allows."""
        if sys.byteorder == "big":
            return self._component_array(idx)
        acc = self.accessors[idx]
        span = self._span(idx)
        if span is None:
            return None
        buf, start, stride, elem_size = span
        fmt_char, comp_size = _COMP_FORMATS[acc["_comp"]]
        if stride % comp_size != 0:
            return None
        count = acc["_count"]
        if count == 0:
            return memoryview(b"").cast(fmt_char)
        total_bytes = (count - 1) * stride + elem_size
        return memoryview(buf)[start : start + total_bytes].cast(fmt_char)

    def _sparse_overrides(self, idx: int) -> dict[int, tuple[float | int, ...]]:
        acc = self.accessors[idx]
        sparse = acc["_sparse"]
        if not sparse or sparse["count"] == 0:
            return {}
        fmt_char, comp_size = _COMP_FORMATS[sparse["indices_comp"]]
        ibv = self.buffer_views[sparse["indices_bv"]]
        ibuf = self.buffers[ibv["_buffer"]]
        istart = ibv["_offset"] + sparse["indices_offset"]
        iend = istart + sparse["count"] * comp_size
        if sparse["indices_offset"] + sparse["count"] * comp_size > ibv["_length"] or iend > len(ibuf):
            raise _fail(f"accessors[{idx}].sparse.indices exceeds its bufferView")
        indices = array.array(fmt_char)
        indices.frombytes(ibuf[istart:iend])
        if sys.byteorder == "big":
            indices.byteswap()
        vfmt, vcomp_size = _COMP_FORMATS[acc["_comp"]]
        elem_size = vcomp_size * acc["_ncomp"]
        vbv = self.buffer_views[sparse["values_bv"]]
        vbuf = self.buffers[vbv["_buffer"]]
        vstart = vbv["_offset"] + sparse["values_offset"]
        vend = vstart + sparse["count"] * elem_size
        if sparse["values_offset"] + sparse["count"] * elem_size > vbv["_length"] or vend > len(vbuf):
            raise _fail(f"accessors[{idx}].sparse.values exceeds its bufferView")
        unpack = struct.Struct(f"<{acc['_ncomp']}{vfmt}").unpack_from
        overrides: dict[int, tuple[float | int, ...]] = {}
        for k, target in enumerate(indices):
            if target >= acc["_count"]:
                raise _fail(
                    f"accessors[{idx}].sparse index {target} out of range "
                    f"(count {acc['_count']})"
                )
            vals = unpack(vbuf, vstart + k * elem_size)
            if acc["_normalized"] and acc["_comp"] != 5126:
                vals = tuple(_normalize_int(int(v), acc["_comp"]) for v in vals)
            overrides[int(target)] = vals
        return overrides

    def fetch(self, idx: int, element: int) -> tuple[float | int, ...]:
        """Random-access one element (sparse overrides applied by caller
        when fetching many; here they are resolved directly)."""
        overrides = self._sparse_overrides(idx)
        if element in overrides:
            return overrides[element]
        return self._fetch_base(idx, element)

    def _fetch_base(self, idx: int, element: int) -> tuple[float | int, ...]:
        acc = self.accessors[idx]
        span = self._span(idx)
        fmt_char, _ = _COMP_FORMATS[acc["_comp"]]
        if span is None:
            zero: float | int = 0.0 if acc["_comp"] == 5126 or acc["_normalized"] else 0
            return (zero,) * acc["_ncomp"]
        buf, start, stride, _elem = span
        vals = struct.unpack_from(
            f"<{acc['_ncomp']}{fmt_char}", buf, start + element * stride
        )
        if acc["_normalized"] and acc["_comp"] != 5126:
            vals = tuple(_normalize_int(int(v), acc["_comp"]) for v in vals)
        return vals

    def fetch_many(
        self, idx: int, elements: list[int]
    ) -> list[tuple[float | int, ...]]:
        overrides = self._sparse_overrides(idx)
        out: list[tuple[float | int, ...]] = []
        for element in elements:
            if element in overrides:
                out.append(overrides[element])
            else:
                out.append(self._fetch_base(idx, element))
        return out

    def read_all(self, idx: int, *, limit: int = 4_000_000) -> list[tuple[float | int, ...]]:
        """Materialise an accessor. Only for genuinely small data; the
        limit stops a bufferless accessor with a huge count from forcing
        a giant zero-filled list."""
        acc = self.accessors[idx]
        if acc["_count"] > limit:
            raise _fail(
                f"accessors[{idx}] has {acc['_count']} elements, over the "
                f"{limit} materialisation limit"
            )
        return self.fetch_many(idx, list(range(acc["_count"])))

    def hash_accessor(self, idx: int) -> str:
        """Content hash of every element in the accessor.

        Never sampled: a skipped element would be a silently missed edit.
        Interleaved data is packed first, so the hash depends on the values
        and not on the buffer layout.
        """
        cached = self._hash_cache.get(idx)
        if cached is not None:
            return cached
        acc = self.accessors[idx]
        digest = hashlib.sha256()
        digest.update(
            f"{acc['_comp']}:{acc.get('type')}:{acc['_count']}:"
            f"{int(acc['_normalized'])}:".encode()
        )
        span = self._span(idx)
        if span is None:
            digest.update(b"bufferless")
        else:
            buf, start, stride, elem_size = span
            count = acc["_count"]
            total = (count - 1) * stride + elem_size if count else 0
            if stride == elem_size:
                digest.update(memoryview(buf)[start : start + total])
            elif start + total <= len(buf):
                digest.update(_pack_rows(buf, start, total, stride, elem_size, count))
            else:
                # Meshopt fallback views may extend past the real buffer.
                digest.update(memoryview(buf)[start : start + total])
        overrides = self._sparse_overrides(idx)
        for target in sorted(overrides):
            digest.update(struct.pack("<I", target))
            digest.update(repr(overrides[target]).encode())
        result = digest.hexdigest()
        self._hash_cache[idx] = result
        return result

    def packed(self, idx: int) -> PackedData | None:
        """Plain element bytes, or None for sparse/bufferless/short data."""
        acc = self.accessors[idx]
        span = self._span(idx)
        if span is None or acc["_count"] == 0 or self._sparse_overrides(idx):
            return None
        buf, start, stride, elem_size = span
        count = acc["_count"]
        total = (count - 1) * stride + elem_size
        if start + total > len(buf):
            return None
        return PackedData(
            raw=bytes(_pack_rows(buf, start, total, stride, elem_size, count)),
            element_size=elem_size,
            is_float=acc["_comp"] == 5126,
        )

    def declared_aabb(self, idx: int) -> AABB | None:
        acc = self.accessors[idx]
        mn, mx = acc["_min"], acc["_max"]
        if mn is None or mx is None or len(mn) < 3 or len(mx) < 3:
            return None
        lo = tuple(min(mn[i], mx[i]) for i in range(3))
        hi = tuple(max(mn[i], mx[i]) for i in range(3))
        if lo != tuple(mn[:3]) or hi != tuple(mx[:3]):
            self._warn(f"accessors[{idx}] declared min/max are inverted; normalised")
        return AABB(min_pt=lo, max_pt=hi)  # type: ignore[arg-type]

    def vec3_aabb(self, idx: int) -> AABB | None:
        """Exact AABB of a VEC3 accessor without materialising tuples."""
        acc = self.accessors[idx]
        count = acc["_count"]
        if count == 0:
            return None
        overrides = self._sparse_overrides(idx)
        span = self._span(idx)
        if span is None and not overrides:
            return AABB(min_pt=(0.0, 0.0, 0.0), max_pt=(0.0, 0.0, 0.0))
        # Fast path for very large meshes: glTF requires POSITION min/max,
        # so sample-verify the declared bounds instead of scanning every
        # vertex. A sample outside the bounds falls through to a full scan.
        if count > 1_000_000 and not overrides and span is not None:
            declared = self.declared_aabb(idx)
            if declared is not None:
                step = max(1, count // 8192)
                sample_ids = list(range(0, count, step)) + [count - 1]
                ok = True
                for point in self.fetch_many(idx, sample_ids):
                    for c in range(3):
                        value = float(point[c])
                        if math.isfinite(value) and not (
                            declared.min_pt[c] - 1e-4 <= value <= declared.max_pt[c] + 1e-4
                        ):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    return declared
                self._warn(
                    f"accessors[{idx}] declared min/max do not contain sampled "
                    "vertices; recomputing exact bounds"
                )
        arr = self._component_view(idx) if span is not None else None
        if arr is not None and not overrides:
            _buf, _start, stride, elem_size = span  # type: ignore[misc]
            comp_size = _COMP_FORMATS[acc["_comp"]][1]
            step = stride // comp_size
            mins: list[float] = []
            maxs: list[float] = []
            for comp in range(3):
                column = arr[comp :: step] if step != 3 else arr[comp::3]
                # Slicing a strided array still yields exactly `count`
                # entries only when the span ends at the last element.
                column = column[:count]
                lo, hi = min(column), max(column)
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    return self._vec3_aabb_slow(idx, overrides)
                mins.append(float(lo))
                maxs.append(float(hi))
            return AABB(
                min_pt=self._convert_point(mins, acc),  # type: ignore[arg-type]
                max_pt=self._convert_point(maxs, acc),  # type: ignore[arg-type]
            )
        return self._vec3_aabb_slow(idx, overrides)

    def _convert_point(self, values: list[float], acc: dict[str, Any]) -> Vec3:
        if acc["_normalized"] and acc["_comp"] != 5126:
            scale, floor = _norm_scale(acc["_comp"])
            return tuple(max(v * scale, floor) for v in values)  # type: ignore[return-value]
        return (values[0], values[1], values[2])

    def _vec3_aabb_slow(
        self, idx: int, overrides: dict[int, tuple[float | int, ...]]
    ) -> AABB | None:
        acc = self.accessors[idx]
        count = acc["_count"]
        mins = [math.inf, math.inf, math.inf]
        maxs = [-math.inf, -math.inf, -math.inf]
        seen = 0
        non_finite = 0
        # Bufferless base is all zeros: only overrides matter.
        if acc["_bv"] is None:
            points: list[tuple[float | int, ...]] = [(0.0, 0.0, 0.0)]
            points.extend(overrides.values())
            iterable = points
        else:
            iterable = (
                overrides.get(i) or self._fetch_base(idx, i) for i in range(count)
            )
        for point in iterable:
            if not all(math.isfinite(float(point[c])) for c in range(3)):
                non_finite += 1
                continue
            seen += 1
            for c in range(3):
                value = float(point[c])
                if value < mins[c]:
                    mins[c] = value
                if value > maxs[c]:
                    maxs[c] = value
        if non_finite:
            self._warn(
                f"accessors[{idx}] contains {non_finite} non-finite vertices; "
                "excluded from bounds"
            )
        if seen == 0:
            return None
        return AABB(
            min_pt=(mins[0], mins[1], mins[2]), max_pt=(maxs[0], maxs[1], maxs[2])
        )

    def scalar_max(self, idx: int) -> float:
        acc = self.accessors[idx]
        if acc["_count"] == 0:
            return 0.0
        arr = self._component_view(idx)
        if arr is not None:
            _buf, _start, stride, _elem = self._span(idx)  # type: ignore[misc]
            comp_size = _COMP_FORMATS[acc["_comp"]][1]
            column = arr[:: stride // comp_size][: acc["_count"]]
            top = float(max(column)) if len(column) else 0.0
            if math.isfinite(top):
                return top
            values = [float(v) for v in column if math.isfinite(float(v))]
            return max(values) if values else 0.0
        values = [
            float(v[0])
            for v in self.fetch_many(idx, list(range(min(acc["_count"], 1_000_000))))
            if math.isfinite(float(v[0]))
        ]
        return max(values) if values else 0.0

    def index_max(self, idx: int) -> int | None:
        acc = self.accessors[idx]
        if acc["_count"] == 0:
            return None
        arr = self._component_view(idx)
        if arr is None:
            return None
        _buf, _start, stride, _elem = self._span(idx)  # type: ignore[misc]
        comp_size = _COMP_FORMATS[acc["_comp"]][1]
        column = arr[:: stride // comp_size][: acc["_count"]]
        return int(max(column)) if len(column) else None


def _pack_rows(
    buf: bytes, start: int, total: int, stride: int, elem_size: int, count: int
) -> bytes | bytearray | memoryview:
    """Elements of a possibly interleaved span, back to back."""
    if stride == elem_size:
        return memoryview(buf)[start : start + total]
    packed = bytearray(count * elem_size)
    for byte in range(elem_size):
        packed[byte::elem_size] = buf[start + byte : start + total : stride]
    return packed


def _data_reader(
    reader: _AccessorReader, sources: dict[str, list[int]]
) -> Callable[[str], list[PackedData] | None]:
    def read(name: str) -> list[PackedData] | None:
        packed = [reader.packed(idx) for idx in sources.get(name, [])]
        found = [item for item in packed if item is not None]
        return found if found and len(found) == len(packed) else None

    return read


def _triangle_count(elem_count: int, mode: int) -> int:
    if mode == 4:
        return elem_count // 3
    if mode in (5, 6):
        return max(0, elem_count - 2)
    return 0


def _sample_triangle_ids(
    reader: _AccessorReader,
    indices_idx: int | None,
    vertex_count: int,
    mode: int,
    max_tris: int,
) -> list[tuple[int, int, int]]:
    """Evenly sampled triangles; only sampled indices are ever fetched."""
    if max_tris <= 0 or mode not in (4, 5, 6):
        return []
    if indices_idx is not None:
        elem_count = reader.info(indices_idx)["_count"]
    else:
        elem_count = vertex_count
    tri_count = _triangle_count(elem_count, mode)
    if tri_count == 0:
        return []
    if tri_count <= max_tris:
        ordinals = list(range(tri_count))
    else:
        step = (tri_count - 1) / (max_tris - 1) if max_tris > 1 else 0
        ordinals = [round(k * step) for k in range(max_tris)]

    def elem_at(position: int) -> int:
        if indices_idx is None:
            return position
        return int(reader.fetch(indices_idx, position)[0])

    tris: list[tuple[int, int, int]] = []
    for ordinal in ordinals:
        if mode == 4:
            base = ordinal * 3
            tris.append((elem_at(base), elem_at(base + 1), elem_at(base + 2)))
        elif mode == 5:
            if ordinal % 2 == 0:
                tris.append(
                    (elem_at(ordinal), elem_at(ordinal + 1), elem_at(ordinal + 2))
                )
            else:
                tris.append(
                    (elem_at(ordinal + 1), elem_at(ordinal), elem_at(ordinal + 2))
                )
        else:  # mode == 6, triangle fan
            tris.append((elem_at(0), elem_at(ordinal + 1), elem_at(ordinal + 2)))
    return tris


def _sample_mesh_edges(
    prim_edge_lists: list[list[tuple[Vec3, Vec3]]],
    budget: int,
) -> list[tuple[Vec3, Vec3]]:
    if budget <= 0:
        return []
    non_empty = [edges for edges in prim_edge_lists if edges]
    if not non_empty:
        return []
    total = sum(len(edges) for edges in non_empty)
    if total <= budget:
        out: list[tuple[Vec3, Vec3]] = []
        for edges in non_empty:
            out.extend(edges)
        return out
    n_prims = len(non_empty)
    out = []
    if budget <= n_prims:
        for i in range(budget):
            out.append(non_empty[i][0])
        return out
    alloc = [1] * n_prims
    rem = budget - n_prims
    caps = [len(edges) - 1 for edges in non_empty]
    total_cap = sum(caps)
    if total_cap > 0 and rem > 0:
        extra = [min(caps[i], (rem * caps[i]) // total_cap) for i in range(n_prims)]
        for i in range(n_prims):
            alloc[i] += extra[i]
        leftover = budget - sum(alloc)
        for i in range(n_prims):
            if leftover <= 0:
                break
            room = len(non_empty[i]) - alloc[i]
            if room > 0:
                take = min(room, leftover)
                alloc[i] += take
                leftover -= take
    for edges, quota in zip(non_empty, alloc):
        if quota >= len(edges):
            out.extend(edges)
        elif quota == 1:
            out.append(edges[0])
        else:
            step = (len(edges) - 1) / (quota - 1)
            for k in range(quota):
                out.append(edges[round(k * step)])
    return out


def _node_local_matrix(
    node: dict[str, Any], warnings: list[str], idx: int
) -> tuple[tuple[float, ...], Vec3, tuple[float, float, float, float], Vec3, bool]:
    mat = node.get("matrix")
    translation = _vec(node.get("translation"), 3, f"nodes[{idx}].translation", (0.0, 0.0, 0.0))
    rotation = _vec(
        node.get("rotation"), 4, f"nodes[{idx}].rotation", (0.0, 0.0, 0.0, 1.0)
    )
    scale = _vec(node.get("scale"), 3, f"nodes[{idx}].scale", (1.0, 1.0, 1.0))
    if mat is not None:
        if any(k in node for k in ("translation", "rotation", "scale")):
            if len(warnings) < MAX_WARNINGS:
                warnings.append(
                    f"nodes[{idx}] defines both matrix and TRS; matrix wins "
                    "(glTF forbids the combination)"
                )
        values = _vec(mat, 16, f"nodes[{idx}].matrix", tuple(IDENTITY_MAT4))
        return (
            values,
            (values[12], values[13], values[14]),
            (0.0, 0.0, 0.0, 1.0),
            (
                math.hypot(values[0], values[1], values[2]),
                math.hypot(values[4], values[5], values[6]),
                math.hypot(values[8], values[9], values[10]),
            ),
            True,
        )
    return (
        mat4_from_trs(translation, rotation, scale),  # type: ignore[arg-type]
        translation,  # type: ignore[return-value]
        rotation,  # type: ignore[return-value]
        scale,  # type: ignore[return-value]
        False,
    )


def _instance_count(node_def: dict[str, Any], accessors: list[Any], node_idx: int) -> int:
    """How many times a node draws its mesh (EXT_mesh_gpu_instancing aware)."""
    where = f"nodes[{node_idx}].extensions"
    instancing = _as_dict(node_def.get("extensions"), where).get("EXT_mesh_gpu_instancing")
    if instancing is None:
        return 1
    where += ".EXT_mesh_gpu_instancing"
    attributes = _as_dict(_as_dict(instancing, where).get("attributes"), f"{where}.attributes")
    counts = [
        accessors[_index(acc_idx, len(accessors), f"{where}.attributes.{name}")]["_count"]
        for name, acc_idx in attributes.items()
    ]
    return min(counts) if counts else 1


def _reject_json_constant(value: str) -> Any:
    raise _fail(f"Invalid JSON constant {value!r} in glTF document")


def _loads_json(raw: bytes, what: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"), parse_constant=_reject_json_constant
        )
    except GlbParseError:
        raise
    except RecursionError as exc:
        raise _fail(f"{what} JSON is nested too deeply") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _fail(f"Invalid {what} JSON: {exc}") from exc


def parse_asset(
    path: str | Path,
    max_wireframe_edges_per_mesh: int = 800,
    max_file_bytes: int = MAX_FILE_BYTES,
    load_external: bool = True,
) -> AssetSummary:
    """Parse a .glb/.gltf asset.

    With ``load_external=False`` external buffers and images are never
    opened: counts and declared bounds are still reported, and a warning
    names each skipped resource.
    """
    p = Path(path)
    try:
        file_size = p.stat().st_size
    except OSError as exc:
        raise _fail(f"Cannot read asset '{p}': {exc}") from exc
    if file_size > max_file_bytes:
        raise _fail(
            f"Asset '{p}' is {file_size} bytes, over the {max_file_bytes}-byte cap"
        )
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise _fail(f"Cannot read asset '{p}': {exc}") from exc
    base_dir = p.parent.resolve()

    def read_external(uri: str, limit: int | None, what: str) -> bytes:
        return _read_external(base_dir, uri, limit=limit, what=what)

    return parse_asset_bytes(
        raw,
        str(p),
        read_external=read_external if load_external else None,
        max_wireframe_edges_per_mesh=max_wireframe_edges_per_mesh,
    )


def parse_asset_bytes(
    raw: bytes,
    source_name: str,
    *,
    read_external: Callable[[str, int | None, str], bytes] | None = None,
    max_wireframe_edges_per_mesh: int = 800,
) -> AssetSummary:
    """Parse asset content that is already in memory.

    *source_name* labels the result, and its suffix helps pick the container.
    ``read_external(uri, limit, what)`` supplies external buffers/images;
    without it they are skipped as in ``parse_asset(load_external=False)``.
    """
    _reject_lfs_pointer(raw, source_name)
    file_size = len(raw)
    # Counted in the reported size, so that a .gltf is comparable to a .glb
    # and size budgets see growth in its .bin and images.
    external_sizes: dict[str, int] = {}
    warnings: list[str] = []

    def warn(message: str) -> None:
        if len(warnings) < MAX_WARNINGS and message not in warnings:
            warnings.append(message)

    glb_bin_chunk: bytes | None = None
    doc: Any = None

    if (file_size >= 4 and raw[:4] == b"glTF") or source_name.lower().endswith(".glb"):
        container_format = "glb"
        if file_size < 20:
            raise _fail("GLB file too small (< 20 bytes)")
        magic, version, declared_len = struct.unpack_from("<III", raw, 0)
        if magic != _GLB_MAGIC:
            raise _fail(f"Invalid GLB magic header: 0x{magic:08x}")
        if version != 2:
            raise _fail(f"Unsupported GLB version: {version}")
        if declared_len != file_size:
            raise _fail(
                f"GLB declared length ({declared_len}) does not match file size ({file_size})"
            )
        offset = 12
        chunk_idx = 0
        while offset < file_size:
            if offset + 8 > file_size:
                raise _fail("Truncated GLB chunk header")
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            if chunk_len % 4 != 0:
                raise _fail(f"GLB chunk length {chunk_len} is not 4-byte aligned")
            if offset + chunk_len > file_size:
                raise _fail("GLB chunk extends beyond file bounds")
            chunk_data = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_idx == 0:
                if chunk_type != _GLB_CHUNK_JSON:
                    raise _fail("GLB chunk 0 must be JSON")
                doc = _loads_json(chunk_data, "GLB")
            elif chunk_type == _GLB_CHUNK_BIN:
                if glb_bin_chunk is not None:
                    raise _fail("Multiple BIN chunks in GLB")
                glb_bin_chunk = chunk_data
            elif chunk_type == _GLB_CHUNK_JSON:
                raise _fail("Duplicate JSON chunk in GLB")
            # Unknown chunk types are explicitly allowed by the spec.
            chunk_idx += 1
        if doc is None:
            raise _fail("GLB contains no JSON chunk")
    else:
        container_format = "gltf"
        doc = _loads_json(raw, "glTF")

    if not isinstance(doc, dict):
        raise _fail("glTF root JSON must be an object")

    asset_obj = _as_dict(doc.get("asset"), "asset")
    gltf_version = asset_obj.get("version")
    if not isinstance(gltf_version, str) or not gltf_version.startswith("2."):
        raise _fail(f"Unsupported glTF version: {gltf_version!r}")
    min_version = asset_obj.get("minVersion")
    if min_version is not None and (
        not isinstance(min_version, str) or not min_version.startswith("2.")
    ):
        raise _fail(f"Unsupported glTF minVersion: {min_version!r}")
    generator_raw = asset_obj.get("generator")
    generator = generator_raw[:512] if isinstance(generator_raw, str) and generator_raw else "unknown"

    extensions_used = sorted(set(_str_list(doc.get("extensionsUsed"), "extensionsUsed")))
    extensions_required = sorted(
        set(_str_list(doc.get("extensionsRequired"), "extensionsRequired"))
    )
    for ext in extensions_required:
        if ext not in extensions_used:
            warn(f"Extension {ext} is required but not listed in extensionsUsed")
    unsupported_extensions = [e for e in extensions_required if e not in _SUPPORTED_REQUIRED]
    for ext in unsupported_extensions:
        warn(
            f"Required extension {ext} is not understood by glbdiff; "
            "affected data may be incomplete"
        )
    if "KHR_draco_mesh_compression" in extensions_required:
        warn("Draco-compressed geometry: counts and declared bounds only, no wireframe")
    if "EXT_meshopt_compression" in extensions_required:
        warn("Meshopt-compressed buffers: counts and declared bounds only, no wireframe")

    buffers: list[bytes] = []
    unloaded_buffers: set[int] = set()
    total_buffer_bytes = 0
    for idx, buf_def in enumerate(_dict_list(doc.get("buffers"), "buffers")):
        if "byteLength" not in buf_def:
            raise _fail(f"buffers[{idx}] is missing required byteLength")
        byte_len = _int(buf_def["byteLength"], f"buffers[{idx}].byteLength")
        if byte_len < 0:
            raise _fail(f"Negative buffer byteLength at index {idx}: {byte_len}")
        if byte_len > MAX_EXTERNAL_BYTES:
            raise _fail(f"buffers[{idx}].byteLength {byte_len} exceeds size cap")
        total_buffer_bytes += byte_len
        if total_buffer_bytes > MAX_TOTAL_BUFFER_BYTES:
            raise _fail("Total declared buffer bytes exceed size cap")
        uri = buf_def.get("uri")
        if uri is None:
            if idx == 0 and container_format == "glb":
                if glb_bin_chunk is None or len(glb_bin_chunk) < byte_len:
                    raise _fail("GLB BIN chunk missing or shorter than declared byteLength")
                buffers.append(glb_bin_chunk[:byte_len])
            else:
                raise _fail(f"Buffer {idx} has no URI outside GLB chunk 0")
        elif isinstance(uri, str) and uri.startswith("data:"):
            data = _decode_data_uri(uri, MAX_EXTERNAL_BYTES)
            if len(data) < byte_len:
                raise _fail(f"Data-URI buffer {idx} shorter than declared byteLength")
            buffers.append(data[:byte_len])
        elif isinstance(uri, str) and read_external is None:
            warn(
                f"External buffer '{uri}' not loaded; "
                "counts and declared bounds only"
            )
            unloaded_buffers.add(idx)
            buffers.append(b"")
        elif isinstance(uri, str):
            data = read_external(uri, byte_len, "buffer")
            external_sizes[uri] = len(data)
            if len(data) < byte_len:
                raise _fail(f"External buffer {idx} shorter than declared byteLength")
            buffers.append(data[:byte_len])
        else:
            raise _fail(f"Invalid buffer URI type at index {idx}")

    reader = _AccessorReader(doc, buffers, warnings, frozenset(unloaded_buffers))
    accessors = reader.accessors

    # --- Textures / images (before materials, which reference them) ---
    images_raw = _dict_list(doc.get("images"), "images")
    textures_raw = _dict_list(doc.get("textures"), "textures")
    samplers_raw = _dict_list(doc.get("samplers"), "samplers")

    def load_image_bytes(img_def: dict[str, Any], img_idx: int) -> bytes:
        bv_idx = img_def.get("bufferView")
        uri = img_def.get("uri")
        if bv_idx is not None and uri is not None:
            raise _fail(f"images[{img_idx}] defines both bufferView and uri")
        if bv_idx is not None:
            bv_idx = _index(bv_idx, len(reader.buffer_views), f"images[{img_idx}].bufferView")
            if img_def.get("mimeType") is None:
                warn(f"images[{img_idx}] uses bufferView without a mimeType")
            bv = reader.buffer_views[bv_idx]
            buf = buffers[bv["_buffer"]]
            return buf[bv["_offset"] : bv["_offset"] + bv["_length"]]
        if isinstance(uri, str):
            if uri.startswith("data:"):
                return _decode_data_uri(uri, MAX_IMAGE_BYTES)
            if read_external is None:
                warn(f"External image '{uri}' not loaded")
                return b""
            data = read_external(uri, None, "image")
            external_sizes[uri] = len(data)
            return data
        if uri is not None:
            raise _fail(f"images[{img_idx}].uri must be a string")
        return b""

    def summarise_image(
        index: int, name: str, img_def: dict[str, Any], img_idx: int
    ) -> tuple[TextureSummary, int]:
        img_bytes = load_image_bytes(img_def, img_idx)
        declared_mime = img_def.get("mimeType")
        mime, width, height = sniff_image_header(img_bytes)
        if mime == "application/octet-stream" and isinstance(declared_mime, str):
            mime = declared_mime[:128]
        if width is not None and (width == 0 or width > 65536):
            warn(f"Texture '{name}' declares implausible width {width}")
            width = None
        if height is not None and (height == 0 or height > 65536):
            warn(f"Texture '{name}' declares implausible height {height}")
            height = None
        summary = TextureSummary(
            index=index,
            name=name,
            mime_type=mime,
            byte_length=len(img_bytes),
            width=width,
            height=height,
            sha256=hashlib.sha256(img_bytes).hexdigest() if img_bytes else None,
            vram_bytes=estimate_vram_bytes(width, height),
            png_data=img_bytes if mime == "image/png" else b"",
        )
        return summary, len(img_bytes)

    textures: list[TextureSummary] = []
    seen_image_bytes: dict[int, int] = {}
    seen_image_vram: dict[int, int] = {}
    if textures_raw:
        tex_names = _disambiguate_names(textures_raw, "texture")
        for t_idx, tex_def in enumerate(textures_raw):
            sampler_idx = tex_def.get("sampler")
            if sampler_idx is not None:
                _index(sampler_idx, len(samplers_raw), f"textures[{t_idx}].sampler")
            src_idx = tex_def.get("source")
            if src_idx is None:
                ktx_ext = _as_dict(
                    _as_dict(tex_def.get("extensions"), f"textures[{t_idx}].extensions").get(
                        "KHR_texture_basisu"
                    ),
                    "KHR_texture_basisu",
                )
                src_idx = ktx_ext.get("source")
            if src_idx is None:
                textures.append(
                    TextureSummary(
                        index=t_idx, name=tex_names[t_idx], mime_type="external",
                        byte_length=0, width=None, height=None,
                    )
                )
                continue
            src_idx = _index(src_idx, len(images_raw), f"textures[{t_idx}].source")
            img_def = images_raw[src_idx]
            name = tex_names[t_idx]
            if name.startswith("<unnamed_texture_") and isinstance(img_def.get("name"), str):
                if img_def["name"].strip():
                    name = img_def["name"].strip()
            summary, n_bytes = summarise_image(t_idx, name, img_def, src_idx)
            textures.append(summary)
            seen_image_bytes[src_idx] = n_bytes
            if summary.vram_bytes:
                seen_image_vram[src_idx] = summary.vram_bytes
    elif images_raw:
        img_names = _disambiguate_names(images_raw, "texture")
        for i_idx, img_def in enumerate(images_raw):
            summary, n_bytes = summarise_image(i_idx, img_names[i_idx], img_def, i_idx)
            textures.append(summary)
            seen_image_bytes[i_idx] = n_bytes
            if summary.vram_bytes:
                seen_image_vram[i_idx] = summary.vram_bytes
    total_texture_bytes = sum(seen_image_bytes.values())
    total_texture_vram = sum(seen_image_vram.values())

    # --- Materials ---
    materials_raw = _dict_list(doc.get("materials"), "materials")
    material_names = _disambiguate_names(materials_raw, "material")
    materials: list[MaterialSummary] = []
    _slot_fields = (
        ("baseColor", "pbr", "baseColorTexture"),
        ("metallicRoughness", "pbr", "metallicRoughnessTexture"),
        ("normal", "mat", "normalTexture"),
        ("occlusion", "mat", "occlusionTexture"),
        ("emissive", "mat", "emissiveTexture"),
    )
    for m_idx, mat_def in enumerate(materials_raw):
        pbr = _as_dict(mat_def.get("pbrMetallicRoughness"), f"materials[{m_idx}].pbrMetallicRoughness")
        base_color = _vec(
            pbr.get("baseColorFactor"), 4,
            f"materials[{m_idx}].baseColorFactor", (1.0, 1.0, 1.0, 1.0),
        )
        emissive = _vec(
            mat_def.get("emissiveFactor"), 3,
            f"materials[{m_idx}].emissiveFactor", (0.0, 0.0, 0.0),
        )
        alpha_mode = mat_def.get("alphaMode") or "OPAQUE"
        if alpha_mode not in ("OPAQUE", "MASK", "BLEND"):
            raise _fail(f"materials[{m_idx}].alphaMode {alpha_mode!r} is not a glTF alpha mode")
        metallic = _float(pbr.get("metallicFactor", 1.0), f"materials[{m_idx}].metallicFactor") \
            if pbr.get("metallicFactor") is not None else 1.0
        roughness = _float(pbr.get("roughnessFactor", 1.0), f"materials[{m_idx}].roughnessFactor") \
            if pbr.get("roughnessFactor") is not None else 1.0
        for label, value in (("metallicFactor", metallic), ("roughnessFactor", roughness)):
            if not (0.0 <= value <= 1.0):
                warn(f"materials[{m_idx}].{label} {value} is outside [0, 1]")
        alpha_cutoff = (
            _float(mat_def["alphaCutoff"], f"materials[{m_idx}].alphaCutoff")
            if mat_def.get("alphaCutoff") is not None
            else 0.5
        )
        if alpha_cutoff < 0:
            raise _fail(f"materials[{m_idx}].alphaCutoff must be >= 0")
        slots: dict[str, str] = {}
        slot_hashes: dict[str, str | None] = {}
        slot_indices: set[int] = set()
        for slot_name, where, field_name in _slot_fields:
            tex_obj = (pbr if where == "pbr" else mat_def).get(field_name)
            if tex_obj is None:
                continue
            tex_obj = _as_dict(tex_obj, f"materials[{m_idx}].{field_name}")
            tex_idx = _index(
                tex_obj.get("index"), len(textures), f"materials[{m_idx}].{field_name}.index"
            )
            if tex_obj.get("texCoord") is not None:
                _int(tex_obj["texCoord"], f"materials[{m_idx}].{field_name}.texCoord", minimum=0)
            slot_indices.add(tex_idx)
            slots[slot_name] = textures[tex_idx].name
            slot_hashes[slot_name] = textures[tex_idx].sha256
        mat_exts = sorted(_as_dict(mat_def.get("extensions"), f"materials[{m_idx}].extensions"))
        materials.append(
            MaterialSummary(
                name=material_names[m_idx],
                alpha_mode=alpha_mode,
                double_sided=_bool(mat_def.get("doubleSided"), f"materials[{m_idx}].doubleSided"),
                metallic_factor=metallic,
                roughness_factor=roughness,
                base_color=base_color,  # type: ignore[arg-type]
                texture_count=len(slot_indices),
                emissive_factor=emissive,  # type: ignore[arg-type]
                alpha_cutoff=alpha_cutoff,
                texture_slots=slots,
                texture_hashes=slot_hashes,
                extensions=mat_exts,
            )
        )

    # --- Meshes ---
    meshes_raw = _dict_list(doc.get("meshes"), "meshes")
    mesh_names = _disambiguate_names(meshes_raw, "mesh")
    meshes: list[MeshSummary] = []
    mesh_local_edges_map: dict[int, list[tuple[Vec3, Vec3]]] = {}
    total_primitives = 0
    total_vertices = 0
    total_triangles = 0

    for m_idx, mesh_def in enumerate(meshes_raw):
        primitives = _dict_list(mesh_def.get("primitives"), f"meshes[{m_idx}].primitives")
        extras = _as_dict(mesh_def.get("extras"), f"meshes[{m_idx}].extras")
        target_names_raw = extras.get("targetNames")
        morph_names: list[str] = []
        if target_names_raw is not None:
            morph_names = [
                str(n) if isinstance(n, str) else f"target_{i}"
                for i, n in enumerate(_as_list(target_names_raw, f"meshes[{m_idx}].extras.targetNames"))
            ]
        weights = mesh_def.get("weights")
        if weights is not None:
            for w in _as_list(weights, f"meshes[{m_idx}].weights"):
                _float(w, f"meshes[{m_idx}].weights")

        m_verts = 0
        m_tris = 0
        attr_set: set[str] = set()
        mat_names_used: list[str] = []
        morph_count = 0
        morph_attr_sets: list[set[str]] = []
        morph_hashes: list[str | None] = []
        is_draco = False
        is_meshopt = False
        prim_aabbs: list[AABB] = []
        prim_modes: list[int] = []
        fingerprint_parts: list[str] = []
        data_sources: dict[str, list[int]] = {}
        data_parts: dict[str, list[str]] = {}
        # First pass: validate primitives and gather counts so the
        # wireframe budget can be shared proportionally.
        prim_infos: list[dict[str, Any]] = []
        for p_idx, prim in enumerate(primitives):
            where = f"meshes[{m_idx}].primitives[{p_idx}]"
            attrs_raw = _as_dict(prim.get("attributes"), f"{where}.attributes")
            attrs: dict[str, int] = {}
            for attr_name, acc_idx in attrs_raw.items():
                attrs[str(attr_name)] = _index(
                    acc_idx, len(accessors), f"{where}.attributes.{attr_name}"
                )
            attr_set.update(attrs)
            mode = _int(prim.get("mode", 4), f"{where}.mode", minimum=0, maximum=6)
            prim_modes.append(mode)
            prim_exts = _as_dict(prim.get("extensions"), f"{where}.extensions")
            prim_draco = "KHR_draco_mesh_compression" in prim_exts
            if prim_draco:
                is_draco = True
                draco_ext = _as_dict(
                    prim_exts["KHR_draco_mesh_compression"], f"{where}.extensions.draco"
                )
                draco_bv = draco_ext.get("bufferView")
                if draco_bv is not None and not (
                    isinstance(draco_bv, int)
                    and not isinstance(draco_bv, bool)
                    and 0 <= draco_bv < len(reader.buffer_views)
                ):
                    # The compressed payload is never read, so a dangling
                    # reference degrades to a warning rather than a failure.
                    warn(f"{where} Draco bufferView {draco_bv!r} is out of range")
            mat_idx = prim.get("material")
            if mat_idx is not None:
                mat_idx = _index(mat_idx, len(material_names), f"{where}.material")
                if material_names[mat_idx] not in mat_names_used:
                    mat_names_used.append(material_names[mat_idx])

            targets_raw = _dict_list(prim.get("targets"), f"{where}.targets")
            if targets_raw:
                if morph_count and len(targets_raw) != morph_count:
                    warn(
                        f"Mesh '{mesh_names[m_idx]}' primitives disagree on morph "
                        "target count"
                    )
                morph_count = max(morph_count, len(targets_raw))
                while len(morph_attr_sets) < len(targets_raw):
                    morph_attr_sets.append(set())
                    morph_hashes.append(None)
                for t_idx, target in enumerate(targets_raw):
                    for attr_name, acc_idx in target.items():
                        acc_idx = _index(
                            acc_idx, len(accessors), f"{where}.targets[{t_idx}].{attr_name}"
                        )
                        morph_attr_sets[t_idx].add(str(attr_name))
                        if reader.is_unreadable(acc_idx):
                            continue
                        if attr_name == "POSITION" and morph_hashes[t_idx] is None:
                            morph_hashes[t_idx] = reader.hash_accessor(acc_idx)
                        else:
                            data_parts.setdefault(f"morph {t_idx} {attr_name}", []).append(
                                f"{p_idx}:{reader.hash_accessor(acc_idx)}"
                            )

            pos_idx = attrs.get("POSITION")
            prim_vcount = 0
            prim_meshopt = False
            if pos_idx is not None:
                pos_acc = accessors[pos_idx]
                if pos_acc.get("type") != "VEC3":
                    raise _fail(f"{where}.attributes.POSITION must be a VEC3 accessor")
                prim_vcount = pos_acc["_count"]
                prim_meshopt = reader.is_meshopt(pos_idx)
                for attr_name, acc_idx in attrs.items():
                    if accessors[acc_idx]["_count"] != prim_vcount:
                        warn(
                            f"{where}.attributes.{attr_name} count "
                            f"{accessors[acc_idx]['_count']} != POSITION count {prim_vcount}"
                        )
            indices_idx = prim.get("indices")
            elem_count = prim_vcount
            if indices_idx is not None:
                indices_idx = _index(indices_idx, len(accessors), f"{where}.indices")
                idx_acc = accessors[indices_idx]
                if idx_acc.get("type") != "SCALAR" or idx_acc["_comp"] not in (5121, 5123, 5125):
                    raise _fail(
                        f"{where}.indices must be a SCALAR unsigned-integer accessor"
                    )
                if idx_acc["_normalized"]:
                    raise _fail(f"{where}.indices must not be normalized")
                elem_count = idx_acc["_count"]
                if reader.is_meshopt(indices_idx):
                    prim_meshopt = True
            if prim_meshopt:
                is_meshopt = True
            prim_unloaded = any(
                reader.is_unloaded(i) for i in (pos_idx, indices_idx) if i is not None
            )
            if not prim_draco:
                hashed = dict(attrs)
                if indices_idx is not None:
                    hashed["INDICES"] = indices_idx
                for data_name, acc_idx in hashed.items():
                    if not reader.is_unreadable(acc_idx):
                        data_parts.setdefault(data_name, []).append(
                            f"{p_idx}:{reader.hash_accessor(acc_idx)}"
                        )
                        data_sources.setdefault(data_name, []).append(acc_idx)
            tri_count = _triangle_count(elem_count, mode)
            m_verts += prim_vcount
            m_tris += tri_count
            prim_infos.append(
                {
                    "attrs": attrs,
                    "mode": mode,
                    "pos_idx": pos_idx,
                    "indices_idx": indices_idx,
                    "vcount": prim_vcount,
                    "elem_count": elem_count,
                    "tri_count": tri_count,
                    "unreadable": prim_draco or prim_meshopt or prim_unloaded,
                }
            )

        total_prim_tris = sum(info["tri_count"] for info in prim_infos)
        prim_edge_lists: list[list[tuple[Vec3, Vec3]]] = []
        for info in prim_infos:
            pos_idx = info["pos_idx"]
            if pos_idx is not None:
                if info["unreadable"]:
                    declared = reader.declared_aabb(pos_idx)
                    if declared is not None:
                        prim_aabbs.append(declared)
                    else:
                        warn(
                            f"Mesh '{mesh_names[m_idx]}' vertex data is not readable and "
                            "its POSITION accessor declares no min/max; bounds unknown"
                        )
                else:
                    computed = reader.vec3_aabb(pos_idx)
                    if computed is not None:
                        prim_aabbs.append(computed)
                        declared = reader.declared_aabb(pos_idx)
                        if declared is not None and any(
                            abs(declared.min_pt[c] - computed.min_pt[c]) > 1e-4
                            or abs(declared.max_pt[c] - computed.max_pt[c]) > 1e-4
                            for c in range(3)
                        ):
                            warn(
                                f"Mesh '{mesh_names[m_idx]}' POSITION accessor "
                                "min/max disagree with the actual vertex data"
                            )
                if not reader.is_unloaded(pos_idx):
                    fingerprint_parts.append(reader.hash_accessor(pos_idx)[:16])
                if info["indices_idx"] is not None and not info["unreadable"]:
                    fingerprint_parts.append(
                        reader.hash_accessor(info["indices_idx"])[:16]
                    )
                    idx_max = reader.index_max(info["indices_idx"])
                    if idx_max is not None and info["vcount"] and idx_max >= info["vcount"]:
                        warn(
                            f"Mesh '{mesh_names[m_idx]}' has indices up to {idx_max} "
                            f"but only {info['vcount']} vertices"
                        )

            if (
                pos_idx is not None
                and not info["unreadable"]
                and max_wireframe_edges_per_mesh > 0
                and info["tri_count"] > 0
            ):
                share = (
                    max(1, (max_wireframe_edges_per_mesh * 2 * info["tri_count"]) // max(1, total_prim_tris))
                    if total_prim_tris
                    else max_wireframe_edges_per_mesh * 2
                )
                tris = _sample_triangle_ids(
                    reader, info["indices_idx"], info["vcount"], info["mode"], share
                )
                needed = sorted({v for tri in tris for v in tri if 0 <= v < info["vcount"]})
                fetched = {
                    v: point
                    for v, point in zip(needed, reader.fetch_many(pos_idx, needed))
                }
                edge_set: set[tuple[int, int]] = set()
                prim_edges: list[tuple[Vec3, Vec3]] = []
                for a, b, c in tris:
                    if not all(0 <= v < info["vcount"] for v in (a, b, c)):
                        continue
                    for u, v in ((a, b), (b, c), (c, a)):
                        key = (u, v) if u < v else (v, u)
                        if key in edge_set:
                            continue
                        edge_set.add(key)
                        pu = tuple(float(x) for x in fetched[u][:3])
                        pv = tuple(float(x) for x in fetched[v][:3])
                        if all(math.isfinite(coord) for coord in pu + pv):
                            prim_edges.append((pu, pv))  # type: ignore[arg-type]
                prim_edge_lists.append(prim_edges)

        local_edges = _sample_mesh_edges(prim_edge_lists, max_wireframe_edges_per_mesh)
        local_aabb = merge_aabbs(prim_aabbs)
        mesh_local_edges_map[m_idx] = local_edges
        total_primitives += len(primitives)
        total_vertices += m_verts
        total_triangles += m_tris
        morph_targets = [
            MorphTargetSummary(
                name=morph_names[i] if i < len(morph_names) else f"target_{i}",
                attributes=sorted(morph_attr_sets[i]) if i < len(morph_attr_sets) else [],
                position_hash=morph_hashes[i] if i < len(morph_hashes) else None,
            )
            for i in range(morph_count)
        ]
        aabb_key = (
            ",".join(f"{v:.4f}" for v in local_aabb.min_pt + local_aabb.max_pt)
            if local_aabb is not None
            else "none"
        )
        structural = (
            f"v{m_verts}/t{m_tris}/p{len(primitives)}/"
            f"{','.join(sorted(attr_set))}/{aabb_key}/m{morph_count}"
        )
        meshes.append(
            MeshSummary(
                name=mesh_names[m_idx],
                primitive_count=len(primitives),
                vertex_count=m_verts,
                triangle_count=m_tris,
                attributes=sorted(attr_set),
                morph_target_count=morph_count,
                material_names=mat_names_used,
                is_draco_compressed=is_draco,
                local_aabb=local_aabb,
                is_meshopt_compressed=is_meshopt,
                morph_targets=morph_targets,
                primitive_modes=prim_modes,
                fingerprint=structural + "|" + ".".join(fingerprint_parts),
                data_hashes={
                    data_name: hashlib.sha256("|".join(parts).encode()).hexdigest()
                    for data_name, parts in sorted(data_parts.items())
                },
                read_data=_data_reader(reader, data_sources),
            )
        )

    # --- Nodes / scene graph (iterative: deep rigs must not recurse) ---
    nodes_raw = _dict_list(doc.get("nodes"), "nodes")
    node_names = _disambiguate_names(nodes_raw, "node")
    cameras_raw = _dict_list(doc.get("cameras"), "cameras")
    skins_count_hint = len(_as_list(doc.get("skins"), "skins"))
    parent_of: dict[int, int] = {}
    children_of: list[list[int]] = []
    for n_idx, node_def in enumerate(nodes_raw):
        children: list[int] = []
        for ch_idx in _as_list(node_def.get("children"), f"nodes[{n_idx}].children"):
            ch_idx = _index(ch_idx, len(nodes_raw), f"nodes[{n_idx}].children")
            if ch_idx == n_idx:
                raise _fail(f"Node {n_idx} is its own child (cyclic hierarchy)")
            if ch_idx in parent_of:
                raise _fail(f"Node {ch_idx} has multiple parents")
            parent_of[ch_idx] = n_idx
            children.append(ch_idx)
        children_of.append(children)
        if node_def.get("mesh") is not None:
            _index(node_def["mesh"], len(meshes), f"nodes[{n_idx}].mesh")
        if node_def.get("skin") is not None:
            _index(node_def["skin"], skins_count_hint, f"nodes[{n_idx}].skin")
        if node_def.get("camera") is not None:
            _index(node_def["camera"], len(cameras_raw), f"nodes[{n_idx}].camera")
        node_weights = node_def.get("weights")
        if node_weights is not None:
            for w in _as_list(node_weights, f"nodes[{n_idx}].weights"):
                _float(w, f"nodes[{n_idx}].weights")

    scenes_raw = _dict_list(doc.get("scenes"), "scenes")
    if scenes_raw:
        scene_idx = _index(doc.get("scene", 0), len(scenes_raw), "scene")
        scene_roots: list[int] = []
        for root in _as_list(scenes_raw[scene_idx].get("nodes"), "scenes[].nodes"):
            root = _index(root, len(nodes_raw), "scenes[].nodes")
            if root in scene_roots:
                raise _fail(f"Scene lists node {root} more than once")
            if root in parent_of:
                raise _fail(f"Cyclic or invalid hierarchy: scene root node {root} also has a parent")
            scene_roots.append(root)
    else:
        scene_roots = [i for i in range(len(nodes_raw)) if i not in parent_of]

    world_matrices: dict[int, tuple[float, ...]] = {}
    in_scene: set[int] = set()
    visit_order: list[int] = []

    def traverse(roots: list[int], scene: bool) -> None:
        stack: list[tuple[int, tuple[float, ...]]] = [
            (root, IDENTITY_MAT4) for root in reversed(roots)
        ]
        while stack:
            node_idx, parent_mat = stack.pop()
            if node_idx in world_matrices:
                continue
            local_mat, _t, _r, _s, _m = _node_local_matrix(
                nodes_raw[node_idx], warnings, node_idx
            )
            world_mat = mat4_mul(parent_mat, local_mat)
            if not all(math.isfinite(v) for v in world_mat):
                raise _fail(
                    f"Node '{node_names[node_idx]}' world transform is non-finite "
                    "(overflow in the hierarchy)"
                )
            world_matrices[node_idx] = world_mat
            visit_order.append(node_idx)
            if scene:
                in_scene.add(node_idx)
            for ch_idx in reversed(children_of[node_idx]):
                stack.append((ch_idx, world_mat))

    traverse(scene_roots, True)
    orphan_roots = [
        i for i in range(len(nodes_raw)) if i not in world_matrices and i not in parent_of
    ]
    traverse(orphan_roots, False)
    if len(world_matrices) != len(nodes_raw):
        raise _fail("Cyclic node hierarchy detected")

    world_aabbs: list[AABB] = []
    mesh_segments: list[dict[str, Any]] = []
    total_segment_edges = 0
    drawn_triangles = 0
    for node_idx in visit_order:
        if node_idx not in in_scene:
            continue
        mesh_ref = nodes_raw[node_idx].get("mesh")
        if mesh_ref is None:
            continue
        m_summary = meshes[mesh_ref]
        drawn_triangles += m_summary.triangle_count * _instance_count(
            nodes_raw[node_idx], accessors, node_idx
        )
        world_mat = world_matrices[node_idx]
        if m_summary.local_aabb is not None:
            world_aabbs.append(transform_aabb(world_mat, m_summary.local_aabb))
        local_edges = mesh_local_edges_map.get(mesh_ref, [])
        if local_edges and total_segment_edges < MAX_TOTAL_WIREFRAME_EDGES:
            world_edges = [
                (mat4_transform_point(world_mat, p0), mat4_transform_point(world_mat, p1))
                for p0, p1 in local_edges
            ]
            world_edges = [
                (p0, p1)
                for p0, p1 in world_edges
                if all(math.isfinite(c) for c in p0 + p1)
            ]
            total_segment_edges += len(world_edges)
            mesh_segments.append({"name": m_summary.name, "edges": world_edges})
    if total_segment_edges >= MAX_TOTAL_WIREFRAME_EDGES:
        warn("Wireframe preview truncated at the total edge cap")
    world_aabb = merge_aabbs(world_aabbs)

    # --- Skins ---
    skins_raw = _dict_list(doc.get("skins"), "skins")
    skin_names = _disambiguate_names(skins_raw, "skin")
    skins: list[SkinSummary] = []
    bone_segments: list[tuple[Vec3, Vec3]] = []
    for s_idx, skin_def in enumerate(skins_raw):
        joint_indices: list[int] = []
        for j in _as_list(skin_def.get("joints"), f"skins[{s_idx}].joints"):
            joint_indices.append(_index(j, len(nodes_raw), f"skins[{s_idx}].joints"))
        if len(set(joint_indices)) != len(joint_indices):
            raise _fail(f"skins[{s_idx}] lists a joint more than once")
        if not joint_indices:
            raise _fail(f"skins[{s_idx}] has no joints")
        joint_set = set(joint_indices)
        skeleton_name = None
        if skin_def.get("skeleton") is not None:
            skeleton_idx = _index(
                skin_def["skeleton"], len(nodes_raw), f"skins[{s_idx}].skeleton"
            )
            skeleton_name = node_names[skeleton_idx]
        ibm_hash = None
        ibm_idx = skin_def.get("inverseBindMatrices")
        if ibm_idx is not None:
            ibm_idx = _index(ibm_idx, len(accessors), f"skins[{s_idx}].inverseBindMatrices")
            ibm_acc = accessors[ibm_idx]
            if ibm_acc.get("type") != "MAT4" or ibm_acc["_comp"] != 5126:
                raise _fail(
                    f"skins[{s_idx}].inverseBindMatrices must be a MAT4 float accessor"
                )
            if ibm_acc["_count"] != len(joint_indices):
                raise _fail(
                    f"skins[{s_idx}] has {len(joint_indices)} joints but "
                    f"{ibm_acc['_count']} inverse bind matrices"
                )
            if not reader.is_unreadable(ibm_idx):
                ibm_hash = reader.hash_accessor(ibm_idx)
        joints: list[JointInfo] = []
        for j_idx in joint_indices:
            p_idx = parent_of.get(j_idx)
            p_name = node_names[p_idx] if (p_idx is not None and p_idx in joint_set) else None
            joints.append(
                JointInfo(node_index=j_idx, name=node_names[j_idx], parent_name=p_name)
            )
            if (
                p_idx is not None
                and p_idx in joint_set
                and len(bone_segments) < MAX_BONE_SEGMENTS
            ):
                p_pt = mat4_transform_point(world_matrices[p_idx], (0.0, 0.0, 0.0))
                c_pt = mat4_transform_point(world_matrices[j_idx], (0.0, 0.0, 0.0))
                if all(math.isfinite(c) for c in p_pt + c_pt):
                    bone_segments.append((p_pt, c_pt))
        skins.append(
            SkinSummary(
                name=skin_names[s_idx],
                joint_count=len(joints),
                joints=joints,
                has_inverse_bind_matrices=ibm_idx is not None,
                skeleton_name=skeleton_name,
                inverse_bind_hash=ibm_hash,
            )
        )

    node_summaries: list[NodeSummary] = []
    for n_idx, node_def in enumerate(nodes_raw):
        _local, translation, rotation, scale, has_matrix = _node_local_matrix(
            node_def, [], n_idx
        )
        world_mat = world_matrices[n_idx]
        node_summaries.append(
            NodeSummary(
                name=node_names[n_idx],
                parent_name=node_names[parent_of[n_idx]] if n_idx in parent_of else None,
                mesh_name=(
                    meshes[node_def["mesh"]].name
                    if node_def.get("mesh") is not None
                    else None
                ),
                skin_name=(
                    skin_names[node_def["skin"]]
                    if node_def.get("skin") is not None
                    else None
                ),
                translation=translation,
                rotation=rotation,
                scale=scale,
                world_translation=(world_mat[12], world_mat[13], world_mat[14]),
                world_scale=(
                    math.hypot(world_mat[0], world_mat[1], world_mat[2]),
                    math.hypot(world_mat[4], world_mat[5], world_mat[6]),
                    math.hypot(world_mat[8], world_mat[9], world_mat[10]),
                ),
                children=[node_names[c] for c in children_of[n_idx]],
                in_scene=n_idx in in_scene,
                has_matrix=has_matrix,
            )
        )

    # --- Animations ---
    anims_raw = _dict_list(doc.get("animations"), "animations")
    anim_names = _disambiguate_names(anims_raw, "animation")
    animations: list[AnimationSummary] = []
    _path_types = {
        "translation": "VEC3",
        "rotation": "VEC4",
        "scale": "VEC3",
        "weights": "SCALAR",
    }
    for a_idx, anim_def in enumerate(anims_raw):
        channels_raw = _dict_list(anim_def.get("channels"), f"animations[{a_idx}].channels")
        samplers_raw = _dict_list(anim_def.get("samplers"), f"animations[{a_idx}].samplers")
        sampler_infos: list[dict[str, Any]] = []
        duration_sec = 0.0
        for s_idx, samp in enumerate(samplers_raw):
            where = f"animations[{a_idx}].samplers[{s_idx}]"
            in_idx = _index(samp.get("input"), len(accessors), f"{where}.input")
            out_idx = _index(samp.get("output"), len(accessors), f"{where}.output")
            in_acc, out_acc = accessors[in_idx], accessors[out_idx]
            if in_acc.get("type") != "SCALAR" or in_acc["_comp"] != 5126:
                raise _fail(f"{where}.input must be a SCALAR float accessor")
            interpolation = samp.get("interpolation") or "LINEAR"
            if interpolation not in ("LINEAR", "STEP", "CUBICSPLINE"):
                raise _fail(f"{where}.interpolation {interpolation!r} is not a glTF interpolation")
            expected_out = in_acc["_count"] * (3 if interpolation == "CUBICSPLINE" else 1)
            # weights channels carry one scalar per morph target per key, so
            # the exact multiple is only checked for transform paths below.
            if in_acc["_max"]:
                samp_duration = in_acc["_max"][0]
                if samp_duration < 0:
                    raise _fail(f"{where}.input max time is negative")
            elif reader.is_unreadable(in_idx):
                samp_duration = 0.0
                warn(f"Animation '{anim_names[a_idx]}' sampler input is not readable "
                     "and declares no max; duration unknown")
            else:
                samp_duration = reader.scalar_max(in_idx)
            duration_sec = max(duration_sec, samp_duration)
            sampler_infos.append(
                {
                    "input": in_idx,
                    "output": out_idx,
                    "interpolation": interpolation,
                    "keyframes": in_acc["_count"],
                    "duration": samp_duration,
                    "expected_out": expected_out,
                }
            )
        channels: list[AnimationChannelSummary] = []
        for c_idx, channel in enumerate(channels_raw):
            where = f"animations[{a_idx}].channels[{c_idx}]"
            sampler_idx = _index(channel.get("sampler"), len(samplers_raw), f"{where}.sampler")
            target = _as_dict(channel.get("target"), f"{where}.target")
            path_name = target.get("path")
            target_node_name = None
            if target.get("node") is not None:
                node_ref = _index(target["node"], len(nodes_raw), f"{where}.target.node")
                target_node_name = node_names[node_ref]
            if path_name is None and isinstance(
                _as_dict(target.get("extensions"), f"{where}.target.extensions").get(
                    "KHR_animation_pointer"
                ),
                dict,
            ):
                path_name = "pointer"
            if path_name not in (*_path_types, "pointer"):
                raise _fail(f"{where}.target.path {path_name!r} is not a glTF animation path")
            info = sampler_infos[sampler_idx]
            out_acc = accessors[info["output"]]
            if path_name in _path_types and out_acc.get("type") != _path_types[path_name]:
                raise _fail(
                    f"{where} animates {path_name} but its output accessor is "
                    f"{out_acc.get('type')}, expected {_path_types[path_name]}"
                )
            if path_name in ("translation", "rotation", "scale"):
                if out_acc["_count"] != info["expected_out"]:
                    raise _fail(
                        f"{where} output count {out_acc['_count']} does not match "
                        f"input keyframes ({info['expected_out']} expected)"
                    )
            channels.append(
                AnimationChannelSummary(
                    target_node=target_node_name,
                    path=str(path_name),
                    interpolation=info["interpolation"],
                    keyframe_count=info["keyframes"],
                    duration_sec=info["duration"],
                    value_hash=(
                        None
                        if reader.is_unreadable(info["output"])
                        else reader.hash_accessor(info["output"])
                    ),
                )
            )
        animations.append(
            AnimationSummary(
                name=anim_names[a_idx],
                channel_count=len(channels),
                sampler_count=len(samplers_raw),
                duration_sec=duration_sec,
                target_paths=sorted({c.path for c in channels}),
                channels=channels,
                keyframe_count=sum(c.keyframe_count for c in channels),
            )
        )

    return AssetSummary(
        path=source_name,
        container_format=container_format,  # type: ignore[arg-type]
        file_size_bytes=file_size + sum(external_sizes.values()),
        generator=generator,
        extensions_used=extensions_used,
        node_count=len(nodes_raw),
        mesh_count=len(meshes),
        total_primitives=total_primitives,
        total_vertices=total_vertices,
        total_triangles=total_triangles,
        drawn_triangles=drawn_triangles,
        total_texture_bytes=total_texture_bytes,
        world_aabb=world_aabb,
        meshes=meshes,
        materials=materials,
        textures=textures,
        skins=skins,
        animations=animations,
        preview=WireframePreview(
            mesh_segments=mesh_segments,
            bone_segments=bone_segments,
            world_aabb=world_aabb,
        ),
        extensions_required=extensions_required,
        unsupported_extensions=unsupported_extensions,
        warnings=warnings,
        nodes=node_summaries,
        total_texture_vram_bytes=total_texture_vram,
        camera_count=len(cameras_raw),
    )
