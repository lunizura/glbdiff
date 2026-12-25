from __future__ import annotations

import math
from dataclasses import dataclass

from glbdiff.errors import PolicyConfigError
from glbdiff.models import DiffReport


_TRIANGLE_METRICS = (
    ("total_triangles", "Triangle"),
    ("drawn_triangles", "Drawn triangle"),
)


@dataclass
class PolicyConfig:
    fail_on_breaking: bool = True
    fail_on_warning: bool = False
    max_tri_increase_pct: float | None = None
    max_file_size_increase_pct: float | None = None
    max_triangles_abs: int | None = None
    max_file_size_bytes_abs: int | None = None
    max_texture_bytes_abs: int | None = None
    max_texture_vram_bytes_abs: int | None = None
    max_vertices_abs: int | None = None

    def __post_init__(self) -> None:
        if self.max_tri_increase_pct is not None:
            if not math.isfinite(self.max_tri_increase_pct) or self.max_tri_increase_pct < 0:
                raise PolicyConfigError("max_tri_increase_pct must be a non-negative finite number")
        if self.max_file_size_increase_pct is not None:
            if (
                not math.isfinite(self.max_file_size_increase_pct)
                or self.max_file_size_increase_pct < 0
            ):
                raise PolicyConfigError(
                    "max_file_size_increase_pct must be a non-negative finite number"
                )
        if self.max_triangles_abs is not None and self.max_triangles_abs < 0:
            raise PolicyConfigError("max_triangles_abs must be >= 0")
        if self.max_file_size_bytes_abs is not None and self.max_file_size_bytes_abs < 0:
            raise PolicyConfigError("max_file_size_bytes_abs must be >= 0")
        for field_name in (
            "max_texture_bytes_abs",
            "max_texture_vram_bytes_abs",
            "max_vertices_abs",
        ):
            value = getattr(self, field_name)
            if value is not None and value < 0:
                raise PolicyConfigError(f"{field_name} must be >= 0")


def evaluate_policy(report: DiffReport, policy: PolicyConfig) -> list[str]:
    violations: list[str] = []

    if policy.fail_on_breaking and report.has_breaking:
        breaking = [f for f in report.findings if f.severity == "BREAKING"]
        codes = ", ".join(f"{f.code}({f.subject})" for f in breaking)
        violations.append(f"Breaking changes detected ({len(breaking)}): {codes}")

    if policy.fail_on_warning:
        warnings = [f for f in report.findings if f.severity == "WARNING"]
        if warnings:
            codes = ", ".join(f"{f.code}({f.subject})" for f in warnings)
            violations.append(f"Warnings detected under strict mode ({len(warnings)}): {codes}")

    # A percentage budget must not pass vacuously when the baseline is
    # zero: 0 -> 100k triangles is an unbounded increase, not "n/a".
    # Drawn triangles only add a violation when stored ones pass, so one
    # regression is not reported twice.
    if policy.max_tri_increase_pct is not None:
        for key, label in _TRIANGLE_METRICS:
            tri = report.metrics[key]
            if tri.old_val == 0 and tri.new_val > 0:
                violations.append(
                    f"{label} count grew from 0 to {tri.new_val}, exceeding the "
                    f"{policy.max_tri_increase_pct:.2f}% increase budget"
                )
                break
            if tri.pct_change is not None and tri.pct_change > policy.max_tri_increase_pct:
                violations.append(
                    f"{label} count increase {tri.pct_change:.2f}% exceeds budget "
                    f"{policy.max_tri_increase_pct:.2f}%"
                )
                break

    if policy.max_file_size_increase_pct is not None:
        size = report.metrics["file_size_bytes"]
        if size.old_val == 0 and size.new_val > 0:
            violations.append(
                f"File size grew from 0 to {size.new_val} bytes, exceeding the "
                f"{policy.max_file_size_increase_pct:.2f}% increase budget"
            )
        elif size.pct_change is not None and size.pct_change > policy.max_file_size_increase_pct:
            violations.append(
                f"File size increase {size.pct_change:.2f}% exceeds budget "
                f"{policy.max_file_size_increase_pct:.2f}%"
            )

    if policy.max_triangles_abs is not None:
        if report.new_asset.total_triangles > policy.max_triangles_abs:
            violations.append(
                f"Total triangles {report.new_asset.total_triangles} exceeds absolute limit "
                f"{policy.max_triangles_abs}"
            )
        elif report.new_asset.drawn_triangles > policy.max_triangles_abs:
            violations.append(
                f"Drawn triangles {report.new_asset.drawn_triangles} exceeds absolute limit "
                f"{policy.max_triangles_abs}"
            )

    if policy.max_file_size_bytes_abs is not None:
        if report.new_asset.file_size_bytes > policy.max_file_size_bytes_abs:
            violations.append(
                f"File size {report.new_asset.file_size_bytes} bytes exceeds absolute limit "
                f"{policy.max_file_size_bytes_abs} bytes"
            )

    if policy.max_texture_bytes_abs is not None:
        if report.new_asset.total_texture_bytes > policy.max_texture_bytes_abs:
            violations.append(
                f"Texture payload {report.new_asset.total_texture_bytes} bytes "
                f"exceeds absolute limit {policy.max_texture_bytes_abs} bytes"
            )

    if policy.max_texture_vram_bytes_abs is not None:
        if report.new_asset.total_texture_vram_bytes > policy.max_texture_vram_bytes_abs:
            violations.append(
                f"Estimated texture VRAM {report.new_asset.total_texture_vram_bytes} "
                f"bytes exceeds absolute limit {policy.max_texture_vram_bytes_abs} bytes"
            )

    if policy.max_vertices_abs is not None:
        if report.new_asset.total_vertices > policy.max_vertices_abs:
            violations.append(
                f"Total vertices {report.new_asset.total_vertices} exceeds "
                f"absolute limit {policy.max_vertices_abs}"
            )

    return violations
