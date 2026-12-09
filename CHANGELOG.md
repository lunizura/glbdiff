# Changelog

## 0.2.0 — 2026-12-12

Audit + overkill release. See `AUDIT.md` for the full findings list.

### Added

- Semantic diff summary (renamed vs moved vs scaled vs rotated vs edited)
  in terminal, Markdown, HTML and JSON output.
- Rename detection for meshes, materials, animation clips, nodes and
  textures — a rename is no longer reported as a breaking removal.
- Animation channel/keyframe diff: retargeted/removed/added channels,
  interpolation and keyframe-count changes, keyframe value edits.
- Material texture-slot and property diff; texture sha256 + perceptual
  hash (re-encode vs real change) and estimated VRAM metrics.
- Skin joint-order / bind-pose / skeleton-root diff; morph target
  rename/remove/edit diff; node moved/scaled/rotated diff.
- Tolerance profiles: `--profile strict|default|lenient`.
- `glbdiff diff --fail-on never|breaking|warning|any` exit codes;
  `check --max-texture-bytes/--max-vram-bytes/--max-vertices`.
- Sparse accessor support; EXT_meshopt_compression detection;
  `extensionsRequired` / unsupported-extension reporting and parse
  warnings in summaries, textconv and JSON.
- PyPI-ready packaging metadata and `py.typed` (not yet published).

### Fixed

- Malformed glTF no longer crashes with uncaught
  `ValueError`/`TypeError`/`IndexError`/`RecursionError`; everything
  raises `GlbParseError` (exit 2). Deep node hierarchies parse.
- Terminal-escape and Markdown injection via crafted asset names.
- CI percentage budgets passing vacuously from a zero baseline.
- Accessor reads running past their bufferView; NaN bounds/JSON;
  unbounded LLM response reads and plaintext-HTTP API-key endpoints;
  report output overwriting input assets.
- Performance: 100 MB GLB parses in ~1 s (was ~30 s at 72 MB).

### Changed (potentially breaking)

- Stricter validation: wrong-typed fields, dangling references, invalid
  enums, duplicate joints/scene roots and NaN/Infinity JSON constants are
  now parse errors instead of being silently tolerated.
- Resource caps: 512 MiB input/external files, 256M elements per accessor,
  1M entries per top-level array.
