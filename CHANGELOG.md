# Changelog

## Unreleased

## 0.3.0 — 2026-12-25

### Added

- GitHub Action (`uses: lunizura/glbdiff@v0.3.0`): finds the models changed in
  a pull request or push, checks each against its base version, and reports in
  the job summary and one pull request comment that is updated on each run.

- Compare Git versions directly: `diff`, `check`, `html` and `summary` accept
  `REV:path` (for example `HEAD~1:models/hero.glb`) for either asset. A
  `.gltf` takes its `.bin` and images from the same revision.
- `--allow-new` treats a file missing from the old revision as a newly added
  asset. Absolute caps still apply; percentage budgets do not.
- Git LFS: versions stored in LFS are read from the local LFS cache.

### Fixed

- A Git LFS pointer is now named as such, with the command that downloads the
  file, instead of "Invalid GLB magic header". `textconv` prints the pointer,
  so `git diff` no longer aborts on it.
- Loading a model decoded every PNG in pure Python, taking 5 seconds or more
  with 1024x1024 textures. Only textures that changed are decoded now, up to a
  limit per comparison. `perceptual_hash` is therefore `null` in JSON output
  for textures that did not need it.
- Re-exporting an unchanged model from Blender reported `NORMAL` edits on
  nearly every mesh. Rounding differences up to 0.002 in normals and tangents
  are now ignored.
- An export that also changed the vertex count hid UV, colour and skin edits,
  and turned a renamed mesh into a breaking `MESH_REMOVED`.
- The size of a `.gltf` left out its `.bin` and images, so size budgets missed
  their growth.
- Edits to UVs, normals, tangents, vertex colours, skin weights/joints and
  morph deltas that keep the same counts were reported as "no changes". They
  now produce `MESH_DATA_CHANGED` (`INFO`, or `WARNING` with
  `--profile strict`). Hashes cover every element instead of a sample.
- `git diff` showed nothing for some edits that `glbdiff diff` detects. The
  `textconv` output now includes content hashes, node rotation, joint order,
  and emissive/alpha-cutoff values.
- `git diff` aborted on `.gltf` files with an external `.bin` or images.
  `textconv` no longer opens external files: it reports counts and declared
  bounds, and names each skipped file.
- Triangle budgets and `TRIANGLE_SPIKE` ignored meshes drawn by many nodes or
  GPU instances. `drawn_triangles` is now reported beside `total_triangles`,
  and `--max-tris` / `--max-tri-pct` fail when either exceeds the limit.
- Tests failed to import when another installed package was named `tests`.

### Known limits

- Draco and meshopt data is not decoded, so edits inside it are not itemised.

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
