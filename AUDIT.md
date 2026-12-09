# glbdiff audit — v0.2.0 (2026-12-12)

Local audit + overkill pass. Nothing pushed. Baseline: 28 tests (27 pass;
`test_cli_git_setup_print_only_and_repo_mode` fails in this VM because the
git wrapper strips `diff.glb.textconv` from `.git/config` — environment,
not code; it passes the write/idempotency assertions before that check).
After: 69 tests (68 pass + the same environment-blocked git test).

Method: read every module, probed ~45 malformed-document cases against the
old parser, fuzzed 6,000 mutated GLBs (3,000 byte-level + 3,000 JSON-level)
through parse → diff → text/Markdown/JSON/HTML render, cross-checked counts
against pygltflib, and benchmarked a synthetic 100 MB GLB.

## Critical / High — fixed

- **Uncaught crashes on malformed glTF** (High). Wrong-typed fields reached
  bare `int()`/`float()`/`len()` calls: `count: "abc"` → `ValueError`,
  `translation: 5` → `TypeError`, POSITION as VEC2/SCALAR → `IndexError`,
  `count: Infinity` → `OverflowError`, string material factors, string
  scene/joint/mode, etc. All fields are now strictly typed (bool is not an
  int, non-integral floats rejected, NaN/Infinity JSON constants rejected)
  and raise `GlbParseError` (CLI exit 2).
- **Memory/time amplification** (High). A bufferless accessor with
  `count: 5,000,000` materialised 5M zero tuples (~9.6 s); a Draco
  accessor could claim 10¹² vertices. Counts are capped (256M/accessor,
  1M/top-level array, 512 MiB file/external, 1 GiB total buffers), and
  bufferless accessors are never materialised.
- **Deep hierarchy recursion** (High). Node traversal was recursive; a
  2,000-deep chain raised `RecursionError`. Traversal is iterative
  (100k-deep chain parses); deeply nested JSON is caught and typed.
- **Terminal-escape / Markdown injection** (High). Asset names containing
  ESC/OSC-8 sequences were printed raw by `textconv` and terminal diff;
  backticks/newlines in names could break Markdown code spans and inject
  headings/links into PR comments. All rendered names/paths/messages now
  pass through `glbdiff.sanitize` (controls, bidi overrides and backticks
  stripped, length capped) in text, textconv, Markdown, HTML and the
  heuristic PR summary. HTML also gained a CSP meta tag and row caps.
- **Policy gate vacuity** (High, correctness). `--max-tri-pct` passed when
  the baseline had 0 triangles (0 → 100k was "n/a"). Percentage budgets now
  fail on growth from a zero baseline.
- **Performance** (High). Every position/index was materialised as Python
  tuples: a 72 MB GLB (4M verts) took ~27–32 s and ~2 GB peak. AABBs and
  hashes now run on `array`/`memoryview` slices, the wireframe fetches
  only sampled vertices, and >1M-vertex meshes sample-verify the
  spec-required declared POSITION min/max. A 100.8 MB GLB (5.6M verts,
  2.8M tris) now parses in ~0.95–1.34 s; parse+diff ≈ 1.0 s.

## Medium — fixed

- **Sparse accessors ignored**: overrides now apply to AABB, wireframe and
  hashes (previously bounds were silently wrong).
- **EXT_meshopt_compression misread**: compressed bufferViews were read as
  raw floats. Now detected; counts + declared bounds are used and a
  warning is recorded (same degraded mode as Draco). Unknown
  `extensionsRequired` are surfaced as `unsupported_extensions` + warnings
  instead of being silently ignored.
- **bufferView bounds ignored**: accessor reads could run past their
  bufferView into neighbouring data; `byteStride: 13` produced garbage.
  Reads are bounded by the view, stride must be a multiple of 4, GLB chunk
  lengths must be 4-aligned, bufferViews must fit their buffer.
- **Dangling references silently accepted**: attribute/morph/material/
  skin skeleton+IBM/animation sampler+target+path/texture source+sampler/
  node mesh+skin+camera indices are all validated, as are primitive mode,
  index accessor type, animation output type/count vs input, IBM count vs
  joint count, duplicate joints/scene roots, and alphaMode/interpolation
  enums. (One deliberate exception: a dangling Draco bufferView is a
  warning, since the payload is never read.)
- **NaN world AABB**: NaN TRS/matrix/material values propagated into
  bounds, scale ratio and invalid JSON (`NaN` tokens). Non-finite values
  are rejected at parse; non-finite vertices are excluded from bounds with
  a warning; all JSON output uses `allow_nan=False`; AABB diagonal uses
  `math.hypot` (no overflow to inf).
- **External resource reads**: external buffers/images were read whole
  before slicing; buffers now read only the declared prefix, data URIs are
  size-checked before decoding, and path-traversal checks are unchanged.
- **LLM client**: unbounded `resp.read()` (now 1 MiB cap, 4 KiB error
  detail), API keys could be sent to a plaintext-HTTP endpoint via
  `base_url` (now HTTPS or localhost only), unbounded prompt (capped).
- **CLI footguns**: report output could overwrite an input asset (refused);
  `git-setup` would write through a symlinked `.gitattributes` (refused).
- **Unbounded output**: findings, semantic summary, textconv sections,
  HTML tables, wireframe segments and bone segments are all capped with
  explicit truncation notes.

## Low / correctness — fixed

- Inverted declared accessor min/max normalised with a warning; declared
  min/max cross-checked against actual vertex data (≤1M verts) with a
  warning on mismatch; out-of-range indices warned.
- Material `texture_count` counts unique referenced textures; emissive
  factor, alpha cutoff, texture slots and material extensions captured.
- Texture dimensions of 0 or >65536 treated as unknown with a warning.

## Features added

- **Semantic diff summary** (text/Markdown/HTML/JSON): plain-language
  renamed vs moved vs scaled vs rotated vs edited entries.
- **Rename detection** for meshes (geometry fingerprint), materials
  (properties + texture hashes), animation clips (channels/keyframes,
  resolved through node renames), nodes and textures (identical bytes).
  Renames no longer report as breaking removals (strict profile: breaking).
- **Animation diff**: channel added/removed/retargeted, interpolation and
  keyframe-count changes, and keyframe *value* edits via sampler output
  hashing (same name/duration/count no longer hides an edit).
- **Material/texture diff**: per-slot texture swaps, property changes,
  texture sha256 + 64-bit perceptual (average) hash for PNG (zero-dep
  decoder) distinguishing re-encodes from real image changes, estimated
  VRAM (RGBA8 + mips) metric and spike finding.
- **Skin/skeleton diff**: joint added, joint order changed, bind-pose
  (IBM hash) changed, skeleton root changed.
- **Morph target diff**: named targets (extras.targetNames) renamed /
  removed / edited via position hashes.
- **Node diff**: moved (world distance), scaled (worst-axis ratio),
  rotated, reparented, mesh/skin changed, removed.
- **Tolerance profiles** `strict` / `default` / `lenient`
  (`--profile` on diff/check/html/summary; `DiffOptions` in the API).
- **CI exit codes**: `diff --fail-on never|breaking|warning|any`
  (0/1, 2 on parse/config error as before); `check` gains
  `--max-texture-bytes`, `--max-vram-bytes`, `--max-vertices`.
- **HTML visual diff**: semantic summary section, node/texture structure
  rows, CSP, capped tables (dual-canvas inspector unchanged).
- **PyPI-ready packaging** (not published): classifiers, keywords, URLs,
  `py.typed`, PEP 639 license; sdist+wheel build and `twine check` pass.

## Verification

- 69 tests: 28 pre-existing (27 pass + 1 environment-blocked git test)
  and 41 new audit/feature tests including a seeded 600-case fuzz test and
  an optional pygltflib cross-check (`importorskip`).
- Ad-hoc fuzz: 6,000 mutated GLBs, zero uncaught exceptions, no ESC in any
  rendered output, JSON always `allow_nan=False`-clean.
- Benchmark (synthetic, this VM): 100.8 MB GLB parse 0.95–1.34 s,
  parse+diff ≈ 1.0 s (before: 72 MB in ~27–32 s, ~2 GB peak).
- `ruff check --select E4,E7,E9,F` clean; full ruff clean.

## Caveats

- Draco/meshopt geometry is not decoded (zero-dependency constraint):
  counts and declared bounds only, no wireframe — now explicit via
  warnings instead of silently wrong data.
- Perceptual hash covers PNG only; JPEG/WebP/KTX2 texture changes report
  hash/dimension changes without a visual-distance score.
- For meshes over 1M vertices the AABB trusts the declared POSITION
  min/max after sample verification (glTF requires exporters to declare
  exact bounds); a deliberately lying exporter could hide an outlier
  vertex from the bounds, though sampled wireframe/hash still see data.
- `docs/preview.png` was not refreshed (no browser in this VM); the demo
  `docs/index.html` was regenerated and now includes the semantic summary
  section, so the screenshot is slightly stale.
- Stricter validation will reject some assets the old parser tolerated
  (wrong-typed fields, dangling references, invalid enums). That is
  intentional for a CI gate, but worth a changelog note for users.
