# glbdiff

[![CI](https://github.com/lunizura/glbdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/lunizura/glbdiff/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-HTML5%20Inspector-38bdf8)](https://lunizura.github.io/glbdiff/)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776ab)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-34d399)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Semantic diff tool, breaking-change detector, CI budget gate, Git `textconv` driver, BYOK PR summarizer, and offline dual-canvas 3D HTML diff inspector for Khronos glTF 2.0 (`.glb` and `.gltf`) assets.

`dependencies = []` — 100% Python 3.10+ standard library at runtime.

**[Launch Live Interactive HTML5 Demo ->](https://lunizura.github.io/glbdiff/)**

<p align="center">
  <a href="https://lunizura.github.io/glbdiff/">
    <img src="docs/preview.png" alt="glbdiff Interactive HTML5 Inspector" width="100%">
  </a>
</p>

---

## Why `git diff` Fails on `.glb` Files

To Git, a `.glb` is an opaque binary blob (`Binary files a/hero.glb and b/hero.glb differ`). Standard Git diffs cannot tell you when a re-export silently:

- **Shifted world scale by 100x** (Blender/Maya meter vs. centimeter export mismatch).
- **Broke a character rig** (renamed, removed, or reparented skeleton joints).
- **Dropped `TEXCOORD_0` or morph targets** (breaking shaders and facial blendshapes).
- **Deleted an animation clip** or altered clip duration.
- **Switched a material from `OPAQUE` to `BLEND`** (causing alpha-sorting regressions).
- **Spiked triangle counts or embedded texture VRAM** past your runtime budget.

`glbdiff` parses the binary GLB chunks, interleaved `byteStride` vertex buffers, sparse accessors, node transform hierarchy, skins, animations, and embedded PNG/JPEG/WebP/KTX2 image headers directly in pure Python. It recognises renamed meshes/clips/nodes (instead of reporting a breaking removal), moved/scaled/rotated nodes, edited keyframes, swapped material textures (sha256 + perceptual hash, so a re-encode is not flagged as an art change), and prints a plain-language semantic summary. A 100 MB GLB parses in about a second.

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `glbdiff.parser` | Binary `.glb` chunk reader & `.gltf` (data-URI / path-safe external `.bin`) scene & wireframe extractor |
| `glbdiff.math3d` | Column-major 4x4 matrix math, TRS-to-mat4, and 8-corner world AABB transforms |
| `glbdiff.textures` | Pure-stdlib header sniffer for PNG, JPEG, WebP (`VP8X`/`VP8L`/`VP8`), and KTX2 dimensions |
| `glbdiff.diff` | Semantic scene-graph diff & `BREAKING` / `WARNING` / `INFO` classifier |
| `glbdiff.policy` | CI budget gate evaluator (triangle/size deltas, absolute caps, strict warning/breaking gates) |
| `glbdiff.report_html` | Zero-CDN standalone dark-mode HTML5 viewer with synchronized dual-canvas 3D orbit/zoom |
| `glbdiff.llm_client` | Offline heuristic PR summary + zero-SDK HTTP clients for Gemini Interactions (`2026-05-20`), OpenAI, and Ollama |
| `glbdiff.sanitize` | Terminal-escape / Markdown injection stripping for untrusted asset names |
| `glbdiff.cli` | 6 subcommands: `diff`, `check`, `textconv`, `git-setup`, `html`, `summary` |

---

## Breaking-Change & Diagnostic Rules

| Code | Severity | Trigger |
| --- | --- | --- |
| `UNIT_SCALE_100X_SHIFT` | `BREAKING` | World AABB diagonal ratio in `[90, 110]` or `[0.009, 0.011]` |
| `LARGE_SCALE_DRIFT` | `WARNING` | World AABB diagonal ratio `> 2.0` or `< 0.5` (non-100x) |
| `SKELETON_JOINT_REMOVED` | `BREAKING` | Joint missing from matching skin or entire skin removed |
| `SKELETON_JOINT_REPARENTED` | `BREAKING` | Joint changed `parent_name` within skeleton hierarchy |
| `ANIMATION_CLIP_REMOVED` | `BREAKING` | Animation clip present in old asset missing in new asset |
| `ANIMATION_DURATION_CHANGED` | `WARNING` | Matching animation duration delta `> 0.05s` |
| `UV_CHANNEL_DROPPED` | `BREAKING` | `TEXCOORD_*` attribute removed from a matching mesh |
| `MORPH_TARGETS_DROPPED` | `BREAKING` | Morph target count decreased on a matching mesh |
| `MESH_REMOVED` | `BREAKING` | Named mesh removed from asset |
| `MATERIAL_ALPHA_MODE_CHANGED` | `WARNING` | Matching material changed `alphaMode` (e.g. `OPAQUE` -> `BLEND`) |
| `TRIANGLE_SPIKE` | `WARNING` | Stored or drawn triangles increased by `> 20.0%` |
| `MESH_DATA_CHANGED` | `INFO` (`WARNING` in strict) | Vertex attributes, indices or morph deltas edited with the same triangle count (rounding in normals is ignored) |
| `TEXTURE_MEMORY_SPIKE` | `WARNING` | Embedded texture bytes increased by `> 25.0%` |
| `ASSET_OPTIMIZED` | `INFO` | Triangles or file size decreased by `>= 5.0%` with zero `BREAKING` findings |
| `MESH_RENAMED` / `ANIMATION_CLIP_RENAMED` / `NODE_RENAMED` | `WARNING` (`BREAKING` in strict) | Same geometry/channels/transform under a new name |
| `NODE_MOVED` / `NODE_SCALED` / `NODE_ROTATED` | `INFO`–`WARNING` | Node world transform changed beyond tolerance |
| `ANIMATION_CHANNEL_REMOVED` / `..._RETARGETED` | `WARNING` | Clip lost a channel or it now drives a different node |
| `ANIMATION_KEYFRAMES_EDITED` | `INFO` | Keyframe values changed with same count/duration |
| `TEXTURE_CHANGED` / `TEXTURE_REENCODED` | `WARNING` / `INFO` | Image changed visually vs bytes-only re-encode (perceptual hash) |
| `MATERIAL_TEXTURE_REMOVED` | `WARNING` | Material lost a texture slot (e.g. normal map) |
| `SKELETON_JOINT_ORDER_CHANGED` / `SKELETON_BIND_POSE_CHANGED` | `WARNING` | Joint order or inverse bind matrices changed |
| `MORPH_TARGET_REMOVED` | `BREAKING` | Named morph target removed |
| `EXTENSION_REQUIRED_ADDED` | `INFO`–`WARNING` | New required glTF extension (warning if unsupported) |

Tolerance profiles (`--profile strict|default|lenient`) tune rename severity, move/scale/duration tolerances and spike thresholds.

---

## 30-Second Quickstart

```bash
pip install git+https://github.com/lunizura/glbdiff.git
# Or install from a local clone:
pip install -e .

# Generate two sample rigged .glb assets in examples/samples/
python examples/generate_demo_glbs.py

# 1. Terminal semantic diff
glbdiff diff examples/samples/character_v1.glb examples/samples/character_v2.glb

# 2. CI budget gate (exit 0 = pass, 1 = policy fail, 2 = parse/config error)
glbdiff check examples/samples/character_v1.glb examples/samples/character_v2.glb --max-tri-pct 15

# 2b. Or gate directly on the diff (exit 1 on breaking/warning/any change)
glbdiff diff examples/samples/character_v1.glb examples/samples/character_v2.glb --fail-on breaking --profile strict

# 3. Synchronized dual-canvas 3D HTML diff inspector (zero CDN, works offline)
glbdiff html examples/samples/character_v1.glb examples/samples/character_v2.glb -o diff_report.html

# 4. Offline PR review summary
glbdiff summary examples/samples/character_v1.glb examples/samples/character_v2.glb --provider heuristic
```

---

## Native `git diff` Integration (`textconv`)

Configure `.gitattributes` and Git's `textconv` driver in one command:

```bash
glbdiff git-setup
```

Or inspect/apply manually:

```gitattributes
*.glb diff=glb
*.gltf diff=glb
```

```bash
git config diff.glb.textconv "glbdiff textconv"
git diff HEAD~1 -- assets/character.glb
```

Git passes `textconv` only the `.gltf` itself, so external `.bin` and image files are not read there: you get counts and declared bounds. Use `glbdiff diff` to compare their contents.

---

## Compare Git Versions

`diff`, `check`, `html` and `summary` accept a Git version in place of a file:

```bash
glbdiff diff HEAD~1:models/hero.glb models/hero.glb   # last commit vs working copy
glbdiff diff main:models/hero.glb HEAD:models/hero.glb
glbdiff diff HEAD:./hero.glb hero.glb                 # relative to the current folder
```

Paths start at the repository root unless they begin with `./`, as in Git itself. A `.gltf` takes its `.bin` and images from the same version.

If the old version does not contain the file, glbdiff exits with `2`. Add `--allow-new` to treat it as a newly added asset: absolute caps still apply, percentage budgets do not.

**Git LFS:** versions stored in LFS are read from your local LFS cache. glbdiff never downloads anything; if a version is missing, the error gives the `git lfs fetch` command to run.

---

## GitHub Action

Checks every model changed in a pull request and keeps one comment up to date with what changed:

```yaml
name: 3D models
on: pull_request

permissions:
  contents: read
  pull-requests: write   # for the comment

jobs:
  glbdiff:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          lfs: true      # only if you store models in Git LFS
      - uses: lunizura/glbdiff@v0.3.0
        with:
          max-tris: 50000
          max-tri-pct: 10
          max-size-pct: 15
```

All limits are optional and match the `glbdiff check` options; see [action.yml](action.yml) for the full list. Breaking changes fail the job unless `allow-breaking` is `true`. New models only need to meet the absolute limits. A `.gltf` is also checked when only its `.bin` or an image changed.

Pull requests from forks get a read-only token, so they have no comment; the report is still in the job summary. On `push`, the action compares with the previous push.

## CI Budget Gate for a Single File

```bash
# The checkout needs 'fetch-depth: 0'. With LFS, first run: git lfs fetch origin main
glbdiff check origin/main:assets/hero.glb assets/hero.glb --allow-new \
  --max-tri-pct 10 \
  --max-size-pct 15 \
  --max-tris 50000
```

Exit codes for `glbdiff check`:
- `0`: All policy checks passed.
- `1`: One or more policy violations (breaking changes or budget exceeded).
- `2`: Invalid GLB/glTF input, missing Git version or LFS file, path-traversal error, or invalid threshold configuration.

`--max-tris` and `--max-tri-pct` check both stored triangles and drawn triangles (a mesh used by 500 nodes is drawn 500 times).

Percentage budgets also fail when the baseline is zero (0 → 100k triangles is not "n/a"). Additional caps: `--max-texture-bytes`, `--max-vram-bytes`, `--max-vertices`.

---

## BYOK LLM PR Summaries

Generate a deterministic Markdown review offline (`--provider heuristic`), or point to a model provider using standard library `urllib.request`:

```bash
# Offline deterministic summary (0 API keys)
glbdiff summary v1.glb v2.glb --provider heuristic -o pr_comment.md

# Gemini Interactions API (Api-Revision: 2026-05-20, default: gemini-4-hydrogen)
export GEMINI_API_KEY="..."
glbdiff summary v1.glb v2.glb --provider gemini

# OpenAI-compatible (default: gpt-4o-mini) or local Ollama (default: qwen2.5-coder:7b)
glbdiff summary v1.glb v2.glb --provider ollama --model qwen2.5-coder:7b
```

---

## Related tools by lunizura

Part of a small ecosystem of free, open-source tools — if this one helped, these might too:

| Tool | What it does | Demo |
| :--- | :--- | :---: |
| [binscope](https://github.com/lunizura/binscope) | Zero-dependency binary triage: PE/ELF/Mach-O/Wasm/DEX parsing, entropy, strings, diffing, YARA-lite, HTML reports | — |
| [patchradar](https://github.com/lunizura/patchradar) | Semantic PE/ELF patch differ for spotting silent security fixes between builds | [Live](https://lunizura.github.io/patchradar/) |
| [sigforge](https://github.com/lunizura/sigforge) | Synthesises x86-64 AOB signatures that survive recompiles, with generated C++20 scanners | [Live](https://lunizura.github.io/sigforge/) |
| [structforge](https://github.com/lunizura/structforge) | Recovers C++ class/struct layouts from RTTI, vtables and heap dumps | [Live](https://lunizura.github.io/structforge/) |
| [codecforge](https://github.com/lunizura/codecforge) | Infers unknown binary formats from samples and generates round-trip-verified codecs | [Live](https://lunizura.github.io/codecforge/) |
| [wirespec](https://github.com/lunizura/wirespec) | Reverse-engineers wire protocols from pcap captures into Wireshark/Kaitai/C++ dissectors | [Live](https://lunizura.github.io/wirespec/) |
| [dllshim](https://github.com/lunizura/dllshim) | Generates proxy DLLs and live API tracers for x64 Windows binaries | [Live](https://lunizura.github.io/dllshim/) |
| **glbdiff** | Semantic diff and CI budget gate for glTF/GLB 3D assets | [Live](https://lunizura.github.io/glbdiff/) |

Also by lunizura: [stardew-save-studio](https://github.com/lunizura/stardew-save-studio) (in-browser Stardew Valley save editor) and [gachaforge](https://github.com/lunizura/gachaforge) (gacha pity simulator, [live](https://lunizura.github.io/gachaforge/)).
