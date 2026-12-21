# CC0 Anatomical Base Mesh Source Log

Verified on: `2026-12-21`

## Bundle Information

- **Name:** Blender Studio Human Base Meshes — Asset Bundle v1.4.1
- **Source URL:** `https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip`
- **Official Demo Files Page:** `https://www.blender.org/download/demo-files/`
- **Archive Path:** `assets/raw/human-base-meshes-bundle-v1.4.1.zip`
- **Archive Size:** `50,643,039` bytes (~48.3 MiB)
- **SHA-256:** `811F43ACCBB31A88266D932F8F5563B2D13586FCA0BA2693AAD1F5FE582B3515`
- **Extracted Blend File:** `assets/raw/human-base-meshes-bundle-v1.4.1/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend` (`49,420,489` bytes)

## License Verification

- **License:** **CC0 1.0 Universal (Public Domain)**
- **Embedded proof:** Confirmed inside the `.blend` file's `README` text datablock:
  > *"Human Base Meshes: Asset Bundle - Version 1.4 — All provided assets are public domain under the CC0 license. The minimum supported Blender version is 4.2!"*
- **Note on extra text block:** The `.blend` also carries a leftover `License` text datablock referencing "Rain Rig" (CC-BY 4.0) from the studio template file; the Human Base Meshes assets themselves are explicitly published as CC0 Public Domain per the bundle `README` and Blender Foundation demo-files listing.

## Male Base Mesh Inspection (Headless Blender 5.3.1)

- **Object name:** `GEO-body_male_realistic`
- **Verified headless open:** Opened cleanly with `blender --background` (minor `Invalid driver` warnings on unrelated stylized mask modifiers; zero errors on `GEO-body_male_realistic`).
- **Base topology (Multires level 0):**
  - Vertices: `10,582`
  - Polygons: `10,590` (`10,570` quads, `20` triangles, `0` n-gons)
  - Triangulated count: **`21,160` triangles** (closely matches current `grappler_clean.glb`: `22,520` triangles)
- **Evaluated topology (Multires level 3 — DO NOT export directly for WebGL):**
  - Vertices: `677,442`
  - Polygons: `677,440`
  - Triangles: `1,354,880`
- **Modifiers:** `[("Multires", "MULTIRES", levels=3, render_levels=3, total_levels=3)]`
- **UV layer:** `['UVMap']` — **UDIM layout** (`U: [0.039, 8.949]`, `V: [0.030, 3.967]`)
- **Materials:** `[]` (no material slots yet)
- **World origin offset in bundle scene:** `(-2.2643, 0.0, 0.0)`
- **World bounding box (Blender Z-up):**
  - `X`: `[-2.7047, -1.8240]` (arm span `0.8807 m`)
  - `Y`: `[-0.1795, 0.1110]` (facing `-Y` in Blender Z-up -> maps to glTF `+Z`)
  - `Z`: `[-0.0055, 1.6844]` (height **`1.6900 m`**)
- **Pose:** **Low A-pose**
  - Upper arm (78%→64% height, `+X` side): **`71.6°` below horizontal** (`18.4°` from vertical down)
  - Forearm (64%→54% height, `+X` side): **`64.5°` below horizontal** (`25.5°` from vertical down), bending slightly forward (`-Y` Blender / `+Z` glTF)
  - Matches current `grappler_clean.glb` A-pose (`68.3°` below horizontal / `21.7°` from vertical down) within `~3.3°`!

## Also Available in Bundle

- `GEO-body_male_stylized` (`12,502` verts / `25,000` tris, no Multires)
- Individual anatomical assets (`realistic_hand`, `realistic_foot`, `realistic_head_anim`, `realistic_head_sculpt`, `realistic_jaw`, `realistic_eye`, `realistic_skull`, `realistic_skeleton`)

## Phase 1 Prep Notes

1. Extract `GEO-body_male_realistic` at **Multires level 0** (`21,160` tris; optionally bake a tangent-space normal map from level 3).
2. Center world X offset (`-2.2643 m` -> `0.0 m`) and shift bottom Z to `0.0 m`.
3. Scale uniformly by `~1.078×` (`1.8220 / 1.6900`) to match the current athlete height (`1.8220 m`).
4. Repack UDIM UVs into single-tile `[0, 1]` UV space if using single-tile textures (`skinNormal`, `skinRough`, `lycraBump`, `ripstopBump`).
5. Preserve or reassign the 8 material slots (`mat_head`, `mat_rashguard`, `mat_shorts`, `mat_arm_lower`, `mat_leg_lower`, `mat_skin`, `mat_palm`, `mat_sole`) and vertex `COLOR_0` attribute required by `src/grapple3d/sceneCore.ts`.
