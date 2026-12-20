# Grappling Lab Seamless Skinned 3D Engine v9.1 — AI Studio Build Spec

- **Cleaned Unified `SkinnedMesh` (`public/assets/grappler_clean.glb`, 938 KB, 12,682 verts, 22,520 tris):**
  - 0 orphan vertices, 0 zero normals (all unit length 1.0000), 0 inverted normals, ear UVs isolated to pure-skin corner `u=[0.02..0.06], v=[0.88..0.94]`.
  - Continuous torso+neck, 7-ring elbow/knee flex zones, curved 5-finger C-grip hands, 5-toe barefoot feet, flat 17-bone skeleton.
- **Pre-Baked Shared PBR Textures (`public/assets/textures/`, 548 KB total):**
  - `face_p0/p1_albedo.webp` (1536×1536 sRGB), `face_p0/p1_rough.png` (512×512 linear), seamless `lycra_normal.png`, `ripstop_normal.png`, `skin_normal.png` (512×512), `tatami_dark/light.webp` (512×512 sRGB, alpha-composited borders).
  - Zero synchronous startup generation; shared across both rigs via `TextureLoader` (`flipY=false`).
- **Hardened Runtime (`src/grapple3d/`):**
  - Zero-alloc Jacobi PBD (`collisionSolver.ts`) with rigid rotated `Heel` tracking.
  - Non-tearing `Quality: AUTO / MOBILE / HIGH / ULTRA` switching, `antialias: true`, `forceContextLoss()`, perpendicular upper-arm stripe, evicted failed `assetCache`, instant `Debug Axes` QA toggle, `fstr.length === 276` guard, keyboard shortcuts.
