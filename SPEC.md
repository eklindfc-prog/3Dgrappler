# Grappling Lab Pro 3D No-Gi Engine v6 — Google AI Studio Build Spec

## Locked Architecture (Verified)
- **3D Model (`public/assets/grappler_clean.glb`, 382 KB, 19.8k tris, 0 inverted normals):**
  - Short-sleeve no-gi athletic rashguard + loose fight shorts overhang + bare muscular forearms, knees, calves & ankles (switchable live to Long-Sleeve/Spats via `kitStyle: 'short' | 'long' | 'clean'`).
  - High-res sculpted barefoot feet (`foot_L`/`foot_R`) with 5 distinct toes, medial arch, Achilles taper, medial/lateral malleoli, and darker natural sole.
  - High-res chiseled athletic head (48×64) with crisp brow, eyelid ridge, nose, jawline, ears, and geometric short-crop hair volume.
- **Shaders & Studio Floor (`src/grapple3d/sceneCore.ts`):**
  - Procedural matte vinyl BJJ tatami tile mat (`CanvasTexture`) replacing wireframe grids.
  - Seamless 100% raglan shoulder seam with subtle flatlock stitch highlight, UV-free lycra/ripstop/skin micro-detail + `dFdx`/`dFdy` fabric micro-normals, refined eyebrows/eye-crease shading, and Blue (clean-shaven) vs. Red (short stubble/beard fade) head contrast.
- **Real-Time Physics & Pose (`poseSolver.ts`, `collisionSolver.ts`):**
  - Native right-handed GrappleMap `(X, Y, Z)` decoder, 50/50 waist twist, flat-hand fallback, anti-flip knees.
  - Twin-ribcage + foot-capsule Jacobi PBD collision solver (`0.000 mm` mirror symmetry).
- **Drop-In Module (`src/grapple3d/`):** Zero dependencies beyond `react` and `three`.
