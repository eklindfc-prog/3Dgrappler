# Grappling Lab Pro 3D Engine v5 — Specification

## Architecture (Verified & Locked)
- **3D Model (`public/assets/grappler_clean.glb`, 255 KB, 12.9k tris, 0 inverted normals):**
  - Chiseled athletic male head (Loomis proportions, crisp brow/nose/jawline, sculpted ears, 2.4 mm geometric buzzcut lift, zero zombie eye/mouth holes).
  - Sculpted musculature (pectorals, sternum dip, lats, spinal furrow, deltoids, biceps/triceps, quads, gastrocnemius calves).
  - Competition fight-shorts silhouette (raised elastic waistband + board-short leg overhang over spats), beveled crewneck collar, sleeve/ankle cuffs, seamless single-loft C-grip hands, anatomical feet.
- **Shaders & Materials (`src/grapple3d/sceneCore.ts`):**
  - UV-free procedural 64×64 RGBA micro-texture (lycra knit, ripstop shorts, skin grain, hair grain) + `dFdx`/`dFdy` fabric micro-normals.
  - Per-pixel athletic buzzcut fade + subtle brow tint, raglan sleeves, chest/bicep competition stripes, side rib panels, waistband piping, outer-leg stripe, `KitStyle: 'pro' | 'clean'`.
- **Real-Time Physics & Pose (`poseSolver.ts`, `collisionSolver.ts`):**
  - Native right-handed GrappleMap `(X, Y, Z)` decoding, 50/50 waist spinal-twist blend, flat-hand fallback, anti-flip knees.
  - Twin-ribcage Jacobi PBD collision solver (`0.000 mm` mirror parity, preserves clasped grips & bone lengths, rigidly carries hands & feet).
- **Drop-In Module (`src/grapple3d/`):** Zero extra deps beyond `react` and `three`. Copy `src/grapple3d/` + `public/assets/` straight into Grappling Lab.
