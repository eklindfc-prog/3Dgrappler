# Grappling Lab 3D Engine — Master Specification (Google AI Studio Build)

## 1. Product Goal
Clean, human-readable, real-time 3D visualization for ALL 725 GrappleMap positions and 1,485 transitions — built to drop directly into **Grappling Lab** (`eklindfc-prog/New`) and maintained inside **Google AI Studio Build**.

**Priority Hierarchy:**
1. **Technique Clarity FIRST:** Head angle, hip line, frames, underhooks, palm orientation (thumb + lighter palm), and hooks/feet (heel + darker sole) must be readable in 1 second.
2. **Clean Human Silhouette:** Smooth, sleek, matte no-gi anatomical mannequin (`public/assets/grappler_clean.glb`, 170 KB, ~7.8k tris) with sculpted human head, seamless rounded joints, crisp crewneck collar, razor-straight shorts hem, and C-grip grappling hands.
3. **Photorealism & Zero-mm Physics are EXPLICITLY OUT OF SCOPE:** Minor 1–2 cm soft overlap in extreme compressed positions is accepted by design so ALL 2,210 GrappleMap techniques render reliably at 60 fps with zero per-clip baking.

## 2. Non-Negotiable Architecture Rules
- **Reusable Module Boundary:** All reusable 3D code MUST stay inside `src/grapple3d/` with zero global CSS dependencies and zero coupling to the demo sidebar in `src/App.tsx`.
- **Single Asset:** Always load `grappler_clean.glb` + `segment_meta.json` (configurable via `assetBaseUrl`).
- **FORBIDDEN:**
  - Procedural primitive cylinders/spheres replacing the GLB model
  - Skinned-mesh re-rigging, corrective shape keys, per-frame vertex offsets, or contact morphs
  - Negative mesh scale (`scale.x = -1`) for `mirror` mode (keep X-mirror + L/R joint swap in `decoder.ts`)
  - Blender scripts, Playwright CLI scripts, or git CLI commands inside this browser repo
- **Visual Style:** Matte PBR (`roughness: 0.76–0.86`, zero glossy plastic highlights), `RoomEnvironment` studio lighting, Grappling Lab dark theme (`#0e1116` default) + light theme support, desaturated Slate Blue (`#4571A0`) vs. Warm Terracotta (`#BD5443`).
- **2-Attempt Checkpoint Rule:** If any visual or code change does not cleanly work within 2 attempts in Google AI Studio Build, click **Restore Checkpoint** instead of stacking patches.
