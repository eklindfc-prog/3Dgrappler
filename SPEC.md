# GrappleMap 3D Upgrade — Master Specification (Single Source of Truth)

## 1. Mission
Upgrade the 3D character models for GrappleMap (725 positions, 1,485 transitions, 23 3D joint coordinates per fighter) so they look clean, anatomical, and realistic enough to read grappling mechanics instantly — while staying lightweight, rock-solid in real-time WebGL (Three.js), and 100% reproducible without manual Blender sculpting or patch scripts.

---

## 2. Non-Negotiable Architecture Rules

### 2.1 Locked 3D Approach: Segmented Anatomical Mesh (NO Procedural Primitives, NO Fragile Skinning)
- **FORBIDDEN:** Building human anatomy from procedural Three.js primitives (cylinders, stretched spheres, LatheGeometry, boxes).
- **FORBIDDEN:** Complex skinned-mesh weight-painting hacks, corrective shape keys, per-frame contact morphs, per-frame vertex offset tables, or body-part-specific patch scripts (e.g., `fix_neck_v12.py`, `fix_crotch_seam.py`, `fix_forearm_sliver.py`).
- **REQUIRED:** Start from ONE clean, slim, athletic human base mesh (e.g., GrappleMap's public-domain `grappleman.mhm` or a verified CC0 anatomical mannequin mesh).
- Use ONE short, deterministic Blender Python script (`scripts/build_segments.py`, max 250 lines) to slice the base mesh into discrete, cleanly capped anatomical segments:
  - `head` (must have clear jawline, nose ridge, and ears — NO egg head, NO painted white debug stripe)
  - `neck`
  - `chest` (upper torso with natural trapezius slope into neck)
  - `waist` (soft bridging abdominal/lumbar segment to eliminate gaps when arching or flexing)
  - `pelvis` (shorts/hip landmark)
  - `upper_arm_L`, `upper_arm_R`
  - `forearm_L`, `forearm_R`
  - `hand_L`, `hand_R` (sculpted mitten/open-grip hand WITH distinct thumb and lighter palm material so palm-up vs. palm-down is immediately readable)
  - `thigh_L`, `thigh_R`
  - `shin_L`, `shin_R`
  - `foot_L`, `foot_R` (distinct heel, arch, and flatter/darker sole so hooks and foot rotation are immediately readable)
- **Consistent Pivot Convention:** Every segment exported in `assets/fighter_segments.glb` MUST have its origin at the proximal joint and its primary bone length aligned along `+Y` (with local `+Z` forward and `+X` right).
- **Slim Athletic Proportions:** Because GrappleMap's raw joint data was authored for thin stick figures without collision physics, trim torso depth and thigh volume by **10–15%** compared to a heavy build so close positions do not suffer severe static clipping.
- **Joint Blending:** Joint caps/spheres MUST match the exact material/color of the adjacent limb (or max 10% darker). **NO black/dark metallic robot joint balls.**

### 2.2 Visual & Rendering Standards
- **Finish:** Matte/satin PBR (`roughness: 0.74–0.84`, `metalness: 0.0–0.05`). Zero glossy plastic highlights.
- **Lighting:** Studio environment map (`RoomEnvironment` via `PMREMGenerator`), soft key light + subtle rim light to separate overlapping limbs, plus a light neutral mat with soft contact shadows underneath the fighters.
- **Color Palette:** Desaturated, high-readability athletic tones (NO oversaturated primary toy red/blue):
  - Player A (Blue): Slate blue rashguard (`#3B5978`) + dark charcoal shorts (`#232830`)
  - Player B (Red): Warm terracotta rashguard (`#A84A3B`) + dark warm-slate shorts (`#2B2626`)
  - Distinct subtle tone for palms and soles for orientation readability.
- **Performance:** Shared materials, minimal draw calls, single lightweight `.glb` (< 1.5 MB).

### 2.3 GrappleMap Compatibility Invariants
- Preserve all **23 joint indices** and exact limb endpoints from `GrappleMap.txt`. Never shift joint origins in ways that break grips or contact points.
- `external`, `red`, `blue`, and `mirror` view modes MUST all work cleanly with zero flipped normals, inverted handedness, or swapped left/right thumbs.

---

## 3. Code Hygiene & Anti-Spiral Rules
1. **Single Config Object:** All segment scales, joint cap sizes, colors, roughness, and lighting values MUST live in one top-level `src/config/modelConfig.ts` (or `.js`).
2. **Modular Files:** Keep every source file under ~300 lines. Separate:
   - `src/data/` (GrappleMap parser + 6 fixed test cases)
   - `src/math/` (pure bone orientation, pole vectors, twist, SLERP/Catmull-Rom)
   - `src/scene/` (GLB loader, material factory, studio lighting, floor/shadows)
   - `src/viewer/` (integration + mode toggles)
3. **The 2-Attempt Rollback Rule:** If a visual or mathematical bug is not solved within **2 attempts**, STOP patching. Run `git reset --hard` to the last approved gate commit, diagnose the root cause from first principles, and try a cleaner method.
4. **One Gate at a Time:** Never modify code belonging to an already-approved gate unless explicitly instructed by the user.

---

## 4. The 6 Fixed Test Cases (Extracted First)
All development and visual QA runs strictly against these 6 cases extracted from `GrappleMap.txt`:
1. `standing_neutral` — Upright neutral stance (proportion & anatomy check)
2. `back_control` — Tight back control / seatbelt (torso-to-back clipping, waist gap, grips)
3. `triangle` — Triangle choke (extreme hip/leg angles, leg-over-neck readability)
4. `kimura` — Kimura or Americana (shoulder & forearm twist, thumb orientation)
5. `fifty_fifty` — 50/50 or deep half guard (limb separation when legs intertwine)
6. `transition_leg_swing` — Transition with leg swinging over head/torso (e.g., back to armbar/spiderweb) for interpolation & clipping check

---

## 5. Automated Contact Sheet Requirement
A single CLI command (`npm run qa:sheet`) MUST launch a headless browser (Playwright), render the current state, and save a single labeled PNG grid (`qa/contact-sheet.png`) containing:
- Front, Side, Back views of `standing_neutral`
- Tight views of `back_control`, `triangle`, `kimura`, `fifty_fifty`
- Close-up of hands/head in `back_control` and `kimura`
- Side-by-side Normal vs. `mirror` view (to prove mirror parity)
- During Gate 3 only: a second sheet `qa/contact-sheet-axes.png` with local XYZ debug axes visible on head, pelvis, hands, and feet.

---

## 6. The 5 Locked Quality Gates
Work MUST proceed strictly in order. Do NOT advance until the user replies `APPROVED`.

- **Gate 0 — Test Harness & Contact Sheet:** Repo skeleton, `GrappleMap.txt` parser, 6 fixed test cases JSON, headless `npm run qa:sheet` working with simple debug sticks.
- **Gate 1 — Base Mesh & Segmented GLB:** Clean `scripts/build_segments.py` produces `assets/fighter_segments.glb`. Neutral pose rendered in front/side/back views shows clean human anatomy (jawline, ears, thumb, heel, trapezius, waist bridge), slim athletic volume, and zero flipped normals.
- **Gate 2 — Shading, Lighting & Palette:** Matte PBR, `RoomEnvironment`, soft floor contact shadow, desaturated slate-blue vs. terracotta kit, color-matched joints, readable palms/soles. Zero plastic specular glare.
- **Gate 3 — 23-Joint Math, Pole Vectors & Mirror Parity:** Pure math maps all 23 joints across all 6 test cases. Debug-axes sheet proves head, pelvis, palms, thumbs, and soles point correctly in normal AND `mirror` mode with zero 180-degree flips.
- **Gate 4 — Smooth Transitions:** Catmull-Rom position interpolation + shortest-path quaternion SLERP. Optional general lightweight capsule clearance for swinging limbs (NO per-frame vertex morphs). Export a short MP4/GIF or multi-frame strip of `transition_leg_swing`.
- **Gate 5 — Full GrappleMap Integration:** Drop-in integration with GrappleMap viewer (`external`, `red`, `blue`, `mirror`), verified performance and draw-call budget across catalog switching.
