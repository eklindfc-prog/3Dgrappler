# Exakta copy-paste-prompter till din Byggar-AI

**Så här jobbar du (utan att koda eller öppna Blender själv):**
1. Packa upp alla filer från detta paket direkt i roten på ditt nya, tomma Git-repo.
2. Kopiera bara **en prompt i taget** (Grind 0 → Grind 5) till din AI-kodagent.
3. Efter varje grind skapar agenten automatiskt bilden `qa/contact-sheet.png`.
4. Ladda upp `qa/contact-sheet.png` + `SPEC.md` till en **ny, ren chatt i Google AI Studio** med prompten i `PROMPT_GRANSKARE.md`.
5. Om Granskaren säger `UNDERKÄND` → klistra in Granskarens exakta åtgärd tillbaka till Byggaren (max 2 försök, annars kör **Rollback-prompten**).
6. Om Granskaren säger `GODKÄND` → kör **Commit-prompten**, öppna en **helt ny chatt** hos Byggaren, och gå vidare till nästa grind.

---

## GRIND 0 — Automatisk testrigg & 6 testfall (Kör detta först)

```text
Read SPEC.md and AGENTS.md first.

We are starting from scratch at GATE 0 ONLY. Do NOT build final 3D character meshes or final shaders yet.

Your tasks for Gate 0:
1. Initialize a clean, lightweight Vite + TypeScript + Three.js + Playwright project.
2. Fetch or include GrappleMap.txt from https://github.com/Eelis/GrappleMap and build a clean parser in `src/data/grappleMapParser.ts`.
3. Extract the 6 fixed test cases defined in SPEC.md Section 4 into `src/data/testCases.json`.
4. Render the 6 test cases using simple temporary debug sticks/joints in Three.js.
5. Build the single command `npm run qa:sheet` using Playwright to render `qa/contact-sheet.png` matching SPEC.md Section 5 (labeled grid with front/side/back standing, the 5 stress tests, closeups, and a side-by-side normal vs. mirror view).
6. Create `src/config/modelConfig.ts` as the single source of truth for all future dimensions, colors, and lighting settings.

Run `npm run qa:sheet`, verify the PNG is generated cleanly with no console errors, and stop for review.
```

---

## GRIND 1 — Ren basmesh & segmenterad GLB (Neutral pose)

```text
Read SPEC.md and AGENTS.md. Gate 0 is approved and committed.

Start GATE 1 ONLY. Do NOT tune final lighting/materials (Gate 2) or full pose math (Gate 3) yet.

Your tasks for Gate 1:
1. Source ONE clean, slim, athletic public-domain/CC0 human base mesh (you may use `grappleman.mhm` from the GrappleMap repo converted cleanly via Blender, or an equivalent clean CC0 athletic human mesh with proper jawline, ears, hands with distinct thumbs, and feet with distinct heels).
2. Write ONE short, deterministic Blender Python script (`scripts/build_segments.py`, under 250 lines) that:
   - Trims torso depth and thigh volume by 10–15% for slim grappling clearance.
   - Slices the mesh cleanly into the exact named segments listed in SPEC.md Section 2.1 (`head`, `neck`, `chest`, `waist`, `pelvis`, `upper_arm_L/R`, `forearm_L/R`, `hand_L/R`, `thigh_L/R`, `shin_L/R`, `foot_L/R`).
   - Caps cut ends cleanly and assigns subtle material slots for `rashguard`, `shorts`, `skin_or_neutral`, `palm`, and `sole`.
   - Sets every segment's origin at its proximal joint with `+Y` along the bone axis and `+Z` forward, applies transforms, recalculates normals outward, and exports `public/assets/fighter_segments.glb` (< 1.5 MB).
3. Run the Blender script headlessly to generate `public/assets/fighter_segments.glb`.
4. Load `fighter_segments.glb` in the standing neutral pose using neutral gray clay material and run `npm run qa:sheet`.

Verify zero flipped normals, zero missing segments, and clean silhouette. Stop and wait for review.
```

---

## GRIND 2 — Material, ljussättning & färgpalett

```text
Read SPEC.md and AGENTS.md. Gate 1 is approved and committed.

Start GATE 2 ONLY. Do NOT change mesh geometry or Blender scripts unless a material slot is missing.

Your tasks for Gate 2:
1. Implement studio lighting in `src/scene/lighting.ts` using Three.js `RoomEnvironment` + `PMREMGenerator`, soft directional key light with shadows, subtle rim light to separate overlapping limbs, and ACESFilmic tone mapping.
2. Add a clean light-neutral grappling mat floor with soft contact shadows.
3. Implement shared PBR materials in `src/scene/materials.ts` driven strictly by `src/config/modelConfig.ts`:
   - Matte/satin finish (roughness 0.76–0.84, metalness 0.02, zero glossy plastic highlights).
   - Slate blue (`#3B5978`) vs. warm terracotta (`#A84A3B`) rashguards, dark charcoal shorts, subtle palm/sole readability contrast.
   - Color-matched joint caps/spheres (NO dark mechanical/black joint balls).
4. Run `npm run qa:sheet` and verify that specular plastic glare is completely eliminated and front/back/limb separation is crisp.

Stop and wait for review.
```

---

## GRIND 3 — 23-leders matte, pole vectors & mirror-paritet

```text
Read SPEC.md and AGENTS.md. Gate 2 is approved and committed.

Start GATE 3 ONLY. Do NOT add per-frame morphs or vertex hacks.

Your tasks for Gate 3:
1. Implement clean, pure 3D orientation math in `src/math/poseSolver.ts`:
   - Derive pelvis and chest orthonormal basis matrices from hip/spine and shoulder/neck cross products.
   - Derive limb orientations using anatomical pole vectors (hip-knee-ankle, shoulder-elbow-wrist) with stable fallbacks when limbs approach 180 degrees straight.
   - Derive consistent head, hand (thumb/palm), and foot (heel/sole) orientations with NO sudden 180-degree flips.
2. Ensure `mirror` mode preserves proper handedness (swapping L/R cleanly without inside-out normals or backward thumbs).
3. Add a `?debugAxes=1` toggle that renders small RGB XYZ axes on head, pelvis, hands, and feet.
4. Update `npm run qa:sheet` to output both `qa/contact-sheet.png` (all 6 test cases + closeups + normal vs. mirror) AND `qa/contact-sheet-axes.png` (with debug axes enabled).

Run `npm run qa:sheet`, inspect for console errors, and stop for review.
```

---

## GRIND 4 — Mjuka övergångar (Catmull-Rom + SLERP)

```text
Read SPEC.md and AGENTS.md. Gate 3 is approved and committed.

Start GATE 4 ONLY. FORBIDDEN: per-frame vertex offsets, corrective shape keys, or contact morphs.

Your tasks for Gate 4:
1. Implement smooth keyframe interpolation in `src/math/transitionPlayer.ts`:
   - Catmull-Rom spline interpolation for the 23 joint positions.
   - Shortest-path quaternion SLERP (dot-product hemisphere check) for all segment rotations so no limb ever spins 360 degrees mid-transition.
2. If limbs slice directly through the opponent's head/torso during `transition_leg_swing`, implement ONLY a lightweight, general capsule-to-capsule clearance push (driven by a single toggle + max-push millimeter cap in `modelConfig.ts`) — never transition-specific hardcoding.
3. Add a script `npm run qa:transition` that renders an 8-frame storyboard PNG (`qa/transition-strip.png`) and/or short video clip of `transition_leg_swing`.

Run both `npm run qa:sheet` and `npm run qa:transition` and stop for review.
```

---

## GRIND 5 — Full GrappleMap-integration & prestandakontroll

```text
Read SPEC.md and AGENTS.md. Gate 4 is approved and committed.

Start GATE 5 ONLY.

Your tasks for Gate 5:
1. Integrate the upgraded segmented GLB character renderer cleanly into the GrappleMap viewer interface supporting all modes: `external`, `red`, `blue`, and `mirror`, plus position/transition switching across the full catalog (725 positions, 1,485 transitions).
2. Verify memory and rendering efficiency: shared geometries/materials, zero leaks when switching positions, low draw calls, 60 fps target.
3. Run an automated Playwright smoke test across 20 diverse positions/transitions (including `back`, `triangle`, `kimura`, `50_50`, `rubber_guard`, `standing`) in all view modes (`external`, `red`, `blue`, `mirror`) and output `qa/final-verification.png` plus a brief performance report (draw calls, triangles, load time).

Stop and wait for final review.
```

---

## HJÄLPPROMPTER (Använd vid behov)

### När Granskaren säger GODKÄND:
```text
Gate [NUMMER] is APPROVED.
Clean up any temporary debug files that don't belong in git, make a clean git commit titled "gate-[NUMMER]: approved", and confirm `git status` is clean. Do NOT start the next gate yet.
```
*(Öppna sedan en NY chatt hos Byggaren för nästa grind!)*

### När Byggaren misslyckats 2 gånger (Anti-spiral Rollback):
```text
STOP. This is attempt 2 and the issue is still not cleanly resolved.
Per SPEC.md Section 3 (2-Attempt Rollback Rule):
1. Do NOT add another patch or workaround.
2. Run `git reset --hard` back to the last approved gate commit.
3. Explain in 5 bullet points what the actual root cause is and propose a cleaner architectural fix before writing any new code.
```
