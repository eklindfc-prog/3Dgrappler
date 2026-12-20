# Färdiga prompter för Google AI Studio Build

Appen fungerar redan komplett direkt efter uppladdning. Klistra först in `SYSTEM_INSTRUCTIONS_AI_STUDIO.txt` i *System Instructions* (Temperature `0.2`), och använd bara prompterna nedan vid behov:

### 1. Första kontrollen (ingen kodändring)
```text
Read SPEC.md first. Do NOT modify any code yet.
Verify that the project compiles cleanly in the live preview, loads `public/assets/grappler_clean.glb` and `public/data/testCases.json`, and report if there are any TypeScript or console warnings.
```

### 2. Finslipa färger / ljus mot Grappling Lab
```text
Read SPEC.md. Update ONLY `src/grapple3d/config.ts` (do not touch poseSolver.ts or the GLB):
Tune the dark-theme mat surface, rim light intensity, and Player A / Player B colors so the silhouettes pop cleanly against `#0e1116` while keeping matte roughness between 0.76 and 0.84.
```

### 3. Lägg till snabba kameravinklar (Front / Side / Top / Reset)
```text
Read SPEC.md. Add optional camera preset buttons (Front, Side, Top-Down, Reset) to `src/App.tsx` and expose an optional `cameraPreset` prop on `src/grapple3d/GrappleStage.tsx` without changing poseSolver.ts or breaking OrbitControls.
```

### 4. Visuell granskning (bifoga din exporterade QA PNG)
```text
Review the attached QA Contact Sheet PNG against SPEC.md.
1. List max 3 concrete visual issues (if any) referencing exact panel numbers.
2. State clearly: READY FOR GRAPPLING LAB or NEEDS FIX.
3. Do NOT edit code until I confirm which fix to apply.
```
