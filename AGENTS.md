# Agent Operating Rules (MANDATORY)

Before writing or editing ANY file in this repository:
1. Read `SPEC.md` completely and obey every constraint in it.
2. Check which **Quality Gate (0–5)** the user has requested. Touch ONLY what is required for that gate.
3. NEVER create body-part-specific patch scripts, per-frame vertex offsets, or procedural primitive human meshes.
4. Keep every file modular and under ~300 lines. Put all visual/dimensional tuning numbers in `src/config/modelConfig.ts`.
5. After every code change, automatically run `npm run qa:sheet` (once Gate 0 is complete) and report:
   - Exact files changed
   - Exact command run and pass/fail status
   - Path to the updated `qa/contact-sheet.png`
6. STOP and wait for the user's `APPROVED` or `REJECTED` verdict before moving to the next gate.
7. If you fail to resolve an issue in 2 attempts, DO NOT stack another workaround. Propose reverting to the last clean commit (`git reset --hard`) and explain the root cause.
