# Integration i Grappling Lab (`eklindfc-prog/New`)

1. Kopiera `src/grapple3d/` in i `src/grapple3d/` i Grappling Lab.
2. Kopiera `public/assets/grappler_clean.glb`, `public/assets/segment_meta.json` och hela mappen `public/assets/textures/` in i `public/assets/` (~1,5 MB totalt, cachas per fil).
3. Lazy-loada `<GrappleStage />` via `React.lazy` med `assetBaseUrl="/assets"` (`quality: 'auto'` väljer `mobile` eller `high` automatiskt).
