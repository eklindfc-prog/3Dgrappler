# Integration i Grappling Lab (`eklindfc-prog/New`)

1. Kopiera mappen `src/grapple3d/` in i `src/grapple3d/` i Grappling Lab.
2. Kopiera `public/assets/grappler_clean.glb` och `public/assets/segment_meta.json` in i `public/assets/` i Grappling Lab (~390 KB totalt).
3. Använd `<GrappleStage />` i valfri vy (t.ex. TeknikLabbet / MatStudio):

```tsx
import { GrappleStage } from './grapple3d';

<div style={{ width: '100%', height: 480 }}>
  <GrappleStage
    frames={technique.frames}
    frameIndex={frame}
    playing={isPlaying}
    speed={0.5}
    cameraMode="external"
    mirror={isMirrored}
    assetBaseUrl="/assets"
  />
</div>
```
