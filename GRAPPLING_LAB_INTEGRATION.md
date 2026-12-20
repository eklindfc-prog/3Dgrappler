# Så lyfter du in 3D-modulen i Grappling Lab (3 steg)

När du är nöjd med utseendet i Google AI Studio Build flyttar du över modulen till Grappling Lab (`eklindfc-prog/New`) på under 2 minuter:

### 1. Kopiera in bara två saker i Grappling Lab
* Mappen `src/grapple3d/` → kopiera in i `src/grapple3d/` i Grappling Lab.
* Filerna `public/assets/grappler_clean.glb` och `public/assets/segment_meta.json` → kopiera in i Grappling Labs `public/assets/` (totalt bara ~178 KB).

### 2. Använd `<GrappleStage />` i valfri vy (t.ex. TeknikLabbet / MatStudio)
Komponenten sköter smidig 60 fps-uppspelning internt och anpassar sig automatiskt till valfri container (`ResizeObserver`):

```tsx
import { GrappleStage } from './grapple3d';

<div style={{ width: '100%', height: 480 }}>
  <GrappleStage
    frames={selectedTechnique.frames}   // string[] i GrappleMap 276-teckensformat
    frameIndex={currentFrame}           // används när playing={false}
    playing={isPlaying}                 // 60 fps smidig uppspelning utan React-lagg
    speed={0.5}                         // 0.25x – 1.0x
    cameraMode="external"               // 'external' | 'blue' | 'red'
    mirror={isMirrored}
    assetBaseUrl="/assets"
  />
</div>
```

### 3. Noll extra paket-bloat
Modulen kräver endast `react` och `three`, har noll globala CSS-konflikter och städar upp alla WebGL-resurser automatiskt vid unmount.
