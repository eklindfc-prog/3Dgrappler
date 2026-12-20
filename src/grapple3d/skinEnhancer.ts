import * as THREE from 'three';
import { PlayerPalette } from './config';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/**
 * Generates a tileable 256x256 dermal micro-normal map featuring multi-scale
 * pores and subtle Langer's tension micro-grooves so bare skin scatters studio
 * light organically instead of looking smooth or waxy.
 */
export function createEnhancedSkinNormalMap(maxAniso = 8): THREE.Texture {
  if (typeof document === 'undefined') {
    const data = new Uint8Array([128, 128, 255, 255]);
    const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    tex.flipY = false;
    tex.needsUpdate = true;
    return tex;
  }

  const size = 256;
  const hMap = new Float32Array(size * size);
  const rng = mulberry32(73319);

  // Base continuous organic dermal surface & fine Langer's tension lines (periodic over tile)
  const twoPi = Math.PI * 2;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const ay = v * twoPi;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const ax = u * twoPi;
      const d1 = Math.sin(ax * 12 + ay * 9 + Math.sin(ay * 4) * 0.65) * 0.08;
      const d2 = Math.sin(ax * 11 - ay * 13 + Math.cos(ax * 3) * 0.60) * 0.07;
      const grain = (rng() - 0.5) * 0.065;
      const fine = Math.sin(ax * 30 + ay * 34) * 0.03 + Math.cos(ax * 36 - ay * 28) * 0.03;
      hMap[y * size + x] = d1 + d2 + fine + grain;
    }
  }

  // Stamp tile-wrapped microscopic skin pores across two scales
  const stampPore = (cx: number, cy: number, rad: number, depth: number) => {
    const rCeil = Math.ceil(rad);
    for (let dy = -rCeil; dy <= rCeil; dy++) {
      const py = (cy + dy + size) & (size - 1);
      for (let dx = -rCeil; dx <= rCeil; dx++) {
        const dist = Math.hypot(dx, dy);
        if (dist >= rad) continue;
        const t = 1 - dist / rad;
        const px = (cx + dx + size) & (size - 1);
        hMap[py * size + px] -= t * t * depth;
      }
    }
  };

  for (let i = 0; i < 650; i++) {
    stampPore(
      Math.floor(rng() * size),
      Math.floor(rng() * size),
      1.2 + rng() * 1.3,
      0.16 + rng() * 0.14
    );
  }
  for (let i = 0; i < 360; i++) {
    stampPore(
      Math.floor(rng() * size),
      Math.floor(rng() * size),
      1.9 + rng() * 1.5,
      0.12 + rng() * 0.10
    );
  }

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const strength = 2.35;

  for (let y = 0; y < size; y++) {
    const y0 = (y - 1 + size) & (size - 1);
    const y1 = (y + 1) & (size - 1);
    for (let x = 0; x < size; x++) {
      const x0 = (x - 1 + size) & (size - 1);
      const x1 = (x + 1) & (size - 1);
      const dx = (hMap[y * size + x1] - hMap[y * size + x0]) * strength;
      const dy = (hMap[y1 * size + x] - hMap[y0 * size + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1);
      const idx = (y * size + x) * 4;
      d[idx] = clampByte((-dx * invLen * 0.5 + 0.5) * 255);
      d[idx + 1] = clampByte((-dy * invLen * 0.5 + 0.5) * 255);
      d[idx + 2] = clampByte((invLen * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 4);
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates a tileable 256x256 procedural dermal roughness variation map so bare
 * skin exhibits subtle organic sheen modulation (0.50–0.62 effective roughness)
 * with zero external image dependencies.
 */
export function createProceduralSkinRoughnessMap(maxAniso = 8): THREE.Texture {
  if (typeof document === 'undefined') {
    const tex = new THREE.DataTexture(new Uint8Array([242, 242, 242, 255]), 1, 1, THREE.RGBAFormat);
    tex.flipY = false;
    tex.needsUpdate = true;
    return tex;
  }

  const size = 256;
  const rng = mulberry32(91427);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const twoPi = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const ay = (y / size) * twoPi;
    for (let x = 0; x < size; x++) {
      const ax = (x / size) * twoPi;
      // Low-frequency natural skin oil/sweat variation + fine pore grain
      const macro =
        Math.sin(ax * 2 + ay * 3) * 0.35 +
        Math.cos(ax * 3 - ay * 2 + 1.1) * 0.30 +
        Math.sin(ax * 5 + ay * 4) * 0.18;
      const micro = (rng() - 0.5) * 0.32 + Math.sin(ax * 24 + ay * 22) * 0.10;
      // Centered near ~0.94 (range ~0.87..1.00) so multiplying roughness ~0.58 lands cleanly in 0.50..0.62
      const v = clampByte((0.94 + macro * 0.042 + micro * 0.032) * 255);
      const idx = (y * size + x) * 4;
      d[idx] = v;
      d[idx + 1] = v;
      d[idx + 2] = v;
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 4);
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

export interface ProceduralFabricMaps {
  bumpMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

/**
 * Generates paired tileable 256x256 procedural athletic fabric bump & roughness
 * CanvasTextures (interlock lycra knit for rashguards or crosshatch ripstop for
 * fight shorts) with zero external image dependencies.
 */
export function createProceduralFabricMaps(
  kind: 'lycra' | 'ripstop',
  maxAniso = 8
): ProceduralFabricMaps {
  if (typeof document === 'undefined') {
    const b = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat);
    const r = new THREE.DataTexture(new Uint8Array([242, 242, 242, 255]), 1, 1, THREE.RGBAFormat);
    b.flipY = false;
    r.flipY = false;
    b.needsUpdate = true;
    r.needsUpdate = true;
    return { bumpMap: b, roughnessMap: r };
  }

  const size = 256;
  const rng = mulberry32(kind === 'lycra' ? 44109 : 66821);
  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;
  const bImg = bCtx.createImageData(size, size);
  const bd = bImg.data;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  const rImg = rCtx.createImageData(size, size);
  const rd = rImg.data;

  const twoPi = Math.PI * 2;
  for (let y = 0; y < size; y++) {
    const ay = (y / size) * twoPi;
    for (let x = 0; x < size; x++) {
      const ax = (x / size) * twoPi;
      const noise = (rng() - 0.5) * 0.14;
      let h = 0.5;
      let rv = 0.95;

      if (kind === 'lycra') {
        // Fine stretchy interlock jersey rib knit (vertical wales + staggered micro-loops)
        const wale = Math.sin(ax * 48);
        const course = Math.sin(ay * 48 + (Math.floor((x / size) * 48) % 2) * Math.PI);
        const microLoop = 0.5 + 0.5 * (wale * 0.58 + course * 0.42);
        const softCrease = Math.sin(ax * 4 + ay * 6) * 0.08;
        h = 0.16 + microLoop * 0.68 + softCrease + noise * 0.30;
        // Raised knit threads slightly smoother (~0.90), recessed inter-thread troughs rougher (~1.00)
        rv = 0.99 - microLoop * 0.085 + noise * 0.05;
      } else {
        // Woven athletic fight-short ripstop grid (fine plain weave + raised reinforcement yarns)
        const warp = Math.sin(ax * 32);
        const weft = Math.sin(ay * 32);
        const plainWeave = 0.5 + 0.5 * (warp * weft);
        const gridX = Math.pow(Math.max(0, Math.cos(ax * 8)), 10);
        const gridY = Math.pow(Math.max(0, Math.cos(ay * 8)), 10);
        const ripGrid = Math.max(gridX, gridY);
        h = 0.15 + plainWeave * 0.38 + ripGrid * 0.42 + noise * 0.34;
        // Crisp matte ripstop with distinct thread tops on reinforcement grid
        rv = 0.995 - ripGrid * 0.075 - plainWeave * 0.030 + noise * 0.04;
      }

      const bByte = clampByte(h * 255);
      const rByte = clampByte(rv * 255);
      const idx = (y * size + x) * 4;
      bd[idx] = bByte;
      bd[idx + 1] = bByte;
      bd[idx + 2] = bByte;
      bd[idx + 3] = 255;

      rd[idx] = rByte;
      rd[idx + 1] = rByte;
      rd[idx + 2] = rByte;
      rd[idx + 3] = 255;
    }
  }

  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const repeatCount = kind === 'lycra' ? 10 : 9;
  const setupTex = (canvas: HTMLCanvasElement) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.flipY = false;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeatCount, repeatCount);
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.anisotropy = Math.min(8, maxAniso);
    tex.needsUpdate = true;
    return tex;
  };

  return {
    bumpMap: setupTex(bumpCanvas),
    roughnessMap: setupTex(roughCanvas),
  };
}

/**
 * Generates a tileable 256x256 procedural matte athletic vinyl / tatami
 * pebble micro-grain bump & roughness CanvasTexture pair (zero external images)
 * so close-ups and grazing light show realistic tactile mat grain while keeping
 * effective mat roughness around 0.85–0.92.
 */
export function createProceduralMatVinylMaps(maxAniso = 8): ProceduralFabricMaps {
  if (typeof document === 'undefined') {
    const b = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat);
    const r = new THREE.DataTexture(new Uint8Array([245, 245, 245, 255]), 1, 1, THREE.RGBAFormat);
    b.flipY = false;
    r.flipY = false;
    b.needsUpdate = true;
    r.needsUpdate = true;
    return { bumpMap: b, roughnessMap: r };
  }

  const size = 256;
  const rng = mulberry32(51923);
  // Tileable jittered cell grid (24x24 cells) for fine rounded athletic vinyl pebbles
  const cells = 24;
  const cellPx = size / cells;
  const ptX = new Float32Array(cells * cells);
  const ptY = new Float32Array(cells * cells);
  const ptAmp = new Float32Array(cells * cells);
  for (let cy = 0; cy < cells; cy++) {
    for (let cx = 0; cx < cells; cx++) {
      const i = cy * cells + cx;
      ptX[i] = cx + 0.16 + rng() * 0.68;
      ptY[i] = cy + 0.16 + rng() * 0.68;
      ptAmp[i] = 0.72 + rng() * 0.28;
    }
  }

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;
  const bImg = bCtx.createImageData(size, size);
  const bd = bImg.data;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  const rImg = rCtx.createImageData(size, size);
  const rd = rImg.data;

  const twoPi = Math.PI * 2;
  for (let y = 0; y < size; y++) {
    const gy = y / cellPx;
    const cy0 = Math.floor(gy);
    const ay = (y / size) * twoPi;
    for (let x = 0; x < size; x++) {
      const gx = x / cellPx;
      const cx0 = Math.floor(gx);
      const ax = (x / size) * twoPi;

      let d1 = 99;
      let d2 = 99;
      let amp1 = 1;
      for (let oy = -1; oy <= 1; oy++) {
        const ncy = (cy0 + oy + cells) % cells;
        for (let ox = -1; ox <= 1; ox++) {
          const ncx = (cx0 + ox + cells) % cells;
          const ci = ncy * cells + ncx;
          const px = ptX[ci] + (cx0 + ox - ncx);
          const py = ptY[ci] + (cy0 + oy - ncy);
          const dist = Math.hypot(gx - px, gy - py);
          if (dist < d1) {
            d2 = d1;
            d1 = dist;
            amp1 = ptAmp[ci];
          } else if (dist < d2) {
            d2 = dist;
          }
        }
      }

      // Rounded vinyl pebble mound (high in pebble center, narrow trough at Voronoi border)
      const edgeGap = Math.min(1, (d2 - d1) * 2.35);
      const dome = Math.max(0, 1 - d1 * 1.15);
      const pebble = (0.35 * dome + 0.65 * Math.sqrt(edgeGap)) * amp1;
      const fineGrain = (rng() - 0.5) * 0.12 + Math.sin(ax * 28 + ay * 28) * 0.04;
      const h = 0.14 + pebble * 0.72 + fineGrain;
      // Micro-roughness variation in ~0.94..1.00 (with base roughness 0.90 -> 0.85..0.90)
      const rv = 0.995 - pebble * 0.052 + (rng() - 0.5) * 0.02;

      const bByte = clampByte(h * 255);
      const rByte = clampByte(rv * 255);
      const idx = (y * size + x) * 4;
      bd[idx] = bByte;
      bd[idx + 1] = bByte;
      bd[idx + 2] = bByte;
      bd[idx + 3] = 255;

      rd[idx] = rByte;
      rd[idx + 1] = rByte;
      rd[idx + 2] = rByte;
      rd[idx + 3] = 255;
    }
  }

  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const setupTex = (canvas: HTMLCanvasElement) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.flipY = false;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(34, 34);
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.anisotropy = Math.min(8, maxAniso);
    tex.needsUpdate = true;
    return tex;
  };

  return {
    bumpMap: setupTex(bumpCanvas),
    roughnessMap: setupTex(roughCanvas),
  };
}

interface NailSpec {
  pos: [number, number, number];
  norm: [number, number, number];
  axis: [number, number, number];
  width: number;
  length: number;
  arch: number;
}

// Measured directly against grappler_clean.glb in bone-local space (hand_L / foot_L)
const HAND_L_NAILS: NailSpec[] = [
  // Thumb (lateral-anterior +Z_world -> local [-0.9, 0.3, 0.3])
  { pos: [-0.0344, 0.0868, 0.0724], norm: [-0.88, 0.28, 0.38], axis: [0.22, 0.65, 0.72], width: 0.0080, length: 0.0084, arch: 0.0014 },
  // Index (dorsal -Z_local)
  { pos: [-0.0272, 0.1308, 0.0218], norm: [0.16, 0.60, -0.78], axis: [0.04, 0.78, 0.62], width: 0.0068, length: 0.0076, arch: 0.0012 },
  // Middle
  { pos: [-0.0080, 0.1372, 0.0256], norm: [0.14, 0.62, -0.77], axis: [0.00, 0.76, 0.65], width: 0.0070, length: 0.0080, arch: 0.0012 },
  // Ring
  { pos: [0.0086, 0.1310, 0.0260], norm: [-0.14, 0.66, -0.74], axis: [0.00, 0.73, 0.68], width: 0.0064, length: 0.0074, arch: 0.0011 },
  // Pinky
  { pos: [0.0275, 0.1142, 0.0234], norm: [-0.14, 0.70, -0.70], axis: [0.00, 0.69, 0.72], width: 0.0054, length: 0.0062, arch: 0.0010 },
];

const FOOT_L_NAILS: NailSpec[] = [
  // Hallux (big toe) — dorsal flat top (+Y_local)
  { pos: [-0.0275, -0.0497, 0.1582], norm: [0.02, 0.98, 0.17], axis: [0.00, -0.17, 0.98], width: 0.0092, length: 0.0078, arch: 0.0013 },
  // 2nd toe
  { pos: [-0.0080, -0.0517, 0.1590], norm: [0.02, 0.97, 0.21], axis: [0.00, -0.21, 0.98], width: 0.0060, length: 0.0058, arch: 0.0010 },
  // 3rd toe
  { pos: [0.0074, -0.0520, 0.1520], norm: [0.05, 0.97, 0.24], axis: [0.04, -0.24, 0.97], width: 0.0054, length: 0.0054, arch: 0.0009 },
  // 4th toe
  { pos: [0.0194, -0.0524, 0.1400], norm: [0.12, 0.96, 0.26], axis: [0.08, -0.25, 0.96], width: 0.0048, length: 0.0048, arch: 0.0008 },
  // 5th toe
  { pos: [0.0235, -0.0524, 0.1368], norm: [0.24, 0.96, 0.16], axis: [0.10, -0.16, 0.98], width: 0.0042, length: 0.0042, arch: 0.0007 },
];

function buildMergedNailGeometry(specs: NailSpec[], mirrorX: boolean): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  const segU = 3; // across nail width
  const segV = 3; // along nail length
  const cols = segU + 1;
  const rows = segV + 1;

  for (const s of specs) {
    const baseVertex = positions.length / 3;
    const pos = new THREE.Vector3(s.pos[0] * (mirrorX ? -1 : 1), s.pos[1], s.pos[2]);
    const nrm = new THREE.Vector3(s.norm[0] * (mirrorX ? -1 : 1), s.norm[1], s.norm[2]).normalize();
    const fwdRaw = new THREE.Vector3(s.axis[0] * (mirrorX ? -1 : 1), s.axis[1], s.axis[2]);
    // Orthogonalize forward axis along surface tangent
    const fwd = fwdRaw.addScaledVector(nrm, -fwdRaw.dot(nrm)).normalize();
    const side = new THREE.Vector3().crossVectors(fwd, nrm).normalize();

    // Ensure geometric triangle winding (side x fwd) aligns strictly with +nrm
    const flipWinding = new THREE.Vector3().crossVectors(side, fwd).dot(nrm) < 0;
    const center = pos.clone().addScaledVector(nrm, 0.00045);

    for (let j = 0; j < rows; j++) {
      const tv = j / segV; // 0 = cuticle base, 1 = free distal edge
      const vOff = (tv - 0.5) * s.length;
      const widthScale = 0.85 + 0.15 * Math.sin(tv * Math.PI);
      const isTip = Math.max(0, (tv - 0.72) / 0.28);
      const isCuticle = Math.max(0, 1 - tv / 0.25);
      const rCol = 0.96 + 0.04 * (isTip + isCuticle * 0.5);
      const gCol = 0.88 + 0.10 * isTip + 0.05 * isCuticle;
      const bCol = 0.84 + 0.11 * isTip + 0.06 * isCuticle;

      for (let i = 0; i < cols; i++) {
        const tu = (i / segU) * 2 - 1; // -1 .. +1
        const uOff = tu * (s.width * 0.5) * widthScale;
        const archLift = (1 - tu * tu) * s.arch - tv * tv * 0.00018;
        const pt = center
          .clone()
          .addScaledVector(side, uOff)
          .addScaledVector(fwd, vOff)
          .addScaledVector(nrm, archLift);

        const vertNorm = nrm
          .clone()
          .addScaledVector(side, tu * 0.30)
          .addScaledVector(fwd, (tv - 0.5) * 0.12)
          .normalize();

        positions.push(pt.x, pt.y, pt.z);
        normals.push(vertNorm.x, vertNorm.y, vertNorm.z);
        colors.push(rCol, gCol, bCol);
      }
    }

    for (let j = 0; j < segV; j++) {
      for (let i = 0; i < segU; i++) {
        const a = baseVertex + j * cols + i;
        const b = a + 1;
        const c = a + cols;
        const d = c + 1;
        if (flipWinding) {
          indices.push(a, c, b, b, c, d);
        } else {
          indices.push(a, b, c, b, d, c);
        }
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.setIndex(indices);
  return geo;
}

export interface HandFootDetailHandle {
  updatePalette: (pal: PlayerPalette) => void;
  dispose: () => void;
}

function computeNailColor(skinHex: string): THREE.Color {
  const base = new THREE.Color(skinHex);
  const nailTone = new THREE.Color('#fcebe3');
  return base.lerp(nailTone, 0.66);
}

/**
 * Attaches ultra-lightweight (~240 tris total) merged keratin nail plates directly
 * onto hand_L, hand_R, foot_L, and foot_R bones so fingers and toes catch studio
 * specular highlights naturally in close-ups with negligible draw-call impact.
 */
export function attachHandFootDetails(
  bonesByName: Record<string, THREE.Object3D>,
  pal: PlayerPalette
): HandFootDetailHandle {
  const mat = new THREE.MeshPhysicalMaterial({
    color: computeNailColor(pal.skin),
    roughness: 0.34,
    metalness: 0.0,
    clearcoat: 0.34,
    clearcoatRoughness: 0.28,
    emissive: new THREE.Color('#3a2018'),
    emissiveIntensity: 0.14,
    vertexColors: true,
    side: THREE.FrontSide,
  });

  const geos: THREE.BufferGeometry[] = [];
  const meshes: THREE.Mesh[] = [];

  const attach = (boneName: string, specs: NailSpec[], mirrorX: boolean) => {
    const bone = bonesByName[boneName];
    if (!bone) return;
    const geo = buildMergedNailGeometry(specs, mirrorX);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    bone.add(mesh);
    geos.push(geo);
    meshes.push(mesh);
  };

  attach('hand_L', HAND_L_NAILS, false);
  attach('hand_R', HAND_L_NAILS, true);
  attach('foot_L', FOOT_L_NAILS, false);
  attach('foot_R', FOOT_L_NAILS, true);

  return {
    updatePalette(nextPal: PlayerPalette) {
      mat.color.copy(computeNailColor(nextPal.skin));
    },
    dispose() {
      for (const m of meshes) m.parent?.remove(m);
      for (const g of geos) g.dispose();
      mat.dispose();
    },
  };
}
