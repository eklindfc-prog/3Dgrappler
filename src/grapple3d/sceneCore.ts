import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Grapple3DConfig, PlayerPalette, THEME_SURFACES } from './config';
import { SegmentMetaFile, SolvedPlayerPose } from './poseSolver';

export type MaterialSlotName = 'mat_rashguard' | 'mat_shorts' | 'mat_spats' | 'mat_skin' | 'mat_palm' | 'mat_sole';

export interface LoadedGrapplerAsset {
  templateRoot: THREE.Group;
  meta: SegmentMetaFile;
}

const AXES_SEGMENTS = new Set(['head', 'pelvis', 'hand_L', 'hand_R', 'foot_L', 'foot_R']);
const assetCache = new Map<string, Promise<LoadedGrapplerAsset>>();

function disposeMaterial(mat: THREE.Material | THREE.Material[]): void {
  if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
  else mat.dispose();
}

/**
 * Generates a compact 64x64 RGBA procedural fabric/skin/hair micro-detail texture (16 KB):
 *   R: fine 2-way athletic lycra knit weave (rashguard & spats)
 *   G: matte ripstop / twill cross-hatch (fight shorts)
 *   B: subtle organic skin grain
 *   A: soft cropped-hair micro-texture
 */
function createFabricMicroTexture(): THREE.DataTexture {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      const lycra = 0.5 + 0.28 * Math.sin(u * 16) * Math.cos(v * 16) + 0.14 * Math.sin(u * 32 + v * 16);
      const ripstop = 0.5 + 0.24 * Math.sin(u * 8) + 0.24 * Math.sin(v * 8) - 0.10 * Math.cos((u + v) * 16);
      const skin = 0.5 + 0.22 * Math.sin(u * 3 + Math.cos(v * 5)) * Math.cos(v * 4 + Math.sin(u * 3)) + 0.12 * Math.sin(u * 7 - v * 9);
      const hair = 0.5 + 0.25 * Math.sin(u * 14 + Math.sin(v * 10)) + 0.20 * Math.cos(v * 20 - u * 6);
      const idx = (y * size + x) * 4;
      data[idx] = Math.round(Math.max(0, Math.min(1, lycra)) * 255);
      data[idx + 1] = Math.round(Math.max(0, Math.min(1, ripstop)) * 255);
      data[idx + 2] = Math.round(Math.max(0, Math.min(1, skin)) * 255);
      data[idx + 3] = Math.round(Math.max(0, Math.min(1, hair)) * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

export function loadGrapplerAsset(assetBaseUrl = './assets'): Promise<LoadedGrapplerAsset> {
  const base = assetBaseUrl.replace(/\/+$/, '');
  const existing = assetCache.get(base);
  if (existing) return existing;

  const promise = (async () => {
    const [metaRes, gltf] = await Promise.all([
      fetch(`${base}/segment_meta.json`),
      new GLTFLoader().loadAsync(`${base}/grappler_clean.glb`),
    ]);
    if (!metaRes.ok) throw new Error(`Failed to load ${base}/segment_meta.json (${metaRes.status})`);
    const meta = (await metaRes.json()) as SegmentMetaFile;
    return { templateRoot: gltf.scene, meta };
  })();
  assetCache.set(base, promise);
  return promise;
}

export interface StudioRig {
  updateConfig: (cfg: Grapple3DConfig) => void;
  dispose: () => void;
}

export function setupStudioLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  cfg: Grapple3DConfig
): StudioRig {
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.98;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;

  const surf = THEME_SURFACES[cfg.theme];
  scene.environmentIntensity = cfg.envIntensity;
  scene.background = new THREE.Color(surf.bg);

  const hemi = new THREE.HemisphereLight('#ffffff', '#6f7e91', 0.56);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight('#fffaf2', cfg.keyIntensity);
  keyLight.position.set(2.8, 5.2, 3.2);
  keyLight.castShadow = true;
  const shadowRes = typeof window !== 'undefined' && window.innerWidth < 768 ? 1024 : 1536;
  keyLight.shadow.mapSize.set(shadowRes, shadowRes);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 14;
  keyLight.shadow.camera.left = -2.4;
  keyLight.shadow.camera.right = 2.4;
  keyLight.shadow.camera.top = 2.4;
  keyLight.shadow.camera.bottom = -2.4;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.015;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight('#cce2ff', cfg.rimIntensity);
  rimLight.position.set(-3.2, 3.4, -3.5);
  scene.add(rimLight);

  const matGeo = new THREE.CircleGeometry(4.5, 64);
  const matMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color(surf.mat),
    roughness: 0.92,
    metalness: 0.0,
  });
  const matMesh = new THREE.Mesh(matGeo, matMaterial);
  matMesh.rotation.x = -Math.PI / 2;
  matMesh.receiveShadow = true;
  scene.add(matMesh);

  let gridHelper = new THREE.GridHelper(6, 12, surf.gridMajor, surf.gridMinor);
  gridHelper.position.y = 0.001;
  scene.add(gridHelper);
  let lastTheme = cfg.theme;

  return {
    updateConfig(next: Grapple3DConfig) {
      const nextSurf = THEME_SURFACES[next.theme];
      scene.environmentIntensity = next.envIntensity;
      scene.background = new THREE.Color(nextSurf.bg);
      keyLight.intensity = next.keyIntensity;
      rimLight.intensity = next.rimIntensity;
      matMaterial.color.set(nextSurf.mat);
      if (next.theme !== lastTheme) {
        scene.remove(gridHelper);
        gridHelper.geometry.dispose();
        disposeMaterial(gridHelper.material);
        gridHelper = new THREE.GridHelper(6, 12, nextSurf.gridMajor, nextSurf.gridMinor);
        gridHelper.position.y = 0.001;
        scene.add(gridHelper);
        lastTheme = next.theme;
      }
    },
    dispose() {
      envTex.dispose();
      pmrem.dispose();
      matGeo.dispose();
      matMaterial.dispose();
      gridHelper.geometry.dispose();
      disposeMaterial(gridHelper.material);
    },
  };
}

interface UniformBag {
  uMicroTex: { value: THREE.DataTexture };
  uProMode: { value: number };
  uHairColor: { value: THREE.Color };
  uSleeveColor: { value: THREE.Color };
  uPanelDark: { value: THREE.Color };
  uStripeColor: { value: THREE.Color };
  uAccentColor: { value: THREE.Color };
}

/**
 * Segment code passed into shader so shared materials can render crisp competition
 * paneling without creating 50 separate shader programs:
 *   0 = generic, 1 = head, 2 = neck, 3 = chest, 4 = waist, 5 = pelvis,
 *   6 = upper_arm, 7 = forearm, 8 = thigh_L/shin_L (outer=-X), 9 = thigh_R/shin_R (outer=+X)
 */
function segmentCodeFor(segName: string): number {
  if (segName === 'head') return 1;
  if (segName === 'neck') return 2;
  if (segName === 'chest') return 3;
  if (segName === 'waist') return 4;
  if (segName === 'pelvis') return 5;
  if (segName === 'upper_arm_L' || segName === 'upper_arm_R') return 6;
  if (segName === 'forearm_L' || segName === 'forearm_R') return 7;
  if (segName === 'thigh_L' || segName === 'shin_L') return 8;
  if (segName === 'thigh_R' || segName === 'shin_R') return 9;
  return 0;
}

function injectLocalShader(
  mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial,
  slot: MaterialSlotName,
  segCode: number,
  sharedUniforms: UniformBag
): void {
  const cacheKey = `gl-v5-${slot}-${segCode}`;
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMicroTex = sharedUniforms.uMicroTex;
    shader.uniforms.uProMode = sharedUniforms.uProMode;
    shader.uniforms.uHairColor = sharedUniforms.uHairColor;
    shader.uniforms.uSleeveColor = sharedUniforms.uSleeveColor;
    shader.uniforms.uPanelDark = sharedUniforms.uPanelDark;
    shader.uniforms.uStripeColor = sharedUniforms.uStripeColor;
    shader.uniforms.uAccentColor = sharedUniforms.uAccentColor;
    shader.uniforms.uSegCode = { value: segCode };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vLocalPos;
        varying vec3 vLocalNorm;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vLocalPos = position;
        vLocalNorm = normalize(normal);`
      );

    const commonFrag = `#include <common>
      varying vec3 vLocalPos;
      varying vec3 vLocalNorm;
      uniform sampler2D uMicroTex;
      uniform float uProMode;
      uniform vec3 uHairColor;
      uniform vec3 uSleeveColor;
      uniform vec3 uPanelDark;
      uniform vec3 uStripeColor;
      uniform vec3 uAccentColor;
      uniform float uSegCode;

      vec4 sampleTriMicro(vec3 p, vec3 n, float freq) {
        vec3 w = abs(n);
        w /= max(w.x + w.y + w.z, 0.0001);
        return texture2D(uMicroTex, p.xy * freq) * w.z
             + texture2D(uMicroTex, p.zy * freq) * w.x
             + texture2D(uMicroTex, p.xz * freq) * w.y;
      }`;

    let colorChunk = '#include <color_fragment>';
    let roughChunk = '#include <roughnessmap_fragment>';
    let normChunk = '#include <normal_fragment_maps>';

    if (slot === 'mat_skin') {
      colorChunk = `#include <color_fragment>
        vec4 mSkin = sampleTriMicro(vLocalPos, vLocalNorm, 8.0);
        diffuseColor.rgb *= (0.97 + 0.06 * mSkin.b);
        if (uSegCode > 0.5 && uSegCode < 1.5) {
          // Head: warm under-jaw ambient sculpt + crisp athletic buzzcut fade + subtle brow shadow
          float underJaw = smoothstep(-0.04, -0.10, vLocalPos.y) * smoothstep(0.06, -0.02, vLocalPos.z);
          diffuseColor.rgb *= (1.0 - 0.16 * underJaw);

          float hl = 0.052 - 0.096 * clamp((-vLocalPos.z + 0.048) / 0.145, 0.0, 1.0);
          float sideLift = 0.026 * smoothstep(0.048, 0.072, abs(vLocalPos.x)) * smoothstep(-0.032, 0.045, vLocalPos.z);
          float hairMix = smoothstep(hl + sideLift - 0.009, hl + sideLift + 0.013, vLocalPos.y);
          vec3 hairCol = uHairColor * (0.86 + 0.28 * mSkin.a);
          diffuseColor.rgb = mix(diffuseColor.rgb, hairCol, hairMix);

          // Subtle sculpted eyebrow tint along brow arch (readable gaze, zero cartoon outline)
          float browArch = 0.022 + 0.004 * exp(-0.5 * pow((abs(vLocalPos.x) / 0.073 - 0.32) / 0.22, 2.0));
          float eb = exp(-0.5 * pow((vLocalPos.y - browArch) / 0.0040, 2.0))
                   * smoothstep(0.008, 0.014, abs(vLocalPos.x))
                   * smoothstep(0.048, 0.036, abs(vLocalPos.x))
                   * smoothstep(0.068, 0.080, vLocalPos.z);
          diffuseColor.rgb = mix(diffuseColor.rgb, uHairColor, eb * 0.30 * uProMode);
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mSkinR = sampleTriMicro(vLocalPos, vLocalNorm, 8.0);
        roughnessFactor = clamp(roughnessFactor + (mSkinR.b - 0.5) * 0.08, 0.44, 0.64);
        if (uSegCode > 0.5 && uSegCode < 1.5) {
          float hlR = 0.052 - 0.096 * clamp((-vLocalPos.z + 0.048) / 0.145, 0.0, 1.0);
          float slR = 0.026 * smoothstep(0.048, 0.072, abs(vLocalPos.x)) * smoothstep(-0.032, 0.045, vLocalPos.z);
          float hairR = smoothstep(hlR + slR - 0.009, hlR + slR + 0.013, vLocalPos.y);
          roughnessFactor = mix(roughnessFactor, 0.88, hairR);
        }`;
    } else if (slot === 'mat_rashguard') {
      colorChunk = `#include <color_fragment>
        vec4 mLy = sampleTriMicro(vLocalPos, vLocalNorm, 18.0);
        diffuseColor.rgb *= (0.96 + 0.08 * mLy.r);
        if (uProMode > 0.5) {
          if (uSegCode > 1.5 && uSegCode < 2.5) {
            // Crewneck collar band
            diffuseColor.rgb = uPanelDark * (0.96 + 0.08 * mLy.r);
          } else if (uSegCode > 2.5 && uSegCode < 3.5) {
            // Chest: dark athletic side rib panels + crisp competition chest stripe & accent piping
            float sideP = smoothstep(0.118, 0.156, abs(vLocalPos.x));
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, sideP * 0.72);
            float mainBand = smoothstep(0.194, 0.198, vLocalPos.y) * smoothstep(0.230, 0.226, vLocalPos.y);
            float accentBand = smoothstep(0.182, 0.186, vLocalPos.y) * smoothstep(0.196, 0.192, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, accentBand * 0.90);
            diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, mainBand * 0.94);
          } else if (uSegCode > 3.5 && uSegCode < 4.5) {
            // Waist: matching side rib panels + lower hem trim
            float sideW = smoothstep(0.102, 0.136, abs(vLocalPos.x));
            float lowHem = smoothstep(0.115, 0.085, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, clamp(sideW * 0.72 + lowHem * 0.45, 0.0, 0.80));
          } else if (uSegCode > 5.5 && uSegCode < 6.5) {
            // Upper arm: raglan darker sleeve + competition bicep band
            diffuseColor.rgb = mix(diffuseColor.rgb, uSleeveColor, 0.88);
            float armBand = smoothstep(0.134, 0.138, vLocalPos.y) * smoothstep(0.160, 0.156, vLocalPos.y);
            float armEdge = smoothstep(0.125, 0.129, vLocalPos.y) * smoothstep(0.136, 0.132, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, armEdge * 0.88);
            diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, armBand * 0.92);
          } else if (uSegCode > 6.5 && uSegCode < 7.5) {
            // Forearm: raglan darker sleeve + dark wrist cuff
            diffuseColor.rgb = mix(diffuseColor.rgb, uSleeveColor, 0.88);
            float cuff = smoothstep(0.194, 0.206, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, cuff * 0.78);
          }
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mLyR = sampleTriMicro(vLocalPos, vLocalNorm, 18.0);
        roughnessFactor = clamp(roughnessFactor + (mLyR.r - 0.5) * 0.14, 0.50, 0.82);`;
      normChunk = `#include <normal_fragment_maps>
        float lyH = sampleTriMicro(vLocalPos, vLocalNorm, 22.0).r;
        vec3 dLy = vec3(dFdx(lyH), dFdy(lyH), 0.0);
        normal = normalize(normal - dLy * 0.35);`;
    } else if (slot === 'mat_shorts') {
      colorChunk = `#include <color_fragment>
        vec4 mRip = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        diffuseColor.rgb *= (0.95 + 0.10 * mRip.g);
        if (uProMode > 0.5) {
          if (uSegCode > 4.5 && uSegCode < 5.5) {
            // Pelvis: competition elastic waistband piping
            float wb = smoothstep(0.072, 0.076, vLocalPos.y) * smoothstep(0.098, 0.094, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, wb * 0.84);
          } else if (uSegCode > 7.5) {
            // Thigh shorts: vertical outer-leg team stripe + subtle hem trim
            float outerX = (uSegCode < 8.5) ? -vLocalPos.x : vLocalPos.x;
            float sideStr = smoothstep(0.056, 0.062, outerX) * smoothstep(0.246, 0.236, vLocalPos.y);
            float hemTrim = smoothstep(0.228, 0.244, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, sideStr * 0.82);
            diffuseColor.rgb *= (1.0 - hemTrim * 0.22);
          }
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mRipR = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        roughnessFactor = clamp(roughnessFactor + (mRipR.g - 0.5) * 0.12, 0.78, 0.96);`;
      normChunk = `#include <normal_fragment_maps>
        float ripH = sampleTriMicro(vLocalPos, vLocalNorm, 16.0).g;
        vec3 dRip = vec3(dFdx(ripH), dFdy(ripH), 0.0);
        normal = normalize(normal - dRip * 0.45);`;
    } else if (slot === 'mat_spats') {
      colorChunk = `#include <color_fragment>
        vec4 mSp = sampleTriMicro(vLocalPos, vLocalNorm, 18.0);
        diffuseColor.rgb *= (0.96 + 0.08 * mSp.r);
        if (uProMode > 0.5 && uSegCode > 7.5) {
          float outerX = (uSegCode < 8.5) ? -vLocalPos.x : vLocalPos.x;
          float legStr = smoothstep(0.036, 0.042, outerX);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, legStr * 0.65);
          float ankleCuff = smoothstep(0.352, 0.366, vLocalPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, ankleCuff * 0.70);
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mSpR = sampleTriMicro(vLocalPos, vLocalNorm, 18.0);
        roughnessFactor = clamp(roughnessFactor + (mSpR.r - 0.5) * 0.12, 0.54, 0.82);`;
    }

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', commonFrag)
      .replace('#include <color_fragment>', colorChunk)
      .replace('#include <roughnessmap_fragment>', roughChunk)
      .replace('#include <normal_fragment_maps>', normChunk);
  };
}

export interface FighterRigInstance {
  group: THREE.Group;
  applyPose: (pose: SolvedPlayerPose) => void;
  applyRestPose: () => void;
  setDebugAxes: (visible: boolean) => void;
  updateConfig: (cfg: Grapple3DConfig) => void;
  dispose: () => void;
}

export function createFighterRig(
  asset: LoadedGrapplerAsset,
  playerIndex: 0 | 1,
  cfg: Grapple3DConfig
): FighterRigInstance {
  const pal: PlayerPalette = cfg.players[playerIndex];
  const microTex = createFabricMicroTexture();

  const sharedUniforms: UniformBag = {
    uMicroTex: { value: microTex },
    uProMode: { value: cfg.kitStyle === 'pro' ? 1.0 : 0.0 },
    uHairColor: { value: new THREE.Color(pal.hair) },
    uSleeveColor: { value: new THREE.Color(pal.sleeve) },
    uPanelDark: { value: new THREE.Color(pal.panelDark) },
    uStripeColor: { value: new THREE.Color(pal.stripe) },
    uAccentColor: { value: new THREE.Color(pal.accent) },
  };

  const createdMaterials: Array<{ mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial; slot: MaterialSlotName }> = [];
  const matCache = new Map<string, THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial>();

  const getMaterial = (slot: MaterialSlotName, segName: string) => {
    const code = segmentCodeFor(segName);
    const key = `${slot}:${code}`;
    const existing = matCache.get(key);
    if (existing) return existing;

    let mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial;
    if (slot === 'mat_rashguard') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.rashguard),
        roughness: Math.min(0.88, Math.max(0.52, cfg.roughness - 0.06)),
        metalness: 0.01,
        sheen: 0.40,
        sheenRoughness: 0.56,
        sheenColor: new THREE.Color(pal.accent),
      });
    } else if (slot === 'mat_spats') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.spats),
        roughness: Math.min(0.88, Math.max(0.54, cfg.roughness - 0.02)),
        metalness: 0.01,
        sheen: 0.28,
        sheenRoughness: 0.62,
        sheenColor: new THREE.Color(pal.accent),
      });
    } else if (slot === 'mat_shorts') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.shorts),
        roughness: Math.min(0.95, Math.max(0.75, cfg.roughness + 0.12)),
        metalness: 0.0,
      });
    } else if (slot === 'mat_skin') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.skin),
        roughness: 0.52,
        metalness: 0.0,
        sheen: 0.24,
        sheenRoughness: 0.65,
        sheenColor: new THREE.Color('#d88c6a'),
      });
    } else if (slot === 'mat_palm') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.palm),
        roughness: 0.62,
        metalness: 0.0,
      });
    } else {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.sole),
        roughness: 0.78,
        metalness: 0.0,
      });
    }

    if (slot === 'mat_skin' || slot === 'mat_rashguard' || slot === 'mat_shorts' || slot === 'mat_spats') {
      injectLocalShader(mat, slot, code, sharedUniforms);
    }

    matCache.set(key, mat);
    createdMaterials.push({ mat, slot });
    return mat;
  };

  const group = new THREE.Group();
  const segments: Record<string, THREE.Object3D> = {};
  const axesHelpers: THREE.AxesHelper[] = [];

  for (const child of asset.templateRoot.children) {
    const segClone = child.clone(true);
    segClone.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = true;
        obj.receiveShadow = false;
        const origMat = obj.material as THREE.Material | THREE.Material[];
        if (Array.isArray(origMat)) {
          obj.material = origMat.map((m) => getMaterial((m.name as MaterialSlotName) || 'mat_skin', child.name));
        } else {
          obj.material = getMaterial((origMat?.name as MaterialSlotName) || 'mat_skin', child.name);
        }
      }
    });
    if (AXES_SEGMENTS.has(child.name)) {
      const axes = new THREE.AxesHelper(0.14);
      axes.visible = false;
      segClone.add(axes);
      axesHelpers.push(axes);
    }
    segments[child.name] = segClone;
    group.add(segClone);
  }

  return {
    group,
    applyPose(pose: SolvedPlayerPose) {
      for (const [name, tf] of Object.entries(pose)) {
        const obj = segments[name];
        if (!obj) continue;
        obj.position.copy(tf.position);
        obj.quaternion.copy(tf.quaternion);
        obj.scale.copy(tf.scale);
      }
    },
    applyRestPose() {
      for (const [name, info] of Object.entries(asset.meta.segments)) {
        const obj = segments[name];
        if (!obj) continue;
        obj.position.set(info.restPosition[0], info.restPosition[1], info.restPosition[2]);
        obj.quaternion.set(
          info.restQuaternionXYZW[0],
          info.restQuaternionXYZW[1],
          info.restQuaternionXYZW[2],
          info.restQuaternionXYZW[3]
        );
        obj.scale.set(1, 1, 1);
      }
    },
    setDebugAxes(visible: boolean) {
      for (const a of axesHelpers) a.visible = visible;
    },
    updateConfig(nextCfg: Grapple3DConfig) {
      const np = nextCfg.players[playerIndex];
      sharedUniforms.uProMode.value = nextCfg.kitStyle === 'pro' ? 1.0 : 0.0;
      sharedUniforms.uHairColor.value.set(np.hair);
      sharedUniforms.uSleeveColor.value.set(np.sleeve);
      sharedUniforms.uPanelDark.value.set(np.panelDark);
      sharedUniforms.uStripeColor.value.set(np.stripe);
      sharedUniforms.uAccentColor.value.set(np.accent);

      for (const { mat, slot } of createdMaterials) {
        if (slot === 'mat_rashguard') {
          mat.color.set(np.rashguard);
          mat.roughness = Math.min(0.88, Math.max(0.50, nextCfg.roughness - 0.06));
        } else if (slot === 'mat_spats') {
          mat.color.set(np.spats);
          mat.roughness = Math.min(0.88, Math.max(0.52, nextCfg.roughness - 0.02));
        } else if (slot === 'mat_shorts') {
          mat.color.set(np.shorts);
          mat.roughness = Math.min(0.95, Math.max(0.75, nextCfg.roughness + 0.12));
        } else if (slot === 'mat_skin') {
          mat.color.set(np.skin);
        } else if (slot === 'mat_palm') {
          mat.color.set(np.palm);
        } else if (slot === 'mat_sole') {
          mat.color.set(np.sole);
        }
      }
    },
    dispose() {
      for (const { mat } of createdMaterials) mat.dispose();
      microTex.dispose();
    },
  };
}
