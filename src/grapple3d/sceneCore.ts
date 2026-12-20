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
  if (Array.isArray(mat)) {
    mat.forEach((m) => m.dispose());
  } else {
    mat.dispose();
  }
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
  renderer.toneMappingExposure = 1.04;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;

  const surf = THEME_SURFACES[cfg.theme];
  scene.environmentIntensity = cfg.envIntensity;
  scene.background = new THREE.Color(surf.bg);

  const hemi = new THREE.HemisphereLight('#ffffff', '#6f7e91', 0.42);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight('#fffaf2', cfg.keyIntensity);
  keyLight.position.set(2.8, 5.2, 3.2);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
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
  const makeMat = (hex: string, ro: number, met = cfg.metalness) =>
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(hex),
      roughness: Math.min(0.95, Math.max(0.55, cfg.roughness + ro)),
      metalness: met,
    });

  const slots: Record<MaterialSlotName, THREE.MeshStandardMaterial> = {
    mat_rashguard: makeMat(pal.rashguard, 0.0),
    mat_shorts: makeMat(pal.shorts, 0.04),
    mat_spats: makeMat(pal.spats, -0.02),
    mat_skin: makeMat(pal.skin, -0.02, 0.01),
    mat_palm: makeMat(pal.palm, 0.02, 0.01),
    mat_sole: makeMat(pal.sole, 0.06, 0.01),
  };

  const group = new THREE.Group();
  const segments: Record<string, THREE.Object3D> = {};
  const axesHelpers: THREE.AxesHelper[] = [];

  for (const child of asset.templateRoot.children) {
    const segClone = child.clone(true);
    segClone.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        const origMat = obj.material as THREE.Material | THREE.Material[];
        if (Array.isArray(origMat)) {
          obj.material = origMat.map((m) => slots[m.name as MaterialSlotName] ?? slots.mat_skin);
        } else {
          obj.material = slots[origMat?.name as MaterialSlotName] ?? slots.mat_skin;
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
      const cr = (r: number) => Math.min(0.95, Math.max(0.55, r));
      slots.mat_rashguard.color.set(np.rashguard);
      slots.mat_rashguard.roughness = cr(nextCfg.roughness);
      slots.mat_rashguard.metalness = nextCfg.metalness;

      slots.mat_shorts.color.set(np.shorts);
      slots.mat_shorts.roughness = cr(nextCfg.roughness + 0.04);

      slots.mat_spats.color.set(np.spats);
      slots.mat_spats.roughness = cr(nextCfg.roughness - 0.02);

      slots.mat_skin.color.set(np.skin);
      slots.mat_skin.roughness = cr(nextCfg.roughness - 0.02);

      slots.mat_palm.color.set(np.palm);
      slots.mat_palm.roughness = cr(nextCfg.roughness + 0.02);

      slots.mat_sole.color.set(np.sole);
      slots.mat_sole.roughness = cr(nextCfg.roughness + 0.06);
    },
    dispose() {
      Object.values(slots).forEach((m) => m.dispose());
    },
  };
}
