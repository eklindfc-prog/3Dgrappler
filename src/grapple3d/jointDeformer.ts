import * as THREE from 'three';

export interface SkinPrimitiveInput {
  positions: Float32Array;
  skinIndices: Float32Array | Uint16Array | Uint8Array;
  skinWeights: Float32Array;
  indices: Uint16Array | Uint32Array | null;
  slotName: string;
}

export interface JointDeformDrivers {
  /** (elevation/abduction, cross-body adduction, posterior extension, axial twist) in [0..1] */
  shoulderL: THREE.Vector4;
  shoulderR: THREE.Vector4;
  /** (flexion, lateral abduction, posterior extension, cross-midline adduction) in [0..1] */
  hipL: THREE.Vector4;
  hipR: THREE.Vector4;
  /** (kneeFlex, elbowFlex, kneeTwist, waistTwist) in [0..1] */
  kneeL: THREE.Vector4;
  kneeR: THREE.Vector4;
}

const BONE_COUNT = 17;
const EPS = 1e-5;

// Exact JOINTS_0 order from public/models/athlete.glb
const BONE_PELVIS = 0;
const BONE_WAIST = 1;
const BONE_CHEST = 2;
const BONE_UPPER_ARM_L = 5;
const BONE_FOREARM_L = 6;
const BONE_UPPER_ARM_R = 8;
const BONE_FOREARM_R = 9;
const BONE_THIGH_L = 11;
const BONE_SHIN_L = 12;
const BONE_THIGH_R = 14;
const BONE_SHIN_R = 15;

const MIRROR_BONE_MAP: readonly number[] = [
  0, // pelvis
  1, // waist
  2, // chest
  3, // neck
  4, // head
  8, // upper_arm_L <-> upper_arm_R
  9, // forearm_L <-> forearm_R
  10, // hand_L <-> hand_R
  5, // upper_arm_R <-> upper_arm_L
  6, // forearm_R <-> forearm_L
  7, // hand_R <-> hand_L
  14, // thigh_L <-> thigh_R
  15, // shin_L <-> shin_R
  16, // foot_L <-> foot_R
  11, // thigh_R <-> thigh_L
  12, // shin_R <-> shin_L
  13, // foot_R <-> foot_L
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Returns a [0..1] smoothing mask restricted strictly to the shoulder/axilla,
 * hip/glute/groin, and knee articulation zones, leaving head, hands, feet,
 * and rigid mid-limbs completely untouched.
 */
function jointWeightSmoothMask(x: number, y: number, slotName: string): number {
  if (slotName === 'mat_head' || slotName === 'mat_palm' || slotName === 'mat_sole') return 0;
  const ax = Math.abs(x);
  // Protect hands/wrists and feet/ankles
  if ((ax > 0.34 && y < 1.04) || y < 0.16) return 0;

  // 1. Shoulder, deltoid, armpit & upper-arm junction (pivot at |x|=0.168, y=1.460)
  const shY = smoothstep(1.27, 1.34, y) * (1 - smoothstep(1.52, 1.57, y));
  const shX = smoothstep(0.06, 0.12, ax) * (1 - smoothstep(0.24, 0.29, ax));
  const shoulderW = shY * shX * 0.78;

  // 2. Hip, pelvis, glute & groin junction (pivot at |x|=0.114, y=0.920)
  const hipY = smoothstep(0.73, 0.80, y) * (1 - smoothstep(0.98, 1.05, y));
  const hipX = 1 - smoothstep(0.20, 0.24, ax);
  const hipW = hipY * hipX * 0.86;

  // 3. Knee articulation band (pivot at |x|=0.122, y=0.487)
  const kneeY = smoothstep(0.39, 0.44, y) * (1 - smoothstep(0.54, 0.59, y));
  const kneeX = smoothstep(0.05, 0.08, ax) * (1 - smoothstep(0.22, 0.25, ax));
  const kneeW = kneeY * kneeX * 0.72;

  return Math.max(shoulderW, hipW, kneeW);
}

/**
 * Computes seam-welded, X-symmetric smoothed skinning weights across shoulder,
 * hip, and knee joint bands so complex grappling bends deform smoothly without
 * sharp crease kinks or opposite-thigh groin pulling.
 */
export function computeSmoothedJointWeights(
  primitives: SkinPrimitiveInput[],
  iterations = 3,
  alpha = 0.52
): Array<{ skinIndices: Uint16Array; skinWeights: Float32Array }> {
  const epsSq = EPS * EPS;
  const cellSize = Math.max(EPS * 2, 1e-5);
  const invCell = 1 / cellSize;

  // 1. Weld identical base positions across all material/UV seams
  const buckets = new Map<string, number[]>();
  const groupPos: number[] = [];
  const vertToGroup: Int32Array[] = [];
  let groupCount = 0;

  const findOrCreateGroup = (x: number, y: number, z: number): number => {
    const cx = Math.floor(x * invCell);
    const cy = Math.floor(y * invCell);
    const cz = Math.floor(z * invCell);
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = buckets.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const gid = list[i];
            const gx = groupPos[gid * 3] - x;
            const gy = groupPos[gid * 3 + 1] - y;
            const gz = groupPos[gid * 3 + 2] - z;
            if (gx * gx + gy * gy + gz * gz <= epsSq) return gid;
          }
        }
      }
    }
    const gid = groupCount++;
    groupPos.push(x, y, z);
    const key = `${cx},${cy},${cz}`;
    let list = buckets.get(key);
    if (!list) {
      list = [];
      buckets.set(key, list);
    }
    list.push(gid);
    return gid;
  };

  for (let pi = 0; pi < primitives.length; pi++) {
    const pos = primitives[pi].positions;
    const vCount = (pos.length / 3) | 0;
    const map = new Int32Array(vCount);
    for (let vi = 0; vi < vCount; vi++) {
      map[vi] = findOrCreateGroup(pos[vi * 3], pos[vi * 3 + 1], pos[vi * 3 + 2]);
    }
    vertToGroup.push(map);
  }

  // 2. Build welded 1-ring adjacency and accumulate dense per-group weights (17 bones)
  const adj: Set<number>[] = Array.from({ length: groupCount }, () => new Set<number>());
  const groupDense = new Float32Array(groupCount * BONE_COUNT);
  const groupMemberCount = new Uint16Array(groupCount);
  const groupMask = new Float32Array(groupCount);
  groupMask.fill(1);

  for (let pi = 0; pi < primitives.length; pi++) {
    const prim = primitives[pi];
    const map = vertToGroup[pi];
    const vCount = map.length;
    for (let vi = 0; vi < vCount; vi++) {
      const g = map[vi];
      groupMemberCount[g]++;
      const m = jointWeightSmoothMask(groupPos[g * 3], groupPos[g * 3 + 1], prim.slotName);
      if (m < groupMask[g]) groupMask[g] = m;
      const baseG = g * BONE_COUNT;
      for (let k = 0; k < 4; k++) {
        const w = prim.skinWeights[vi * 4 + k];
        if (w <= 0) continue;
        const bi = Math.round(prim.skinIndices[vi * 4 + k]);
        if (bi >= 0 && bi < BONE_COUNT) groupDense[baseG + bi] += w;
      }
    }

    const idx = prim.indices;
    const linkTri = (a: number, b: number, c: number) => {
      const ga = map[a], gb = map[b], gc = map[c];
      if (ga !== gb) {
        adj[ga].add(gb);
        adj[gb].add(ga);
      }
      if (gb !== gc) {
        adj[gb].add(gc);
        adj[gc].add(gb);
      }
      if (gc !== ga) {
        adj[gc].add(ga);
        adj[ga].add(gc);
      }
    };
    if (idx) {
      for (let t = 0; t + 2 < idx.length; t += 3) linkTri(idx[t], idx[t + 1], idx[t + 2]);
    } else {
      for (let t = 0; t + 2 < vCount; t += 3) linkTri(t, t + 1, t + 2);
    }
  }

  // Average welded seam vertices and clean up opposite-thigh bleed in hip/groin band
  for (let g = 0; g < groupCount; g++) {
    const baseG = g * BONE_COUNT;
    const cnt = groupMemberCount[g] || 1;
    let sum = 0;
    for (let b = 0; b < BONE_COUNT; b++) {
      groupDense[baseG + b] /= cnt;
      sum += groupDense[baseG + b];
    }
    if (sum > 1e-6) {
      for (let b = 0; b < BONE_COUNT; b++) groupDense[baseG + b] /= sum;
    }

    // Attenuate stray opposite-leg bleeding away from the sagittal midline (prevents inner-groin cross-pinch)
    const gx = groupPos[g * 3];
    const gy = groupPos[g * 3 + 1];
    if (groupMask[g] > 0.01 && gy >= 0.72 && gy <= 1.04) {
      const sideClear = smoothstep(0.014, 0.042, Math.abs(gx));
      if (sideClear > 0.01) {
        const oppThigh = gx > 0 ? BONE_THIGH_R : BONE_THIGH_L;
        const ownThigh = gx > 0 ? BONE_THIGH_L : BONE_THIGH_R;
        const bleed = groupDense[baseG + oppThigh] * sideClear * 0.88;
        if (bleed > 1e-5) {
          groupDense[baseG + oppThigh] -= bleed;
          groupDense[baseG + BONE_PELVIS] += bleed * 0.65;
          groupDense[baseG + ownThigh] += bleed * 0.35;
        }
      }
    }
  }

  // 3. Curvature-preserving Laplacian diffusion strictly inside shoulder, hip, and knee zones
  let curr = new Float32Array(groupDense);
  let next = new Float32Array(groupDense.length);
  for (let iter = 0; iter < iterations; iter++) {
    next.set(curr);
    for (let g = 0; g < groupCount; g++) {
      const m = groupMask[g];
      if (m <= 0.001) continue;
      const neighbors = adj[g];
      if (neighbors.size === 0) continue;

      const baseG = g * BONE_COUNT;
      const gx = groupPos[g * 3];
      const blend = alpha * m;
      const invBlend = 1 - blend;
      const invDeg = 1 / neighbors.size;

      let sum = 0;
      for (let b = 0; b < BONE_COUNT; b++) {
        let nbAvg = 0;
        for (const nb of neighbors) {
          nbAvg += curr[nb * BONE_COUNT + b];
        }
        nbAvg *= invDeg;
        const val = curr[baseG + b] * invBlend + nbAvg * blend;
        next[baseG + b] = val;
        sum += val;
      }

      // Prevent diffusion from leaking opposite-leg weights across the thigh split
      if (Math.abs(gx) > 0.025 && groupPos[g * 3 + 1] < 1.02) {
        const oppThigh = gx > 0 ? BONE_THIGH_R : BONE_THIGH_L;
        const oppShin = gx > 0 ? BONE_SHIN_R : BONE_SHIN_L;
        const cut = next[baseG + oppThigh] + next[baseG + oppShin];
        if (cut > 0) {
          next[baseG + oppThigh] = 0;
          next[baseG + oppShin] = 0;
          next[baseG + BONE_PELVIS] += cut * 0.6;
          next[baseG + (gx > 0 ? BONE_THIGH_L : BONE_THIGH_R)] += cut * 0.4;
        }
      }

      if (sum > 1e-6) {
        for (let b = 0; b < BONE_COUNT; b++) next[baseG + b] /= sum;
      }
    }
    const tmp = curr;
    curr = next;
    next = tmp;
  }

  // 4. Enforce exact X-symmetry across mirrored welded groups
  const symCell = 0.004;
  const invSym = 1 / symCell;
  const symBuckets = new Map<string, number[]>();
  for (let g = 0; g < groupCount; g++) {
    if (groupMask[g] <= 0.001) continue;
    const gx = groupPos[g * 3];
    if (gx >= -0.0015) continue;
    const key = `${Math.floor(gx * invSym)},${Math.floor(groupPos[g * 3 + 1] * invSym)},${Math.floor(groupPos[g * 3 + 2] * invSym)}`;
    let list = symBuckets.get(key);
    if (!list) {
      list = [];
      symBuckets.set(key, list);
    }
    list.push(g);
  }

  const tmpL = new Float32Array(BONE_COUNT);
  for (let g = 0; g < groupCount; g++) {
    if (groupMask[g] <= 0.001) continue;
    const gx = groupPos[g * 3];
    if (gx <= 0.0015) continue;
    const mx = -gx;
    const gy = groupPos[g * 3 + 1];
    const gz = groupPos[g * 3 + 2];
    const cx = Math.floor(mx * invSym);
    const cy = Math.floor(gy * invSym);
    const cz = Math.floor(gz * invSym);
    let bestG = -1;
    let bestD2 = 0.0035 * 0.0035;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = symBuckets.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const rg = list[i];
            const ddx = groupPos[rg * 3] - mx;
            const ddy = groupPos[rg * 3 + 1] - gy;
            const ddz = groupPos[rg * 3 + 2] - gz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestG = rg;
            }
          }
        }
      }
    }
    if (bestG >= 0) {
      const baseL = g * BONE_COUNT;
      const baseR = bestG * BONE_COUNT;
      for (let b = 0; b < BONE_COUNT; b++) {
        tmpL[b] = 0.5 * (curr[baseL + b] + curr[baseR + MIRROR_BONE_MAP[b]]);
      }
      for (let b = 0; b < BONE_COUNT; b++) {
        curr[baseL + b] = tmpL[b];
        curr[baseR + MIRROR_BONE_MAP[b]] = tmpL[b];
      }
    }
  }

  // 5. Quantize back to top-4 normalized bone influences per vertex (untouched where groupMask == 0)
  const results: Array<{ skinIndices: Uint16Array; skinWeights: Float32Array }> = [];
  const topIdx = new Int32Array(4);
  const topW = new Float32Array(4);

  for (let pi = 0; pi < primitives.length; pi++) {
    const prim = primitives[pi];
    const map = vertToGroup[pi];
    const vCount = map.length;
    const outIdx = new Uint16Array(vCount * 4);
    const outW = new Float32Array(vCount * 4);

    for (let vi = 0; vi < vCount; vi++) {
      const g = map[vi];
      if (groupMask[g] <= 0.001) {
        for (let k = 0; k < 4; k++) {
          outIdx[vi * 4 + k] = Math.round(prim.skinIndices[vi * 4 + k]);
          outW[vi * 4 + k] = prim.skinWeights[vi * 4 + k];
        }
        continue;
      }

      const baseG = g * BONE_COUNT;
      topIdx.fill(0);
      topW.fill(0);
      for (let b = 0; b < BONE_COUNT; b++) {
        const w = curr[baseG + b];
        if (w <= topW[3]) continue;
        let slot = 3;
        while (slot > 0 && w > topW[slot - 1]) {
          topW[slot] = topW[slot - 1];
          topIdx[slot] = topIdx[slot - 1];
          slot--;
        }
        topW[slot] = w;
        topIdx[slot] = b;
      }

      const sum = topW[0] + topW[1] + topW[2] + topW[3];
      if (sum > 1e-6) {
        const inv = 1 / sum;
        for (let k = 0; k < 4; k++) {
          outIdx[vi * 4 + k] = topIdx[k];
          outW[vi * 4 + k] = topW[k] * inv;
        }
      } else {
        for (let k = 0; k < 4; k++) {
          outIdx[vi * 4 + k] = Math.round(prim.skinIndices[vi * 4 + k]);
          outW[vi * 4 + k] = prim.skinWeights[vi * 4 + k];
        }
      }
    }
    results.push({ skinIndices: outIdx, skinWeights: outW });
  }

  return results;
}

/**
 * Applies seam-welded joint skin-weight smoothing in place to all SkinnedMeshes
 * under `root` at load time (preserving vertex count, topology, UVs, and GLB file).
 */
export function smoothAthleteJointWeights(root: THREE.Object3D): void {
  const meshes: THREE.SkinnedMesh[] = [];
  const inputs: SkinPrimitiveInput[] = [];

  root.traverse((obj) => {
    if (!(obj instanceof THREE.SkinnedMesh)) return;
    const geo = obj.geometry;
    const posAttr = geo.getAttribute('position');
    const idxAttr = geo.getAttribute('skinIndex');
    const wtAttr = geo.getAttribute('skinWeight');
    if (!posAttr || !idxAttr || !wtAttr) return;

    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const slotName = mat?.name || 'mat_skin';
    const vCount = posAttr.count;

    const positions = new Float32Array(vCount * 3);
    const skinIndices = new Uint16Array(vCount * 4);
    const skinWeights = new Float32Array(vCount * 4);
    for (let i = 0; i < vCount; i++) {
      positions[i * 3] = posAttr.getX(i);
      positions[i * 3 + 1] = posAttr.getY(i);
      positions[i * 3 + 2] = posAttr.getZ(i);
      skinIndices[i * 4] = idxAttr.getX(i);
      skinIndices[i * 4 + 1] = idxAttr.getY(i);
      skinIndices[i * 4 + 2] = idxAttr.getZ(i);
      skinIndices[i * 4 + 3] = idxAttr.getW(i);
      skinWeights[i * 4] = wtAttr.getX(i);
      skinWeights[i * 4 + 1] = wtAttr.getY(i);
      skinWeights[i * 4 + 2] = wtAttr.getZ(i);
      skinWeights[i * 4 + 3] = wtAttr.getW(i);
    }

    const triIdxAttr = geo.getIndex();
    let indices: Uint16Array | Uint32Array | null = null;
    if (triIdxAttr) {
      const arr = triIdxAttr.array;
      indices = arr instanceof Uint32Array ? new Uint32Array(arr) : new Uint16Array(arr);
    }

    meshes.push(obj);
    inputs.push({ positions, skinIndices, skinWeights, indices, slotName });
  });

  if (inputs.length === 0) return;

  const smoothed = computeSmoothedJointWeights(inputs);
  for (let i = 0; i < meshes.length; i++) {
    const geo = meshes[i].geometry;
    geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(smoothed[i].skinIndices, 4));
    geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(smoothed[i].skinWeights, 4));
  }
}

export function createJointDeformDrivers(): JointDeformDrivers {
  return {
    shoulderL: new THREE.Vector4(0, 0, 0, 0),
    shoulderR: new THREE.Vector4(0, 0, 0, 0),
    hipL: new THREE.Vector4(0, 0, 0, 0),
    hipR: new THREE.Vector4(0, 0, 0, 0),
    kneeL: new THREE.Vector4(0, 0, 0, 0),
    kneeR: new THREE.Vector4(0, 0, 0, 0),
  };
}

// Reusable scratch objects (zero per-frame GC allocations)
const _qRel = new THREE.Quaternion();
const _qPInv = new THREE.Quaternion();
const _vDir = new THREE.Vector3();
const _vRestDir = new THREE.Vector3();
const _vChildLocal = new THREE.Vector3();
const _vRestLocal = new THREE.Vector3();
const _vUnitY = new THREE.Vector3(0, 1, 0);

function boneTwist01(
  qP: THREE.Quaternion,
  qPRestInv: THREE.Quaternion,
  qC: THREE.Quaternion,
  qCRestInv: THREE.Quaternion,
  qCRest: THREE.Quaternion,
  maxDeg: number
): number {
  // dP = qP * qPRestInv, dC = qC * qCRestInv, qRel = dP^-1 * dC
  _qPInv.copy(qP).multiply(qPRestInv).normalize().invert();
  _qRel.copy(qC).multiply(qCRestInv).normalize();
  _qRel.premultiply(_qPInv).normalize();
  _vRestDir.copy(_vUnitY).applyQuaternion(qCRest).normalize();
  const proj = _qRel.x * _vRestDir.x + _qRel.y * _vRestDir.y + _qRel.z * _vRestDir.z;
  const len = Math.hypot(proj, _qRel.w);
  if (len < 1e-6) return 0;
  let ang = Math.abs(2 * Math.atan2(proj, _qRel.w));
  if (ang > Math.PI) ang = 2 * Math.PI - ang;
  return clamp((ang * 180) / (Math.PI * maxDeg), 0, 1);
}

/**
 * Updates the 6 GPU pose-space deformation driver vectors directly from current
 * bone quaternions and rest quaternions (exact zero at rest pose, exact L<->R
 * mirror parity under X reflection, zero per-frame allocations).
 */
export function updateJointDeformDrivers(
  out: JointDeformDrivers,
  bones: readonly { quaternion: THREE.Quaternion }[],
  restQuats: readonly THREE.Quaternion[],
  restQuatsInv: readonly THREE.Quaternion[]
): void {
  if (bones.length < BONE_COUNT) {
    out.shoulderL.set(0, 0, 0, 0);
    out.shoulderR.set(0, 0, 0, 0);
    out.hipL.set(0, 0, 0, 0);
    out.hipR.set(0, 0, 0, 0);
    out.kneeL.set(0, 0, 0, 0);
    out.kneeR.set(0, 0, 0, 0);
    return;
  }

  const qPelvis = bones[BONE_PELVIS].quaternion;
  const qWaist = bones[BONE_WAIST].quaternion;
  const qChest = bones[BONE_CHEST].quaternion;

  // Waist twist magnitude (pelvis -> chest)
  const waistTwist = boneTwist01(
    qPelvis,
    restQuatsInv[BONE_PELVIS],
    qChest,
    restQuatsInv[BONE_CHEST],
    restQuats[BONE_CHEST],
    65
  );

  // Helper to evaluate child bone +Y direction expressed in parent's local frame vs rest
  const evalShoulder = (boneIdx: number, sideSign: 1 | -1, target: THREE.Vector4) => {
    const qArm = bones[boneIdx].quaternion;
    _vDir.copy(_vUnitY).applyQuaternion(qArm).normalize();
    _qPInv.copy(qChest).invert();
    _vChildLocal.copy(_vDir).applyQuaternion(_qPInv);

    _vRestDir.copy(_vUnitY).applyQuaternion(restQuats[boneIdx]).normalize();
    _vRestLocal.copy(_vRestDir).applyQuaternion(restQuatsInv[BONE_CHEST]);

    // Delta in chest-local space: +Y is up (elevation), -sideSign*X is across chest, +Z is forward, -Z is behind
    const dUp = _vChildLocal.y - _vRestLocal.y; // rest is ~ -0.929; horizontal ~ 0 (dUp~0.93), overhead ~ +1 (dUp~1.93)
    const elev = smoothstep(0.12, 1.48, dUp);
    const crossIn = smoothstep(0.08, 0.85, -sideSign * (_vChildLocal.x - _vRestLocal.x)) * smoothstep(-0.15, 0.45, _vChildLocal.z);
    const fwdReach = smoothstep(0.16, 0.88, _vChildLocal.z - _vRestLocal.z);
    const crossAdd = clamp(Math.max(crossIn, fwdReach * 0.72), 0, 1);
    const postExt = smoothstep(0.14, 0.82, -(_vChildLocal.z - _vRestLocal.z));
    const twist = boneTwist01(
      qChest,
      restQuatsInv[BONE_CHEST],
      qArm,
      restQuatsInv[boneIdx],
      restQuats[boneIdx],
      110
    );
    target.set(elev, crossAdd, postExt, twist);
  };

  const evalHip = (boneIdx: number, sideSign: 1 | -1, target: THREE.Vector4) => {
    const qThigh = bones[boneIdx].quaternion;
    _vDir.copy(_vUnitY).applyQuaternion(qThigh).normalize();
    _qPInv.copy(qPelvis).invert();
    _vChildLocal.copy(_vDir).applyQuaternion(_qPInv);

    _vRestDir.copy(_vUnitY).applyQuaternion(restQuats[boneIdx]).normalize();
    _vRestLocal.copy(_vRestDir).applyQuaternion(restQuatsInv[BONE_PELVIS]);

    // In pelvis local space: rest thigh points ~ (0, -1, 0).
    // Hip flexion brings thigh forward (+Z) and upward (+Y).
    const dZ = _vChildLocal.z - _vRestLocal.z;
    const dY = _vChildLocal.y - _vRestLocal.y;
    const dOut = sideSign * (_vChildLocal.x - _vRestLocal.x);
    const hipFlex = smoothstep(0.14, 1.12, dZ * 0.85 + Math.max(0, dY) * 0.55);
    const hipAbd = smoothstep(0.12, 0.88, dOut);
    const hipExt = smoothstep(0.12, 0.78, -dZ);
    const hipAdd = smoothstep(0.10, 0.65, -dOut);
    target.set(hipFlex, hipAbd, hipExt, hipAdd);
  };

  const evalKneeAndElbow = (
    thighIdx: number,
    shinIdx: number,
    uaIdx: number,
    faIdx: number,
    target: THREE.Vector4
  ) => {
    // Knee flexion: angle between thigh +Y and shin +Y relative to rest
    _vDir.copy(_vUnitY).applyQuaternion(bones[thighIdx].quaternion).normalize();
    _vChildLocal.copy(_vUnitY).applyQuaternion(bones[shinIdx].quaternion).normalize();
    const restKneeDot = _vRestDir
      .copy(_vUnitY)
      .applyQuaternion(restQuats[thighIdx])
      .dot(_vRestLocal.copy(_vUnitY).applyQuaternion(restQuats[shinIdx]));
    const curKneeDot = _vDir.dot(_vChildLocal);
    const kneeFlex = smoothstep(0.06, 1.55, Math.max(0, restKneeDot - curKneeDot));

    // Elbow flexion: angle between upper_arm +Y and forearm +Y relative to rest
    _vDir.copy(_vUnitY).applyQuaternion(bones[uaIdx].quaternion).normalize();
    _vChildLocal.copy(_vUnitY).applyQuaternion(bones[faIdx].quaternion).normalize();
    const restElbowDot = _vRestDir
      .copy(_vUnitY)
      .applyQuaternion(restQuats[uaIdx])
      .dot(_vRestLocal.copy(_vUnitY).applyQuaternion(restQuats[faIdx]));
    const curElbowDot = _vDir.dot(_vChildLocal);
    const elbowFlex = smoothstep(0.08, 1.45, Math.max(0, restElbowDot - curElbowDot));

    const kneeTwist = boneTwist01(
      bones[thighIdx].quaternion,
      restQuatsInv[thighIdx],
      bones[shinIdx].quaternion,
      restQuatsInv[shinIdx],
      restQuats[shinIdx],
      28
    );

    // Keep waist bone referenced cleanly
    const waistCheck = qWaist ? waistTwist : 0;
    target.set(kneeFlex, elbowFlex, kneeTwist, waistCheck);
  };

  evalShoulder(BONE_UPPER_ARM_L, 1, out.shoulderL);
  evalShoulder(BONE_UPPER_ARM_R, -1, out.shoulderR);
  evalHip(BONE_THIGH_L, 1, out.hipL);
  evalHip(BONE_THIGH_R, -1, out.hipR);
  evalKneeAndElbow(BONE_THIGH_L, BONE_SHIN_L, BONE_UPPER_ARM_L, BONE_FOREARM_L, out.kneeL);
  evalKneeAndElbow(BONE_THIGH_R, BONE_SHIN_R, BONE_UPPER_ARM_R, BONE_FOREARM_R, out.kneeR);
}
