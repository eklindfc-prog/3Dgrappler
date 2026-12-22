import * as THREE from 'three';

export const DQS_BONE_COUNT = 17;
/** Maximum physiological DQS-over-LBS radial volume-lift (meters) before smooth tanh saturation. */
export const DQS_MAX_LIFT_M = 0.024;
export const DQS_NORM_TRUST_LO = 0.55;
export const DQS_NORM_TRUST_HI = 0.85;

export interface RigidDualQuat {
  /** Real unit quaternion (x, y, z, w). */
  qr: THREE.Vector4;
  /** Dual quaternion (x, y, z, w), strictly orthogonal to qr. */
  qd: THREE.Vector4;
}

export interface DqsSkinResult {
  position: THREE.Vector3;
  normal: THREE.Vector3;
  lbsPosition: THREE.Vector3;
  dqsUnclampedPosition: THREE.Vector3;
  blendNorm: number;
  liftMeters: number;
}

export interface LbsSkinResult {
  position: THREE.Vector3;
  normal: THREE.Vector3;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function quatRotateVec(q: THREE.Vector4, v: THREE.Vector3): THREE.Vector3 {
  const qx = q.x;
  const qy = q.y;
  const qz = q.z;
  const qw = q.w;
  const cx = qy * v.z - qz * v.y + qw * v.x;
  const cy = qz * v.x - qx * v.z + qw * v.y;
  const cz = qx * v.y - qy * v.x + qw * v.z;
  return new THREE.Vector3(
    v.x + 2 * (qy * cz - qz * cy),
    v.y + 2 * (qz * cx - qx * cz),
    v.z + 2 * (qx * cy - qy * cx)
  );
}

export function dualQuatTransformPoint(qr: THREE.Vector4, qd: THREE.Vector4, v: THREE.Vector3): THREE.Vector3 {
  const r = quatRotateVec(qr, v);
  const tx = 2 * (qd.x * qr.w - qr.x * qd.w + (qr.y * qd.z - qr.z * qd.y));
  const ty = 2 * (qd.y * qr.w - qr.y * qd.w + (qr.z * qd.x - qr.x * qd.z));
  const tz = 2 * (qd.z * qr.w - qr.z * qd.w + (qr.x * qd.y - qr.y * qd.x));
  return r.add(new THREE.Vector3(tx, ty, tz));
}

/**
 * Extracts the exact scale-free SO(3) rigid rotation matrix from a 4x4 boneMatrix
 * (M = T * R_pose * S * R_rest^T * T_rest^-1) via 4 iterations of Higham's polar
 * decomposition R_{k+1} = 0.5 * (R_k + R_k^{-T}), removing non-uniform column scale
 * and bind-rotated shear with zero NaN/Inf risk.
 */
export function extractRigidRotationFromMat4(m: THREE.Matrix4): THREE.Matrix3 {
  const e = m.elements;
  const c0 = new THREE.Vector3(e[0], e[1], e[2]);
  const c1 = new THREE.Vector3(e[4], e[5], e[6]);
  const c2 = new THREE.Vector3(e[8], e[9], e[10]);

  const avgLen = (c0.length() + c1.length() + c2.length()) / 3;
  if (!Number.isFinite(avgLen) || avgLen < 1e-6) {
    return new THREE.Matrix3().identity();
  }
  const invAvg = 1 / avgLen;
  c0.multiplyScalar(invAvg);
  c1.multiplyScalar(invAvg);
  c2.multiplyScalar(invAvg);

  const k0 = new THREE.Vector3();
  const k1 = new THREE.Vector3();
  const k2 = new THREE.Vector3();
  for (let i = 0; i < 4; i++) {
    k0.crossVectors(c1, c2);
    k1.crossVectors(c2, c0);
    k2.crossVectors(c0, c1);
    const det = c0.dot(k0);
    if (!Number.isFinite(det) || Math.abs(det) < 1e-6) break;
    const invDet = 1 / det;
    c0.addScaledVector(k0, invDet).multiplyScalar(0.5);
    c1.addScaledVector(k1, invDet).multiplyScalar(0.5);
    c2.addScaledVector(k2, invDet).multiplyScalar(0.5);
  }

  const l0 = Math.max(c0.length(), 1e-6);
  c0.divideScalar(l0);
  c1.addScaledVector(c0, -c0.dot(c1));
  const l1 = Math.max(c1.length(), 1e-6);
  c1.divideScalar(l1);
  c2.crossVectors(c0, c1);

  const out = new THREE.Matrix3();
  // Matrix3.set takes row-major arguments
  out.set(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z);
  return out;
}

/**
 * Shepperd's 4-branch SO(3) -> unit quaternion (x, y, z, w), matching GLSL 1:1.
 */
export function mat3ToUnitQuatVec4(r: THREE.Matrix3): THREE.Vector4 {
  const e = r.elements;
  // Column-major elements: r[col][row] -> e[col * 3 + row]
  const r00 = e[0];
  const r10 = e[1];
  const r20 = e[2];
  const r01 = e[3];
  const r11 = e[4];
  const r21 = e[5];
  const r02 = e[6];
  const r12 = e[7];
  const r22 = e[8];

  const trace = r00 + r11 + r22;
  let x: number;
  let y: number;
  let z: number;
  let w: number;
  if (trace > 0) {
    const s = 2 * Math.sqrt(Math.max(1 + trace, 1e-6));
    w = 0.25 * s;
    x = (r21 - r12) / s;
    y = (r02 - r20) / s;
    z = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2 * Math.sqrt(Math.max(1 + r00 - r11 - r22, 1e-6));
    w = (r21 - r12) / s;
    x = 0.25 * s;
    y = (r01 + r10) / s;
    z = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2 * Math.sqrt(Math.max(1 + r11 - r00 - r22, 1e-6));
    w = (r02 - r20) / s;
    x = (r01 + r10) / s;
    y = 0.25 * s;
    z = (r12 + r21) / s;
  } else {
    const s = 2 * Math.sqrt(Math.max(1 + r22 - r00 - r11, 1e-6));
    w = (r10 - r01) / s;
    x = (r02 + r20) / s;
    y = (r12 + r21) / s;
    z = 0.25 * s;
  }
  const len = Math.max(Math.hypot(x, y, z, w), 1e-6);
  return new THREE.Vector4(x / len, y / len, z / len, w / len);
}

/**
 * Converts a Three.js boneMatrix into a strictly rigid, pivot-anchored Dual Quaternion
 * by extracting & removing scale first, then anchoring translation at `restPivot`.
 */
export function boneMatrixToRigidDualQuat(
  boneMatrix: THREE.Matrix4,
  restPivot: THREE.Vector3
): RigidDualQuat {
  const rot = extractRigidRotationFromMat4(boneMatrix);
  const qr = mat3ToUnitQuatVec4(rot);
  const worldPivot = restPivot.clone().applyMatrix4(boneMatrix);
  const rotPivot = quatRotateVec(qr, restPivot);
  const tx = worldPivot.x - rotPivot.x;
  const ty = worldPivot.y - rotPivot.y;
  const tz = worldPivot.z - rotPivot.z;
  const qd = new THREE.Vector4(
    0.5 * (tx * qr.w + ty * qr.z - tz * qr.y),
    0.5 * (ty * qr.w + tz * qr.x - tx * qr.z),
    0.5 * (tz * qr.w + tx * qr.y - ty * qr.x),
    0.5 * (-tx * qr.x - ty * qr.y - tz * qr.z)
  );
  return { qr, qd };
}

/**
 * Reference CPU Linear Blend Skinning (LBS) for A/B testing against DQS.
 */
export function skinVertexLbs(
  vBind: THREE.Vector3,
  nBind: THREE.Vector3,
  skinIndices: readonly [number, number, number, number],
  skinWeights: readonly [number, number, number, number],
  boneMatrices: readonly THREE.Matrix4[]
): LbsSkinResult {
  const pos = new THREE.Vector3();
  const norm = new THREE.Vector3();
  const tmp = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  for (let k = 0; k < 4; k++) {
    const w = skinWeights[k];
    if (w <= 0) continue;
    const bm = boneMatrices[skinIndices[k]];
    tmp.copy(vBind).applyMatrix4(bm);
    pos.addScaledVector(tmp, w);
    tmpN.copy(nBind).transformDirection(bm);
    norm.addScaledVector(tmpN, w);
  }
  const nLen = Math.max(norm.length(), 1e-6);
  norm.divideScalar(nLen);
  return { position: pos, normal: norm };
}

/**
 * Reference CPU Dual Quaternion Skinning matching `buildDqsGlslChunks()` 1:1:
 * - Scale extracted & removed from each boneMatrix before DQ conversion.
 * - Dominant-bone antipodal hemisphere alignment for all 4 influences.
 * - Guarded normalization `max(length(real), 1e-6)` + strict real/dual orthogonality.
 * - Scale cleanly re-applied with smooth tanh-bounded DQS volume-lift over LBS.
 */
export function skinVertexDqs(
  vBind: THREE.Vector3,
  nBind: THREE.Vector3,
  skinIndices: readonly [number, number, number, number],
  skinWeights: readonly [number, number, number, number],
  boneMatrices: readonly THREE.Matrix4[],
  restPivots: readonly THREE.Vector3[],
  palette?: readonly RigidDualQuat[]
): DqsSkinResult {
  const dqs: RigidDualQuat[] = [];
  const lbsPos = new THREE.Vector3();
  const lbsNorm = new THREE.Vector3();
  const scaledPts: THREE.Vector3[] = [];

  for (let k = 0; k < 4; k++) {
    const idx = Math.max(0, Math.min(boneMatrices.length - 1, Math.round(skinIndices[k])));
    const bm = boneMatrices[idx];
    const rp = restPivots[idx];
    dqs.push(palette?.[idx] ?? boneMatrixToRigidDualQuat(bm, rp));
    const sp = vBind.clone().applyMatrix4(bm);
    scaledPts.push(sp);
    lbsPos.addScaledVector(sp, skinWeights[k]);
    const sn = nBind.clone().transformDirection(bm);
    lbsNorm.addScaledVector(sn, skinWeights[k]);
  }

  let refIdx = 0;
  let maxW = skinWeights[0];
  for (let k = 1; k < 4; k++) {
    if (skinWeights[k] > maxW) {
      maxW = skinWeights[k];
      refIdx = k;
    }
  }
  const refQr = dqs[refIdx].qr.clone();

  const bQr = new THREE.Vector4(0, 0, 0, 0);
  const bQd = new THREE.Vector4(0, 0, 0, 0);
  for (let k = 0; k < 4; k++) {
    let qr = dqs[k].qr;
    let qd = dqs[k].qd;
    if (refQr.dot(qr) < 0) {
      qr = qr.clone().negate();
      qd = qd.clone().negate();
    }
    const w = skinWeights[k];
    bQr.addScaledVector(qr, w);
    bQd.addScaledVector(qd, w);
  }

  const blendNorm = bQr.length();
  const invNorm = 1 / Math.max(blendNorm, 1e-6);
  bQr.multiplyScalar(invNorm);
  bQd.multiplyScalar(invNorm);
  const orthoDot = bQr.dot(bQd);
  bQd.addScaledVector(bQr, -orthoDot);

  const dqsRigidPos = dualQuatTransformPoint(bQr, bQd, vBind);
  const dqsScaleDelta = new THREE.Vector3();
  for (let k = 0; k < 4; k++) {
    const w = skinWeights[k];
    if (w <= 0) continue;
    const rigidPt = dualQuatTransformPoint(dqs[k].qr, dqs[k].qd, vBind);
    dqsScaleDelta.addScaledVector(scaledPts[k].clone().sub(rigidPt), w);
  }

  const dqsUnclampedPosition = dqsRigidPos.clone().add(dqsScaleDelta);
  const dqsLift = dqsUnclampedPosition.clone().sub(lbsPos);
  const liftLen = dqsLift.length();
  const normTrust = smoothstep(DQS_NORM_TRUST_LO, DQS_NORM_TRUST_HI, blendNorm);
  const liftX = Math.min(liftLen / DQS_MAX_LIFT_M, 12);
  const e2x = Math.exp(-2 * liftX);
  const th = (1 - e2x) / (1 + e2x);
  const safeLiftScale = liftLen > 1e-6 ? ((DQS_MAX_LIFT_M * th) / liftLen) * normTrust : 0;
  const position = lbsPos.clone().addScaledVector(dqsLift, safeLiftScale);

  const dqsNorm = quatRotateVec(bQr, nBind);
  const normal = lbsNorm.clone().lerp(dqsNorm, normTrust);
  normal.divideScalar(Math.max(normal.length(), 1e-6));

  return {
    position,
    normal,
    lbsPosition: lbsPos,
    dqsUnclampedPosition,
    blendNorm,
    liftMeters: liftLen * safeLiftScale,
  };
}

/**
 * Builds GLSL vertex-shader chunks for Three.js `onBeforeCompile` that mirror
 * `skinVertexDqs()` 1:1 on the GPU, extracting & removing bone scale directly
 * from `boneMatX..W` before Dual Quaternion conversion.
 */
export function buildDqsGlslChunks(boneCount = DQS_BONE_COUNT): {
  dqsParsVertex: string;
  dqsSkinNormalVertex: string;
  dqsSkinVertex: string;
} {
  const maxIdx = boneCount - 1;
  const dqsParsVertex = `#include <skinning_pars_vertex>
#ifdef USE_SKINNING
uniform vec3 uBoneRestPos[${boneCount}];

vec3 glQuatRotateVec(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

vec3 glDualQuatTransform(vec4 qr, vec4 qd, vec3 v) {
  vec3 r = glQuatRotateVec(qr, v);
  vec3 t = 2.0 * (qd.xyz * qr.w - qr.xyz * qd.w + cross(qr.xyz, qd.xyz));
  return r + t;
}

mat3 glExtractRigidRot(mat4 m) {
  vec3 c0 = m[0].xyz;
  vec3 c1 = m[1].xyz;
  vec3 c2 = m[2].xyz;
  float avgLen = (length(c0) + length(c1) + length(c2)) * 0.33333333;
  if (avgLen < 1e-6) return mat3(1.0);
  float invAvg = 1.0 / avgLen;
  c0 *= invAvg;
  c1 *= invAvg;
  c2 *= invAvg;
  for (int i = 0; i < 4; i++) {
    vec3 k0 = cross(c1, c2);
    vec3 k1 = cross(c2, c0);
    vec3 k2 = cross(c0, c1);
    float det = dot(c0, k0);
    if (abs(det) < 1e-6) break;
    float invDet = 1.0 / det;
    c0 = 0.5 * (c0 + k0 * invDet);
    c1 = 0.5 * (c1 + k1 * invDet);
    c2 = 0.5 * (c2 + k2 * invDet);
  }
  c0 /= max(length(c0), 1e-6);
  c1 -= c0 * dot(c0, c1);
  c1 /= max(length(c1), 1e-6);
  c2 = cross(c0, c1);
  return mat3(c0, c1, c2);
}

vec4 glMat3ToQuat(mat3 r) {
  float trace = r[0][0] + r[1][1] + r[2][2];
  vec4 q;
  if (trace > 0.0) {
    float s = 2.0 * sqrt(max(1.0 + trace, 1e-6));
    q = vec4((r[1][2] - r[2][1]) / s, (r[2][0] - r[0][2]) / s, (r[0][1] - r[1][0]) / s, 0.25 * s);
  } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
    float s = 2.0 * sqrt(max(1.0 + r[0][0] - r[1][1] - r[2][2], 1e-6));
    q = vec4(0.25 * s, (r[1][0] + r[0][1]) / s, (r[2][0] + r[0][2]) / s, (r[1][2] - r[2][1]) / s);
  } else if (r[1][1] > r[2][2]) {
    float s = 2.0 * sqrt(max(1.0 + r[1][1] - r[0][0] - r[2][2], 1e-6));
    q = vec4((r[1][0] + r[0][1]) / s, 0.25 * s, (r[2][1] + r[1][2]) / s, (r[2][0] - r[0][2]) / s);
  } else {
    float s = 2.0 * sqrt(max(1.0 + r[2][2] - r[0][0] - r[1][1], 1e-6));
    q = vec4((r[2][0] + r[0][2]) / s, (r[2][1] + r[1][2]) / s, 0.25 * s, (r[0][1] - r[1][0]) / s);
  }
  return q / max(length(q), 1e-6);
}

void glMat4ToRigidDq(mat4 m, vec3 restPivot, out vec4 qr, out vec4 qd) {
  mat3 rot = glExtractRigidRot(m);
  qr = glMat3ToQuat(rot);
  vec3 worldPivot = (m * vec4(restPivot, 1.0)).xyz;
  vec3 t = worldPivot - glQuatRotateVec(qr, restPivot);
  qd = vec4(
    0.5 * ( t.x * qr.w + t.y * qr.z - t.z * qr.y),
    0.5 * ( t.y * qr.w + t.z * qr.x - t.x * qr.z),
    0.5 * ( t.z * qr.w + t.x * qr.y - t.y * qr.x),
    0.5 * (-t.x * qr.x - t.y * qr.y - t.z * qr.z)
  );
}
#endif`;

  const dqsSkinNormalVertex = `#ifdef USE_SKINNING
  int dqsIdx0 = clamp(int(skinIndex.x + 0.5), 0, ${maxIdx});
  int dqsIdx1 = clamp(int(skinIndex.y + 0.5), 0, ${maxIdx});
  int dqsIdx2 = clamp(int(skinIndex.z + 0.5), 0, ${maxIdx});
  int dqsIdx3 = clamp(int(skinIndex.w + 0.5), 0, ${maxIdx});

  vec4 dqsQr0, dqsQd0;
  vec4 dqsQr1, dqsQd1;
  vec4 dqsQr2, dqsQd2;
  vec4 dqsQr3, dqsQd3;
  glMat4ToRigidDq(boneMatX, uBoneRestPos[dqsIdx0], dqsQr0, dqsQd0);
  glMat4ToRigidDq(boneMatY, uBoneRestPos[dqsIdx1], dqsQr1, dqsQd1);
  glMat4ToRigidDq(boneMatZ, uBoneRestPos[dqsIdx2], dqsQr2, dqsQd2);
  glMat4ToRigidDq(boneMatW, uBoneRestPos[dqsIdx3], dqsQr3, dqsQd3);

  // Antipodal shortest-hemisphere alignment relative to dominant-weight bone
  vec4 dqsQrRef = dqsQr0;
  float dqsMaxW = skinWeight.x;
  if (skinWeight.y > dqsMaxW) { dqsMaxW = skinWeight.y; dqsQrRef = dqsQr1; }
  if (skinWeight.z > dqsMaxW) { dqsMaxW = skinWeight.z; dqsQrRef = dqsQr2; }
  if (skinWeight.w > dqsMaxW) { dqsQrRef = dqsQr3; }
  if (dot(dqsQrRef, dqsQr0) < 0.0) { dqsQr0 = -dqsQr0; dqsQd0 = -dqsQd0; }
  if (dot(dqsQrRef, dqsQr1) < 0.0) { dqsQr1 = -dqsQr1; dqsQd1 = -dqsQd1; }
  if (dot(dqsQrRef, dqsQr2) < 0.0) { dqsQr2 = -dqsQr2; dqsQd2 = -dqsQd2; }
  if (dot(dqsQrRef, dqsQr3) < 0.0) { dqsQr3 = -dqsQr3; dqsQd3 = -dqsQd3; }

  vec4 dqsBlendQr = dqsQr0 * skinWeight.x + dqsQr1 * skinWeight.y + dqsQr2 * skinWeight.z + dqsQr3 * skinWeight.w;
  vec4 dqsBlendQd = dqsQd0 * skinWeight.x + dqsQd1 * skinWeight.y + dqsQd2 * skinWeight.z + dqsQd3 * skinWeight.w;
  float dqsNorm = length(dqsBlendQr);
  float dqsInvNorm = 1.0 / max(dqsNorm, 1e-6);
  dqsBlendQr *= dqsInvNorm;
  dqsBlendQd *= dqsInvNorm;
  dqsBlendQd -= dqsBlendQr * dot(dqsBlendQr, dqsBlendQd);
  float dqsNormTrust = smoothstep(${DQS_NORM_TRUST_LO.toFixed(2)}, ${DQS_NORM_TRUST_HI.toFixed(2)}, dqsNorm);

  vec3 dqsBindNorm = mat3(bindMatrix) * objectNormal;
  mat3 dqsLbsRot =
    mat3(boneMatX) * skinWeight.x +
    mat3(boneMatY) * skinWeight.y +
    mat3(boneMatZ) * skinWeight.z +
    mat3(boneMatW) * skinWeight.w;
  vec3 dqsLbsNorm = dqsLbsRot * dqsBindNorm;
  vec3 dqsRotNorm = glQuatRotateVec(dqsBlendQr, dqsBindNorm);
  vec3 dqsFinalNorm = mix(dqsLbsNorm, dqsRotNorm, dqsNormTrust);
  dqsFinalNorm /= max(length(dqsFinalNorm), 1e-6);
  objectNormal = mat3(bindMatrixInverse) * dqsFinalNorm;
  #ifdef USE_TANGENT
    vec3 dqsBindTan = mat3(bindMatrix) * objectTangent;
    vec3 dqsFinalTan = mix(dqsLbsRot * dqsBindTan, glQuatRotateVec(dqsBlendQr, dqsBindTan), dqsNormTrust);
    dqsFinalTan /= max(length(dqsFinalTan), 1e-6);
    objectTangent = mat3(bindMatrixInverse) * dqsFinalTan;
  #endif
#endif`;

  const dqsSkinVertex = `#ifdef USE_SKINNING
  vec4 skinVertex = bindMatrix * vec4(transformed, 1.0);
  vec3 dqsPt0 = (boneMatX * skinVertex).xyz;
  vec3 dqsPt1 = (boneMatY * skinVertex).xyz;
  vec3 dqsPt2 = (boneMatZ * skinVertex).xyz;
  vec3 dqsPt3 = (boneMatW * skinVertex).xyz;
  vec3 dqsLbsPos = dqsPt0 * skinWeight.x + dqsPt1 * skinWeight.y + dqsPt2 * skinWeight.z + dqsPt3 * skinWeight.w;
  vec3 dqsRigidPos = glDualQuatTransform(dqsBlendQr, dqsBlendQd, skinVertex.xyz);
  vec3 dqsScaleDelta =
    (dqsPt0 - glDualQuatTransform(dqsQr0, dqsQd0, skinVertex.xyz)) * skinWeight.x +
    (dqsPt1 - glDualQuatTransform(dqsQr1, dqsQd1, skinVertex.xyz)) * skinWeight.y +
    (dqsPt2 - glDualQuatTransform(dqsQr2, dqsQd2, skinVertex.xyz)) * skinWeight.z +
    (dqsPt3 - glDualQuatTransform(dqsQr3, dqsQd3, skinVertex.xyz)) * skinWeight.w;
  vec3 dqsLift = (dqsRigidPos + dqsScaleDelta) - dqsLbsPos;
  float dqsLiftLen = length(dqsLift);
  float dqsLiftX = min(dqsLiftLen / ${DQS_MAX_LIFT_M.toFixed(4)}, 12.0);
  float dqsExp = exp(-2.0 * dqsLiftX);
  float dqsTanh = (1.0 - dqsExp) / (1.0 + dqsExp);
  float dqsLiftScale = dqsLiftLen > 1e-6 ? (${DQS_MAX_LIFT_M.toFixed(4)} * dqsTanh / dqsLiftLen) * dqsNormTrust : 0.0;
  transformed = (bindMatrixInverse * vec4(dqsLbsPos + dqsLift * dqsLiftScale, 1.0)).xyz;
#endif`;

  return { dqsParsVertex, dqsSkinNormalVertex, dqsSkinVertex };
}
