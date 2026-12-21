import * as THREE from 'three';
import { DecodedFrame, JOINT_NAMES, JointName, PlayerJoints } from './decoder';

export interface SegmentMetaEntry {
  restPosition: [number, number, number];
  restQuaternionXYZW: [number, number, number, number];
  restLength: number;
  scaleMode: 'fixed' | 'lengthY' | 'uniform';
  triangles: number;
  localBoundsMin: [number, number, number];
  localBoundsMax: [number, number, number];
}

export interface SegmentMetaFile {
  source: string;
  coordinateSystem: string;
  materials: string[];
  segments: Record<string, SegmentMetaEntry>;
}

export interface SegmentTransform {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
}

export type SolvedPlayerPose = Record<string, SegmentTransform>;

const _tmpM = new THREE.Matrix4();
const _UNIT_Y = new THREE.Vector3(0, 1, 0);
const _UNIT_X = new THREE.Vector3(1, 0, 0);

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function safeUnit(v: THREE.Vector3, fallback = new THREE.Vector3(0, 1, 0)): THREE.Vector3 {
  const len = v.length();
  return len > 1e-8 ? v.clone().divideScalar(len) : fallback.clone();
}

function reject(v: THREE.Vector3, ontoUnit: THREE.Vector3): THREE.Vector3 {
  return v.clone().addScaledVector(ontoUnit, -v.dot(ontoUnit));
}

function makeBasisQuat(yAxis: THREE.Vector3, zHint: THREE.Vector3): THREE.Quaternion {
  const Y = safeUnit(yAxis);
  let Z = reject(zHint, Y);
  if (Z.lengthSq() < 1e-10) {
    const fb = Math.abs(Y.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
    Z = reject(fb, Y);
  }
  Z.normalize();
  const X = new THREE.Vector3().crossVectors(Y, Z).normalize();
  _tmpM.makeBasis(X, Y, Z);
  return new THREE.Quaternion().setFromRotationMatrix(_tmpM);
}

function restQuatFromMeta(meta: Record<string, SegmentMetaEntry>, name: string): THREE.Quaternion {
  const entry = meta[name];
  if (!entry) return new THREE.Quaternion();
  const [x, y, z, w] = entry.restQuaternionXYZW;
  return new THREE.Quaternion(x, y, z, w).normalize();
}

function swingAlign(
  fromUnit: THREE.Vector3,
  toUnit: THREE.Vector3,
  fallbackPerp: THREE.Vector3
): THREE.Quaternion {
  const d = clamp(fromUnit.dot(toUnit), -1, 1);
  if (d > 0.999999) return new THREE.Quaternion();
  if (d < -0.999999) {
    let ax = reject(fallbackPerp, fromUnit);
    if (ax.lengthSq() < 1e-8) {
      const fb = Math.abs(fromUnit.x) < 0.9 ? _UNIT_X : new THREE.Vector3(0, 0, 1);
      ax = reject(fb, fromUnit);
    }
    ax.normalize();
    return new THREE.Quaternion().setFromAxisAngle(ax, Math.PI);
  }
  return new THREE.Quaternion().setFromUnitVectors(fromUnit, toUnit);
}

/**
 * Signed twist angle (radians in [-PI, PI]) of relative quaternion `qRel`
 * decomposed around unit axis `axis`.
 */
function signedTwistRad(qRel: THREE.Quaternion, axis: THREE.Vector3): number {
  const proj = qRel.x * axis.x + qRel.y * axis.y + qRel.z * axis.z;
  const len = Math.hypot(proj, qRel.w);
  if (len < 1e-8) return 0;
  let ang = 2 * Math.atan2(proj, qRel.w);
  if (ang > Math.PI) ang -= 2 * Math.PI;
  if (ang < -Math.PI) ang += 2 * Math.PI;
  return ang;
}

/**
 * Parallel-transport / swing-twist propagation from parent bone to child bone.
 * Preserves exact bind-pose local frame offsets (restQuat) with zero 180-deg
 * up-vector flips and strictly bounds relative axial twist to [-maxTwistDeg, +maxTwistDeg].
 */
function transportSwingTwist(
  qP: THREE.Quaternion,
  qPRest: THREE.Quaternion,
  qCRest: THREE.Quaternion,
  uChildTarget: THREE.Vector3,
  zTargetHint: THREE.Vector3 | null,
  maxTwistDeg: number,
  twistBlend = 1.0
): THREE.Quaternion {
  const dP = qP.clone().multiply(qPRest.clone().invert()).normalize();
  const qTrans = dP.clone().multiply(qCRest).normalize();
  const uTrans = _UNIT_Y.clone().applyQuaternion(qTrans).normalize();
  const pX = _UNIT_X.clone().applyQuaternion(qP);
  const qSwing = swingAlign(uTrans, uChildTarget, pX);
  const qBase = qSwing.multiply(qTrans).normalize();

  if (maxTwistDeg <= 0 || !zTargetHint || twistBlend <= 1e-4) {
    return qBase;
  }

  const qWant = makeBasisQuat(uChildTarget, zTargetHint);
  const dWant = qWant.clone().multiply(qCRest.clone().invert()).normalize();
  const qRel = dP.clone().invert().multiply(dWant).normalize();
  const restAxis = _UNIT_Y.clone().applyQuaternion(qCRest).normalize();
  const rawTwist = signedTwistRad(qRel, restAxis);
  const maxRad = (maxTwistDeg * Math.PI) / 180;
  // Continuous on S^1 (no 2*maxRad snap across +-180 deg) and exact 1:1 inside [-maxRad, +maxRad]
  const scaled = rawTwist * twistBlend;
  let clampedTwist: number;
  if (Math.abs(scaled) <= maxRad) {
    clampedTwist = scaled;
  } else {
    const tWrap = (Math.PI - Math.abs(scaled)) / Math.max(1e-6, Math.PI - maxRad);
    clampedTwist = Math.sign(scaled) * maxRad * clamp(tWrap, 0, 1);
  }

  return new THREE.Quaternion().setFromAxisAngle(uChildTarget, clampedTwist).multiply(qBase).normalize();
}

/**
 * Clamps the relative axial twist (around parent's rest +Y axis) of a desired
 * child orientation `qWant` (used for shin->foot ankle twist bounds without
 * distorting natural plantarflexion/dorsiflexion swing).
 */
function clampParentAxisTwist(
  qP: THREE.Quaternion,
  qPRest: THREE.Quaternion,
  qCRest: THREE.Quaternion,
  qWant: THREE.Quaternion,
  maxTwistDeg: number
): THREE.Quaternion {
  const dP = qP.clone().multiply(qPRest.clone().invert()).normalize();
  const dC = qWant.clone().multiply(qCRest.clone().invert()).normalize();
  const qRel = dP.clone().invert().multiply(dC).normalize();
  const parentRestAxis = _UNIT_Y.clone().applyQuaternion(qPRest).normalize();

  const proj = qRel.x * parentRestAxis.x + qRel.y * parentRestAxis.y + qRel.z * parentRestAxis.z;
  const tLen = Math.hypot(proj, qRel.w);
  let qTwist: THREE.Quaternion;
  if (tLen < 1e-8) {
    qTwist = new THREE.Quaternion();
  } else {
    qTwist = new THREE.Quaternion(
      (parentRestAxis.x * proj) / tLen,
      (parentRestAxis.y * proj) / tLen,
      (parentRestAxis.z * proj) / tLen,
      qRel.w / tLen
    );
  }
  const qSwing = qRel.clone().multiply(qTwist.clone().invert()).normalize();

  const rawAng = signedTwistRad(qTwist, parentRestAxis);
  const maxRad = (maxTwistDeg * Math.PI) / 180;
  let clampedAng: number;
  if (Math.abs(rawAng) <= maxRad) {
    clampedAng = rawAng;
  } else {
    const tWrap = (Math.PI - Math.abs(rawAng)) / Math.max(1e-6, Math.PI - maxRad);
    clampedAng = Math.sign(rawAng) * maxRad * clamp(tWrap, 0, 1);
  }
  const qTwistClamped = new THREE.Quaternion().setFromAxisAngle(parentRestAxis, clampedAng);

  const qRelClamped = qSwing.multiply(qTwistClamped).normalize();
  return dP.multiply(qRelClamped).multiply(qCRest).normalize();
}

export function solvePlayerPose(
  jm: PlayerJoints,
  meta: Record<string, SegmentMetaEntry>,
  thicknessScale = 0.92,
  oppJm?: PlayerJoints | null
): SolvedPlayerPose {
  const out: SolvedPlayerPose = {};
  const ts = clamp(thicknessScale, 0.78, 1.22);

  const hipMid = jm.LeftHip.clone().add(jm.RightHip).multiplyScalar(0.5);
  const yPelvis = safeUnit(jm.Core.clone().sub(hipMid));
  const xHip = safeUnit(jm.LeftHip.clone().sub(jm.RightHip), new THREE.Vector3(1, 0, 0));
  const zPelvis = safeUnit(new THREE.Vector3().crossVectors(xHip, yPelvis), new THREE.Vector3(0, 0, 1));
  const qPelvis = makeBasisQuat(yPelvis, zPelvis);

  const yChest = safeUnit(jm.Neck.clone().sub(jm.Core));
  const xSh = safeUnit(jm.LeftShoulder.clone().sub(jm.RightShoulder), new THREE.Vector3(1, 0, 0));
  const zChest = safeUnit(new THREE.Vector3().crossVectors(xSh, yChest), zPelvis);
  const qChest = makeBasisQuat(yChest, zChest);

  // Smooth 50/50 waist twist blend + mild twist-volume compensation prevents pinching in deep axial twists
  const zWaist = safeUnit(zPelvis.clone().add(zChest), zPelvis);
  const qWaist = makeBasisQuat(yPelvis, zWaist);
  const twistCos = clamp(zPelvis.dot(zChest), -1, 1);
  const twistSinSq = 1 - twistCos * twistCos;
  const waistTwistBoost = 1 + 0.085 * Math.min(1, twistSinSq);

  const sides: Array<['Left' | 'Right', 'L' | 'R']> = [['Left', 'L'], ['Right', 'R']];
  const qPelvisRest = restQuatFromMeta(meta, 'pelvis');
  const qChestRest = restQuatFromMeta(meta, 'chest');
  const qNeckRest = restQuatFromMeta(meta, 'neck');
  const qHeadRest = restQuatFromMeta(meta, 'head');

  // Natural cervical coupling: split bounded gaze turn smoothly across neck (<=18°) and head (<=32°)
  const yNeck = safeUnit(jm.Head.clone().sub(jm.Neck));
  const zChestPerp = safeUnit(reject(zChest, yNeck), zChest);
  let zHeadHint = zChestPerp.clone();
  if (oppJm) {
    const oppTarget = oppJm.Head.clone().multiplyScalar(0.55).addScaledVector(oppJm.Core, 0.45);
    const toOpp = oppTarget.sub(jm.Head);
    const oppDist = toOpp.length();
    const gazePerp = reject(toOpp, yNeck);
    const gazeLen = gazePerp.length();
    if (gazeLen > 1e-4) {
      const gazeUnit = gazePerp.divideScalar(gazeLen);
      const fwdDot = gazeUnit.dot(zChestPerp);
      // Gate smoothly by distance, non-vertical separation, and front/side hemisphere (zero ±180° flips)
      const wDist = smoothstep01(0.10, 0.30, oppDist);
      const wPerp = smoothstep01(0.06, 0.22, gazeLen);
      const wHemisphere = smoothstep01(-0.22, 0.38, fwdDot);
      const gazeWeight = wDist * wPerp * wHemisphere * 0.72;
      if (gazeWeight > 1e-4) {
        zHeadHint = safeUnit(
          zChestPerp.clone().multiplyScalar(1 - gazeWeight).addScaledVector(gazeUnit, gazeWeight),
          zChestPerp
        );
      }
    }
  }
  const qNeck = transportSwingTwist(qChest, qChestRest, qNeckRest, yNeck, zHeadHint, 18, 0.40);
  const qHead = transportSwingTwist(qNeck, qNeckRest, qHeadRest, yNeck, zHeadHint, 32, 0.85);

  out.pelvis = {
    position: hipMid.clone(),
    quaternion: qPelvis,
    scale: new THREE.Vector3(clamp(jm.LeftHip.distanceTo(jm.RightHip) / 0.228, 0.88, 1.12) * ts, 1.0, ts),
  };
  out.waist = {
    position: hipMid.clone(),
    quaternion: qWaist,
    scale: new THREE.Vector3(ts * waistTwistBoost, clamp(jm.Core.distanceTo(hipMid) / meta.waist.restLength, 0.75, 1.32), ts * waistTwistBoost),
  };
  out.chest = {
    position: jm.Core.clone(),
    quaternion: qChest,
    scale: new THREE.Vector3(
      clamp(jm.LeftShoulder.distanceTo(jm.RightShoulder) / 0.336, 0.88, 1.12) * ts,
      clamp(jm.Neck.distanceTo(jm.Core) / meta.chest.restLength, 0.75, 1.32),
      ts
    ),
  };
  out.neck = {
    position: jm.Neck.clone(),
    quaternion: qNeck,
    scale: new THREE.Vector3(ts, clamp(jm.Head.distanceTo(jm.Neck) / meta.neck.restLength, 0.82, 1.22), ts),
  };
  out.head = {
    position: jm.Head.clone(),
    quaternion: qHead,
    scale: new THREE.Vector3(1, 1, 1),
  };

  for (const [side, tag] of sides) {
    const S = jm[`${side}Shoulder` as JointName];
    const E = jm[`${side}Elbow` as JointName];
    const W = jm[`${side}Wrist` as JointName];
    const H = jm[`${side}Hand` as JointName];
    const F = jm[`${side}Fingers` as JointName];

    const vUa = E.clone().sub(S); const uUa = safeUnit(vUa);
    const vFa = W.clone().sub(E); const uFa = safeUnit(vFa);
    const bendArm = reject(uFa, uUa);
    const bendMag = bendArm.length();

    const vWh = H.clone().sub(W); const uWh = safeUnit(vWh, uFa);
    const palmPerp = reject(F.clone().sub(H), uWh);
    const palmMag = palmPerp.length();
    const zPalmFallback = bendMag > 0.05 ? safeUnit(bendArm) : safeUnit(reject(zChest, uWh), zChest);
    let zPalm: THREE.Vector3;
    if (palmMag > 1e-5) {
      const pUnit = palmPerp.clone().divideScalar(palmMag);
      const wPalm = smoothstep01(0.008, 0.045, palmMag);
      const fbAligned = pUnit.dot(zPalmFallback) < -0.85 ? zPalmFallback.clone().negate() : zPalmFallback;
      zPalm = safeUnit(pUnit.multiplyScalar(wPalm).addScaledVector(fbAligned, 1 - wPalm), zPalmFallback);
    } else {
      zPalm = zPalmFallback;
    }

    let hintArm = reject(zPalm, uUa);
    if (hintArm.length() < 0.15) hintArm = reject(zChest, uUa);
    hintArm = safeUnit(hintArm, zChest);

    let zUa: THREE.Vector3;
    if (bendMag < 0.25) {
      const bDir = bendMag > 1e-4 ? safeUnit(bendArm) : hintArm.clone();
      if (bDir.dot(hintArm) < 0 && bendMag < 0.12) bDir.negate();
      const t = clamp((bendMag - 0.08) / 0.17, 0, 1);
      zUa = safeUnit(bDir.multiplyScalar(t).addScaledVector(hintArm, 1 - t), hintArm);
    } else {
      zUa = safeUnit(bendArm);
    }

    const qUaRest = restQuatFromMeta(meta, `upper_arm_${tag}`);
    const qFaRest = restQuatFromMeta(meta, `forearm_${tag}`);
    const qHandRest = restQuatFromMeta(meta, `hand_${tag}`);

    // Parallel-transport chain: chest -> upper_arm -> forearm -> hand
    const qUa = transportSwingTwist(qChest, qChestRest, qUaRest, uUa, zUa, 120, 1.0);
    const zFaRaw = reject(zPalm, uFa);
    const zFaHint = zFaRaw.length() > 0.10 ? safeUnit(zFaRaw) : null;
    // Hinge elbow: keep |axialTwist| <= 20° (safely inside ±25° anatomical limit)
    const qFa = transportSwingTwist(qUa, qUaRest, qFaRest, uFa, zFaHint, 20, 0.55);
    // Pronation/supination wrist: keep |axialTwist| <= 68° (safely inside ±75° anatomical limit)
    const qHand = transportSwingTwist(qFa, qFaRest, qHandRest, uWh, zPalm, 68, 0.94);

    // Subtle cross-sectional volume preservation in deep elbow flexion & shoulder elevation (Y length untouched)
    const elbowFlex = clamp(1 - uUa.dot(uFa), 0, 2);
    const shoulderElev = clamp(uUa.dot(yChest) + 0.93, 0, 1.9);
    const armVolBoost = 1 + 0.052 * smoothstep01(0.35, 1.55, elbowFlex);
    const upperArmVolBoost =
      armVolBoost * (1 + 0.036 * smoothstep01(0.30, 1.38, shoulderElev));

    const hs = clamp(F.distanceTo(W) / meta[`hand_${tag}`].restLength, 0.88, 1.08);
    out[`upper_arm_${tag}`] = {
      position: S.clone(),
      quaternion: qUa,
      scale: new THREE.Vector3(ts * upperArmVolBoost, clamp(vUa.length() / meta[`upper_arm_${tag}`].restLength, 0.45, 1.75), ts * upperArmVolBoost),
    };
    out[`forearm_${tag}`] = {
      position: E.clone(),
      quaternion: qFa,
      scale: new THREE.Vector3(ts * armVolBoost, clamp(vFa.length() / meta[`forearm_${tag}`].restLength, 0.45, 1.75), ts * armVolBoost),
    };
    out[`hand_${tag}`] = {
      position: W.clone(),
      quaternion: qHand,
      scale: new THREE.Vector3(hs, hs, hs),
    };
  }

  let maxHipFlex01 = 0;
  for (const [side, tag] of sides) {
    const Hip = jm[`${side}Hip` as JointName];
    const K = jm[`${side}Knee` as JointName];
    const A = jm[`${side}Ankle` as JointName];
    const Heel = jm[`${side}Heel` as JointName];
    const Toe = jm[`${side}Toe` as JointName];

    const vTh = K.clone().sub(Hip); const uTh = safeUnit(vTh);
    const vSh = A.clone().sub(K);   const uSh = safeUnit(vSh);

    const zFoot = safeUnit(Toe.clone().sub(Heel), zPelvis);
    const fhRaw = reject(zFoot, uTh);
    const fh = fhRaw.length() > 0.15 ? safeUnit(fhRaw) : safeUnit(reject(zPelvis, uTh), zPelvis);

    const backKnee = reject(uSh, uTh);
    const bendMag = backKnee.length();
    let zLeg: THREE.Vector3;
    if (bendMag < 0.25) {
      const kFwd = bendMag > 1e-4 ? safeUnit(backKnee.clone().negate()) : fh.clone();
      if (kFwd.dot(fh) < 0) zLeg = fh.clone();
      else {
        const t = clamp((bendMag - 0.08) / 0.17, 0, 1);
        zLeg = safeUnit(kFwd.multiplyScalar(t).addScaledVector(fh, 1 - t), fh);
      }
    } else {
      zLeg = safeUnit(backKnee.clone().negate());
    }

    const fhsRaw = reject(zFoot, uSh);
    const zShHint = fhsRaw.length() > 0.15
      ? safeUnit(zLeg.clone().multiplyScalar(0.65).addScaledVector(safeUnit(fhsRaw), 0.35), zLeg)
      : zLeg.clone();

    const qThRest = restQuatFromMeta(meta, `thigh_${tag}`);
    const qShRest = restQuatFromMeta(meta, `shin_${tag}`);
    const qFootRest = restQuatFromMeta(meta, `foot_${tag}`);

    // Parallel-transport chain: pelvis -> thigh -> shin -> foot
    const qTh = transportSwingTwist(qPelvis, qPelvisRest, qThRest, uTh, zLeg, 108, 1.0);
    // Hinge knee: keep |axialTwist| <= 20° (safely inside ±25° anatomical limit)
    const qSh = transportSwingTwist(qTh, qThRest, qShRest, uSh, zShHint, 20, 0.55);

    const yFootRaw = reject(A.clone().sub(Heel), zFoot);
    const yFoot = yFootRaw.length() > 0.01 ? safeUnit(yFootRaw) : safeUnit(uSh.clone().negate());
    const qFootWant = makeBasisQuat(yFoot, zFoot);
    // Ankle twist clamp about shin rest +Y axis: |axialTwist| <= 30° (safely inside ±35°)
    const qFoot = clampParentAxisTwist(qSh, qShRest, qFootRest, qFootWant, 30);

    // Subtle cross-sectional volume preservation in deep knee & hip flexion (Y length strictly untouched)
    const kneeFlex = clamp(1 - uTh.dot(uSh), 0, 2);
    const hipFlexRaw = clamp(uTh.dot(zPelvis) + Math.max(0, uTh.dot(yPelvis) + 0.95) * 0.5, 0, 1.6);
    const hipFlex01 = smoothstep01(0.24, 1.15, hipFlexRaw);
    if (hipFlex01 > maxHipFlex01) maxHipFlex01 = hipFlex01;
    const legVolBoost = 1 + 0.052 * smoothstep01(0.35, 1.55, kneeFlex);
    const thighVolBoost = legVolBoost * (1 + 0.040 * hipFlex01);

    const fs = clamp(Toe.distanceTo(Heel) / meta[`foot_${tag}`].restLength, 0.85, 1.12);
    out[`thigh_${tag}`] = {
      position: Hip.clone(),
      quaternion: qTh,
      scale: new THREE.Vector3(ts * thighVolBoost, clamp(vTh.length() / meta[`thigh_${tag}`].restLength, 0.45, 1.75), ts * thighVolBoost),
    };
    out[`shin_${tag}`] = {
      position: K.clone(),
      quaternion: qSh,
      scale: new THREE.Vector3(ts * legVolBoost, clamp(vSh.length() / meta[`shin_${tag}`].restLength, 0.45, 1.75), ts * legVolBoost),
    };
    out[`foot_${tag}`] = {
      position: A.clone(),
      quaternion: qFoot,
      scale: new THREE.Vector3(fs, fs, fs),
    };
  }

  // Stabilize anterior-posterior pelvis volume during deep guard / hip tuck flexion
  if (maxHipFlex01 > 1e-4) {
    out.pelvis.scale.z = ts * (1 + 0.032 * maxHipFlex01);
  }

  return out;
}

function catmullRomVec3(p0: THREE.Vector3, p1: THREE.Vector3, p2: THREE.Vector3, p3: THREE.Vector3, t: number): THREE.Vector3 {
  const t2 = t * t;
  const t3 = t2 * t;
  return new THREE.Vector3(
    0.5 * (2 * p1.x + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
    0.5 * (2 * p1.y + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
    0.5 * (2 * p1.z + (-p0.z + p2.z) * t + (2 * p0.z - 5 * p1.z + 4 * p2.z - p3.z) * t2 + (-p0.z + 3 * p1.z - 3 * p2.z + p3.z) * t3)
  );
}

export function interpolateFramesCatmullRom(frames: DecodedFrame[], floatIndex: number): DecodedFrame {
  if (frames.length <= 1) return frames[0];
  const clamped = clamp(floatIndex, 0, frames.length - 1);
  const i1 = Math.min(Math.floor(clamped), frames.length - 2);
  const i0 = Math.max(0, i1 - 1);
  const i2 = i1 + 1;
  const i3 = Math.min(frames.length - 1, i1 + 2);
  const t = clamped - i1;

  const outPlayers: PlayerJoints[] = [];
  for (let p = 0; p < 2; p++) {
    const jm = {} as PlayerJoints;
    for (const name of JOINT_NAMES) {
      jm[name] = catmullRomVec3(frames[i0][p][name], frames[i1][p][name], frames[i2][p][name], frames[i3][p][name], t);
    }
    outPlayers.push(jm);
  }
  return [outPlayers[0], outPlayers[1]];
}

export function computeFrameCentroid(frame: DecodedFrame): THREE.Vector3 {
  const acc = new THREE.Vector3();
  const keys: JointName[] = ['Core', 'LeftHip', 'RightHip', 'Neck'];
  for (let p = 0; p < 2; p++) {
    for (const k of keys) acc.add(frame[p][k]);
  }
  return acc.divideScalar(8);
}
