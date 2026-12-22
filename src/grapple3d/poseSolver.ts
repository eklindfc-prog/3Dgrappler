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
  const clampedTwist = smoothClampTwistS1(rawTwist, maxRad) * twistBlend;

  return new THREE.Quaternion().setFromAxisAngle(uChildTarget, clampedTwist).multiply(qBase).normalize();
}

/**
 * Smoothly clamps an axial twist angle in [-pi, pi] to [-maxRad, +maxRad].
 * Holds a flat plateau across [maxRad, plateauEnd] (no backwards unwinding during
 * deep external hip/shoulder rotation), then smoothly cosine-tapers only across the
 * narrow antipodal band [plateauEnd, pi] so S^1 stays C1-continuous with zero 180-deg snaps.
 */
function smoothClampTwistS1(angleRad: number, maxRad: number): number {
  const a = Math.abs(angleRad);
  if (a <= maxRad) return angleRad;
  // Wide ball-and-socket joints (hip/shoulder, maxRad >= 100 deg) hold a flat plateau up to 129 deg
  // so deep guard poses do not unwind backwards, then taper smoothly across [129, 180] deg.
  // Narrow hinge/ankle/spine joints taper gently across the full [maxRad, 180] deg band.
  const plateauEnd = maxRad >= (100 * Math.PI) / 180 ? Math.max(maxRad, (129 * Math.PI) / 180) : maxRad;
  if (a <= plateauEnd) return Math.sign(angleRad) * maxRad;
  const tWrap = clamp((Math.PI - a) / Math.max(1e-6, Math.PI - plateauEnd), 0, 1);
  return Math.sign(angleRad) * maxRad * tWrap;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Singularity-free anatomical ankle solver: decomposes foot orientation directly in
 * the parallel-transported shin frame into bounded axial yaw (<= 28 deg), continuous
 * plantarflexion/dorsiflexion pitch ([-78 deg, +55 deg]), and gentle inversion/eversion
 * roll (<= 16 deg). Eliminates plantarflexion gimbal-lock & 170-deg backwards foot flips.
 */
function solveAnkleFromShin(
  qSh: THREE.Quaternion,
  qShRest: THREE.Quaternion,
  qFootRest: THREE.Quaternion,
  zFootTarget: THREE.Vector3,
  ankleToHeel: THREE.Vector3,
  limitAnkleForContact: boolean
): THREE.Quaternion {
  const dSh = qSh.clone().multiply(qShRest.clone().invert()).normalize();
  const qBase = dSh.clone().multiply(qFootRest).normalize();
  const xBase = _UNIT_X.clone().applyQuaternion(qBase).normalize();
  const yBase = _UNIT_Y.clone().applyQuaternion(qBase).normalize();
  const zBase = new THREE.Vector3(0, 0, 1).applyQuaternion(qBase).normalize();

  // 1. Axial yaw around shin axis (yBase), gated smoothly to 0 under deep plantarflexion
  const zx = zFootTarget.dot(xBase);
  const zz = zFootTarget.dot(zBase);
  const zy = zFootTarget.dot(yBase);
  const horizMag = Math.hypot(zx, zz);
  const yawWeight = smoothstep(0.14, 0.48, horizMag);
  const rawYaw = horizMag > 1e-6 ? Math.atan2(zx, zz) : 0;
  const maxYawRad = (28 * Math.PI) / 180;
  const clampedYaw = smoothClampTwistS1(rawYaw, maxYawRad) * yawWeight;
  const qYaw = new THREE.Quaternion().setFromAxisAngle(yBase, clampedYaw).multiply(qBase).normalize();

  // 2. Sagittal plantarflexion / dorsiflexion pitch around yawed medial-lateral axis
  const xYaw = _UNIT_X.clone().applyQuaternion(qYaw).normalize();
  const zYaw = new THREE.Vector3(0, 0, 1).applyQuaternion(qYaw).normalize();
  const fwdProj = Math.max(0.08, zFootTarget.dot(zYaw));
  const rawPitch = Math.atan2(zy, fwdProj);
  // Contact-aware playback prioritizes clearance over following toe markers.
  const minPitch = limitAnkleForContact ? -52 : -68;
  const maxPitch = limitAnkleForContact ? 28 : 39;
  const clampedPitch = clamp(rawPitch, minPitch * Math.PI / 180, maxPitch * Math.PI / 180);
  const qPitch = new THREE.Quaternion().setFromAxisAngle(xYaw, -clampedPitch).multiply(qYaw).normalize();

  // 3. Gentle bounded inversion / eversion roll around the pitched toe axis
  const zPitched = new THREE.Vector3(0, 0, 1).applyQuaternion(qPitch).normalize();
  const yPitched = _UNIT_Y.clone().applyQuaternion(qPitch).normalize();
  const xPitched = _UNIT_X.clone().applyQuaternion(qPitch).normalize();
  const yFootRaw = reject(ankleToHeel, zFootTarget);
  const yRawLen = yFootRaw.length();
  const rollBlend = smoothstep(0.015, 0.055, yRawLen);
  let qFinal = qPitch;
  if (rollBlend > 1e-4) {
    const yWant = yFootRaw.clone().divideScalar(yRawLen);
    // Keep dorsal axis in the same hemisphere as yPitched (prevents upside-down foot roll)
    const yProjY = yWant.dot(yPitched);
    const yProjX = yWant.dot(xPitched);
    if (yProjY > 0.15) {
      const rawRoll = Math.atan2(-yProjX, yProjY);
      const clampedRoll = clamp(rawRoll, (-16 * Math.PI) / 180, (16 * Math.PI) / 180) * rollBlend;
      qFinal = new THREE.Quaternion().setFromAxisAngle(zPitched, clampedRoll).multiply(qPitch).normalize();
    }
  }
  return clampParentAxisTwistHard(qSh, qShRest, qFootRest, qFinal, 32);
}

/**
 * Final safety bound ensuring relative axial twist about parent's rest +Y axis
 * never exceeds [-maxTwistDeg, +maxTwistDeg].
 */
function clampParentAxisTwistHard(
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
  const rawAng = signedTwistRad(qTwist, parentRestAxis);
  const maxRad = (maxTwistDeg * Math.PI) / 180;
  if (Math.abs(rawAng) <= maxRad) return qWant;
  const qSwing = qRel.clone().multiply(qTwist.clone().invert()).normalize();
  const clampedAng = smoothClampTwistS1(rawAng, maxRad);
  const qTwistClamped = new THREE.Quaternion().setFromAxisAngle(parentRestAxis, clampedAng);
  const qRelClamped = qSwing.multiply(qTwistClamped).normalize();
  return dP.multiply(qRelClamped).multiply(qCRest).normalize();
}

export function solvePlayerPose(
  jm: PlayerJoints,
  meta: Record<string, SegmentMetaEntry>,
  thicknessScale = 0.92,
  { limitAnkleForContact = false } = {}
): SolvedPlayerPose {
  const out: SolvedPlayerPose = {};
  const ts = clamp(thicknessScale, 0.78, 1.22);

  const qPelvisRest = restQuatFromMeta(meta, 'pelvis');
  const qWaistRest = restQuatFromMeta(meta, 'waist');
  const qChestRest = restQuatFromMeta(meta, 'chest');
  const qNeckRest = restQuatFromMeta(meta, 'neck');
  const qHeadRest = restQuatFromMeta(meta, 'head');

  const hipMid = jm.LeftHip.clone().add(jm.RightHip).multiplyScalar(0.5);
  const yPelvis = safeUnit(jm.Core.clone().sub(hipMid));
  const xHip = safeUnit(jm.LeftHip.clone().sub(jm.RightHip), new THREE.Vector3(1, 0, 0));
  const zPelvis = safeUnit(new THREE.Vector3().crossVectors(xHip, yPelvis), new THREE.Vector3(0, 0, 1));
  const qPelvis = makeBasisQuat(yPelvis, zPelvis);

  const yChest = safeUnit(jm.Neck.clone().sub(jm.Core));
  const xSh = safeUnit(jm.LeftShoulder.clone().sub(jm.RightShoulder), new THREE.Vector3(1, 0, 0));
  const zChestRaw = safeUnit(new THREE.Vector3().crossVectors(xSh, yChest), zPelvis);

  // Continuous zero-gap spine propagation: pelvis -> waist -> chest -> neck -> head
  // Keep waist strictly aligned along hipMid -> Core (0 mm gap at both pelvis and chest)
  // while smoothly splitting axial torso twist 50/50 between pelvis and chest.
  const qWaist = transportSwingTwist(qPelvis, qPelvisRest, qWaistRest, yPelvis, zChestRaw, 45, 0.50);
  const qChest = transportSwingTwist(qWaist, qWaistRest, qChestRest, yChest, zChestRaw, 50, 1.0);
  const zChest = new THREE.Vector3(0, 0, 1).applyQuaternion(qChest).normalize();
  const twistCos = clamp(zPelvis.dot(zChest), -1, 1);
  const twistSinSq = 1 - twistCos * twistCos;
  const waistTwistBoost = 1 + 0.085 * Math.min(1, twistSinSq);

  const yNeck = safeUnit(jm.Head.clone().sub(jm.Neck));
  const qNeck = transportSwingTwist(qChest, qChestRest, qNeckRest, yNeck, zChest, 48, 1.0);
  const qHead = transportSwingTwist(qNeck, qNeckRest, qHeadRest, yNeck, zChest, 38, 1.0);

  const waistLen = jm.Core.distanceTo(hipMid);
  const waistPos = hipMid.clone();

  out.pelvis = {
    position: hipMid.clone(),
    quaternion: qPelvis,
    scale: new THREE.Vector3(clamp(jm.LeftHip.distanceTo(jm.RightHip) / 0.228, 0.88, 1.12) * ts, 1.0, ts),
  };
  out.waist = {
    position: waistPos,
    quaternion: qWaist,
    scale: new THREE.Vector3(ts * waistTwistBoost, clamp(waistLen / meta.waist.restLength, 0.75, 1.32), ts * waistTwistBoost),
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

  const sides: Array<['Left' | 'Right', 'L' | 'R']> = [['Left', 'L'], ['Right', 'R']];

  const chRestPos = meta.chest.restPosition;
  for (const [side, tag] of sides) {
    const Sraw = jm[`${side}Shoulder` as JointName];
    const uaRestPos = meta[`upper_arm_${tag}`].restPosition;
    const shSocket = new THREE.Vector3(
      (uaRestPos[0] - chRestPos[0]) * out.chest.scale.x,
      (uaRestPos[1] - chRestPos[1]) * out.chest.scale.y,
      (uaRestPos[2] - chRestPos[2]) * out.chest.scale.z
    )
      .applyQuaternion(out.chest.quaternion)
      .add(out.chest.position);
    // Anchor shoulder 70% toward chest socket to eliminate 45-60mm armpit rips while keeping arm->elbow gap 0mm
    const S = Sraw.clone().lerp(shSocket, 0.70);
    const E = jm[`${side}Elbow` as JointName];
    const W = jm[`${side}Wrist` as JointName];
    const H = jm[`${side}Hand` as JointName];
    const F = jm[`${side}Fingers` as JointName];

    const vUa = E.clone().sub(S); const uUa = safeUnit(vUa);
    const vFa = W.clone().sub(E); const uFa = safeUnit(vFa);
    const bendArm = reject(uFa, uUa);
    const bendMag = bendArm.length();

    const vWh = H.clone().sub(W); const uWhRaw = safeUnit(vWh, uFa);
    // Cap physiological wrist flexion/extension cone at 58 deg so extreme raw frames
    // cannot fold or side-break the hand through the forearm and spike wrist vertices.
    const maxWristBendRad = (58 * Math.PI) / 180;
    const wristAng = Math.acos(clamp(uFa.dot(uWhRaw), -1, 1));
    let uWh = uWhRaw;
    if (wristAng > maxWristBendRad) {
      const wPerp = reject(uWhRaw, uFa);
      if (wPerp.lengthSq() > 1e-10) {
        wPerp.normalize();
        uWh = uFa
          .clone()
          .multiplyScalar(Math.cos(maxWristBendRad))
          .addScaledVector(wPerp, Math.sin(maxWristBendRad))
          .normalize();
      } else {
        uWh = uFa.clone();
      }
    }

    const palmFallback = bendMag > 0.05 ? safeUnit(bendArm) : zChest.clone();
    const palmPerp = reject(F.clone().sub(H), uWh);
    const palmLen = palmPerp.length();
    // Smooth vector regularization: vanishes continuously as |palmPerp| -> 0 without sign flips
    const fallbackWeight = (1 - smoothstep(0.006, 0.032, palmLen)) * 0.024;
    const zPalm = safeUnit(palmPerp.clone().addScaledVector(palmFallback, fallbackWeight), palmFallback);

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
    const qHand = transportSwingTwist(qFa, qFaRest, qHandRest, uWh, zPalm, 68, 1.0);

    // Finger curl changes reach, never the size of the hand.
    const hs = 1;
    out[`upper_arm_${tag}`] = {
      position: S.clone(),
      quaternion: qUa,
      scale: new THREE.Vector3(ts, clamp(vUa.length() / meta[`upper_arm_${tag}`].restLength, 0.45, 1.75), ts),
    };
    out[`forearm_${tag}`] = {
      position: E.clone(),
      quaternion: qFa,
      scale: new THREE.Vector3(ts, clamp(vFa.length() / meta[`forearm_${tag}`].restLength, 0.45, 1.75), ts),
    };
    out[`hand_${tag}`] = {
      position: W.clone(),
      quaternion: qHand,
      scale: new THREE.Vector3(hs, hs, hs),
    };
  }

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
    const qTh = transportSwingTwist(qPelvis, qPelvisRest, qThRest, uTh, zLeg, 114, 1.0);
    // Hinge knee: keep |axialTwist| <= 20° (safely inside ±25° anatomical limit)
    const qSh = transportSwingTwist(qTh, qThRest, qShRest, uSh, zShHint, 20, 0.55);
    // Singularity-free anatomical ankle: bounded yaw + plantar/dorsiflexion + gentle roll
    const qFoot = solveAnkleFromShin(qSh, qShRest, qFootRest, zFoot, A.clone().sub(Heel), limitAnkleForContact);

    // Toe markers are displaced by contact, but the foot stays rigid.
    const fs = 1;
    out[`thigh_${tag}`] = {
      position: Hip.clone(),
      quaternion: qTh,
      scale: new THREE.Vector3(ts, clamp(vTh.length() / meta[`thigh_${tag}`].restLength, 0.45, 1.75), ts),
    };
    out[`shin_${tag}`] = {
      position: K.clone(),
      quaternion: qSh,
      scale: new THREE.Vector3(ts, clamp(vSh.length() / meta[`shin_${tag}`].restLength, 0.45, 1.75), ts),
    };
    out[`foot_${tag}`] = {
      position: A.clone(),
      quaternion: qFoot,
      scale: new THREE.Vector3(fs, fs, fs),
    };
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

function preserveTwoBoneLimbArc(
  root: THREE.Vector3,
  mid: THREE.Vector3,
  end: THREE.Vector3,
  len1: number,
  len2: number
): void {
  const d = end.clone().sub(root);
  const dist = d.length();
  if (dist < 1e-6 || len1 < 1e-5 || len2 < 1e-5) return;
  const u = d.clone().divideScalar(dist);
  let l1 = len1;
  let l2 = len2;
  const sum = l1 + l2;
  if (dist > sum - 1e-4) {
    const sc = (dist + 1e-4) / Math.max(1e-6, sum);
    l1 *= sc;
    l2 *= sc;
  }
  const minReach = Math.abs(l1 - l2) + 1e-4;
  if (dist < minReach) return;

  // In a folded arm the elbow can project beyond the wrist or behind
  // the shoulder. Clamping to the span causes a jump at the keyframe.
  const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist);
  const h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  const perp = reject(mid.clone().sub(root), u);
  if (perp.lengthSq() < 1e-10) return;
  perp.normalize();
  mid.copy(root).addScaledVector(u, a).addScaledVector(perp, h);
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
    if (t > 1e-5 && t < 1 - 1e-5) {
      const f1 = frames[i1][p];
      const f2 = frames[i2][p];
      for (const s of ['Left', 'Right'] as const) {
        const shK = `${s}Shoulder` as JointName;
        const elK = `${s}Elbow` as JointName;
        const wrK = `${s}Wrist` as JointName;
        const lUa = (1 - t) * f1[shK].distanceTo(f1[elK]) + t * f2[shK].distanceTo(f2[elK]);
        const lFa = (1 - t) * f1[elK].distanceTo(f1[wrK]) + t * f2[elK].distanceTo(f2[wrK]);
        preserveTwoBoneLimbArc(jm[shK], jm[elK], jm[wrK], lUa, lFa);

        const hpK = `${s}Hip` as JointName;
        const knK = `${s}Knee` as JointName;
        const anK = `${s}Ankle` as JointName;
        const lTh = (1 - t) * f1[hpK].distanceTo(f1[knK]) + t * f2[hpK].distanceTo(f2[knK]);
        const lSh = (1 - t) * f1[knK].distanceTo(f1[anK]) + t * f2[knK].distanceTo(f2[anK]);
        const curTh = jm[hpK].distanceTo(jm[knK]);
        const curSh = jm[knK].distanceTo(jm[anK]);
        const legRatio = Math.min(curTh / Math.max(1e-5, lTh), curSh / Math.max(1e-5, lSh));
        const legArcW = 0.65 * (1 - smoothstep(0.76, 0.92, legRatio));
        if (legArcW > 1e-4) {
          const prevKnee = jm[knK].clone();
          preserveTwoBoneLimbArc(jm[hpK], jm[knK], jm[anK], lTh, lSh);
          jm[knK].lerpVectors(prevKnee, jm[knK], legArcW);
        }
      }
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
