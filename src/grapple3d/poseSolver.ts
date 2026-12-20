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

export function solvePlayerPose(
  jm: PlayerJoints,
  meta: Record<string, SegmentMetaEntry>,
  thicknessScale = 0.92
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

  // Smooth 50/50 waist twist blend prevents hard torso steps in deep spinal twists
  const zWaist = safeUnit(zPelvis.clone().add(zChest), zPelvis);
  const qWaist = makeBasisQuat(yPelvis, zWaist);

  const yNeck = safeUnit(jm.Head.clone().sub(jm.Neck));
  const qNeck = makeBasisQuat(yNeck, zChest);
  const qHead = makeBasisQuat(yNeck, zChest);

  out.pelvis = {
    position: hipMid.clone(),
    quaternion: qPelvis,
    scale: new THREE.Vector3(clamp(jm.LeftHip.distanceTo(jm.RightHip) / 0.228, 0.88, 1.12) * ts, 1.0, ts),
  };
  out.waist = {
    position: hipMid.clone(),
    quaternion: qWaist,
    scale: new THREE.Vector3(ts, clamp(jm.Core.distanceTo(hipMid) / meta.waist.restLength, 0.80, 1.25), ts),
  };
  out.chest = {
    position: jm.Core.clone(),
    quaternion: qChest,
    scale: new THREE.Vector3(
      clamp(jm.LeftShoulder.distanceTo(jm.RightShoulder) / 0.336, 0.88, 1.12) * ts,
      clamp(jm.Neck.distanceTo(jm.Core) / meta.chest.restLength, 0.80, 1.25),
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
    const zPalm = palmPerp.length() > 0.01
      ? safeUnit(palmPerp)
      : (bendMag > 0.05 ? safeUnit(bendArm) : zChest.clone());

    const hs = clamp(F.distanceTo(W) / meta[`hand_${tag}`].restLength, 0.88, 1.08);
    out[`hand_${tag}`] = { position: W.clone(), quaternion: makeBasisQuat(uWh, zPalm), scale: new THREE.Vector3(hs, hs, hs) };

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
    out[`upper_arm_${tag}`] = {
      position: S.clone(),
      quaternion: makeBasisQuat(uUa, zUa),
      scale: new THREE.Vector3(ts, clamp(vUa.length() / meta[`upper_arm_${tag}`].restLength, 0.78, 1.30), ts),
    };

    const zFaRaw = reject(zPalm, uFa);
    const zFa = zFaRaw.length() > 0.10 ? safeUnit(zFaRaw) : zUa.clone();
    out[`forearm_${tag}`] = {
      position: E.clone(),
      quaternion: makeBasisQuat(uFa, zFa),
      scale: new THREE.Vector3(ts, clamp(vFa.length() / meta[`forearm_${tag}`].restLength, 0.78, 1.30), ts),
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
    const zSh = fhsRaw.length() > 0.15
      ? safeUnit(zLeg.clone().multiplyScalar(0.65).addScaledVector(safeUnit(fhsRaw), 0.35), zLeg)
      : zLeg.clone();

    out[`thigh_${tag}`] = {
      position: Hip.clone(),
      quaternion: makeBasisQuat(uTh, zLeg),
      scale: new THREE.Vector3(ts, clamp(vTh.length() / meta[`thigh_${tag}`].restLength, 0.78, 1.25), ts),
    };
    out[`shin_${tag}`] = {
      position: K.clone(),
      quaternion: makeBasisQuat(uSh, zSh),
      scale: new THREE.Vector3(ts, clamp(vSh.length() / meta[`shin_${tag}`].restLength, 0.78, 1.25), ts),
    };

    const yFootRaw = reject(A.clone().sub(Heel), zFoot);
    const yFoot = yFootRaw.length() > 0.01 ? safeUnit(yFootRaw) : safeUnit(uSh.clone().negate());
    const fs = clamp(Toe.distanceTo(Heel) / meta[`foot_${tag}`].restLength, 0.85, 1.12);
    out[`foot_${tag}`] = {
      position: A.clone(),
      quaternion: makeBasisQuat(yFoot, zFoot),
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
