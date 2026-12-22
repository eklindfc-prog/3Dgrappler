import * as THREE from 'three';
import { DecodedFrame, JointName, PlayerJoints } from './decoder';

type ActiveJoint =
  | 'Core' | 'Neck' | 'Head'
  | 'LeftHip' | 'RightHip' | 'LeftShoulder' | 'RightShoulder'
  | 'LeftElbow' | 'RightElbow' | 'LeftWrist' | 'RightWrist'
  | 'LeftKnee' | 'RightKnee' | 'LeftAnkle' | 'RightAnkle'
  | 'LeftToe' | 'RightToe';

const ACTIVE_JOINTS: ActiveJoint[] = [
  'Core', 'Neck', 'Head',
  'LeftHip', 'RightHip', 'LeftShoulder', 'RightShoulder',
  'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist',
  'LeftKnee', 'RightKnee', 'LeftAnkle', 'RightAnkle',
  'LeftToe', 'RightToe',
];

const BONE_CONSTRAINTS: Array<[ActiveJoint, ActiveJoint]> = [
  ['LeftHip', 'RightHip'], ['LeftShoulder', 'RightShoulder'],
  ['LeftHip', 'Core'], ['RightHip', 'Core'], ['Core', 'Neck'], ['Neck', 'Head'],
  ['Neck', 'LeftShoulder'], ['Neck', 'RightShoulder'],
  ['LeftShoulder', 'LeftElbow'], ['LeftElbow', 'LeftWrist'],
  ['RightShoulder', 'RightElbow'], ['RightElbow', 'RightWrist'],
  ['LeftHip', 'LeftKnee'], ['LeftKnee', 'LeftAnkle'], ['LeftAnkle', 'LeftToe'],
  ['RightHip', 'RightKnee'], ['RightKnee', 'RightAnkle'], ['RightAnkle', 'RightToe'],
];

const INV_MASS: Record<ActiveJoint, number> = {
  Core: 0.25, Neck: 0.35, Head: 0.72,
  LeftHip: 0.30, RightHip: 0.30,
  LeftShoulder: 0.45, RightShoulder: 0.45,
  LeftElbow: 1.0, RightElbow: 1.0,
  LeftWrist: 1.0, RightWrist: 1.0,
  LeftKnee: 0.90, RightKnee: 0.90,
  LeftAnkle: 1.0, RightAnkle: 1.0,
  LeftToe: 1.0, RightToe: 1.0,
};

interface CapsuleSpec {
  a: ActiveJoint;
  b: ActiveJoint;
  radius: number;
  isChest: boolean;
}

const CAPSULE_CACHE = new Map<number, CapsuleSpec[]>();
function getCapsules(s: number): CapsuleSpec[] {
  const key = Math.round(s * 1000);
  const existing = CAPSULE_CACHE.get(key);
  if (existing) return existing;
  const specs: CapsuleSpec[] = [
    { a: 'Core', b: 'Neck', radius: 0.112 * s, isChest: true },
    { a: 'Core', b: 'LeftShoulder', radius: 0.100 * s, isChest: true },
    { a: 'Core', b: 'RightShoulder', radius: 0.100 * s, isChest: true },
    { a: 'LeftHip', b: 'RightHip', radius: 0.108 * s, isChest: false },
    { a: 'Head', b: 'Head', radius: 0.126, isChest: false },
    { a: 'LeftShoulder', b: 'LeftElbow', radius: 0.058 * s, isChest: false },
    { a: 'RightShoulder', b: 'RightElbow', radius: 0.058 * s, isChest: false },
    { a: 'LeftElbow', b: 'LeftWrist', radius: 0.054, isChest: false },
    { a: 'RightElbow', b: 'RightWrist', radius: 0.054, isChest: false },
    { a: 'LeftHip', b: 'LeftKnee', radius: 0.098, isChest: false },
    { a: 'RightHip', b: 'RightKnee', radius: 0.098, isChest: false },
    { a: 'LeftKnee', b: 'LeftAnkle', radius: 0.064, isChest: false },
    { a: 'RightKnee', b: 'RightAnkle', radius: 0.064, isChest: false },
    { a: 'LeftAnkle', b: 'LeftToe', radius: 0.036, isChest: false },
    { a: 'RightAnkle', b: 'RightToe', radius: 0.036, isChest: false },
  ];
  CAPSULE_CACHE.set(key, specs);
  return specs;
}

// Reusable module-level scratch vectors & accumulators (ZERO GC allocations inside solver loops!)
const _u = new THREE.Vector3();
const _v = new THREE.Vector3();
const _w = new THREE.Vector3();
const _pa = new THREE.Vector3();
const _pb = new THREE.Vector3();
const _diff = new THREE.Vector3();
const _rawN = new THREE.Vector3();
const _bias = new THREE.Vector3();
const _nAb = new THREE.Vector3();
const _dv = new THREE.Vector3();
const _delta = new THREE.Vector3();
const _yc = new THREE.Vector3();
const _xs = new THREE.Vector3();
const _upFb = new THREE.Vector3(0, 1, 0);
const _zFwd: [THREE.Vector3, THREE.Vector3] = [new THREE.Vector3(), new THREE.Vector3()];
const _vOrigFoot = new THREE.Vector3();
const _vNewFoot = new THREE.Vector3();
const _heelOffset = new THREE.Vector3();
const _qFootRot = new THREE.Quaternion();
const _vOrigArm = new THREE.Vector3();
const _vNewArm = new THREE.Vector3();
const _handOffset = new THREE.Vector3();
const _fingOffset = new THREE.Vector3();
const _qArmRot = new THREE.Quaternion();
const _dw = new THREE.Vector3();

const _acc: [Record<ActiveJoint, THREE.Vector3>, Record<ActiveJoint, THREE.Vector3>] = [
  Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, new THREE.Vector3()])) as Record<ActiveJoint, THREE.Vector3>,
  Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, new THREE.Vector3()])) as Record<ActiveJoint, THREE.Vector3>,
];
const _wt: [Record<ActiveJoint, number>, Record<ActiveJoint, number>] = [
  Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, 0])) as Record<ActiveJoint, number>,
  Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, 0])) as Record<ActiveJoint, number>,
];
const _ba = Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, new THREE.Vector3()])) as Record<ActiveJoint, THREE.Vector3>;
const _bc = Object.fromEntries(ACTIVE_JOINTS.map((k) => [k, 0])) as Record<ActiveJoint, number>;
const _origLens: [number[], number[]] = [
  new Array(BONE_CONSTRAINTS.length).fill(0),
  new Array(BONE_CONSTRAINTS.length).fill(0),
];

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function safeUnitInto(out: THREE.Vector3, fbX: number, fbY: number, fbZ: number): THREE.Vector3 {
  const l = out.length();
  if (l > 1e-8) return out.divideScalar(l);
  return out.set(fbX, fbY, fbZ);
}

function segSegClosestScratch(
  a0: THREE.Vector3,
  a1: THREE.Vector3,
  b0: THREE.Vector3,
  b1: THREE.Vector3
): { sc: number; tc: number } {
  _u.subVectors(a1, a0);
  _v.subVectors(b1, b0);
  _w.subVectors(a0, b0);
  const a = _u.dot(_u);
  const b = _u.dot(_v);
  const c = _v.dot(_v);
  const d = _u.dot(_w);
  const e = _v.dot(_w);
  const D = a * c - b * b;

  let sN = D;
  let sD = D;
  let tN = D;
  let tD = D;

  if (D < 1e-8) {
    sN = 0; sD = 1; tN = e; tD = c;
  } else {
    sN = b * e - c * d;
    tN = a * e - b * d;
    if (sN < 0) {
      sN = 0; tN = e; tD = c;
    } else if (sN > sD) {
      sN = sD; tN = e + b; tD = c;
    }
  }

  if (tN < 0) {
    tN = 0;
    if (-d < 0) sN = 0;
    else if (-d > a) sN = sD;
    else { sN = -d; sD = a; }
  } else if (tN > tD) {
    tN = tD;
    if (-d + b < 0) sN = 0;
    else if (-d + b > a) sN = sD;
    else { sN = -d + b; sD = a; }
  }

  const sc = Math.abs(sN) < 1e-8 ? 0 : sN / sD;
  const tc = Math.abs(tN) < 1e-8 ? 0 : tN / tD;
  _pa.copy(a0).addScaledVector(_u, sc);
  _pb.copy(b0).addScaledVector(_v, tc);
  return { sc, tc };
}

function writeChestForward(pl: PlayerJoints, out: THREE.Vector3): void {
  _yc.subVectors(pl.Neck, pl.Core);
  safeUnitInto(_yc, 0, 1, 0);
  _xs.subVectors(pl.LeftShoulder, pl.RightShoulder);
  safeUnitInto(_xs, 1, 0, 0);
  out.crossVectors(_xs, _yc);
  safeUnitInto(out, 0, 0, 1);
}

/**
 * Twin-ribcage + foot-capsule Jacobi PBD collision solver:
 * - Zero scratch allocations inside inner loops (mobile 60 FPS safe)
 * - Exact mirror parity (order-independent Jacobi accumulation)
 * - Rigidly rotates Heel offset by solved Ankle->Toe delta so foot length/angle stays rigid
 */
export function resolveFrameCollisions(
  frame: DecodedFrame,
  thicknessScale = 0.92,
  iterations = 9,
  maxDisp = 0.145
): DecodedFrame {
  const p: [PlayerJoints, PlayerJoints] = [{} as PlayerJoints, {} as PlayerJoints];
  for (let pi = 0; pi < 2; pi++) {
    for (const k of Object.keys(frame[pi]) as JointName[]) {
      p[pi][k] = frame[pi][k].clone();
    }
    for (let bi = 0; bi < BONE_CONSTRAINTS.length; bi++) {
      const [a, b] = BONE_CONSTRAINTS[bi];
      _origLens[pi][bi] = frame[pi][b].distanceTo(frame[pi][a]);
    }
  }

  const caps = getCapsules(thicknessScale);
  const gripD0 = frame[0].LeftWrist.distanceTo(frame[0].RightWrist);
  const gripD1 = frame[1].LeftWrist.distanceTo(frame[1].RightWrist);
  const gripD: [number, number] = [gripD0, gripD1];
  const gripW: [number, number] = [1 - smoothstep(0.14, 0.22, gripD0), 1 - smoothstep(0.14, 0.22, gripD1)];

  writeChestForward(p[0], _zFwd[0]);
  writeChestForward(p[1], _zFwd[1]);

  for (let it = 0; it < iterations; it++) {
    for (let pi = 0; pi < 2; pi++) {
      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        _acc[pi][k].set(0, 0, 0);
        _wt[pi][k] = 0;
      }
    }

    for (let i = 0; i < caps.length; i++) {
      const c0 = caps[i];
      for (let j = 0; j < caps.length; j++) {
        const c1 = caps[j];
        const { sc, tc } = segSegClosestScratch(p[0][c0.a], p[0][c0.b], p[1][c1.a], p[1][c1.b]);
        _diff.subVectors(_pb, _pa);
        const dist = _diff.length();
        const minD = c0.radius + c1.radius;

        if (dist < minD) {
          const pen = minD - dist;
          if (dist > 1e-5) _rawN.copy(_diff).divideScalar(dist);
          else _rawN.set(0, 0, 0);

          _bias.set(0, 0, 0);
          if (c0.isChest) {
            const cw0 = 1 - smoothstep(0.015, 0.085, dist);
            const fw0 = smoothstep(-0.45, 0.20, _rawN.dot(_zFwd[0]));
            _bias.copy(_zFwd[0]).multiplyScalar(cw0 * (0.25 + 0.75 * fw0));
          } else if (c1.isChest) {
            const cw1 = 1 - smoothstep(0.015, 0.085, dist);
            const fw1 = smoothstep(-0.45, 0.20, -_rawN.dot(_zFwd[1]));
            _bias.copy(_zFwd[1]).multiplyScalar(-cw1 * (0.25 + 0.75 * fw1));
          }

          _nAb.copy(_rawN).multiplyScalar(smoothstep(0, 0.03, dist)).add(_bias);
          safeUnitInto(_nAb, _upFb.x, _upFb.y, _upFb.z);

          const wa0 = c0.a !== c0.b ? (1 - sc) * INV_MASS[c0.a] : INV_MASS[c0.a];
          const wa1 = c0.a !== c0.b ? sc * INV_MASS[c0.b] : 0;
          const wb0 = c1.a !== c1.b ? (1 - tc) * INV_MASS[c1.a] : INV_MASS[c1.a];
          const wb1 = c1.a !== c1.b ? tc * INV_MASS[c1.b] : 0;
          const ws = wa0 + wa1 + wb0 + wb1;

          if (ws > 1e-8) {
            const push = 0.76 * pen;
            const cw = smoothstep(0, 0.015, pen);
            _acc[0][c0.a].addScaledVector(_nAb, -(push * (wa0 / ws)));
            _wt[0][c0.a] += cw;
            if (c0.a !== c0.b) {
              _acc[0][c0.b].addScaledVector(_nAb, -(push * (wa1 / ws)));
              _wt[0][c0.b] += cw;
            }
            _acc[1][c1.a].addScaledVector(_nAb, push * (wb0 / ws));
            _wt[1][c1.a] += cw;
            if (c1.a !== c1.b) {
              _acc[1][c1.b].addScaledVector(_nAb, push * (wb1 / ws));
              _wt[1][c1.b] += cw;
            }
          }
        }
      }
    }

    for (let pi = 0; pi < 2; pi++) {
      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        if (_wt[pi][k] > 1e-6) {
          p[pi][k].addScaledVector(_acc[pi][k], 1 / Math.sqrt(1 + _wt[pi][k]));
        }
      }

      if (gripW[pi] > 0.01) {
        _dv.subVectors(p[pi].RightWrist, p[pi].LeftWrist);
        const cl = _dv.length();
        if (cl > gripD[pi] + 0.005) {
          const corr = (0.40 * gripW[pi] * (cl - gripD[pi])) / cl;
          p[pi].LeftWrist.addScaledVector(_dv, 0.5 * corr);
          p[pi].RightWrist.addScaledVector(_dv, -0.5 * corr);
        }
      }

      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        const tether = INV_MASS[k] >= 0.8 ? 0.04 : 0.09;
        p[pi][k].lerp(frame[pi][k], tether);
      }

      for (let bp = 0; bp < 2; bp++) {
        for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
          const k = ACTIVE_JOINTS[ki];
          _ba[k].set(0, 0, 0);
          _bc[k] = 0;
        }
        for (let bi = 0; bi < BONE_CONSTRAINTS.length; bi++) {
          const [a, b] = BONE_CONSTRAINTS[bi];
          _dv.subVectors(p[pi][b], p[pi][a]);
          const cl = _dv.length();
          const tl = _origLens[pi][bi];
          if (cl > 1e-6 && tl > 1e-6) {
            const corr = (cl - tl) / cl;
            const wa = INV_MASS[a];
            const wb = INV_MASS[b];
            const ws = wa + wb;
            _ba[a].addScaledVector(_dv, corr * (wa / ws));
            _bc[a] += 1;
            _ba[b].addScaledVector(_dv, -corr * (wb / ws));
            _bc[b] += 1;
          }
        }
        for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
          const k = ACTIVE_JOINTS[ki];
          if (_bc[k] > 0) p[pi][k].addScaledVector(_ba[k], 1 / _bc[k]);
        }
      }

      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        _delta.subVectors(p[pi][k], frame[pi][k]);
        const dl = _delta.length();
        if (dl > maxDisp) {
          p[pi][k].copy(frame[pi][k]).addScaledVector(_delta, maxDisp / dl);
        }
        if (p[pi][k].y < 0.02) p[pi][k].y = 0.02;
      }
    }
  }

  for (let pi = 0; pi < 2; pi++) {
    writeChestForward(p[pi], _zFwd[pi]);
    enforceSelfArmTorsoClearance(p[pi], _zFwd[pi], thicknessScale, 0.015, 4);
    // Sync Hand/Fingers rigidly (with forearm swing rotation) BEFORE pair contact polish
    // so palm+finger centroid clearance evaluates exact post-PBD world positions and natural wrist angle.
    const sidesInit: Array<'Left' | 'Right'> = ['Left', 'Right'];
    for (const s of sidesInit) {
      const elbK = `${s}Elbow` as JointName;
      const wristK = `${s}Wrist` as JointName;
      const handK = `${s}Hand` as JointName;
      const fingK = `${s}Fingers` as JointName;
      _vOrigArm.subVectors(frame[pi][wristK], frame[pi][elbK]);
      _vNewArm.subVectors(p[pi][wristK], p[pi][elbK]);
      _handOffset.subVectors(frame[pi][handK], frame[pi][wristK]);
      _fingOffset.subVectors(frame[pi][fingK], frame[pi][wristK]);
      if (_vOrigArm.lengthSq() > 1e-6 && _vNewArm.lengthSq() > 1e-6) {
        _vOrigArm.normalize();
        _vNewArm.normalize();
        _qArmRot.setFromUnitVectors(_vOrigArm, _vNewArm);
        _handOffset.applyQuaternion(_qArmRot);
        _fingOffset.applyQuaternion(_qArmRot);
      }
      p[pi][handK].copy(p[pi][wristK]).add(_handOffset);
      p[pi][fingK].copy(p[pi][wristK]).add(_fingOffset);

      // Keep own palm/fingers outside own skull (prevents buried hands in tight defensive frames)
      const minSelfHandHeadD = 0.148;
      segSegClosestScratch(p[pi][handK], p[pi][fingK], p[pi].Head, p[pi].Head);
      _diff.subVectors(_pa, _pb);
      const hhD = _diff.length();
      if (hhD < minSelfHandHeadD && hhD > 1e-5) {
        const push = minSelfHandHeadD - hhD;
        _nAb.copy(_diff).divideScalar(hhD);
        p[pi][wristK].addScaledVector(_nAb, push);
        p[pi][handK].addScaledVector(_nAb, push);
        p[pi][fingK].addScaledVector(_nAb, push);
      }
    }
  }
  enforcePairContactPolish(p, thicknessScale, 12);

  for (let pi = 0; pi < 2; pi++) {
    const sides: Array<'Left' | 'Right'> = ['Left', 'Right'];
    for (const s of sides) {
      const elbK = `${s}Elbow` as JointName;
      const wristK = `${s}Wrist` as JointName;
      const handK = `${s}Hand` as JointName;
      const fingK = `${s}Fingers` as JointName;
      _vOrigArm.subVectors(frame[pi][wristK], frame[pi][elbK]);
      _vNewArm.subVectors(p[pi][wristK], p[pi][elbK]);
      _handOffset.subVectors(frame[pi][handK], frame[pi][wristK]);
      _fingOffset.subVectors(frame[pi][fingK], frame[pi][wristK]);
      if (_vOrigArm.lengthSq() > 1e-6 && _vNewArm.lengthSq() > 1e-6) {
        _vOrigArm.normalize();
        _vNewArm.normalize();
        _qArmRot.setFromUnitVectors(_vOrigArm, _vNewArm);
        _handOffset.applyQuaternion(_qArmRot);
        _fingOffset.applyQuaternion(_qArmRot);
      }
      p[pi][handK].copy(p[pi][wristK]).add(_handOffset);
      p[pi][fingK].copy(p[pi][wristK]).add(_fingOffset);

      // Rigidly rotate Heel offset around Ankle using solved Ankle->Toe orientation delta
      const ankK = `${s}Ankle` as JointName;
      const toeK = `${s}Toe` as JointName;
      const heelK = `${s}Heel` as JointName;
      _vOrigFoot.subVectors(frame[pi][toeK], frame[pi][ankK]);
      _vNewFoot.subVectors(p[pi][toeK], p[pi][ankK]);
      _heelOffset.subVectors(frame[pi][heelK], frame[pi][ankK]);
      if (_vOrigFoot.lengthSq() > 1e-6 && _vNewFoot.lengthSq() > 1e-6) {
        _vOrigFoot.normalize();
        _vNewFoot.normalize();
        _qFootRot.setFromUnitVectors(_vOrigFoot, _vNewFoot);
        _heelOffset.applyQuaternion(_qFootRot);
      }
      p[pi][heelK].copy(p[pi][ankK]).add(_heelOffset);
    }
  }

  // Uniform floor-surface lift: guarantee neither athlete's soles, hips, glutes, back, or
  // skull sink below y = 0 while preserving 100% exact inter-athlete contact & MIRROR parity.
  let globalFloorPen = 0;
  for (let pi = 0; pi < 2; pi++) {
    const pl = p[pi];
    const checkMin = (y: number, r: number) => {
      const pen = r - y;
      if (pen > globalFloorPen) globalFloorPen = pen;
    };
    const rAnkL = 0.063 + 0.040 * smoothstep(0.055, 0.020, Math.abs(pl.LeftAnkle.y - pl.LeftToe.y));
    const rAnkR = 0.063 + 0.040 * smoothstep(0.055, 0.020, Math.abs(pl.RightAnkle.y - pl.RightToe.y));
    checkMin(pl.LeftAnkle.y, rAnkL);
    checkMin(pl.RightAnkle.y, rAnkR);
    checkMin(pl.LeftHeel.y, 0.004);
    checkMin(pl.RightHeel.y, 0.004);
    checkMin(pl.LeftToe.y, 0.004);
    checkMin(pl.RightToe.y, 0.004);
    checkMin(pl.LeftKnee.y, 0.066);
    checkMin(pl.RightKnee.y, 0.066);
    checkMin(pl.LeftHip.y, 0.105);
    checkMin(pl.RightHip.y, 0.105);
    checkMin(pl.Core.y, 0.108);
    checkMin(pl.Neck.y, 0.072);
    checkMin(pl.Head.y, 0.115);
    checkMin(pl.LeftShoulder.y, 0.090);
    checkMin(pl.RightShoulder.y, 0.090);
    checkMin(pl.LeftElbow.y, 0.056);
    checkMin(pl.RightElbow.y, 0.056);
    checkMin(pl.LeftWrist.y, 0.044);
    checkMin(pl.RightWrist.y, 0.044);
  }
  if (globalFloorPen > 0) {
    const lift = Math.min(0.12, globalFloorPen);
    for (let pi = 0; pi < 2; pi++) {
      for (const k of Object.keys(p[pi]) as JointName[]) {
        p[pi][k].y += lift;
      }
    }
  }

  return p;
}

/**
 * Strictly mirror-symmetric self arm-vs-torso capsule clearance guard.
 * Arcs elbows, forearms, and wrists cleanly outside the athlete's own chest
 * capsule (Core -> Neck) while keeping shoulders anchored and bone lengths intact.
 * Zero allocations (reuses module scratch vectors).
 */
export function enforceSelfArmTorsoClearance(
  pl: PlayerJoints,
  chestForward: THREE.Vector3,
  thicknessScale = 0.92,
  margin = 0.015,
  iterations = 4
): void {
  const chestR = 0.105 * thicknessScale;
  const uaR = 0.050 * thicknessScale;
  const faR = 0.039 * thicknessScale;
  const minUaD = chestR + uaR + margin;
  const minFaD = chestR + faR + margin;

  const sides: Array<'Left' | 'Right'> = ['Left', 'Right'];
  for (const side of sides) {
    const sh = pl[`${side}Shoulder` as JointName];
    const el = pl[`${side}Elbow` as JointName];
    const wr = pl[`${side}Wrist` as JointName];
    const uaLen = el.distanceTo(sh);
    const faLen = wr.distanceTo(el);

    for (let it = 0; it < iterations; it++) {
      // 1. Forearm (Elbow -> Wrist) vs Chest (Core -> Neck)
      const faHit = segSegClosestScratch(pl.Core, pl.Neck, el, wr);
      _diff.subVectors(_pb, _pa);
      const faDist = _diff.length();
      if (faDist < minFaD) {
        const pen = minFaD - faDist;
        if (faDist > 1e-5) {
          _rawN.copy(_diff).divideScalar(faDist);
        } else {
          _rawN.copy(chestForward);
        }
        // Bias gently outward along chest-forward when arm dives near torso centerline
        const fwdBias = 1 - smoothstep(0.015, 0.075, faDist);
        const facingFwd = smoothstep(-0.35, 0.25, _rawN.dot(chestForward));
        _nAb.copy(_rawN).addScaledVector(chestForward, fwdBias * (0.35 + 0.65 * facingFwd));
        safeUnitInto(_nAb, chestForward.x, chestForward.y, chestForward.z);

        const tc = faHit.tc;
        const wEl = 1 - tc;
        const wWr = tc;
        const wSum = Math.max(1e-6, wEl * wEl + wWr * wWr);
        el.addScaledVector(_nAb, pen * (wEl / wSum) * 1.05);
        wr.addScaledVector(_nAb, pen * (wWr / wSum) * 1.05);
      }

      // 2. Upper arm (Shoulder -> Elbow) vs Chest (Core -> Neck), keeping Shoulder anchored
      segSegClosestScratch(pl.Core, pl.Neck, sh, el);
      _diff.subVectors(_pb, _pa);
      const uaDist = _diff.length();
      if (uaDist < minUaD) {
        const pen = minUaD - uaDist;
        if (uaDist > 1e-5) {
          _rawN.copy(_diff).divideScalar(uaDist);
        } else {
          _rawN.copy(chestForward);
        }
        const fwdBias = 1 - smoothstep(0.015, 0.075, uaDist);
        const facingFwd = smoothstep(-0.35, 0.25, _rawN.dot(chestForward));
        _nAb.copy(_rawN).addScaledVector(chestForward, fwdBias * (0.35 + 0.65 * facingFwd));
        safeUnitInto(_nAb, chestForward.x, chestForward.y, chestForward.z);
        el.addScaledVector(_nAb, pen * 0.95);
      }

      // 3. Re-project Elbow and Wrist onto original bone lengths around anchored Shoulder
      if (uaLen > 1e-5) {
        _dv.subVectors(el, sh);
        const cl = _dv.length();
        if (cl > 1e-5) el.copy(sh).addScaledVector(_dv, uaLen / cl);
      }
      if (faLen > 1e-5) {
        _dv.subVectors(wr, el);
        const cl = _dv.length();
        if (cl > 1e-5) wr.copy(el).addScaledVector(_dv, faLen / cl);
      }

      if (el.y < 0.02) el.y = 0.02;
      if (wr.y < 0.02) wr.y = 0.02;
    }

    // 4. Mirror-symmetric self forearm/wrist-vs-head guard so a fighter's own hand never buries into their skull
    const minSelfFaHeadD = 0.115 + 0.052;
    const shF = sh;
    const elF = el;
    const wrF = wr;
    const faF = segSegClosestScratch(elF, wrF, pl.Head, pl.Head);
    _diff.subVectors(_pa, _pb);
    const faHD = _diff.length();
    if (faHD < minSelfFaHeadD && faHD > 1e-5) {
      const pen = minSelfFaHeadD - faHD;
      _nAb.copy(_diff).divideScalar(faHD);
      const tc = faF.sc;
      wrF.addScaledVector(_nAb, pen * (0.45 + 0.55 * tc));
      elF.addScaledVector(_nAb, pen * 0.25 * (1 - tc));
      if (faLen > 1e-5) {
        _dv.subVectors(wrF, elF);
        const cl = _dv.length();
        if (cl > 1e-5) wrF.copy(elF).addScaledVector(_dv, faLen / cl);
      }
      if (uaLen > 1e-5) {
        _dv.subVectors(elF, shF);
        const cl = _dv.length();
        if (cl > 1e-5) elF.copy(shF).addScaledVector(_dv, uaLen / cl);
      }
    }
  }
}

/**
 * Subtle, strictly Jacobi-symmetric contact polish preventing:
 *   1. Hand/wrist-vs-hand deep overlap & forearm-vs-opponent-head clipping
 *   2. Opponent shin/knee-vs-thigh clipping
 *   3. Head-vs-opponent-shoulder/thigh wedging
 * Zero allocations; preserves NORMAL/MIRROR parity to machine epsilon.
 */
// Reusable scratch vectors for palm+finger centroid clearance
const _handCentA = new THREE.Vector3();
const _handCentB = new THREE.Vector3();

function enforcePairContactPolish(
  p: [PlayerJoints, PlayerJoints],
  s: number,
  iterations = 12
): void {
  // Calibrated to actual athlete.glb mesh surface thickness (face/nose protrusion) + safety margin
  const headR = 0.126;
  const forearmR = 0.054;
  const handR = 0.055;
  const thighR = 0.098;
  const shinR = 0.064;
  const footR = 0.042;
  const chestR = 0.115 * s;
  const shoulderR = 0.086 * s;

  const minHandHandD = handR * 2 + 0.010;      // 0.120 m between palm+finger centroids (>= 10 mm gap)
  const faHeadD = headR + forearmR + 0.012;    // 0.192 m
  const faFaD = forearmR * 2 + 0.006;          // 0.114 m forearm-vs-forearm
  const footHeadD = footR + headR + 0.008;     // 0.176 m foot-vs-head
  const footChD = footR + chestR + 0.008;      // ~0.156 m foot-vs-chest
  const footFaD = footR + forearmR + 0.008;    // 0.104 m foot-vs-forearm
  const shinFaD = shinR + forearmR + 0.006;    // 0.124 m shin-vs-forearm
  const shinChD = shinR + chestR + 0.006;      // ~0.176 m shin-vs-chest
  const thighChD = thighR + chestR + 0.006;    // ~0.210 m thigh-vs-chest
  const handFaD = 0.042 + forearmR + 0.008;    // 0.104 m hand-vs-forearm
  const handShinD = 0.042 + shinR + 0.006;     // 0.112 m hand-vs-shin
  const handFootD = 0.042 + footR + 0.006;     // 0.090 m hand-vs-foot
  const shinThighD = thighR + shinR + 0.010;   // 0.172 m
  const headShD = headR + shoulderR + 0.010;   // 0.215 m
  const headThD = headR + thighR + 0.010;      // 0.234 m

  const sides: Array<'Left' | 'Right'> = ['Left', 'Right'];

  const accPush = (
    pIdx: 0 | 1,
    kA: ActiveJoint,
    kB: ActiveJoint | null,
    t: number,
    nx: number,
    ny: number,
    nz: number,
    amt: number
  ) => {
    if (kB === null) {
      _acc[pIdx][kA].x += nx * amt;
      _acc[pIdx][kA].y += ny * amt;
      _acc[pIdx][kA].z += nz * amt;
      _wt[pIdx][kA] += 1;
      return;
    }
    const w0 = 1 - t;
    const w1 = t;
    const ws = Math.max(1e-6, w0 * w0 + w1 * w1);
    const s0 = (w0 / ws) * amt;
    const s1 = (w1 / ws) * amt;
    _acc[pIdx][kA].x += nx * s0;
    _acc[pIdx][kA].y += ny * s0;
    _acc[pIdx][kA].z += nz * s0;
    _wt[pIdx][kA] += 1;
    _acc[pIdx][kB].x += nx * s1;
    _acc[pIdx][kB].y += ny * s1;
    _acc[pIdx][kB].z += nz * s1;
    _wt[pIdx][kB] += 1;
  };

  const applyAcc = () => {
    for (let pi = 0; pi < 2; pi++) {
      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        if (_wt[pi][k] > 0) {
          const invW = 1 / _wt[pi][k];
          const prevX = p[pi][k].x;
          const prevY = p[pi][k].y;
          const prevZ = p[pi][k].z;
          p[pi][k].x += Math.max(-0.045, Math.min(0.045, _acc[pi][k].x * invW));
          p[pi][k].y += Math.max(-0.045, Math.min(0.045, _acc[pi][k].y * invW));
          p[pi][k].z += Math.max(-0.045, Math.min(0.045, _acc[pi][k].z * invW));
          if (p[pi][k].y < 0.02) p[pi][k].y = 0.02;
          // Carry hand/fingers rigidly with wrist delta so palm+finger centroid clearance converges
          if (k === 'LeftWrist' || k === 'RightWrist') {
            const dx = p[pi][k].x - prevX;
            const dy = p[pi][k].y - prevY;
            const dz = p[pi][k].z - prevZ;
            const hk: JointName = k === 'LeftWrist' ? 'LeftHand' : 'RightHand';
            const fk: JointName = k === 'LeftWrist' ? 'LeftFingers' : 'RightFingers';
            p[pi][hk].x += dx;
            p[pi][hk].y += dy;
            p[pi][hk].z += dz;
            p[pi][fk].x += dx;
            p[pi][fk].y += dy;
            p[pi][fk].z += dz;
          } else if (k === 'LeftAnkle' || k === 'RightAnkle') {
            const hk: JointName = k === 'LeftAnkle' ? 'LeftHeel' : 'RightHeel';
            p[pi][hk].x += p[pi][k].x - prevX;
            p[pi][hk].y += p[pi][k].y - prevY;
            p[pi][hk].z += p[pi][k].z - prevZ;
          }
        }
      }
    }
  };

  const clearAcc = () => {
    for (let pi = 0; pi < 2; pi++) {
      for (let ki = 0; ki < ACTIVE_JOINTS.length; ki++) {
        const k = ACTIVE_JOINTS[ki];
        _acc[pi][k].set(0, 0, 0);
        _wt[pi][k] = 0;
      }
    }
  };

  for (let it = 0; it < iterations; it++) {
    // Pass A: Forearm-vs-Head, Shin-vs-Thigh, Head-vs-Shoulder/Thigh (Jacobi-symmetric)
    clearAcc();
    for (const pair of [[0, 1], [1, 0]] as const) {
      const aIdx = pair[0];
      const bIdx = pair[1];
      const pA = p[aIdx];
      const pB = p[bIdx];

      for (const sA of sides) {
        const elA = `${sA}Elbow` as ActiveJoint;
        const wrA = `${sA}Wrist` as ActiveJoint;
        const knA = `${sA}Knee` as ActiveJoint;
        const anA = `${sA}Ankle` as ActiveJoint;
        const toA = `${sA}Toe` as ActiveJoint;
        const shA = `${sA}Shoulder` as ActiveJoint;
        const hpA = `${sA}Hip` as ActiveJoint;

        // Forearm (a) vs Head (b)
        const faH = segSegClosestScratch(pA[elA], pA[wrA], pB.Head, pB.Head);
        _diff.subVectors(_pa, _pb);
        let d = _diff.length();
        if (d < faHeadD && d > 1e-5) {
          const pen = (faHeadD - d) * 0.68;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(aIdx, elA, wrA, faH.sc, nx, ny, nz, pen * 0.72);
          accPush(bIdx, 'Head', null, 0, -nx, -ny, -nz, pen * 0.28);
        }

        // Foot (a) vs Head (b)
        const ftH = segSegClosestScratch(pA[anA], pA[toA], pB.Head, pB.Head);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < footHeadD && d > 1e-5) {
          const pen = (footHeadD - d) * 0.70;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(aIdx, anA, toA, ftH.sc, nx, ny, nz, pen * 0.78);
          accPush(bIdx, 'Head', null, 0, -nx, -ny, -nz, pen * 0.22);
        }

        // Foot (a) vs Chest (b)
        const ftC = segSegClosestScratch(pA[anA], pA[toA], pB.Core, pB.Neck);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < footChD && d > 1e-5) {
          const pen = (footChD - d) * 0.72;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(aIdx, anA, toA, ftC.sc, nx, ny, nz, pen * 0.85);
          accPush(bIdx, 'Core', 'Neck', ftC.tc, -nx, -ny, -nz, pen * 0.15);
        }

        // Shin (a) vs Thigh (b), Forearm (a) vs Forearm (b), Foot (a) vs Forearm (b)
        for (const sB of sides) {
          const hpB = `${sB}Hip` as ActiveJoint;
          const knB = `${sB}Knee` as ActiveJoint;
          const elB = `${sB}Elbow` as ActiveJoint;
          const wrB = `${sB}Wrist` as ActiveJoint;
          const st = segSegClosestScratch(pA[knA], pA[anA], pB[hpB], pB[knB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < shinThighD && d > 1e-5) {
            const pen = (shinThighD - d) * 0.65;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, knA, anA, st.sc, nx, ny, nz, pen * 0.58);
            accPush(bIdx, hpB, knB, st.tc, -nx, -ny, -nz, pen * 0.42);
          }
          // Symmetric forearm-vs-forearm (only push aIdx per ordered pair)
          const ff = segSegClosestScratch(pA[elA], pA[wrA], pB[elB], pB[wrB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < faFaD && d > 1e-5) {
            const pen = (faFaD - d) * 0.50;
            const inv = 1 / d;
            accPush(aIdx, elA, wrA, ff.sc, _diff.x * inv, _diff.y * inv, _diff.z * inv, pen);
          }
          // Foot (a) vs Forearm (b)
          const ftf = segSegClosestScratch(pA[anA], pA[toA], pB[elB], pB[wrB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < footFaD && d > 1e-5) {
            const pen = (footFaD - d) * 0.72;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, anA, toA, ftf.sc, nx, ny, nz, pen * 0.65);
            accPush(bIdx, elB, wrB, ftf.tc, -nx, -ny, -nz, pen * 0.35);
          }
          // Shin (a) vs Forearm (b)
          const sf = segSegClosestScratch(pA[knA], pA[anA], pB[elB], pB[wrB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < shinFaD && d > 1e-5) {
            const pen = (shinFaD - d) * 0.68;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, knA, anA, sf.sc, nx, ny, nz, pen * 0.50);
            accPush(bIdx, elB, wrB, sf.tc, -nx, -ny, -nz, pen * 0.50);
          }
          // Hand (a) vs Shin (b) (wrist push carries hand/fingers rigidly in applyAcc)
          const handAK = `${sA}Hand` as JointName;
          const fingAK = `${sA}Fingers` as JointName;
          const hSh = segSegClosestScratch(pA[handAK], pA[fingAK], pB[knB], pB[`${sB}Ankle` as ActiveJoint]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < handShinD && d > 1e-5) {
            const pen = (handShinD - d) * 0.65;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, wrA, null, 0, nx, ny, nz, pen * 0.72);
            accPush(bIdx, knB, `${sB}Ankle` as ActiveJoint, hSh.tc, -nx, -ny, -nz, pen * 0.28);
          }
          // Hand (a) vs Forearm (b)
          const hFa = segSegClosestScratch(pA[handAK], pA[fingAK], pB[elB], pB[wrB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < handFaD && d > 1e-5) {
            const pen = (handFaD - d) * 0.68;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, wrA, null, 0, nx, ny, nz, pen * 0.72);
            accPush(bIdx, elB, wrB, hFa.tc, -nx, -ny, -nz, pen * 0.28);
          }
          // Hand (a) vs Foot (b) using full Heel->Toe segment
          const anB = `${sB}Ankle` as ActiveJoint;
          const toB = `${sB}Toe` as ActiveJoint;
          const heelBK = `${sB}Heel` as JointName;
          const hFt = segSegClosestScratch(pA[handAK], pA[fingAK], pB[heelBK], pB[toB]);
          _diff.subVectors(_pa, _pb);
          d = _diff.length();
          if (d < handFootD && d > 1e-5) {
            const pen = (handFootD - d) * 0.65;
            const inv = 1 / d;
            const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
            accPush(aIdx, wrA, null, 0, nx, ny, nz, pen * 0.68);
            accPush(bIdx, anB, toB, hFt.tc, -nx, -ny, -nz, pen * 0.32);
          }
        }

        // Shin (a) vs Chest (b)
        const shC = segSegClosestScratch(pA[knA], pA[anA], pB.Core, pB.Neck);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < shinChD && d > 1e-5) {
          const pen = (shinChD - d) * 0.68;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(aIdx, knA, anA, shC.sc, nx, ny, nz, pen * 0.80);
          accPush(bIdx, 'Core', 'Neck', shC.tc, -nx, -ny, -nz, pen * 0.20);
        }

        // Thigh (a) vs Chest (b)
        const thC = segSegClosestScratch(pA[hpA], pA[knA], pB.Core, pB.Neck);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < thighChD && d > 1e-5) {
          const pen = (thighChD - d) * 0.62;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(aIdx, hpA, knA, thC.sc, nx, ny, nz, pen * 0.72);
          accPush(bIdx, 'Core', 'Neck', thC.tc, -nx, -ny, -nz, pen * 0.28);
        }

        // Head (b) vs UpperArm (a) segment (covers shoulder + bicep so head never buries in arm)
        const hUa = segSegClosestScratch(pB.Head, pB.Head, pA[shA], pA[elA]);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < headShD && d > 1e-5) {
          const pen = (headShD - d) * 0.64;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(bIdx, 'Head', null, 0, nx, ny, nz, pen * 0.70);
          accPush(aIdx, shA, elA, hUa.tc, -nx, -ny, -nz, pen * 0.30);
        }

        const ht = segSegClosestScratch(pB.Head, pB.Head, pA[hpA], pA[knA]);
        _diff.subVectors(_pa, _pb);
        d = _diff.length();
        if (d < headThD && d > 1e-5) {
          const pen = (headThD - d) * 0.60;
          const inv = 1 / d;
          const nx = _diff.x * inv, ny = _diff.y * inv, nz = _diff.z * inv;
          accPush(bIdx, 'Head', null, 0, nx, ny, nz, pen * 0.65);
          accPush(aIdx, hpA, knA, ht.tc, -nx, -ny, -nz, pen * 0.35);
        }
      }
    }
    applyAcc();

    // Pass B: Dedicated Jacobi-symmetric palm+finger centroid clearance (never diluted by Pass A)
    // Sum displacements directly (instead of averaging by count) when multiple hands overlap.
    clearAcc();
    for (const pair of [[0, 1], [1, 0]] as const) {
      const aIdx = pair[0];
      const bIdx = pair[1];
      const pA = p[aIdx];
      const pB = p[bIdx];
      for (const sA of sides) {
        const wrA = `${sA}Wrist` as ActiveJoint;
        const fingAK = `${sA}Fingers` as JointName;
        const handAK = `${sA}Hand` as JointName;
        _handCentA.copy(pA[handAK]).add(pA[fingAK]).multiplyScalar(0.5);
        for (const sB of sides) {
          const fingBK = `${sB}Fingers` as JointName;
          const handBK = `${sB}Hand` as JointName;
          _handCentB.copy(pB[handBK]).add(pB[fingBK]).multiplyScalar(0.5);
          _diff.subVectors(_handCentA, _handCentB);
          const d = _diff.length();
          if (d < minHandHandD && d > 1e-5) {
            const pen = (minHandHandD - d) * 0.58;
            const inv = 1 / d;
            _acc[aIdx][wrA].x += _diff.x * inv * pen;
            _acc[aIdx][wrA].y += _diff.y * inv * pen;
            _acc[aIdx][wrA].z += _diff.z * inv * pen;
            _wt[aIdx][wrA] = 1; // keep exact summed push across multiple overlapping hands
          }
        }
      }
    }
    applyAcc();
  }
}
