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
    { a: 'Core', b: 'Neck', radius: 0.105 * s, isChest: true },
    { a: 'Core', b: 'LeftShoulder', radius: 0.092 * s, isChest: true },
    { a: 'Core', b: 'RightShoulder', radius: 0.092 * s, isChest: true },
    { a: 'LeftHip', b: 'RightHip', radius: 0.096 * s, isChest: false },
    { a: 'Head', b: 'Head', radius: 0.090, isChest: false },
    { a: 'LeftShoulder', b: 'LeftElbow', radius: 0.050 * s, isChest: false },
    { a: 'RightShoulder', b: 'RightElbow', radius: 0.050 * s, isChest: false },
    { a: 'LeftElbow', b: 'LeftWrist', radius: 0.039 * s, isChest: false },
    { a: 'RightElbow', b: 'RightWrist', radius: 0.039 * s, isChest: false },
    { a: 'LeftHip', b: 'LeftKnee', radius: 0.076 * s, isChest: false },
    { a: 'RightHip', b: 'RightKnee', radius: 0.076 * s, isChest: false },
    { a: 'LeftKnee', b: 'LeftAnkle', radius: 0.049 * s, isChest: false },
    { a: 'RightKnee', b: 'RightAnkle', radius: 0.049 * s, isChest: false },
    { a: 'LeftAnkle', b: 'LeftToe', radius: 0.032, isChest: false },
    { a: 'RightAnkle', b: 'RightToe', radius: 0.032, isChest: false },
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
    const sides: Array<'Left' | 'Right'> = ['Left', 'Right'];
    for (const s of sides) {
      const wristK = `${s}Wrist` as JointName;
      const handK = `${s}Hand` as JointName;
      const fingK = `${s}Fingers` as JointName;
      _dw.subVectors(p[pi][wristK], frame[pi][wristK]);
      p[pi][handK].copy(frame[pi][handK]).add(_dw);
      p[pi][fingK].copy(frame[pi][fingK]).add(_dw);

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

  return p;
}
