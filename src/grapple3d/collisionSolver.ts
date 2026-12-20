import * as THREE from 'three';
import { DecodedFrame, JointName, PlayerJoints } from './decoder';

type CoreJoint =
  | 'Core' | 'Neck' | 'Head'
  | 'LeftHip' | 'RightHip' | 'LeftShoulder' | 'RightShoulder'
  | 'LeftElbow' | 'RightElbow' | 'LeftWrist' | 'RightWrist'
  | 'LeftKnee' | 'RightKnee' | 'LeftAnkle' | 'RightAnkle';

const CORE_JOINTS: CoreJoint[] = [
  'Core', 'Neck', 'Head',
  'LeftHip', 'RightHip', 'LeftShoulder', 'RightShoulder',
  'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist',
  'LeftKnee', 'RightKnee', 'LeftAnkle', 'RightAnkle',
];

const BONE_CONSTRAINTS: Array<[CoreJoint, CoreJoint]> = [
  ['LeftHip', 'RightHip'], ['LeftShoulder', 'RightShoulder'],
  ['LeftHip', 'Core'], ['RightHip', 'Core'], ['Core', 'Neck'], ['Neck', 'Head'],
  ['Neck', 'LeftShoulder'], ['Neck', 'RightShoulder'],
  ['LeftShoulder', 'LeftElbow'], ['LeftElbow', 'LeftWrist'],
  ['RightShoulder', 'RightElbow'], ['RightElbow', 'RightWrist'],
  ['LeftHip', 'LeftKnee'], ['LeftKnee', 'LeftAnkle'],
  ['RightHip', 'RightKnee'], ['RightKnee', 'RightAnkle'],
];

const INV_MASS: Record<CoreJoint, number> = {
  Core: 0.25, Neck: 0.35, Head: 0.72,
  LeftHip: 0.30, RightHip: 0.30,
  LeftShoulder: 0.45, RightShoulder: 0.45,
  LeftElbow: 1.0, RightElbow: 1.0,
  LeftWrist: 1.0, RightWrist: 1.0,
  LeftKnee: 0.90, RightKnee: 0.90,
  LeftAnkle: 1.0, RightAnkle: 1.0,
};

interface CapsuleSpec {
  name: string;
  a: CoreJoint;
  b: CoreJoint;
  radius: number;
  isChest: boolean;
}

function makeTwinRibCapsules(s: number): CapsuleSpec[] {
  return [
    // Twin ribcage + central sternum matches the wide elliptical athletic torso 1:1
    { name: 'chest', a: 'Core', b: 'Neck', radius: 0.105 * s, isChest: true },
    { name: 'rib_L', a: 'Core', b: 'LeftShoulder', radius: 0.092 * s, isChest: true },
    { name: 'rib_R', a: 'Core', b: 'RightShoulder', radius: 0.092 * s, isChest: true },
    { name: 'pelvis', a: 'LeftHip', b: 'RightHip', radius: 0.096 * s, isChest: false },
    { name: 'head', a: 'Head', b: 'Head', radius: 0.090, isChest: false },
    { name: 'upper_arm_L', a: 'LeftShoulder', b: 'LeftElbow', radius: 0.050 * s, isChest: false },
    { name: 'upper_arm_R', a: 'RightShoulder', b: 'RightElbow', radius: 0.050 * s, isChest: false },
    { name: 'forearm_L', a: 'LeftElbow', b: 'LeftWrist', radius: 0.039 * s, isChest: false },
    { name: 'forearm_R', a: 'RightElbow', b: 'RightWrist', radius: 0.039 * s, isChest: false },
    { name: 'thigh_L', a: 'LeftHip', b: 'LeftKnee', radius: 0.075 * s, isChest: false },
    { name: 'thigh_R', a: 'RightHip', b: 'RightKnee', radius: 0.075 * s, isChest: false },
    { name: 'shin_L', a: 'LeftKnee', b: 'LeftAnkle', radius: 0.049 * s, isChest: false },
    { name: 'shin_R', a: 'RightKnee', b: 'RightAnkle', radius: 0.049 * s, isChest: false },
  ];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function safeUnit(v: THREE.Vector3, fb: THREE.Vector3): THREE.Vector3 {
  const l = v.length();
  return l > 1e-8 ? v.clone().divideScalar(l) : fb.clone();
}

function segSegClosest(
  a0: THREE.Vector3,
  a1: THREE.Vector3,
  b0: THREE.Vector3,
  b1: THREE.Vector3
): { pa: THREE.Vector3; pb: THREE.Vector3; sc: number; tc: number } {
  const u = a1.clone().sub(a0);
  const v = b1.clone().sub(b0);
  const w = a0.clone().sub(b0);
  const a = u.dot(u);
  const b = u.dot(v);
  const c = v.dot(v);
  const d = u.dot(w);
  const e = v.dot(w);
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
  return {
    pa: a0.clone().addScaledVector(u, sc),
    pb: b0.clone().addScaledVector(v, tc),
    sc,
    tc,
  };
}

function computeChestForward(pl: PlayerJoints): THREE.Vector3 {
  const yc = safeUnit(pl.Neck.clone().sub(pl.Core), new THREE.Vector3(0, 1, 0));
  const xs = safeUnit(pl.LeftShoulder.clone().sub(pl.RightShoulder), new THREE.Vector3(1, 0, 0));
  return safeUnit(new THREE.Vector3().crossVectors(xs, yc), new THREE.Vector3(0, 0, 1));
}

/**
 * Twin-ribcage Jacobi Position-Based Dynamics collision solver (100% mirror-symmetric,
 * C1-smooth, preserves clasped grips & exact bone lengths, rigidly carries hands & feet).
 */
export function resolveFrameCollisions(
  frame: DecodedFrame,
  thicknessScale = 0.92,
  iterations = 9,
  maxDisp = 0.145
): DecodedFrame {
  const p: [PlayerJoints, PlayerJoints] = [
    {} as PlayerJoints,
    {} as PlayerJoints,
  ];
  for (let pi = 0; pi < 2; pi++) {
    for (const k of Object.keys(frame[pi]) as JointName[]) {
      p[pi][k] = frame[pi][k].clone();
    }
  }

  const caps = makeTwinRibCapsules(thicknessScale);
  const origLens = [0, 1].map((pi) =>
    BONE_CONSTRAINTS.map(([a, b]) => frame[pi][b].distanceTo(frame[pi][a]))
  );

  const gripD = [0, 1].map((pi) => frame[pi].LeftWrist.distanceTo(frame[pi].RightWrist));
  const gripW = gripD.map((d) => 1 - smoothstep(0.14, 0.22, d));
  const zFwd: [THREE.Vector3, THREE.Vector3] = [computeChestForward(p[0]), computeChestForward(p[1])];
  const upFb = new THREE.Vector3(0, 1, 0);

  for (let it = 0; it < iterations; it++) {
    const acc: [Record<CoreJoint, THREE.Vector3>, Record<CoreJoint, THREE.Vector3>] = [
      {} as Record<CoreJoint, THREE.Vector3>,
      {} as Record<CoreJoint, THREE.Vector3>,
    ];
    const wt: [Record<CoreJoint, number>, Record<CoreJoint, number>] = [
      {} as Record<CoreJoint, number>,
      {} as Record<CoreJoint, number>,
    ];
    for (let pi = 0; pi < 2; pi++) {
      for (const k of CORE_JOINTS) {
        acc[pi][k] = new THREE.Vector3();
        wt[pi][k] = 0;
      }
    }

    for (let i = 0; i < caps.length; i++) {
      const c0 = caps[i];
      for (let j = 0; j < caps.length; j++) {
        const c1 = caps[j];
        const { pa, pb, sc, tc } = segSegClosest(p[0][c0.a], p[0][c0.b], p[1][c1.a], p[1][c1.b]);
        const diff = pb.clone().sub(pa);
        const dist = diff.length();
        const minD = c0.radius + c1.radius;

        if (dist < minD) {
          const pen = minD - dist;
          const rawN = dist > 1e-5 ? diff.clone().divideScalar(dist) : new THREE.Vector3();
          const bias = new THREE.Vector3();

          if (c0.isChest) {
            const cw0 = 1 - smoothstep(0.015, 0.085, dist);
            const fw0 = smoothstep(-0.45, 0.20, rawN.dot(zFwd[0]));
            bias.copy(zFwd[0]).multiplyScalar(cw0 * (0.25 + 0.75 * fw0));
          } else if (c1.isChest) {
            const cw1 = 1 - smoothstep(0.015, 0.085, dist);
            const fw1 = smoothstep(-0.45, 0.20, -rawN.dot(zFwd[1]));
            bias.copy(zFwd[1]).multiplyScalar(-cw1 * (0.25 + 0.75 * fw1));
          }

          const nAb = safeUnit(rawN.multiplyScalar(smoothstep(0, 0.03, dist)).add(bias), upFb);
          const wa0 = c0.a !== c0.b ? (1 - sc) * INV_MASS[c0.a] : INV_MASS[c0.a];
          const wa1 = c0.a !== c0.b ? sc * INV_MASS[c0.b] : 0;
          const wb0 = c1.a !== c1.b ? (1 - tc) * INV_MASS[c1.a] : INV_MASS[c1.a];
          const wb1 = c1.a !== c1.b ? tc * INV_MASS[c1.b] : 0;
          const ws = wa0 + wa1 + wb0 + wb1;

          if (ws > 1e-8) {
            const push = 0.76 * pen;
            const cw = smoothstep(0, 0.015, pen);
            acc[0][c0.a].addScaledVector(nAb, -(push * (wa0 / ws)));
            wt[0][c0.a] += cw;
            if (c0.a !== c0.b) {
              acc[0][c0.b].addScaledVector(nAb, -(push * (wa1 / ws)));
              wt[0][c0.b] += cw;
            }
            acc[1][c1.a].addScaledVector(nAb, push * (wb0 / ws));
            wt[1][c1.a] += cw;
            if (c1.a !== c1.b) {
              acc[1][c1.b].addScaledVector(nAb, push * (wb1 / ws));
              wt[1][c1.b] += cw;
            }
          }
        }
      }
    }

    for (let pi = 0; pi < 2; pi++) {
      for (const k of CORE_JOINTS) {
        if (wt[pi][k] > 1e-6) {
          p[pi][k].addScaledVector(acc[pi][k], 1 / Math.sqrt(1 + wt[pi][k]));
        }
      }

      if (gripW[pi] > 0.01) {
        const dv = p[pi].RightWrist.clone().sub(p[pi].LeftWrist);
        const cl = dv.length();
        if (cl > gripD[pi] + 0.005) {
          const corr = (0.40 * gripW[pi] * (cl - gripD[pi])) / cl;
          p[pi].LeftWrist.addScaledVector(dv, 0.5 * corr);
          p[pi].RightWrist.addScaledVector(dv, -0.5 * corr);
        }
      }

      for (const k of CORE_JOINTS) {
        const tether = INV_MASS[k] >= 0.8 ? 0.04 : 0.09;
        p[pi][k].lerp(frame[pi][k], tether);
      }

      for (let bp = 0; bp < 2; bp++) {
        const ba = {} as Record<CoreJoint, THREE.Vector3>;
        const bc = {} as Record<CoreJoint, number>;
        for (const k of CORE_JOINTS) {
          ba[k] = new THREE.Vector3();
          bc[k] = 0;
        }
        for (let bi = 0; bi < BONE_CONSTRAINTS.length; bi++) {
          const [a, b] = BONE_CONSTRAINTS[bi];
          const dv = p[pi][b].clone().sub(p[pi][a]);
          const cl = dv.length();
          const tl = origLens[pi][bi];
          if (cl > 1e-6 && tl > 1e-6) {
            const corr = (cl - tl) / cl;
            const wa = INV_MASS[a];
            const wb = INV_MASS[b];
            const ws = wa + wb;
            ba[a].addScaledVector(dv, corr * (wa / ws));
            bc[a] += 1;
            ba[b].addScaledVector(dv, -corr * (wb / ws));
            bc[b] += 1;
          }
        }
        for (const k of CORE_JOINTS) {
          if (bc[k] > 0) p[pi][k].addScaledVector(ba[k], 1 / bc[k]);
        }
      }

      for (const k of CORE_JOINTS) {
        const delta = p[pi][k].clone().sub(frame[pi][k]);
        const dl = delta.length();
        if (dl > maxDisp) {
          p[pi][k].copy(frame[pi][k]).addScaledVector(delta, maxDisp / dl);
        }
        if (p[pi][k].y < 0.02) p[pi][k].y = 0.02;
      }
    }
  }

  for (let pi = 0; pi < 2; pi++) {
    const sides: Array<'Left' | 'Right'> = ['Left', 'Right'];
    for (const s of sides) {
      const dw = p[pi][`${s}Wrist` as JointName].clone().sub(frame[pi][`${s}Wrist` as JointName]);
      p[pi][`${s}Hand` as JointName] = frame[pi][`${s}Hand` as JointName].clone().add(dw);
      p[pi][`${s}Fingers` as JointName] = frame[pi][`${s}Fingers` as JointName].clone().add(dw);
      const da = p[pi][`${s}Ankle` as JointName].clone().sub(frame[pi][`${s}Ankle` as JointName]);
      p[pi][`${s}Heel` as JointName] = frame[pi][`${s}Heel` as JointName].clone().add(da);
      p[pi][`${s}Toe` as JointName] = frame[pi][`${s}Toe` as JointName].clone().add(da);
    }
  }

  return p;
}
