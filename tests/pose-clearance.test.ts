import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, test } from 'node:test';
import * as THREE from 'three';
import { resolveFrameCollisions } from '../src/grapple3d/collisionSolver.ts';
import { DecodedFrame, decodeFrameString, GrappleDataset, JOINT_NAMES, mirrorFrame } from '../src/grapple3d/decoder.ts';
import { interpolateFramesCatmullRom } from '../src/grapple3d/poseSolver.ts';

const REPO_ROOT = path.resolve(import.meta.dirname ?? process.cwd(), '..');
const DATASET_PATH = path.join(REPO_ROOT, 'public', 'data', 'testCases.json');
const LIMB_SCALE = 0.92;
const MIN_SURFACE_CLEARANCE_M = 0.006;

// Calibrated capsule radii matching actual CC0 athlete.glb mesh surface thickness
const R_HEAD = 0.115;
const R_SHOULDER = 0.086 * LIMB_SCALE;
const R_FOREARM = 0.054;
const R_HAND = 0.055;
const R_THIGH = 0.098;
const R_SHIN = 0.064;

function segSegDist(
  a0: THREE.Vector3,
  a1: THREE.Vector3,
  b0: THREE.Vector3,
  b1: THREE.Vector3
): number {
  const u = a1.clone().sub(a0);
  const v = b1.clone().sub(b0);
  const w = a0.clone().sub(b0);
  const a = u.dot(u);
  const b = u.dot(v);
  const c = v.dot(v);
  const d = u.dot(w);
  const e = v.dot(w);
  const D = a * c - b * b;
  let sc: number;
  let tc: number;
  if (D < 1e-8) {
    sc = 0;
    tc = c > 1e-8 ? Math.max(0, Math.min(1, e / c)) : 0;
  } else {
    sc = Math.max(0, Math.min(1, (b * e - c * d) / D));
    tc = c > 1e-8 ? (b * sc + e) / c : 0;
    if (tc < 0) {
      tc = 0;
      sc = a > 1e-8 ? Math.max(0, Math.min(1, -d / a)) : 0;
    } else if (tc > 1) {
      tc = 1;
      sc = a > 1e-8 ? Math.max(0, Math.min(1, (b - d) / a)) : 0;
    }
  }
  return a0.clone().addScaledVector(u, sc).distanceTo(b0.clone().addScaledVector(v, tc));
}

function loadClipFrames(id: string): DecodedFrame[] {
  const ds = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf8')) as GrappleDataset;
  const clip = ds.cases.find((c) => c.id === id);
  assert.ok(clip, `Missing clip ${id}`);
  return clip.frames.map(decodeFrameString);
}

interface ClearanceViolation {
  check: string;
  clearanceM: number;
}

function auditFrameClearances(frame: DecodedFrame): ClearanceViolation[] {
  const violations: ClearanceViolation[] = [];
  const sides = ['Left', 'Right'] as const;

  for (const [aIdx, bIdx] of [[0, 1], [1, 0]] as const) {
    const a = frame[aIdx];
    const b = frame[bIdx];
    const nameA = aIdx === 0 ? 'Blue' : 'Red';
    const nameB = bIdx === 0 ? 'Blue' : 'Red';

    for (const sA of sides) {
      const elA = a[`${sA}Elbow`];
      const wrA = a[`${sA}Wrist`];
      const knA = a[`${sA}Knee`];
      const anA = a[`${sA}Ankle`];
      const shA = a[`${sA}Shoulder`];
      const hpA = a[`${sA}Hip`];

      // 1. Forearm/wrist vs opponent head/face
      const dFaHead = segSegDist(elA, wrA, b.Head, b.Head) - (R_FOREARM + R_HEAD);
      if (dFaHead < MIN_SURFACE_CLEARANCE_M) {
        violations.push({ check: `${nameA}.${sA}Forearm vs ${nameB}.Head`, clearanceM: dFaHead });
      }

      // 4a. Opponent head vs shoulder
      const dHeadSh = b.Head.distanceTo(shA) - (R_HEAD + R_SHOULDER);
      if (dHeadSh < MIN_SURFACE_CLEARANCE_M) {
        violations.push({ check: `${nameB}.Head vs ${nameA}.${sA}Shoulder`, clearanceM: dHeadSh });
      }

      // 4b. Opponent head vs thigh
      const dHeadTh = segSegDist(b.Head, b.Head, hpA, knA) - (R_HEAD + R_THIGH);
      if (dHeadTh < MIN_SURFACE_CLEARANCE_M) {
        violations.push({ check: `${nameB}.Head vs ${nameA}.${sA}Thigh`, clearanceM: dHeadTh });
      }

      for (const sB of sides) {
        const hpB = b[`${sB}Hip`];
        const knB = b[`${sB}Knee`];
        const wrB = b[`${sB}Wrist`];

        // 2. Knee/shin vs opponent thigh/glute
        const dShinThigh = segSegDist(knA, anA, hpB, knB) - (R_SHIN + R_THIGH);
        if (dShinThigh < MIN_SURFACE_CLEARANCE_M) {
          violations.push({ check: `${nameA}.${sA}Shin vs ${nameB}.${sB}Thigh`, clearanceM: dShinThigh });
        }

        // 3. Hand/finger centroid vs opponent hand/finger centroid
        const handCentA = a[`${sA}Hand`].clone().add(a[`${sA}Fingers`]).multiplyScalar(0.5);
        const handCentB = b[`${sB}Hand`].clone().add(b[`${sB}Fingers`]).multiplyScalar(0.5);
        const dHand = handCentA.distanceTo(handCentB) - (R_HAND * 2);
        if (dHand < MIN_SURFACE_CLEARANCE_M) {
          violations.push({ check: `${nameA}.${sA}Hand vs ${nameB}.${sB}Hand`, clearanceM: dHand });
        }
      }
    }
  }

  return violations;
}

const TEST_TARGETS: Array<{ clipId: string; frame: number; label: string }> = [
  { clipId: 'back_to_pre_web', frame: 0.0, label: 'L4607 f0.0' },
  { clipId: 'back_to_pre_web', frame: 1.0, label: 'L4607 f1.0' },
  { clipId: 'back_to_pre_web', frame: 1.5, label: 'L4607 f1.5' },
  { clipId: 'back_to_pre_web', frame: 2.0, label: 'L4607 f2.0' },
  { clipId: 'back_to_pre_web', frame: 2.4, label: 'L4607 f2.4' },
  { clipId: 'trap_far_arm', frame: 2.0, label: 'L4679 f2.0 (Panel 7)' },
  { clipId: 'to_spider_web', frame: 3.0, label: 'L4626 f3.0 (Panel 6)' },
  { clipId: 'to_spider_web', frame: 5.5, label: 'L4626 f5.5 (Panel 12)' },
];

describe('pose zero-clip clearance & NORMAL/MIRROR parity', () => {
  for (const target of TEST_TARGETS) {
    test(`${target.label} maintains >= ${(MIN_SURFACE_CLEARANCE_M * 1000).toFixed(0)} mm surface clearance in NORMAL and MIRROR`, () => {
      const raw = loadClipFrames(target.clipId);
      const interp = interpolateFramesCatmullRom(raw, target.frame);

      for (const iters of [4, 9] as const) {
        const solvedNormal = resolveFrameCollisions(interp, LIMB_SCALE, iters);
        const solvedMirror = resolveFrameCollisions(mirrorFrame(interp), LIMB_SCALE, iters);

        // Exact NORMAL/MIRROR parity check
        const mirroredBack = mirrorFrame(solvedMirror);
        let maxParityErr = 0;
        for (let pi = 0; pi < 2; pi++) {
          for (const k of JOINT_NAMES) {
            const d = solvedNormal[pi][k].distanceTo(mirroredBack[pi][k]);
            if (d > maxParityErr) maxParityErr = d;
          }
        }
        assert.ok(maxParityErr < 1e-6, `${target.label} (it=${iters}) NORMAL/MIRROR parity error ${maxParityErr} m >= 1e-6 m`);

        const normViolations = auditFrameClearances(solvedNormal);
        const mirrViolations = auditFrameClearances(solvedMirror);

        assert.equal(
          normViolations.length,
          0,
          `${target.label} (it=${iters}) NORMAL violations:\n  ${normViolations.map((v) => `${v.check}: ${(v.clearanceM * 1000).toFixed(1)} mm`).join('\n  ')}`
        );
        assert.equal(
          mirrViolations.length,
          0,
          `${target.label} (it=${iters}) MIRROR violations:\n  ${mirrViolations.map((v) => `${v.check}: ${(v.clearanceM * 1000).toFixed(1)} mm`).join('\n  ')}`
        );
      }
    });
  }
});
