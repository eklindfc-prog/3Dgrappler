import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, test } from 'node:test';
import * as THREE from 'three';
import { decodeFrameString, GrappleDataset, mirrorFrame } from '../src/grapple3d/decoder.ts';
import {
  interpolateFramesCatmullRom,
  SegmentMetaFile,
  solvePlayerPose,
} from '../src/grapple3d/poseSolver.ts';

const REPO_ROOT = path.resolve(import.meta.dirname ?? process.cwd(), '..');
const DATASET_PATH = path.join(REPO_ROOT, 'public', 'data', 'testCases.json');
const META_PATH = path.join(REPO_ROOT, 'public', 'assets', 'segment_meta.json');

interface ChainSpec {
  parent: string;
  child: string;
  maxTwistDeg: number;
  checkDistalGap?: boolean;
  /** Which bone's rest axis defines longitudinal twist. Defaults to child's rest +Y. */
  axisBone?: 'parent' | 'child';
  /** Also check step-to-step frame continuity (catches 180 deg up-vector flips). */
  maxStepJumpDeg?: number;
}

const CHAINS: ChainSpec[] = [
  // Spine chain
  { parent: 'pelvis', child: 'waist', maxTwistDeg: 55, maxStepJumpDeg: 45 },
  { parent: 'waist', child: 'chest', maxTwistDeg: 55, maxStepJumpDeg: 45 },
  { parent: 'chest', child: 'neck', maxTwistDeg: 55, maxStepJumpDeg: 45 },
  { parent: 'neck', child: 'head', maxTwistDeg: 45, maxStepJumpDeg: 45 },
  // Arms
  { parent: 'chest', child: 'upper_arm_L', maxTwistDeg: 140, maxStepJumpDeg: 65 },
  { parent: 'upper_arm_L', child: 'forearm_L', maxTwistDeg: 25, checkDistalGap: true, maxStepJumpDeg: 65 },
  { parent: 'forearm_L', child: 'hand_L', maxTwistDeg: 75, checkDistalGap: true, maxStepJumpDeg: 75 },
  { parent: 'chest', child: 'upper_arm_R', maxTwistDeg: 140, maxStepJumpDeg: 65 },
  { parent: 'upper_arm_R', child: 'forearm_R', maxTwistDeg: 25, checkDistalGap: true, maxStepJumpDeg: 65 },
  { parent: 'forearm_R', child: 'hand_R', maxTwistDeg: 75, checkDistalGap: true, maxStepJumpDeg: 75 },
  // Legs
  { parent: 'pelvis', child: 'thigh_L', maxTwistDeg: 120, maxStepJumpDeg: 65 },
  { parent: 'thigh_L', child: 'shin_L', maxTwistDeg: 25, checkDistalGap: true, maxStepJumpDeg: 65 },
  { parent: 'shin_L', child: 'foot_L', maxTwistDeg: 35, checkDistalGap: true, axisBone: 'parent', maxStepJumpDeg: 65 },
  { parent: 'pelvis', child: 'thigh_R', maxTwistDeg: 120, maxStepJumpDeg: 65 },
  { parent: 'thigh_R', child: 'shin_R', maxTwistDeg: 25, checkDistalGap: true, maxStepJumpDeg: 65 },
  { parent: 'shin_R', child: 'foot_R', maxTwistDeg: 35, checkDistalGap: true, axisBone: 'parent', maxStepJumpDeg: 65 },
];

function restQuat(meta: SegmentMetaFile, name: string): THREE.Quaternion {
  const [x, y, z, w] = meta.segments[name].restQuaternionXYZW;
  return new THREE.Quaternion(x, y, z, w).normalize();
}

/**
 * Signed twist angle (degrees in [-180, 180]) of relative bone deformation
 * qRel = (dP)^-1 * dC decomposed about the chosen rest-pose longitudinal axis.
 */
function relativeAxialTwistDeg(
  qP: THREE.Quaternion,
  qPRest: THREE.Quaternion,
  qC: THREE.Quaternion,
  qCRest: THREE.Quaternion,
  axisWorldRest: THREE.Vector3
): number {
  const dP = qP.clone().multiply(qPRest.clone().invert()).normalize();
  const dC = qC.clone().multiply(qCRest.clone().invert()).normalize();
  const qRel = dP.clone().invert().multiply(dC).normalize();
  const v = new THREE.Vector3(qRel.x, qRel.y, qRel.z);
  const proj = v.dot(axisWorldRest);
  const w = qRel.w;
  const len = Math.hypot(proj, w);
  if (len < 1e-8) return 0;
  let ang = (2 * Math.atan2(proj, w) * 180) / Math.PI;
  if (ang > 180) ang -= 360;
  if (ang < -180) ang += 360;
  return ang;
}

function quatAngleDeg(a: THREE.Quaternion, b: THREE.Quaternion): number {
  const d = Math.min(1, Math.abs(a.dot(b)));
  return (2 * Math.acos(d) * 180) / Math.PI;
}

describe('bone axial twist, continuity & pivot integrity', () => {
  const ds = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf8')) as GrappleDataset;
  const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8')) as SegmentMetaFile;

  for (const clip of ds.cases) {
    test(`clip "${clip.id}" stays within anatomical twist bounds and continuity (NORMAL & MIRROR)`, () => {
      const rawFrames = clip.frames.map(decodeFrameString);
      const maxF = Math.max(0, rawFrames.length - 1);
      const step = 0.1;
      const sampleCount = maxF === 0 ? 1 : Math.round(maxF / step) + 1;

      const violations: string[] = [];

      for (const mode of ['NORMAL', 'MIRROR'] as const) {
        const prevQuats: Array<Record<string, THREE.Quaternion> | null> = [null, null];

        for (let si = 0; si < sampleCount; si++) {
          const f = maxF === 0 ? 0 : Math.min(maxF, +(si * step).toFixed(4));
          const interp = interpolateFramesCatmullRom(rawFrames, f);
          const frame = mode === 'MIRROR' ? mirrorFrame(interp) : interp;

          for (let pi = 0; pi < 2; pi++) {
            const pLabel = pi === 0 ? 'Blue' : 'Red';
            const pose = solvePlayerPose(frame[pi], meta.segments, 0.92, { limitAnkleForContact: true });

            for (const ch of CHAINS) {
              const p = pose[ch.parent];
              const c = pose[ch.child];
              const qPRest = restQuat(meta, ch.parent);
              const qCRest = restQuat(meta, ch.child);
              const axisSrcQ = ch.axisBone === 'parent' ? qPRest : qCRest;
              const restAxis = new THREE.Vector3(0, 1, 0).applyQuaternion(axisSrcQ).normalize();

              const twist = relativeAxialTwistDeg(p.quaternion, qPRest, c.quaternion, qCRest, restAxis);
              if (Math.abs(twist) > ch.maxTwistDeg) {
                violations.push(
                  `${mode} f=${f.toFixed(1)} ${pLabel} ${ch.parent}->${ch.child}: twist=${twist.toFixed(1)}° (limit ±${ch.maxTwistDeg}°)`
                );
              }

              if (ch.checkDistalGap) {
                const restLen = meta.segments[ch.parent].restLength;
                const pTip = p.position
                  .clone()
                  .add(new THREE.Vector3(0, restLen * p.scale.y, 0).applyQuaternion(p.quaternion));
                const gap = pTip.distanceTo(c.position);
                if (gap > 0.002) {
                  violations.push(
                    `${mode} f=${f.toFixed(1)} ${pLabel} ${ch.parent}->${ch.child}: gap=${(gap * 1000).toFixed(2)}mm (>2mm)`
                  );
                }
              }

              if (prevQuats[pi] && ch.maxStepJumpDeg) {
                const jump = quatAngleDeg(prevQuats[pi]![ch.child], c.quaternion);
                if (jump > ch.maxStepJumpDeg) {
                  violations.push(
                    `${mode} f=${f.toFixed(1)} ${pLabel} ${ch.child}: stepJump=${jump.toFixed(1)}° (>${ch.maxStepJumpDeg}°)`
                  );
                }
              }
            }

            const cur: Record<string, THREE.Quaternion> = {};
            for (const [k, v] of Object.entries(pose)) cur[k] = v.quaternion.clone();
            prevQuats[pi] = cur;
          }
        }
      }

      assert.equal(
        violations.length,
        0,
        `Clip ${clip.id} has ${violations.length} bone-twist/gap/flip violations (showing first 30):\n  ${violations.slice(0, 30).join('\n  ')}`
      );
    });
  }
});
