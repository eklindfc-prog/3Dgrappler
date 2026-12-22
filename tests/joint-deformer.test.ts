import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, test } from 'node:test';
import * as THREE from 'three';
import { decodeFrameString, GrappleDataset, mirrorFrame } from '../src/grapple3d/decoder.ts';
import {
  computeSmoothedJointWeights,
  createJointDeformDrivers,
  SkinPrimitiveInput,
  updateJointDeformDrivers,
} from '../src/grapple3d/jointDeformer.ts';
import { SegmentMetaFile, solvePlayerPose } from '../src/grapple3d/poseSolver.ts';

const REPO_ROOT = path.resolve(import.meta.dirname ?? process.cwd(), '..');
const GLB_PATH = path.join(REPO_ROOT, 'public', 'models', 'athlete.glb');
const META_PATH = path.join(REPO_ROOT, 'public', 'assets', 'segment_meta.json');
const DATASET_PATH = path.join(REPO_ROOT, 'public', 'data', 'testCases.json');

const BONE_NAMES_IN_ORDER = [
  'pelvis',
  'waist',
  'chest',
  'neck',
  'head',
  'upper_arm_L',
  'forearm_L',
  'hand_L',
  'upper_arm_R',
  'forearm_R',
  'hand_R',
  'thigh_L',
  'shin_L',
  'foot_L',
  'thigh_R',
  'shin_R',
  'foot_R',
] as const;

const MIRROR_BONE_MAP = [0, 1, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13];

function loadAthletePrimitives(): SkinPrimitiveInput[] {
  const buf = fs.readFileSync(GLB_PATH);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  const bin = buf.subarray(20 + jsonLen + 8);
  const readAcc = (idx: number) => {
    const acc = gltf.accessors[idx];
    const bv = gltf.bufferViews[acc.bufferView];
    const off = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const comps = ({ SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 } as Record<string, number>)[acc.type];
    const count = acc.count * comps;
    if (acc.componentType === 5126) return new Float32Array(bin.buffer, bin.byteOffset + off, count);
    if (acc.componentType === 5123) return new Uint16Array(bin.buffer, bin.byteOffset + off, count);
    if (acc.componentType === 5121) return new Uint8Array(bin.buffer, bin.byteOffset + off, count);
    return new Uint32Array(bin.buffer, bin.byteOffset + off, count);
  };

  return gltf.meshes[0].primitives.map(
    (p: {
      material: number;
      attributes: { POSITION: number; JOINTS_0: number; WEIGHTS_0: number };
      indices: number;
    }) => ({
      slotName: gltf.materials[p.material].name,
      positions: readAcc(p.attributes.POSITION) as Float32Array,
      skinIndices: readAcc(p.attributes.JOINTS_0) as Uint8Array | Uint16Array,
      skinWeights: readAcc(p.attributes.WEIGHTS_0) as Float32Array,
      indices: readAcc(p.indices) as Uint16Array | Uint32Array,
    })
  );
}

describe('jointDeformer: seam-welded skin-weight smoothing on athlete.glb', () => {
  const prims = loadAthletePrimitives();
  const smoothed = computeSmoothedJointWeights(prims);

  test('preserves normalization, finiteness, and leaves head/palm/sole untouched', () => {
    assert.equal(smoothed.length, prims.length);
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi];
      const out = smoothed[pi];
      const vCount = prim.positions.length / 3;
      assert.equal(out.skinIndices.length, vCount * 4);
      assert.equal(out.skinWeights.length, vCount * 4);

      const isProtected =
        prim.slotName === 'mat_head' || prim.slotName === 'mat_palm' || prim.slotName === 'mat_sole';

      for (let vi = 0; vi < vCount; vi++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
          const idx = out.skinIndices[vi * 4 + k];
          const w = out.skinWeights[vi * 4 + k];
          assert.ok(Number.isFinite(w) && w >= -1e-6 && w <= 1.0001, `Invalid weight ${w}`);
          assert.ok(idx >= 0 && idx < 17, `Invalid bone index ${idx}`);
          sum += w;
          if (isProtected) {
            assert.equal(idx, prim.skinIndices[vi * 4 + k], `Protected slot ${prim.slotName} index changed`);
            assert.ok(
              Math.abs(w - prim.skinWeights[vi * 4 + k]) < 1e-6,
              `Protected slot ${prim.slotName} weight changed`
            );
          }
        }
        assert.ok(Math.abs(sum - 1) < 1e-4, `Weight sum ${sum} != 1 on slot ${prim.slotName} vert ${vi}`);
      }
    }
  });

  test('eliminates opposite-thigh bleed in hip/groin band and enforces X-symmetry', () => {
    let maxOppThighBleed = 0;
    let smoothedZoneChanges = 0;

    // Collect dense weights for X-symmetry verification
    const leftVerts: Array<{ x: number; y: number; z: number; dense: Float32Array }> = [];
    const rightVerts: Array<{ x: number; y: number; z: number; dense: Float32Array }> = [];

    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi];
      const out = smoothed[pi];
      const vCount = prim.positions.length / 3;
      for (let vi = 0; vi < vCount; vi++) {
        const x = prim.positions[vi * 3];
        const y = prim.positions[vi * 3 + 1];
        const z = prim.positions[vi * 3 + 2];

        const dense = new Float32Array(17);
        const origDense = new Float32Array(17);
        for (let k = 0; k < 4; k++) {
          dense[out.skinIndices[vi * 4 + k]] += out.skinWeights[vi * 4 + k];
          origDense[prim.skinIndices[vi * 4 + k]] += prim.skinWeights[vi * 4 + k];
        }

        let delta = 0;
        for (let b = 0; b < 17; b++) delta = Math.max(delta, Math.abs(dense[b] - origDense[b]));
        if (delta > 0.01) smoothedZoneChanges++;

        // Check opposite-thigh bleed away from sagittal midline in hip/groin region
        if (Math.abs(x) > 0.045 && y >= 0.76 && y <= 1.00) {
          const oppThigh = x > 0 ? 14 : 11;
          if (dense[oppThigh] > maxOppThighBleed) maxOppThighBleed = dense[oppThigh];
        }

        // Track interior shoulder/hip/knee vertices for exact L<->R symmetry check
        const inJointBand =
          (y >= 1.35 && y <= 1.51 && Math.abs(x) >= 0.12 && Math.abs(x) <= 0.23) ||
          (y >= 0.81 && y <= 0.97 && Math.abs(x) >= 0.04 && Math.abs(x) <= 0.19) ||
          (y >= 0.45 && y <= 0.53 && Math.abs(x) >= 0.09 && Math.abs(x) <= 0.21);
        if (inJointBand && prim.slotName !== 'mat_head') {
          if (x > 0.01) leftVerts.push({ x, y, z, dense });
          else if (x < -0.01) rightVerts.push({ x, y, z, dense });
        }
      }
    }

    assert.ok(smoothedZoneChanges > 200, `Expected >200 smoothed joint vertices, got ${smoothedZoneChanges}`);
    assert.ok(
      maxOppThighBleed < 0.02,
      `Expected opposite-thigh bleed < 0.02 in hip/groin band, got ${maxOppThighBleed.toFixed(4)}`
    );

    let paired = 0;
    let maxSymDiff = 0;
    for (const lv of leftVerts) {
      let bestD2 = 0.0025 * 0.0025;
      let bestR: (typeof rightVerts)[number] | null = null;
      for (const rv of rightVerts) {
        const dx = rv.x + lv.x;
        const dy = rv.y - lv.y;
        const dz = rv.z - lv.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestR = rv;
        }
      }
      if (!bestR) continue;
      paired++;
      for (let b = 0; b < 17; b++) {
        const diff = Math.abs(lv.dense[b] - bestR.dense[MIRROR_BONE_MAP[b]]);
        if (diff > maxSymDiff) maxSymDiff = diff;
      }
    }
    assert.ok(paired > 100, `Expected >100 mirrored joint vertex pairs, got ${paired}`);
    assert.ok(maxSymDiff < 1e-4, `Expected mirrored joint weight diff < 1e-4, got ${maxSymDiff}`);
  });
});

describe('jointDeformer: pose-space drivers rest zero, activation & NORMAL/MIRROR parity', () => {
  const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8')) as SegmentMetaFile;
  const ds = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf8')) as GrappleDataset;

  const restQuats = BONE_NAMES_IN_ORDER.map((name) => {
    const [x, y, z, w] = meta.segments[name].restQuaternionXYZW;
    return new THREE.Quaternion(x, y, z, w).normalize();
  });
  const restQuatsInv = restQuats.map((q) => q.clone().invert());

  test('returns exact zero across all 6 driver vectors at rest pose', () => {
    const bones = restQuats.map((q) => ({ quaternion: q.clone() }));
    const drivers = createJointDeformDrivers();
    updateJointDeformDrivers(drivers, bones, restQuats, restQuatsInv);

    for (const vec of [
      drivers.shoulderL,
      drivers.shoulderR,
      drivers.hipL,
      drivers.hipR,
      drivers.kneeL,
      drivers.kneeR,
    ]) {
      assert.ok(vec.length() < 1e-5, `Expected zero driver at rest, got (${vec.x}, ${vec.y}, ${vec.z}, ${vec.w})`);
    }
  });

  test('activates shoulder, hip, and knee drivers in [0..1] with exact NORMAL/MIRROR parity across all clips', () => {
    const dNorm = createJointDeformDrivers();
    const dMirr = createJointDeformDrivers();
    let peakShoulder = 0;
    let peakHip = 0;
    let peakKnee = 0;
    let maxParityErr = 0;

    for (const clip of ds.cases) {
      const sampleFrames = [clip.frames[0], clip.frames[Math.floor(clip.frames.length / 2)], clip.frames[clip.frames.length - 1]];
      for (const raw of sampleFrames) {
        const normFrame = decodeFrameString(raw);
        const mirrFrame = mirrorFrame(normFrame);

        for (let pi = 0; pi < 2; pi++) {
          const poseN = solvePlayerPose(normFrame[pi], meta.segments, 0.92, normFrame[1 - pi]);
          const poseM = solvePlayerPose(mirrFrame[pi], meta.segments, 0.92, mirrFrame[1 - pi]);

          const bonesN = BONE_NAMES_IN_ORDER.map((name) => ({ quaternion: poseN[name].quaternion }));
          const bonesM = BONE_NAMES_IN_ORDER.map((name) => ({ quaternion: poseM[name].quaternion }));

          updateJointDeformDrivers(dNorm, bonesN, restQuats, restQuatsInv);
          updateJointDeformDrivers(dMirr, bonesM, restQuats, restQuatsInv);

          for (const v of [dNorm.shoulderL, dNorm.shoulderR, dNorm.hipL, dNorm.hipR, dNorm.kneeL, dNorm.kneeR]) {
            for (const c of [v.x, v.y, v.z, v.w]) {
              assert.ok(Number.isFinite(c) && c >= -1e-6 && c <= 1.0001, `Driver out of [0..1]: ${c}`);
            }
          }

          peakShoulder = Math.max(peakShoulder, dNorm.shoulderL.x, dNorm.shoulderR.x, dNorm.shoulderL.y, dNorm.shoulderR.y);
          peakHip = Math.max(peakHip, dNorm.hipL.x, dNorm.hipR.x, dNorm.hipL.y, dNorm.hipR.y);
          peakKnee = Math.max(peakKnee, dNorm.kneeL.x, dNorm.kneeR.x);

          const pairs: Array<[THREE.Vector4, THREE.Vector4]> = [
            [dNorm.shoulderL, dMirr.shoulderR],
            [dNorm.shoulderR, dMirr.shoulderL],
            [dNorm.hipL, dMirr.hipR],
            [dNorm.hipR, dMirr.hipL],
            [dNorm.kneeL, dMirr.kneeR],
            [dNorm.kneeR, dMirr.kneeL],
          ];
          for (const [a, b] of pairs) {
            const err = Math.max(
              Math.abs(a.x - b.x),
              Math.abs(a.y - b.y),
              Math.abs(a.z - b.z),
              Math.abs(a.w - b.w)
            );
            if (err > maxParityErr) maxParityErr = err;
          }
        }
      }
    }

    assert.ok(peakShoulder > 0.65, `Expected strong shoulder driver activation (>0.65), got ${peakShoulder.toFixed(3)}`);
    assert.ok(peakHip > 0.65, `Expected strong hip driver activation (>0.65), got ${peakHip.toFixed(3)}`);
    assert.ok(peakKnee > 0.65, `Expected strong knee driver activation (>0.65), got ${peakKnee.toFixed(3)}`);
    assert.ok(maxParityErr < 1e-4, `Expected NORMAL/MIRROR driver parity < 1e-4, got ${maxParityErr}`);
  });
});
