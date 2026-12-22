import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, test } from 'node:test';
import * as THREE from 'three';
import { resolveFrameCollisions } from '../src/grapple3d/collisionSolver.ts';
import { decodeFrameString, GrappleDataset, mirrorFrame, PlayerJoints } from '../src/grapple3d/decoder.ts';
import {
  boneMatrixToRigidDualQuat,
  DQS_MAX_LIFT_M,
  extractRigidRotationFromMat4,
  mat3ToUnitQuatVec4,
  skinVertexDqs,
  skinVertexLbs,
} from '../src/grapple3d/dqsSkinning.ts';
import {
  interpolateFramesCatmullRom,
  SegmentMetaFile,
  SolvedPlayerPose,
  solvePlayerPose,
} from '../src/grapple3d/poseSolver.ts';

const REPO_ROOT = path.resolve(import.meta.dirname ?? process.cwd(), '..');
const GLB_PATH = path.join(REPO_ROOT, 'public', 'models', 'athlete.glb');
const DATASET_PATH = path.join(REPO_ROOT, 'public', 'data', 'testCases.json');
const META_PATH = path.join(REPO_ROOT, 'public', 'assets', 'segment_meta.json');

interface ParsedPrim {
  materialName: string;
  pos: Float32Array;
  norm: Float32Array;
  joints: Uint8Array | Uint16Array;
  weights: Float32Array;
  vertexCount: number;
}

interface ParsedAthleteGlb {
  jointNames: string[];
  boneInverses: THREE.Matrix4[];
  primitives: ParsedPrim[];
}

function parseAthleteGlb(filePath: string): ParsedAthleteGlb {
  const buf = fs.readFileSync(filePath);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  assert.equal(dv.getUint32(0, true), 0x46546c67, 'Invalid GLB magic');
  let offset = 12;
  let gltf: any = null;
  let binChunk: Buffer | null = null;
  while (offset < buf.byteLength) {
    const chunkLen = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    const start = offset + 8;
    if (chunkType === 0x4e4f534a) {
      gltf = JSON.parse(buf.subarray(start, start + chunkLen).toString('utf8'));
    } else if (chunkType === 0x004e4942) {
      binChunk = buf.subarray(start, start + chunkLen);
    }
    offset = start + chunkLen;
  }
  assert.ok(gltf && binChunk, 'Missing JSON or BIN chunk in athlete.glb');

  const readAccessor = (accIdx: number): Float32Array | Uint16Array | Uint8Array => {
    const acc = gltf.accessors[accIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const typeCounts: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
    const compCount = typeCounts[acc.type] * acc.count;
    const byteOff = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const slice = binChunk!.subarray(byteOff, byteOff + compCount * (acc.componentType === 5121 ? 1 : acc.componentType === 5123 ? 2 : 4));
    if (acc.componentType === 5126) return new Float32Array(slice.buffer, slice.byteOffset, compCount);
    if (acc.componentType === 5123) return new Uint16Array(slice.buffer, slice.byteOffset, compCount);
    if (acc.componentType === 5121) return new Uint8Array(slice.buffer, slice.byteOffset, compCount);
    throw new Error(`Unsupported componentType ${acc.componentType}`);
  };

  const skin = gltf.skins[0];
  const jointNames: string[] = skin.joints.map((ni: number) => gltf.nodes[ni].name);
  const ibmArr = readAccessor(skin.inverseBindMatrices) as Float32Array;
  const boneInverses: THREE.Matrix4[] = [];
  for (let i = 0; i < jointNames.length; i++) {
    const m = new THREE.Matrix4();
    m.fromArray(ibmArr, i * 16);
    boneInverses.push(m);
  }

  const primitives: ParsedPrim[] = [];
  for (const mesh of gltf.meshes) {
    for (const prim of mesh.primitives) {
      const materialName = gltf.materials[prim.material]?.name ?? 'unknown';
      const pos = readAccessor(prim.attributes.POSITION) as Float32Array;
      const norm = readAccessor(prim.attributes.NORMAL) as Float32Array;
      const joints = readAccessor(prim.attributes.JOINTS_0) as Uint8Array | Uint16Array;
      const weights = readAccessor(prim.attributes.WEIGHTS_0) as Float32Array;
      primitives.push({ materialName, pos, norm, joints, weights, vertexCount: pos.length / 3 });
    }
  }

  return { jointNames, boneInverses, primitives };
}

interface BoneCapsule {
  a: THREE.Vector3;
  b: THREE.Vector3;
  r: number;
}

function buildAnatomicalCapsules(pose: SolvedPlayerPose, jm: PlayerJoints, meta: SegmentMetaFile, ts: number): BoneCapsule[] {
  const hipMid = jm.LeftHip.clone().add(jm.RightHip).multiplyScalar(0.5);
  const caps: BoneCapsule[] = [
    { a: jm.LeftHip, b: jm.RightHip, r: 0.135 * ts },
    { a: hipMid, b: jm.Core, r: 0.145 * ts },
    { a: jm.Core, b: jm.Neck, r: 0.155 * ts },
    { a: jm.LeftShoulder, b: jm.RightShoulder, r: 0.125 * ts },
    { a: jm.Neck, b: jm.Head, r: 0.085 * ts },
    { a: jm.Head, b: jm.Head.clone().add(new THREE.Vector3(0, 0.12, 0).applyQuaternion(pose.head.quaternion)), r: 0.115 },
    { a: jm.LeftShoulder, b: jm.LeftElbow, r: 0.085 * ts },
    { a: jm.RightShoulder, b: jm.RightElbow, r: 0.085 * ts },
    { a: jm.LeftElbow, b: jm.LeftWrist, r: 0.072 * ts },
    { a: jm.RightElbow, b: jm.RightWrist, r: 0.072 * ts },
    { a: jm.LeftWrist, b: jm.LeftFingers, r: 0.068 },
    { a: jm.RightWrist, b: jm.RightFingers, r: 0.068 },
    { a: jm.LeftHip, b: jm.LeftKnee, r: 0.115 * ts },
    { a: jm.RightHip, b: jm.RightKnee, r: 0.115 * ts },
    { a: jm.LeftKnee, b: jm.LeftAnkle, r: 0.085 * ts },
    { a: jm.RightKnee, b: jm.RightAnkle, r: 0.085 * ts },
    { a: jm.LeftHeel, b: jm.LeftToe, r: 0.072 },
    { a: jm.RightHeel, b: jm.RightToe, r: 0.072 },
  ];
  // Also include posed hand & foot distal extents (since hand/foot orientations are anatomically clamped)
  for (const tag of ['L', 'R'] as const) {
    const handTf = pose[`hand_${tag}`];
    const handTip = handTf.position
      .clone()
      .add(new THREE.Vector3(0, meta.segments[`hand_${tag}`].restLength * handTf.scale.y, 0).applyQuaternion(handTf.quaternion));
    caps.push({ a: handTf.position, b: handTip, r: 0.068 });

    const footTf = pose[`foot_${tag}`];
    const footTip = footTf.position
      .clone()
      .add(new THREE.Vector3(0, 0, meta.segments[`foot_${tag}`].restLength * footTf.scale.z).applyQuaternion(footTf.quaternion));
    caps.push({ a: footTf.position, b: footTip, r: 0.075 });
  }
  return caps;
}

function distToSegment(p: THREE.Vector3, a: THREE.Vector3, b: THREE.Vector3): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const abz = b.z - a.z;
  const ab2 = abx * abx + aby * aby + abz * abz;
  let t = 0;
  if (ab2 > 1e-10) {
    t = ((p.x - a.x) * abx + (p.y - a.y) * aby + (p.z - a.z) * abz) / ab2;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = p.x - (a.x + abx * t);
  const dy = p.y - (a.y + aby * t);
  const dz = p.z - (a.z + abz * t);
  return Math.hypot(dx, dy, dz);
}

function minDistOutsideCapsules(p: THREE.Vector3, caps: readonly BoneCapsule[]): number {
  let best = Infinity;
  for (let i = 0; i < caps.length; i++) {
    const c = caps[i];
    const d = Math.max(0, distToSegment(p, c.a, c.b) - c.r);
    if (d < best) best = d;
  }
  return best;
}

function buildBoneMatrices(
  pose: SolvedPlayerPose,
  jointNames: readonly string[],
  boneInverses: readonly THREE.Matrix4[]
): THREE.Matrix4[] {
  const worldMat = new THREE.Matrix4();
  return jointNames.map((name, i) => {
    const tf = pose[name];
    worldMat.compose(tf.position, tf.quaternion, tf.scale);
    return new THREE.Matrix4().multiplyMatrices(worldMat, boneInverses[i]);
  });
}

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
  const proj = qRel.x * axisWorldRest.x + qRel.y * axisWorldRest.y + qRel.z * axisWorldRest.z;
  const len = Math.hypot(proj, qRel.w);
  if (len < 1e-8) return 0;
  let ang = (2 * Math.atan2(proj, qRel.w) * 180) / Math.PI;
  if (ang > 180) ang -= 360;
  if (ang < -180) ang += 360;
  return ang;
}

function quatAngleDeg(a: THREE.Quaternion, b: THREE.Quaternion): number {
  return (2 * Math.acos(Math.min(1, Math.abs(a.dot(b)))) * 180) / Math.PI;
}

describe('DQS scale-free math, A/B skinning bounds & Line 4626 twist integrity', () => {
  const glb = parseAthleteGlb(GLB_PATH);
  const ds = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf8')) as GrappleDataset;
  const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8')) as SegmentMetaFile;
  const restPivots = glb.jointNames.map((name) => {
    const rp = meta.segments[name].restPosition;
    return new THREE.Vector3(rp[0], rp[1], rp[2]);
  });

  test('extractRigidRotationFromMat4 removes non-uniform scale & rest-rotation shear exactly', () => {
    const qRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.45, -0.7, 0.85));
    const qPose = new THREE.Quaternion().setFromEuler(new THREE.Euler(-1.1, 0.9, -0.4));
    const pRest = new THREE.Vector3(-0.24, 1.38, 0.05);
    const pPose = new THREE.Vector3(0.42, 0.77, -0.31);

    for (const scale of [
      new THREE.Vector3(0.92, 1.19, 0.92),
      new THREE.Vector3(1.0, 1.32, 1.0),
      new THREE.Vector3(0.88, 0.72, 1.05),
    ]) {
      const wPose = new THREE.Matrix4().compose(pPose, qPose, scale);
      const wRestInv = new THREE.Matrix4().compose(pRest, qRest, new THREE.Vector3(1, 1, 1)).invert();
      const boneMat = new THREE.Matrix4().multiplyMatrices(wPose, wRestInv);

      const rot = extractRigidRotationFromMat4(boneMat);
      const qExtracted = mat3ToUnitQuatVec4(rot);
      const qExpected = qPose.clone().multiply(qRest.clone().invert()).normalize();
      const dot = Math.abs(
        qExtracted.x * qExpected.x +
          qExtracted.y * qExpected.y +
          qExtracted.z * qExpected.z +
          qExtracted.w * qExpected.w
      );
      assert.ok(dot > 1 - 1e-5, `Polar extraction rotation mismatch: dot=${dot}`);

      const dq = boneMatrixToRigidDualQuat(boneMat, pRest);
      assert.ok(Number.isFinite(dq.qr.x) && Number.isFinite(dq.qd.w), 'Non-finite DQ');
      const pivotAfter = pRest.clone();
      const rPivot = skinVertexDqs(
        pivotAfter,
        new THREE.Vector3(0, 1, 0),
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [boneMat],
        [pRest]
      );
      assert.ok(
        rPivot.position.distanceTo(pPose) < 1e-5,
        `Pivot drift: ${rPivot.position.distanceTo(pPose)}m`
      );
    }
  });

  test('antipodal hemisphere alignment and near-zero blend norm never produce NaN/Inf', () => {
    const m0 = new THREE.Matrix4().makeRotationY(0.1);
    const m1 = new THREE.Matrix4().makeRotationY(Math.PI + 0.1); // near 180 deg away
    const res = skinVertexDqs(
      new THREE.Vector3(0.1, 1.2, 0.05),
      new THREE.Vector3(0, 0, 1),
      [0, 1, 0, 0],
      [0.5, 0.5, 0, 0],
      [m0, m1],
      [new THREE.Vector3(0, 1.0, 0), new THREE.Vector3(0, 1.0, 0)]
    );
    assert.ok(Number.isFinite(res.position.x) && Number.isFinite(res.position.y) && Number.isFinite(res.position.z));
    assert.ok(Number.isFinite(res.normal.x) && Number.isFinite(res.normal.y) && Number.isFinite(res.normal.z));
    assert.ok(Math.abs(res.normal.length() - 1) < 1e-4, `Normal length=${res.normal.length()}`);
  });

  test('rest pose preserves exact athlete.glb bind geometry (< 0.1 mm) for both DQS and LBS', () => {
    const restPose: SolvedPlayerPose = {};
    for (const name of glb.jointNames) {
      const seg = meta.segments[name];
      restPose[name] = {
        position: new THREE.Vector3(...seg.restPosition),
        quaternion: new THREE.Quaternion(...seg.restQuaternionXYZW).normalize(),
        scale: new THREE.Vector3(1, 1, 1),
      };
    }
    const boneMats = buildBoneMatrices(restPose, glb.jointNames, glb.boneInverses);
    let maxDqsErr = 0;
    let maxLbsErr = 0;
    const v = new THREE.Vector3();
    const n = new THREE.Vector3();
    for (const prim of glb.primitives) {
      for (let vi = 0; vi < prim.vertexCount; vi++) {
        v.set(prim.pos[vi * 3], prim.pos[vi * 3 + 1], prim.pos[vi * 3 + 2]);
        n.set(prim.norm[vi * 3], prim.norm[vi * 3 + 1], prim.norm[vi * 3 + 2]);
        const idx: [number, number, number, number] = [
          prim.joints[vi * 4],
          prim.joints[vi * 4 + 1],
          prim.joints[vi * 4 + 2],
          prim.joints[vi * 4 + 3],
        ];
        const w: [number, number, number, number] = [
          prim.weights[vi * 4],
          prim.weights[vi * 4 + 1],
          prim.weights[vi * 4 + 2],
          prim.weights[vi * 4 + 3],
        ];
        const dqs = skinVertexDqs(v, n, idx, w, boneMats, restPivots);
        const lbs = skinVertexLbs(v, n, idx, w, boneMats);
        maxDqsErr = Math.max(maxDqsErr, dqs.position.distanceTo(v));
        maxLbsErr = Math.max(maxLbsErr, lbs.position.distanceTo(v));
      }
    }
    assert.ok(maxDqsErr < 1e-4, `Rest DQS drift=${maxDqsErr}m`);
    assert.ok(maxLbsErr < 1e-4, `Rest LBS drift=${maxLbsErr}m`);
  });

  test('Line 4626 (to_spider_web) A/B DQS vs LBS stays finite, seam-tight, and <= 0.15 m from bone capsules at 0.92x & 1.00x', () => {
    const clip = ds.cases.find((c) => c.id === 'to_spider_web')!;
    assert.ok(clip, 'Missing to_spider_web clip');
    const rawFrames = clip.frames.map(decodeFrameString);
    const sampleFrames = [0, 1.5, 2.25, 3.0, 4.0, 5.5];

    const v = new THREE.Vector3();
    const n = new THREE.Vector3();

    for (const ts of [0.92, 1.0]) {
      let worstOverCapDqs = 0;
      let worstOverCapLbs = 0;
      let worstOverCapLabel = '';
      let maxDqsVsLbs = 0;
      let nonFiniteCount = 0;

      for (const f of sampleFrames) {
        const frame = resolveFrameCollisions(interpolateFramesCatmullRom(rawFrames, f), ts);
        for (let pi = 0; pi < 2; pi++) {
          const pose = solvePlayerPose(frame[pi], meta.segments, ts);
          const boneMats = buildBoneMatrices(pose, glb.jointNames, glb.boneInverses);
          const caps = buildAnatomicalCapsules(pose, frame[pi], meta, ts);

          // Check seam consistency at f=3.0 (exact mid-transition frame)
          const seamPositions = f === 3.0 ? new Map<string, THREE.Vector3>() : null;
          let maxSeamCrack = 0;

          for (const prim of glb.primitives) {
            for (let vi = 0; vi < prim.vertexCount; vi++) {
              v.set(prim.pos[vi * 3], prim.pos[vi * 3 + 1], prim.pos[vi * 3 + 2]);
              n.set(prim.norm[vi * 3], prim.norm[vi * 3 + 1], prim.norm[vi * 3 + 2]);
              const idx: [number, number, number, number] = [
                prim.joints[vi * 4],
                prim.joints[vi * 4 + 1],
                prim.joints[vi * 4 + 2],
                prim.joints[vi * 4 + 3],
              ];
              const w: [number, number, number, number] = [
                prim.weights[vi * 4],
                prim.weights[vi * 4 + 1],
                prim.weights[vi * 4 + 2],
                prim.weights[vi * 4 + 3],
              ];

              const dqs = skinVertexDqs(v, n, idx, w, boneMats, restPivots);
              const lbs = skinVertexLbs(v, n, idx, w, boneMats);

              if (
                !Number.isFinite(dqs.position.x) ||
                !Number.isFinite(dqs.position.y) ||
                !Number.isFinite(dqs.position.z) ||
                !Number.isFinite(dqs.normal.x) ||
                !Number.isFinite(lbs.position.x)
              ) {
                nonFiniteCount++;
                continue;
              }

              const diff = dqs.position.distanceTo(lbs.position);
              if (diff > maxDqsVsLbs) maxDqsVsLbs = diff;

              const dCapDqs = minDistOutsideCapsules(dqs.position, caps);
              const dCapLbs = minDistOutsideCapsules(lbs.position, caps);
              if (dCapDqs > worstOverCapDqs) {
                worstOverCapDqs = dCapDqs;
                worstOverCapLabel = `ts=${ts} f=${f} p${pi} ${prim.materialName} v${vi} bind=(${v.x.toFixed(3)},${v.y.toFixed(3)},${v.z.toFixed(3)})`;
              }
              if (dCapLbs > worstOverCapLbs) worstOverCapLbs = dCapLbs;

              if (seamPositions) {
                const key = `${Math.round(v.x * 1e4)},${Math.round(v.y * 1e4)},${Math.round(v.z * 1e4)}`;
                const prev = seamPositions.get(key);
                if (prev) {
                  const crack = prev.distanceTo(dqs.position);
                  if (crack > maxSeamCrack) maxSeamCrack = crack;
                } else {
                  seamPositions.set(key, dqs.position.clone());
                }
              }
            }
          }

          assert.ok(maxSeamCrack < 1e-4, `Seam crack at ts=${ts} f=3.0 p${pi}: ${(maxSeamCrack * 1000).toFixed(3)}mm`);
        }
      }

      assert.equal(nonFiniteCount, 0, `Found ${nonFiniteCount} non-finite vertices at ts=${ts}`);
      assert.ok(
        maxDqsVsLbs <= DQS_MAX_LIFT_M + 1e-4,
        `DQS-vs-LBS divergence ${(maxDqsVsLbs * 1000).toFixed(1)}mm exceeded cap ${(DQS_MAX_LIFT_M * 1000).toFixed(1)}mm at ts=${ts}`
      );
      assert.ok(
        worstOverCapDqs <= 0.15,
        `DQS spike > 0.15m at ts=${ts}: ${(worstOverCapDqs * 1000).toFixed(1)}mm (${worstOverCapLabel}); LBS=${(worstOverCapLbs * 1000).toFixed(1)}mm`
      );
    }
  });

  test('Line 4626 collision-solved pose has zero twist flips, zero backwards ankles, and bounded wrist flexion (NORMAL & MIRROR)', () => {
    const clip = ds.cases.find((c) => c.id === 'to_spider_web')!;
    const rawFrames = clip.frames.map(decodeFrameString);
    const maxF = rawFrames.length - 1;
    const step = 0.1;
    const sampleCount = Math.round(maxF / step) + 1;

    const restQ = (name: string) => new THREE.Quaternion(...meta.segments[name].restQuaternionXYZW).normalize();
    const chains = [
      { parent: 'pelvis', child: 'waist', maxTwist: 55, maxJump: 45 },
      { parent: 'waist', child: 'chest', maxTwist: 55, maxJump: 45 },
      { parent: 'chest', child: 'neck', maxTwist: 55, maxJump: 45 },
      { parent: 'neck', child: 'head', maxTwist: 45, maxJump: 45 },
      { parent: 'chest', child: 'upper_arm_L', maxTwist: 140, maxJump: 65 },
      { parent: 'upper_arm_L', child: 'forearm_L', maxTwist: 25, maxJump: 65 },
      { parent: 'forearm_L', child: 'hand_L', maxTwist: 75, maxJump: 75 },
      { parent: 'chest', child: 'upper_arm_R', maxTwist: 140, maxJump: 65 },
      { parent: 'upper_arm_R', child: 'forearm_R', maxTwist: 25, maxJump: 65 },
      { parent: 'forearm_R', child: 'hand_R', maxTwist: 75, maxJump: 75 },
      { parent: 'pelvis', child: 'thigh_L', maxTwist: 120, maxJump: 65 },
      { parent: 'thigh_L', child: 'shin_L', maxTwist: 25, maxJump: 65 },
      { parent: 'shin_L', child: 'foot_L', maxTwist: 35, maxJump: 65, parentAxis: true },
      { parent: 'pelvis', child: 'thigh_R', maxTwist: 120, maxJump: 65 },
      { parent: 'thigh_R', child: 'shin_R', maxTwist: 25, maxJump: 65 },
      { parent: 'shin_R', child: 'foot_R', maxTwist: 35, maxJump: 65, parentAxis: true },
    ];

    const violations: string[] = [];
    for (const mode of ['NORMAL', 'MIRROR'] as const) {
      const prev: Array<Record<string, THREE.Quaternion> | null> = [null, null];
      for (let si = 0; si < sampleCount; si++) {
        const f = Math.min(maxF, +(si * step).toFixed(4));
        const base = interpolateFramesCatmullRom(rawFrames, f);
        const frame = resolveFrameCollisions(mode === 'MIRROR' ? mirrorFrame(base) : base, 0.92);
        for (let pi = 0; pi < 2; pi++) {
          const pose = solvePlayerPose(frame[pi], meta.segments, 0.92);
          for (const ch of chains) {
            const qPRest = restQ(ch.parent);
            const qCRest = restQ(ch.child);
            const axis = new THREE.Vector3(0, 1, 0).applyQuaternion(ch.parentAxis ? qPRest : qCRest).normalize();
            const tw = relativeAxialTwistDeg(pose[ch.parent].quaternion, qPRest, pose[ch.child].quaternion, qCRest, axis);
            if (Math.abs(tw) > ch.maxTwist) {
              violations.push(`${mode} f=${f.toFixed(1)} p${pi} ${ch.parent}->${ch.child} twist=${tw.toFixed(1)}°`);
            }
            if (prev[pi]) {
              const jump = quatAngleDeg(prev[pi]![ch.child], pose[ch.child].quaternion);
              if (jump > ch.maxJump) {
                violations.push(`${mode} f=${f.toFixed(1)} p${pi} ${ch.child} jump=${jump.toFixed(1)}°`);
              }
            }
          }
          // Verify zero backwards ankles & anatomical wrist flexion cone (<= 80 deg)
          for (const [side, tag] of [
            ['Left', 'L'],
            ['Right', 'R'],
          ] as const) {
            const zToe = frame[pi][`${side}Toe`].clone().sub(frame[pi][`${side}Heel`]).normalize();
            const zFt = new THREE.Vector3(0, 0, 1).applyQuaternion(pose[`foot_${tag}`].quaternion).normalize();
            if (zFt.dot(zToe) < 0.3) {
              violations.push(`${mode} f=${f.toFixed(1)} p${pi} foot_${tag} misaligned dot(zFt,zToe)=${zFt.dot(zToe).toFixed(3)}`);
            }
            const uFa = new THREE.Vector3(0, 1, 0).applyQuaternion(pose[`forearm_${tag}`].quaternion).normalize();
            const uHand = new THREE.Vector3(0, 1, 0).applyQuaternion(pose[`hand_${tag}`].quaternion).normalize();
            const wBend = (Math.acos(Math.max(-1, Math.min(1, uFa.dot(uHand)))) * 180) / Math.PI;
            if (wBend > 80.5) {
              violations.push(`${mode} f=${f.toFixed(1)} p${pi} wrist_${tag} fold=${wBend.toFixed(1)}° (>80°)`);
            }
          }
          const cur: Record<string, THREE.Quaternion> = {};
          for (const [k, v] of Object.entries(pose)) cur[k] = v.quaternion.clone();
          prev[pi] = cur;
        }
      }
    }
    assert.equal(violations.length, 0, `Line 4626 collision-solved violations:\n  ${violations.slice(0, 20).join('\n  ')}`);
  });
});
