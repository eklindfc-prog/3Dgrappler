import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, test } from 'node:test';

const REPO_ROOT = path.resolve(import.meta.dirname ?? process.cwd(), '..');
const CANDIDATE_PATH = path.join(REPO_ROOT, 'public', 'models', 'athlete.glb');
const SPEC_PATH = path.join(REPO_ROOT, 'assets', 'raw', 'skeleton_spec.json');

const REQUIRED_ATTRIBUTES = [
  'POSITION',
  'NORMAL',
  'TEXCOORD_0',
  'COLOR_0',
  'JOINTS_0',
  'WEIGHTS_0',
] as const;

const EXPECTED_MATERIAL_SLOTS = [
  'mat_head',
  'mat_rashguard',
  'mat_shorts',
  'mat_arm_lower',
  'mat_leg_lower',
  'mat_skin',
  'mat_palm',
  'mat_sole',
] as const;

const MAX_TRIANGLES = 24_000;
const MAX_FILE_BYTES = 2_000_000; // 2.0 MB
const TARGET_HEIGHT_M = 1.822;
const HEIGHT_TOL_M = 0.01;
const CENTER_X_TOL_M = 0.005;
const WEIGHT_SUM_TOL = 1e-4;
const SYMMETRY_POS_TOL_M = 2e-3;
const SYMMETRY_WEIGHT_TOL = 2e-3;
const UV_EPS = 1e-4;

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4';
  min?: number[];
  max?: number[];
}

interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
}

interface GltfNode {
  name?: string;
  children?: number[];
  mesh?: number;
  skin?: number;
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}

interface GltfPrimitive {
  attributes: Record<string, number>;
  indices?: number;
  material?: number;
}

interface GltfJson {
  nodes?: GltfNode[];
  skins?: Array<{ name?: string; joints: number[]; skeleton?: number }>;
  meshes?: Array<{ name?: string; primitives: GltfPrimitive[] }>;
  materials?: Array<{ name?: string }>;
  accessors?: GltfAccessor[];
  bufferViews?: GltfBufferView[];
}

interface SkeletonSpec {
  exportedSkeletonGlb: { exportedJointOrder: string[] };
  bones: Array<{ index: number; name: string; parentName: string | null }>;
}

const COMPONENT_SIZES: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

const TYPE_COUNTS: Record<GltfAccessor['type'], number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
};

function parseGlb(buffer: Buffer): { json: GltfJson; bin: Buffer } {
  assert.ok(buffer.length >= 20, 'GLB buffer too short');
  assert.equal(buffer.readUInt32LE(0), 0x46546c67, 'Invalid GLB magic');
  assert.equal(buffer.readUInt32LE(4), 2, 'Expected glTF version 2');
  const jsonLen = buffer.readUInt32LE(12);
  assert.equal(buffer.readUInt32LE(16), 0x4e4f534a, 'First chunk must be JSON');
  const json = JSON.parse(buffer.subarray(20, 20 + jsonLen).toString('utf8')) as GltfJson;
  const binHeaderOffset = 20 + jsonLen;
  let bin = Buffer.alloc(0);
  if (binHeaderOffset + 8 <= buffer.length) {
    const binLen = buffer.readUInt32LE(binHeaderOffset);
    assert.equal(buffer.readUInt32LE(binHeaderOffset + 4), 0x004e4942, 'Second chunk must be BIN');
    bin = buffer.subarray(binHeaderOffset + 8, binHeaderOffset + 8 + binLen);
  }
  return { json, bin };
}

function readComponent(buf: Buffer, offset: number, componentType: number, normalized = false): number {
  switch (componentType) {
    case 5120: {
      const v = buf.readInt8(offset);
      return normalized ? Math.max(v / 127, -1) : v;
    }
    case 5121: {
      const v = buf.readUInt8(offset);
      return normalized ? v / 255 : v;
    }
    case 5122: {
      const v = buf.readInt16LE(offset);
      return normalized ? Math.max(v / 32767, -1) : v;
    }
    case 5123: {
      const v = buf.readUInt16LE(offset);
      return normalized ? v / 65535 : v;
    }
    case 5125:
      return buf.readUInt32LE(offset);
    case 5126:
      return buf.readFloatLE(offset);
    default:
      throw new Error(`Unsupported componentType ${componentType}`);
  }
}

function readAccessorValues(gltf: GltfJson, bin: Buffer, accessorIndex: number): number[] {
  const acc = gltf.accessors?.[accessorIndex];
  assert.ok(acc, `Missing accessor ${accessorIndex}`);
  assert.ok(acc.bufferView !== undefined, `Accessor ${accessorIndex} has no bufferView`);
  const bv = gltf.bufferViews?.[acc.bufferView];
  assert.ok(bv, `Missing bufferView ${acc.bufferView}`);

  const comps = TYPE_COUNTS[acc.type];
  const compSize = COMPONENT_SIZES[acc.componentType];
  assert.ok(compSize, `Unknown component size for ${acc.componentType}`);
  const stride = bv.byteStride ?? comps * compSize;
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);

  const out = new Array<number>(acc.count * comps);
  for (let i = 0; i < acc.count; i++) {
    const elemOff = baseOffset + i * stride;
    for (let c = 0; c < comps; c++) {
      out[i * comps + c] = readComponent(bin, elemOff + c * compSize, acc.componentType, acc.normalized);
    }
  }
  return out;
}

function mirrorBoneName(name: string): string {
  if (name.endsWith('_L')) return `${name.slice(0, -2)}_R`;
  if (name.endsWith('_R')) return `${name.slice(0, -2)}_L`;
  return name;
}

function buildParentMap(nodes: GltfNode[]): Map<number, number> {
  const parentOf = new Map<number, number>();
  nodes.forEach((node, idx) => {
    for (const child of node.children ?? []) {
      parentOf.set(child, idx);
    }
  });
  return parentOf;
}

const hasCandidate = fs.existsSync(CANDIDATE_PATH);

describe('GLB athlete Phase 1 contract (public/models/athlete.glb)', () => {
  const skipReason = hasCandidate
    ? undefined
    : 'public/models/athlete.glb not built yet (Phase 1 artifact)';

  test('skeleton matches 17 joints, order, and flat GrapplerRoot hierarchy 1:1', { skip: skipReason }, () => {
    const spec = JSON.parse(fs.readFileSync(SPEC_PATH, 'utf8')) as SkeletonSpec;
    const { json } = parseGlb(fs.readFileSync(CANDIDATE_PATH));
    const nodes = json.nodes ?? [];
    const parentOf = buildParentMap(nodes);

    assert.equal((json.skins ?? []).length, 1, 'Expected exactly 1 skin');
    const skin = json.skins![0];
    const jointNames = skin.joints.map((idx) => nodes[idx]?.name ?? '');

    assert.equal(jointNames.length, 17, `Expected 17 joints, got ${jointNames.length}`);
    assert.deepEqual(jointNames, spec.exportedSkeletonGlb.exportedJointOrder);

    for (const jointIdx of skin.joints) {
      const parentIdx = parentOf.get(jointIdx);
      const parentName = parentIdx !== undefined ? nodes[parentIdx]?.name : null;
      assert.equal(
        parentName,
        'GrapplerRoot',
        `Joint ${nodes[jointIdx]?.name} must be a direct child of GrapplerRoot (flat hierarchy), got ${parentName}`,
      );
      assert.equal(
        (nodes[jointIdx]?.children ?? []).length,
        0,
        `Joint ${nodes[jointIdx]?.name} must not have child bone nodes in flat hierarchy`,
      );
    }
  });

  test('contains exact 8 material slots and all required vertex attributes with [0, 1] UVs', { skip: skipReason }, () => {
    const { json, bin } = parseGlb(fs.readFileSync(CANDIDATE_PATH));
    const primitives = (json.meshes ?? []).flatMap((m) => m.primitives);
    assert.equal(primitives.length, 8, `Expected 8 primitives (one per slot), got ${primitives.length}`);

    const foundSlots = new Set<string>();
    for (const prim of primitives) {
      assert.ok(prim.material !== undefined, 'Primitive missing material index');
      const matName = json.materials?.[prim.material]?.name ?? '';
      foundSlots.add(matName);

      for (const attr of REQUIRED_ATTRIBUTES) {
        assert.ok(
          prim.attributes[attr] !== undefined,
          `Material primitive ${matName} missing required attribute ${attr}`,
        );
      }

      // UV bounds check: strictly inside [0, 1] (no UDIM overflow)
      const uvs = readAccessorValues(json, bin, prim.attributes.TEXCOORD_0);
      for (let i = 0; i < uvs.length; i += 2) {
        const u = uvs[i];
        const v = uvs[i + 1];
        assert.ok(Number.isFinite(u) && Number.isFinite(v), `Non-finite UV on ${matName}`);
        assert.ok(
          u >= -UV_EPS && u <= 1 + UV_EPS && v >= -UV_EPS && v <= 1 + UV_EPS,
          `UDIM/out-of-range UV (${u.toFixed(4)}, ${v.toFixed(4)}) on ${matName}`,
        );
      }

      // COLOR_0 validity check (neutral/valid linear color in [0, 1] for vertexColors: true)
      const colorAcc = json.accessors![prim.attributes.COLOR_0];
      const comps = TYPE_COUNTS[colorAcc.type];
      assert.ok(comps === 3 || comps === 4, `COLOR_0 must be VEC3 or VEC4 on ${matName}`);
      const colors = readAccessorValues(json, bin, prim.attributes.COLOR_0);
      for (let i = 0; i < colors.length; i += comps) {
        for (let c = 0; c < 3; c++) {
          const val = colors[i + c];
          assert.ok(Number.isFinite(val) && val >= -1e-4 && val <= 1 + 1e-4, `Invalid COLOR_0 value ${val} on ${matName}`);
        }
      }
    }

    assert.deepEqual(
      Array.from(foundSlots).sort(),
      [...EXPECTED_MATERIAL_SLOTS].sort(),
      'Material slots must match exact 8 required slots',
    );
  });

  test('skinning weights are normalized to 1.0 ± 1e-4, max 4 influences, finite, and non-zero', { skip: skipReason }, () => {
    const { json, bin } = parseGlb(fs.readFileSync(CANDIDATE_PATH));
    const jointCount = json.skins?.[0]?.joints.length ?? 0;

    for (const mesh of json.meshes ?? []) {
      for (const prim of mesh.primitives) {
        const matName = prim.material !== undefined ? json.materials?.[prim.material]?.name ?? 'unknown' : 'unknown';
        const jointsAcc = json.accessors![prim.attributes.JOINTS_0];
        const weightsAcc = json.accessors![prim.attributes.WEIGHTS_0];
        assert.equal(jointsAcc.type, 'VEC4', `JOINTS_0 must be VEC4 (max 4 influences) on ${matName}`);
        assert.equal(weightsAcc.type, 'VEC4', `WEIGHTS_0 must be VEC4 (max 4 influences) on ${matName}`);
        assert.equal(jointsAcc.count, weightsAcc.count, `JOINTS_0/WEIGHTS_0 count mismatch on ${matName}`);

        const joints = readAccessorValues(json, bin, prim.attributes.JOINTS_0);
        const weights = readAccessorValues(json, bin, prim.attributes.WEIGHTS_0);

        for (let v = 0; v < weightsAcc.count; v++) {
          let sum = 0;
          let active = 0;
          for (let k = 0; k < 4; k++) {
            const j = joints[v * 4 + k];
            const w = weights[v * 4 + k];
            assert.ok(Number.isFinite(w), `NaN/Inf weight on ${matName} v${v}`);
            assert.ok(w >= -1e-6, `Negative weight ${w} on ${matName} v${v}`);
            assert.ok(j >= 0 && j < jointCount, `Out-of-range joint index ${j} on ${matName} v${v}`);
            if (w > 1e-6) active += 1;
            sum += w;
          }
          assert.ok(active >= 1, `Unweighted vertex on ${matName} v${v}`);
          assert.ok(
            Math.abs(sum - 1.0) <= WEIGHT_SUM_TOL,
            `Weight sum ${sum} out of tolerance on ${matName} v${v}`,
          );
        }
      }
    }
  });

  test('enforces strict X-symmetry on vertex positions and mirrored bone weights', { skip: skipReason }, () => {
    const { json, bin } = parseGlb(fs.readFileSync(CANDIDATE_PATH));
    const nodes = json.nodes ?? [];
    const jointNames = (json.skins?.[0]?.joints ?? []).map((idx) => nodes[idx]?.name ?? '');
    const mirrorIndex = jointNames.map((n) => jointNames.indexOf(mirrorBoneName(n)));

    interface VertEntry {
      x: number;
      y: number;
      z: number;
      weights: Float32Array;
    }

    // Spatial hash bucketing for fast O(N) mirrored vertex lookup
    const cellSize = SYMMETRY_POS_TOL_M * 2;
    const invCell = 1 / cellSize;
    const leftVerts: VertEntry[] = [];
    const rightBuckets = new Map<string, VertEntry[]>();

    for (const mesh of json.meshes ?? []) {
      for (const prim of mesh.primitives) {
        const pos = readAccessorValues(json, bin, prim.attributes.POSITION);
        const joints = readAccessorValues(json, bin, prim.attributes.JOINTS_0);
        const weights = readAccessorValues(json, bin, prim.attributes.WEIGHTS_0);
        const count = pos.length / 3;

        for (let i = 0; i < count; i++) {
          const x = pos[i * 3];
          const y = pos[i * 3 + 1];
          const z = pos[i * 3 + 2];
          if (Math.abs(x) <= SYMMETRY_POS_TOL_M) continue;

          const wVec = new Float32Array(jointNames.length);
          for (let k = 0; k < 4; k++) {
            const j = joints[i * 4 + k];
            const w = weights[i * 4 + k];
            if (j >= 0 && j < wVec.length) wVec[j] += w;
          }

          const entry: VertEntry = { x, y, z, weights: wVec };
          if (x > 0) {
            leftVerts.push(entry);
          } else {
            const key = `${Math.floor(x * invCell)},${Math.floor(y * invCell)},${Math.floor(z * invCell)}`;
            let list = rightBuckets.get(key);
            if (!list) {
              list = [];
              rightBuckets.set(key, list);
            }
            list.push(entry);
          }
        }
      }
    }

    assert.ok(leftVerts.length > 0, 'Expected non-empty +X hemisphere vertices');

    const tolSq = SYMMETRY_POS_TOL_M * SYMMETRY_POS_TOL_M;
    let maxWeightDiff = 0;
    let unmatchedPos = 0;

    for (const lv of leftVerts) {
      const mx = -lv.x;
      const cx = Math.floor(mx * invCell);
      const cy = Math.floor(lv.y * invCell);
      const cz = Math.floor(lv.z * invCell);

      let best: VertEntry | null = null;
      let bestD2 = tolSq;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            const list = rightBuckets.get(`${cx + dx},${cy + dy},${cz + dz}`);
            if (!list) continue;
            for (const rv of list) {
              const d2 = (rv.x - mx) ** 2 + (rv.y - lv.y) ** 2 + (rv.z - lv.z) ** 2;
              if (d2 <= bestD2) {
                bestD2 = d2;
                best = rv;
              }
            }
          }
        }
      }

      if (!best) {
        unmatchedPos += 1;
        continue;
      }

      for (let j = 0; j < jointNames.length; j++) {
        const mj = mirrorIndex[j];
        const diff = Math.abs(lv.weights[j] - best.weights[mj]);
        if (diff > maxWeightDiff) maxWeightDiff = diff;
      }
    }

    assert.equal(unmatchedPos, 0, `${unmatchedPos} +X vertices lacked a mirrored -X match within ${SYMMETRY_POS_TOL_M} m`);
    assert.ok(
      maxWeightDiff <= SYMMETRY_WEIGHT_TOL,
      `Max mirrored bone weight delta ${maxWeightDiff.toFixed(6)} exceeds ${SYMMETRY_WEIGHT_TOL}`,
    );
  });

  test('meets bind-pose dimensions, centering, +Y up / +Z forward, triangle, and file size budgets', { skip: skipReason }, () => {
    const buf = fs.readFileSync(CANDIDATE_PATH);
    assert.ok(buf.length <= MAX_FILE_BYTES, `File size ${buf.length} B exceeds 2.0 MB budget`);

    const { json, bin } = parseGlb(buf);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let totalTris = 0;

    for (const mesh of json.meshes ?? []) {
      for (const prim of mesh.primitives) {
        const pos = readAccessorValues(json, bin, prim.attributes.POSITION);
        for (let i = 0; i < pos.length; i += 3) {
          const x = pos[i];
          const y = pos[i + 1];
          const z = pos[i + 2];
          assert.ok(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z), 'Non-finite vertex position');
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
        }
        if (prim.indices !== undefined) {
          totalTris += json.accessors![prim.indices].count / 3;
        } else {
          totalTris += pos.length / 9;
        }
      }
    }

    const height = maxY - minY;
    const centerX = 0.5 * (minX + maxX);
    assert.ok(
      Math.abs(height - TARGET_HEIGHT_M) <= HEIGHT_TOL_M,
      `Height ${height.toFixed(4)} m outside ${TARGET_HEIGHT_M} ± ${HEIGHT_TOL_M} m`,
    );
    assert.ok(
      Math.abs(minY) <= 0.01,
      `Feet bottom Y (${minY.toFixed(4)} m) should rest at Y = 0 ± 0.01 m`,
    );
    assert.ok(
      Math.abs(centerX) <= CENTER_X_TOL_M,
      `Center X (${centerX.toFixed(4)} m) outside ±${CENTER_X_TOL_M} m`,
    );
    // +Z forward sanity check: toes & nose extend further in +Z than heel/back of head in -Z
    assert.ok(maxZ > Math.abs(minZ), `Expected +Z facing (maxZ=${maxZ.toFixed(4)} > |minZ|=${Math.abs(minZ).toFixed(4)})`);
    assert.ok(totalTris <= MAX_TRIANGLES, `Triangle count ${totalTris} exceeds ${MAX_TRIANGLES}`);
  });
});
