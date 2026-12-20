import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { computeWeldedSmoothNormals } from '../src/grapple3d/normalSmoother.ts';

test('welds smooth normals across material seams within 1e-5 epsilon', () => {
  // Two angled quads (45 deg) meeting at x = 0, split into two separate primitives
  const primA = {
    slotName: 'mat_rashguard',
    positions: new Float32Array([
      -1, 1.4, 0,
      0, 1.4, 0,
      0, 1.5, 0,
      -1, 1.5, 0,
    ]),
    normals: new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
  const s = Math.SQRT1_2;
  const primB = {
    slotName: 'mat_arm_lower',
    positions: new Float32Array([
      2e-6, 1.4, 0, // within 1e-5 of (0, 1.4, 0)
      s, 1.4, -s,
      s, 1.5, -s,
      2e-6, 1.5, 0, // within 1e-5 of (0, 1.5, 0)
    ]),
    normals: new Float32Array([
      s, 0, s,
      s, 0, s,
      s, 0, s,
      s, 0, s,
    ]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };

  const [outA, outB] = computeWeldedSmoothNormals([primA, primB], { relaxIterations: 0 });
  assert.equal(outA.length, primA.normals.length);
  assert.equal(outB.length, primB.normals.length);

  // Seam vertex (primA v1) and (primB v0) must now share the exact averaged unit normal
  const dot = outA[3] * outB[0] + outA[4] * outB[1] + outA[5] * outB[2];
  assert.ok(dot > 0.9999, `Expected welded seam dot ~1.0, got ${dot}`);
  const lenA = Math.hypot(outA[3], outA[4], outA[5]);
  assert.ok(Math.abs(lenA - 1) < 1e-5, `Expected unit length, got ${lenA}`);
});

test('preserves intentional 90-degree hard crease normals', () => {
  const prim = {
    slotName: 'mat_skin',
    positions: new Float32Array([
      // Face 1 (+Z normal)
      0, 0, 0, 1, 0, 0, 1, 1, 0,
      // Face 2 (+X normal, shares edge at x=1)
      1, 0, 0, 1, 0, -1, 1, 1, 0,
    ]),
    normals: new Float32Array([
      0, 0, 1, 0, 0, 1, 0, 0, 1,
      1, 0, 0, 1, 0, 0, 1, 0, 0,
    ]),
    indices: new Uint16Array([0, 1, 2, 3, 4, 5]),
  };
  const [out] = computeWeldedSmoothNormals([prim], { relaxIterations: 0 });
  // Vertex 1 (+Z face) and Vertex 3 (+X face) share position (1,0,0) but meet at 90 deg -> must stay orthogonal
  const dot = out[3] * out[9] + out[4] * out[10] + out[5] * out[11];
  assert.ok(Math.abs(dot) < 1e-4, `Expected 90 deg crease preserved (dot ~0), got ${dot}`);
});

test('smooths real grappler_clean.glb athlete normals with zero NaN and unit lengths', () => {
  const buf = fs.readFileSync('public/assets/grappler_clean.glb');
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
    return new Uint32Array(bin.buffer, bin.byteOffset + off, count);
  };

  const prims = gltf.meshes[0].primitives.map((p: { material: number; attributes: { POSITION: number; NORMAL: number }; indices: number }) => ({
    slotName: gltf.materials[p.material].name,
    positions: readAcc(p.attributes.POSITION) as Float32Array,
    normals: readAcc(p.attributes.NORMAL) as Float32Array,
    indices: readAcc(p.indices) as Uint16Array | Uint32Array,
  }));

  const smoothed = computeWeldedSmoothNormals(prims);
  assert.equal(smoothed.length, prims.length);
  for (let i = 0; i < smoothed.length; i++) {
    const out = smoothed[i];
    assert.equal(out.length, prims[i].normals.length);
    for (let v = 0; v < out.length; v += 3) {
      const len = Math.hypot(out[v], out[v + 1], out[v + 2]);
      assert.ok(Number.isFinite(len) && Math.abs(len - 1) < 1e-4, `Bad normal length ${len} at prim ${i} vert ${v / 3}`);
    }
  }
});
