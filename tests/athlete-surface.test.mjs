import { surfaceOffsets } from '../src/grapple3d/supportHeight.ts';
import { relaxAthleteWeights } from '../src/grapple3d/athleteWeights.ts';
import { sampleAthletes } from '../src/grapple3d/athletePlayback.ts';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as T from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { skinVertexDqs } from '../src/grapple3d/dqsSkinning';

import { decodeFrameString as decode } from '../src/grapple3d/decoder';
import { cases } from '../public/data/testCases.json';
import meta from '../public/assets/segment_meta.json';

const glb = await new GLTFLoader().parseAsync(
  Uint8Array.from(readFileSync(new URL('../public/models/athlete.glb', import.meta.url))).buffer,
  '',
);
relaxAthleteWeights(glb.scene);
const meshes = [];
glb.scene.traverse((o) => {
  if (o.isSkinnedMesh) meshes.push(o);
});
const sk = meshes[0].skeleton,
  names = sk.bones.map((b) => b.name),
  pivots = names.map((n) => new T.Vector3(...meta.segments[n].restPosition));
function body(pose) {
  let mats = names.map((n, i) => {
    let t = pose[n];
    return new T.Matrix4().compose(t.position, t.quaternion, t.scale).multiply(sk.boneInverses[i]);
  });
  let tris = [],
    floor = Infinity,
    low = '';
  for (const [part, mesh] of meshes.entries()) {
    let g = mesh.geometry,
      a = g.attributes,
      v = [];
    for (let i = 0; i < a.position.count; i++) {
      let j = Array.from(a.skinIndex.array.slice(i * 4, i * 4 + 4)),
        w = Array.from(a.skinWeight.array.slice(i * 4, i * 4 + 4)),
        b = new T.Vector3().fromBufferAttribute(a.position, i);
      let pt =
        w[0] === 1
          ? b.applyMatrix4(mats[j[0]])
          : skinVertexDqs(b, new T.Vector3().fromBufferAttribute(a.normal, i), j, w, mats, pivots).position;
      pt.add(new T.Vector3().fromArray(surfaceOffsets(pose)[part], 3 * i));
      // Two primitives can share a bind vertex along a material seam.
      pt.weld = [a.position.getX(i), a.position.getY(i), a.position.getZ(i)]
        .map((x) => Math.round(x * 1e5))
        .join(',');
      pt.name = names[j[w.indexOf(Math.max(...w))]];
      if (pt.y < floor) {
        floor = pt.y;
        low = pt.name;
      }
      v.push(pt);
    }
    for (let i = 0; i < g.index.count; i += 3) {
      let vs = [0, 1, 2].map((k) => v[g.index.getX(i + k)]),
        box = new T.Box3().setFromPoints(vs);
      tris.push({ vs, box });
    }
  }
  return { floor, low, tris };
}
let ray = new T.Ray(),
  hit = new T.Vector3();
function cuts(a, b) {
  for (let i = 0; i < 3; i++) {
    let p = a[i],
      q = a[(i + 1) % 3];
    ray.origin.copy(p);
    ray.direction.subVectors(q, p);
    if (ray.intersectTriangle(...b, false, hit) && hit.distanceToSquared(p) < p.distanceToSquared(q))
      return true;
  }
}
function grid(box, fn) {
  let a = box.min,
    b = box.max;
  for (let x = Math.floor(a.x * 20); x <= b.x * 20; x++)
    for (let y = Math.floor(a.y * 20); y <= b.y * 20; y++)
      for (let z = Math.floor(a.z * 20); z <= b.z * 20; z++) fn(x * 1000000 + y * 1000 + z);
}
// Check the actual indexed surface after skinning, independently of the solver's spheres.
// Set ATHLETE_SUBSTEPS for denser sweeps between keyframes.
const steps = Number(process.env.ATHLETE_SUBSTEPS ?? 2);
assert.ok(Number.isInteger(steps) && steps > 0);
const asset = { templateRoot: glb.scene, meta, isGlbAthlete: true };

// Only incident faces are exempt from the self-intersection check. Two
// non-adjacent triangles can cut each other even on the same bone.
function crossings(A, B) {
  const map = new Map(),
    res = {};
  const same = A === B;
  for (const t of A.tris)
    grid(t.box, (k) => {
      if (!map.has(k)) map.set(k, []);
      map.get(k).push(t);
    });
  for (const t of B.tris) {
    if (same) t.visited = true;
    grid(t.box, (k) => {
      for (const a of map.get(k) || []) {
        if ((same && a.visited) || a.last === t || !a.box.intersectsBox(t.box)) continue;
        a.last = t;
        if (same && a.vs.some((v) => t.vs.some((w) => v.weld === w.weld))) continue;
        if (cuts(t.vs, a.vs) || cuts(a.vs, t.vs)) {
          const key = a.vs[0].name + '/' + t.vs[0].name;
          res[key] = (res[key] || 0) + 1;
        }
      }
    });
  }
  return res;
}
for (const c of cases)
  test(c.id + ' has mat support and no self or opponent surface crossings', () => {
    const errors = [];
    let frames = c.frames.map((f) => decode(f));
    for (let n = 0; n <= (frames.length - 1) * steps; n++)
      for (const mirror of [false, true]) {
        const i = n / steps;
        const { poses } = sampleAthletes(frames, i, asset, 0.92, true, mirror);
        const [A, B] = poses.map(body);
        const pair = crossings(A, B),
          blue = crossings(A, A),
          red = crossings(B, B);
        const floor = Math.min(A.floor, B.floor);
        if (
          !Number.isFinite(floor) ||
          Math.abs(floor - 0.001) > 1e-5 ||
          [pair, blue, red].some((r) => Object.keys(r).length)
        )
          errors.push({ i, mirror, floor, pair, blue, red });
      }
    assert.deepEqual(errors, []);
  });

// Optional independent regression check against a local GrappleMap JSON export.
// GRAPPLE_IDS narrows a run to specific source clips without copying the dataset.
if (process.env.GRAPPLE_DATASET) {
  const dataset = JSON.parse(readFileSync(process.env.GRAPPLE_DATASET, 'utf8'));
  const selected = new Set(process.env.GRAPPLE_IDS?.split(',') ?? []);
  const clips = dataset.cases.filter(c => !selected.size || selected.has(c.id));
  assert.ok(clips.length && (!selected.size || clips.length === selected.size), 'Missing requested clips');
  for (const clip of clips) {
    test(clip.id + ' keeps both athletes above the mat and clear of each other', () => {
      const frames = clip.frames.map(f => decode(f));
      assert.ok(frames.length);
      for (let n = 0; n <= (frames.length - 1) * steps; n++) {
        for (const mirror of [false, true]) {
          const time = n / steps;
          const { frame, poses } = sampleAthletes(frames, time, asset, 0.92, true, mirror);
          if (clip.id === 'gm_24216') {
            // The bottom athlete lies supine throughout this leg release.
            // A collision-free inversion would still be a playback failure.
            const spine = frame[0].Head.clone().sub(frame[0].Core);
            assert.ok(spine.z > 0.35 && Math.abs(spine.y) < 0.25, JSON.stringify({ time, mirror, spine }));
          }
          const [a, b] = poses.map(body);
          const floor = Math.min(a.floor, b.floor);
          const pair = crossings(a, b);
          const label = JSON.stringify({ time, mirror, floor, pair });
          assert.ok(Math.abs(floor - 0.001) < 1e-5, label);
          assert.deepEqual(pair, {}, label);
        }
      }
    });
  }
}
