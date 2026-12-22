import { contactTree, separateSurfaces } from './surfaceContact';
import { Group, Matrix4, SkinnedMesh, Vector3 } from 'three';
import { boneMatrixToRigidDualQuat, skinVertexDqs } from './dqsSkinning';
import { SegmentMetaFile, SolvedPlayerPose } from './poseSolver';

type Four = [number, number, number, number];
type Vertex = {
  bind: Vector3;
  weights: Four;
  indices: Four;
  adjacent: Set<Vertex>;
  smooth: boolean;
  posed: Vector3;
  current: Vector3;
  next: Vector3;
};

// Weld UV and material splits before filtering. Keep isolated details such
// as fingers, face and toe tips out of the joint smoothing stencil.
function topology(root: Group) {
  const faces: [number, number, number][] = [];
  const ids = new Map<Vertex, number>();
  const unique = new Map<string, Vertex>();
  const parts: Vertex[][] = [];
  let skeleton: SkinnedMesh['skeleton'] | undefined;
  root.traverse((mesh) => {
    if (!(mesh instanceof SkinnedMesh)) return;
    skeleton ??= mesh.skeleton;
    const { position, skinWeight, skinIndex } = mesh.geometry.attributes;
    const part: Vertex[] = [];
    for (let i = 0; i < position.count; i++) {
      const bind = new Vector3().fromBufferAttribute(position, i);
      const key = bind
        .toArray()
        .map((x) => Math.round(x * 1e5))
        .join(',');
      let v = unique.get(key);
      if (!v) {
        const indices = Array.from(skinIndex.array.slice(4 * i, 4 * i + 4)) as Four;
        const weights = Array.from(skinWeight.array.slice(4 * i, 4 * i + 4)) as Four;
        const bone = skeleton.bones[indices[0]].name;
        v = {
          bind,
          indices,
          weights,
          adjacent: new Set(),
          smooth:
            !/^(hand|head|foot|shin)/.test(bone) ||
            (bind.y > 0.405 && bind.y < 0.56) ||
            (bind.y < 0.14 && bind.y > 0.025 && bind.z < -0.018),
          posed: new Vector3(),
          current: new Vector3(),
          next: new Vector3(),
        };
        ids.set(v, ids.size);
        unique.set(key, v);
      }
      part.push(v);
    }
    const index = mesh.geometry.index!;
    for (let i = 0; i < index.count; i += 3)
      for (let j = 0; j < 3; j++) {
        const a = part[index.getX(i + j)],
          b = part[index.getX(i + ((j + 1) % 3))];
        a.adjacent.add(b);
        b.adjacent.add(a);
      }
    for (let i = 0; i < index.count; i += 3)
      faces.push([
        ids.get(part[index.getX(i)])!,
        ids.get(part[index.getX(i + 1)])!,
        ids.get(part[index.getX(i + 2)])!,
      ]);
    parts.push(part);
  });
  const vertices = [...unique.values()];
  const filtered = vertices.filter((v) => v.smooth && v.adjacent.size);
  const folds = filtered.filter(
    ({ bind: { x, y, z } }) =>
      (y > 0.73 && y < 0.94 && Math.abs(x) < 0.1) || (y > 1.35 && y < 1.6 && Math.abs(x) > 0.075),
  );
  const intersect = contactTree(
    vertices.map((v) => v.bind),
    faces,
  );
  const surfaces = [vertices.map(() => new Vector3()), vertices.map((v) => v.current)];
  const original = surfaces.map((points) => points.map(() => new Vector3()));
  return { skeleton: skeleton!, parts, vertices, filtered, folds, intersect, surfaces, ids, original };
}
const cache = new WeakMap<Group, ReturnType<typeof topology>>();
const offsets = new WeakMap<SolvedPlayerPose, Float32Array[]>();
export function surfaceOffsets(pose: SolvedPlayerPose) {
  return offsets.get(pose);
}

// Positions and displacement vectors use the same model coordinates as the
// DQS vertex shader. A common mat translation leaves displacements unchanged.
export function supportHeight(
  root: Group,
  meta: SegmentMetaFile,
  poses: SolvedPlayerPose[],
  passes = 28,
) {
  let model = cache.get(root);
  if (!model) {
    model = topology(root);
    cache.set(root, model);
  }
  const { skeleton, parts, vertices, filtered } = model;
  const pivots = skeleton.bones.map((b) => new Vector3(...meta.segments[b.name].restPosition));
  let min = Infinity;
  let contact = { before: 0, after: 0, shift: 0 };
  const zero = new Vector3();
  for (const [side, pose] of poses.entries()) {
    const matrices = skeleton.bones.map((b, i) => {
      const t = pose[b.name];
      return new Matrix4().compose(t.position, t.quaternion, t.scale).multiply(skeleton.boneInverses[i]);
    });
    const palette = matrices.map((m, i) => boneMatrixToRigidDualQuat(m, pivots[i]));
    for (const v of vertices) {
      if (v.weights[0] === 1) v.posed.copy(v.bind).applyMatrix4(matrices[v.indices[0]]);
      else
        v.posed.copy(skinVertexDqs(v.bind, zero, v.indices, v.weights, matrices, pivots, palette).position);
      v.current.copy(v.posed);
    }
    for (let step = 0; step < 16; step++) {
      const region = step < 10 ? filtered : model.folds;
      for (const v of region) {
        v.next.set(0, 0, 0);
        for (const n of v.adjacent) v.next.add(n.current);
        v.next.multiplyScalar(1 / v.adjacent.size).lerp(v.current, 0.45);
      }
      for (const v of region) v.current.copy(v.next);
    }
    if (side === 0 && poses.length === 2) vertices.forEach((v, i) => model.surfaces[0][i].copy(v.current));
    else if (poses.length !== 2) for (const v of vertices) min = Math.min(min, v.current.y);
    offsets.set(
      pose,
      parts.map((part) => {
        const result = new Float32Array(part.length * 3);
        part.forEach((v, i) => zero.subVectors(v.current, v.posed).toArray(result, 3 * i));
        zero.set(0, 0, 0);
        return result;
      }),
    );
  }
  if (poses.length === 2) {
    const {
      surfaces: [a, b],
      intersect,
      ids,
    } = model;
    contact = separateSurfaces(intersect, a, b, model.original, passes);
    if (contact.before) {
      // Apply identical displacements to duplicate vertices across material seams.
      poses.forEach((pose, side) => {
        const data = offsets.get(pose)!;
        parts.forEach((part, j) =>
          part.forEach((v, i) => {
            const index = ids.get(v)!;
            const d = zero.subVectors(model.surfaces[side][index], model.original[side][index]);
            data[j][3 * i] += d.x;
            data[j][3 * i + 1] += d.y;
            data[j][3 * i + 2] += d.z;
          }),
        );
      });
    }
    // Floor support must be measured after pressure on the other athlete.
    for (const points of [a, b]) for (const v of points) min = Math.min(min, v.y);
  }
  return { min, ...contact };
}
