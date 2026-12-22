import { Group, SkinnedMesh, Vector3, Matrix4, MathUtils } from 'three';
// Smooth influences once on the loaded GLB, across material and UV splits.
// Only connected edges exchange weight, even where an arm touches the ribs.
// All changes are local to the loaded template. The GLB on disk is unchanged.
export function relaxAthleteWeights(root: Group) {
  shapeGrip(root);
  relaxDetails(root);
  const vertices = new Map<string, number>(),
    neighbors: Set<number>[] = [],
    weights: Float32Array[] = [],
    refs: { mesh: SkinnedMesh; i: number; id: number }[] = [];
  root.traverse((mesh) => {
    if (!(mesh instanceof SkinnedMesh)) return;
    const { position, skinWeight, skinIndex } = mesh.geometry.attributes;
    const ids: number[] = [];
    for (let i = 0; i < position.count; i++) {
      const height = position.getY(i);
      if (height > 1.65 || height < 0.012) continue;
      const key = [position.getX(i), position.getY(i), position.getZ(i)]
        .map((x) => Math.round(x * 1e5))
        .join(',');
      let id = vertices.get(key);
      if (id === undefined) {
        id = vertices.size;
        vertices.set(key, id);
        neighbors.push(new Set());
        const w = new Float32Array(mesh.skeleton.bones.length);
        for (let j = 0; j < 4; j++) w[skinIndex.getComponent(i, j)] += skinWeight.getComponent(i, j);
        weights.push(w);
      }
      ids[i] = id;
      refs.push({ mesh, i, id });
    }
    const index = mesh.geometry.index!;
    for (let i = 0; i < index.count; i += 3)
      for (let k = 0; k < 3; k++) {
        const a = ids[index.getX(i + k)],
          b = ids[index.getX(i + ((k + 1) % 3))];
        if (a === undefined || b === undefined) continue;
        neighbors[a].add(b);
        neighbors[b].add(a);
      }
  });
  let current = weights;
  for (let pass = 0; pass < 16; pass++) {
    current = current.map((w, i) => {
      const next = w.slice();
      for (let j = 0; j < w.length; j++) {
        let sum = 0;
        for (const k of neighbors[i]) sum += current[k][j];
        if (neighbors[i].size) next[j] = 0.4 * w[j] + (0.6 * sum) / neighbors[i].size;
      }
      return next;
    });
  }
  for (const { mesh, i, id } of refs) {
    const { skinIndex, skinWeight } = mesh.geometry.attributes;

    if (!neighbors[id].size) continue;
    const fade = Math.min(1, Math.max(0, (mesh.geometry.attributes.position.getY(i) - 1.5) / 0.14));
    const w = current[id].map((v, j) => v + (weights[id][j] - v) * fade);
    const pos = mesh.geometry.attributes.position;
    const y = pos.getY(i),
      z = pos.getZ(i);
    // Keep lips attached to the skull.
    const influence =
      y > 1.5 ? MathUtils.smoothstep(y, 1.54, 1.61) * MathUtils.smoothstep(z, 0.035, 0.095) : 0;
    if (influence > 0) {
      const target = 'head';
      w.forEach(
        (v, j) => (w[j] = MathUtils.lerp(v, Number(mesh.skeleton.bones[j].name === target), influence)),
      );
    }
    const bones = Array.from(w.keys())
      .sort((a, b) => w[b] - w[a])
      .slice(0, 4);
    const sum = bones.reduce((s, j) => s + w[j], 0);
    bones.forEach((b, j) => {
      skinIndex.setComponent(i, j, b);
      skinWeight.setComponent(i, j, w[b] / sum);
    });
  }
}

// Curve the CC0 mesh in its own palm space. +Y runs toward the fingers,
// +Z faces the palm. Both material seams use the same bind-space mapping.
// The thumb opposes the other fingers instead of following their full curl.
function shapeGrip(root: Group) {
  const v = new Vector3(),
    normal = new Vector3(),
    xAxis = new Vector3(1, 0, 0);
  root.traverse((mesh) => {
    if (!(mesh instanceof SkinnedMesh)) return;
    const { position, normal: n } = mesh.geometry.attributes;
    for (const [tag, sign] of [
      ['L', 1],
      ['R', -1],
    ] as const) {
      const index = mesh.skeleton.bones.findIndex((b) => b.name === 'hand_' + tag);
      if (index < 0) continue;
      const inverse = mesh.skeleton.boneInverses[index];
      const rest = new Matrix4().copy(inverse).invert();
      for (let i = 0; i < position.count; i++) {
        v.fromBufferAttribute(position, i);
        if (sign * v.x < 0.245 || v.y > 1.0) continue;
        v.applyMatrix4(inverse);
        if (v.y < 0.024 || v.y > 0.18 || Math.abs(v.x) > 0.11 || Math.abs(v.z) > 0.1) continue;
        const thumb =
          MathUtils.smoothstep(-sign * v.x, 0.023, 0.049) *
          MathUtils.smoothstep(v.z, 0.007, 0.034) *
          (1 - MathUtils.smoothstep(v.y, 0.086, 0.115));
        const spread = MathUtils.smoothstep(v.y, 0.025, 0.146);
        v.x -= (v.x - sign * 0.012) * (0.42 * spread + 0.15 * thumb);
        // Integrate an arc through the knuckles instead of scaling finger length.
        const length = Math.max(0, v.y - 0.077),
          angle = length * 9 * (1 - thumb);
        const z = v.z + 0.016;
        v.y += Math.sin(angle) / 9 - length * (1 - thumb) - Math.sin(angle) * z;
        v.z += (1 - Math.cos(angle)) * (1 / 9 - z);
        v.applyMatrix4(rest);
        position.setXYZ(i, v.x, v.y, v.z);
        normal
          .fromBufferAttribute(n, i)
          .transformDirection(inverse)
          .applyAxisAngle(xAxis, angle)
          .transformDirection(rest);
        n.setXYZ(i, normal.x, normal.y, normal.z);
      }
    }
  });
}

// Local surface relaxation at the closed eyelid, lip and toe seams.
// Keep the boundary of each patch fixed to preserve the facial silhouette.
function relaxDetails(root: Group) {
  const vertices = new Map<string, number>(),
    points: Vector3[] = [],
    adj: Set<number>[] = [],
    refs: { mesh: SkinnedMesh; i: number; id: number }[] = [];
  root.traverse((mesh) => {
    if (!(mesh instanceof SkinnedMesh)) return;
    const pos = mesh.geometry.attributes.position,
      ids: number[] = [];
    for (let i = 0; i < pos.count; i++) {
      const v = new Vector3().fromBufferAttribute(pos, i);
      const key = v
        .toArray()
        .map((x) => Math.round(x * 1e5))
        .join(',');
      let id = vertices.get(key);
      if (id === undefined) {
        id = points.length;
        points.push(v);
        vertices.set(key, id);
        adj.push(new Set());
      }
      ids.push(id);
      refs.push({ mesh, i, id });
    }
    const idx = mesh.geometry.index!;
    for (let i = 0; i < idx.count; i += 3)
      for (let k = 0; k < 3; k++) {
        const a = ids[idx.getX(i + k)],
          b = ids[idx.getX(i + ((k + 1) % 3))];
        adj[a].add(b);
        adj[b].add(a);
      }
  });
  const patch = points
    .map(({ x, y, z }, id) => ({
      id,
      next: new Vector3(),
      passes:
        y < 0.04 && z > 0.11
          ? 10
          : y > 1.61 && y < 1.646 && Math.abs(x) < 0.044 && z > 0.105
            ? 10
            : y > 1.685 && y < 1.73 && Math.abs(x) > 0.012 && Math.abs(x) < 0.05 && z > 0.08
              ? 160
              : 0,
    }))
    .filter((p) => p.passes && adj[p.id].size);
  for (let pass = 0; pass < 160; pass++) {
    for (const v of patch)
      if (v.passes > pass) {
        v.next.set(0, 0, 0);
        for (const j of adj[v.id]) v.next.add(points[j]);
        v.next.multiplyScalar(1 / adj[v.id].size).lerp(points[v.id], 0.45);
      }
    for (const v of patch) if (v.passes > pass) points[v.id].copy(v.next);
  }
  for (const { mesh, i, id } of refs) {
    const v = points[id];
    mesh.geometry.attributes.position.setXYZ(i, v.x, v.y, v.z);
  }
}
