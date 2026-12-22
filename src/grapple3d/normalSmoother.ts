import * as THREE from 'three';

export interface NormalPrimitiveInput {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint16Array | Uint32Array | null;
  slotName: string;
}

export interface SmoothNormalOptions {
  /** Position weld distance tolerance across UV and material seams. */
  epsilon?: number;
  /** Minimum dot product with original vertex normal to preserve intentional extreme creases. */
  creaseCosThreshold?: number;
  /** Number of gentle Laplacian normal smoothing passes on high-flexion anatomical curvature. */
  relaxIterations?: number;
  /** Per-iteration relaxation blend factor (0..1). */
  relaxAlpha?: number;
}

export interface PreparedGeometryResult {
  normals: Float32Array[];
  /** Per-primitive RGB vertex cavity AO arrays (length = vertexCount * 3, values in [0..1]). */
  cavityColors: Float32Array[];
}

const DEFAULT_EPSILON = 1e-5;
const DEFAULT_CREASE_COS = 0.15; // ~81 deg — preserves sharp intentional edges while welding smooth seams
const DEFAULT_RELAX_ITERS = 5;
const DEFAULT_RELAX_ALPHA = 0.58;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Returns a smooth [0..1] weight targeting high-deformation joint curvature zones
 * (shoulders/deltoids/collar-neck, elbows, hips/glutes, knees) while keeping
 * sculpted facial anatomy, ears, fingers, and toes completely untouched.
 */
function jointRelaxWeight(x: number, y: number, slotName: string): number {
  if (slotName === 'mat_head' || slotName === 'mat_palm' || slotName === 'mat_sole') return 0;
  const ax = Math.abs(x);
  // Protect sculpted hands/fingers and feet/toes
  if ((ax > 0.37 && y < 1.01) || y < 0.13) return 0;

  // 1. Deltoids, shoulders, upper-arm & collar-neck transition (y ~ 1.23..1.63)
  const shoulderY = smoothstep(1.23, 1.31, y) * (1 - smoothstep(1.57, 1.63, y));
  const shoulderW = shoulderY > 0.001 ? shoulderY * (0.78 + 0.22 * smoothstep(0.06, 0.15, ax)) : 0;

  // 2. Elbow flexion zone (y ~ 1.13..1.28, lateral arms)
  const elbowY = smoothstep(1.13, 1.18, y) * (1 - smoothstep(1.24, 1.29, y));
  const elbowX = smoothstep(0.21, 0.27, ax) * (1 - smoothstep(0.35, 0.40, ax));
  const elbowW = elbowY * elbowX * 0.52;

  // 3. Hip / glute / upper-thigh transition (y ~ 0.74..1.02)
  const hipY = smoothstep(0.74, 0.81, y) * (1 - smoothstep(0.96, 1.03, y));
  const hipX = 1 - smoothstep(0.20, 0.24, ax);
  const hipW = hipY * hipX * 0.44;

  // 4. Knee flexion zone (y ~ 0.42..0.57)
  const kneeY = smoothstep(0.42, 0.47, y) * (1 - smoothstep(0.52, 0.57, y));
  const kneeX = 1 - smoothstep(0.20, 0.24, ax);
  const kneeW = kneeY * kneeX * 0.54;

  return Math.max(shoulderW, elbowW, hipW, kneeW);
}

/**
 * Computes both position-welded smooth vertex normals AND X-symmetric geometric
 * cavity ambient occlusion (RGB vertex colors) across all athlete mesh primitives
 * without altering topology, vertex count, positions, UVs, or skinning weights.
 */
export function computeWeldedNormalsAndCavityAo(
  primitives: NormalPrimitiveInput[],
  options: SmoothNormalOptions = {}
): PreparedGeometryResult {
  const eps = options.epsilon ?? DEFAULT_EPSILON;
  const epsSq = eps * eps;
  const cellSize = Math.max(eps * 2, 1e-5);
  const invCell = 1 / cellSize;
  const creaseCos = options.creaseCosThreshold ?? DEFAULT_CREASE_COS;
  const relaxIters = options.relaxIterations ?? DEFAULT_RELAX_ITERS;
  const relaxAlpha = options.relaxAlpha ?? DEFAULT_RELAX_ALPHA;

  // 1. Group vertices sharing identical base positions within epsilon across all primitives
  const buckets = new Map<string, number[]>();
  const groupPos: number[] = []; // [x, y, z] per unique welded group
  const vertToGroup: Int32Array[] = [];
  let groupCount = 0;

  const findOrCreateGroup = (x: number, y: number, z: number): number => {
    const cx = Math.floor(x * invCell);
    const cy = Math.floor(y * invCell);
    const cz = Math.floor(z * invCell);

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const key = `${cx + dx},${cy + dy},${cz + dz}`;
          const list = buckets.get(key);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const gid = list[i];
            const gx = groupPos[gid * 3] - x;
            const gy = groupPos[gid * 3 + 1] - y;
            const gz = groupPos[gid * 3 + 2] - z;
            if (gx * gx + gy * gy + gz * gz <= epsSq) {
              return gid;
            }
          }
        }
      }
    }

    const gid = groupCount++;
    groupPos.push(x, y, z);
    const key = `${cx},${cy},${cz}`;
    let list = buckets.get(key);
    if (!list) {
      list = [];
      buckets.set(key, list);
    }
    list.push(gid);
    return gid;
  };

  for (let pi = 0; pi < primitives.length; pi++) {
    const pos = primitives[pi].positions;
    const vCount = (pos.length / 3) | 0;
    const map = new Int32Array(vCount);
    for (let vi = 0; vi < vCount; vi++) {
      map[vi] = findOrCreateGroup(pos[vi * 3], pos[vi * 3 + 1], pos[vi * 3 + 2]);
    }
    vertToGroup.push(map);
  }

  // 2. Accumulate face-area-weighted normals per welded group AND build welded 1-ring adjacency
  const groupNormal = new Float32Array(groupCount * 3);
  const groupWeight = new Float32Array(groupCount);
  const adj: Set<number>[] = Array.from({ length: groupCount }, () => new Set<number>());
  const outNormals: Float32Array[] = primitives.map((p) => new Float32Array(p.normals.length));

  const groupVerts: Array<Array<{ pi: number; vi: number }>> = Array.from({ length: groupCount }, () => []);
  for (let pi = 0; pi < primitives.length; pi++) {
    const map = vertToGroup[pi];
    for (let vi = 0; vi < map.length; vi++) {
      groupVerts[map[vi]].push({ pi, vi });
    }
  }

  const addTri = (pi: number, a: number, b: number, c: number) => {
    const pos = primitives[pi].positions;
    const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    const bx = pos[b * 3], by = pos[b * 3 + 1], bz = pos[b * 3 + 2];
    const cx = pos[c * 3], cy = pos[c * 3 + 1], cz = pos[c * 3 + 2];

    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const fx = aby * acz - abz * acy;
    const fy = abz * acx - abx * acz;
    const fz = abx * acy - aby * acx;
    const flen = Math.hypot(fx, fy, fz);
    if (flen <= 1e-12) return;
    const fnx = fx / flen, fny = fy / flen, fnz = fz / flen;

    const map = vertToGroup[pi];
    const ga = map[a], gb = map[b], gc = map[c];

    if (ga !== gb) {
      adj[ga].add(gb);
      adj[gb].add(ga);
    }
    if (gb !== gc) {
      adj[gb].add(gc);
      adj[gc].add(gb);
    }
    if (gc !== ga) {
      adj[gc].add(ga);
      adj[ga].add(gc);
    }

    const triGroups = [ga, gb, gc];
    for (let k = 0; k < 3; k++) {
      const g = triGroups[k];
      groupNormal[g * 3] += fx;
      groupNormal[g * 3 + 1] += fy;
      groupNormal[g * 3 + 2] += fz;

      const members = groupVerts[g];
      for (let m = 0; m < members.length; m++) {
        const { pi: mpi, vi: mvi } = members[m];
        const origN = primitives[mpi].normals;
        const ox = origN[mvi * 3], oy = origN[mvi * 3 + 1], oz = origN[mvi * 3 + 2];
        const dot = ox * fnx + oy * fny + oz * fnz;
        if (dot >= creaseCos) {
          outNormals[mpi][mvi * 3] += fx;
          outNormals[mpi][mvi * 3 + 1] += fy;
          outNormals[mpi][mvi * 3 + 2] += fz;
        }
      }
    }
  };

  for (let pi = 0; pi < primitives.length; pi++) {
    const prim = primitives[pi];
    const idx = prim.indices;
    if (idx) {
      for (let t = 0; t + 2 < idx.length; t += 3) {
        addTri(pi, idx[t], idx[t + 1], idx[t + 2]);
      }
    } else {
      const vCount = (prim.positions.length / 3) | 0;
      for (let t = 0; t + 2 < vCount; t += 3) {
        addTri(pi, t, t + 1, t + 2);
      }
    }
  }

  // Normalize welded group normals and compute per-group joint relaxation weight
  for (let g = 0; g < groupCount; g++) {
    const nx = groupNormal[g * 3], ny = groupNormal[g * 3 + 1], nz = groupNormal[g * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      groupNormal[g * 3] = nx / len;
      groupNormal[g * 3 + 1] = ny / len;
      groupNormal[g * 3 + 2] = nz / len;
    } else {
      groupNormal[g * 3 + 1] = 1;
    }

    const members = groupVerts[g];
    let minW = 1;
    for (let m = 0; m < members.length; m++) {
      const slot = primitives[members[m].pi].slotName;
      const w = jointRelaxWeight(groupPos[g * 3], groupPos[g * 3 + 1], slot);
      if (w < minW) minW = w;
    }
    groupWeight[g] = minW;
  }

  // Snapshot unrelaxed welded normals for true geometric concavity/cavity AO measurement
  const geomNormal = new Float32Array(groupNormal);

  // 3. Gentle curvature-preserving Laplacian normal relaxation on shoulder/elbow/hip/knee bands
  if (relaxIters > 0 && relaxAlpha > 0) {
    let curr = new Float32Array(groupNormal);
    let next = new Float32Array(groupNormal.length);
    for (let iter = 0; iter < relaxIters; iter++) {
      next.set(curr);
      for (let g = 0; g < groupCount; g++) {
        const w = groupWeight[g];
        if (w <= 0.001) continue;
        const neighbors = adj[g];
        if (neighbors.size === 0) continue;

        const cx = curr[g * 3], cy = curr[g * 3 + 1], cz = curr[g * 3 + 2];
        let sx = 0, sy = 0, sz = 0, count = 0;
        for (const nb of neighbors) {
          const nx = curr[nb * 3], ny = curr[nb * 3 + 1], nz = curr[nb * 3 + 2];
          if (cx * nx + cy * ny + cz * nz >= 0.25) {
            sx += nx;
            sy += ny;
            sz += nz;
            count++;
          }
        }
        if (count > 0) {
          const ax = sx / count, ay = sy / count, az = sz / count;
          const blend = relaxAlpha * w;
          const rx = cx * (1 - blend) + ax * blend;
          const ry = cy * (1 - blend) + ay * blend;
          const rz = cz * (1 - blend) + az * blend;
          const rlen = Math.hypot(rx, ry, rz);
          if (rlen > 1e-12) {
            next[g * 3] = rx / rlen;
            next[g * 3 + 1] = ry / rlen;
            next[g * 3 + 2] = rz / rlen;
          }
        }
      }
      const tmp = curr;
      curr = next;
      next = tmp;
    }
    groupNormal.set(curr);
  }

  // 4. Write final normalized smooth normals back per vertex
  for (let pi = 0; pi < primitives.length; pi++) {
    const out = outNormals[pi];
    const orig = primitives[pi].normals;
    const map = vertToGroup[pi];
    const vCount = map.length;
    for (let vi = 0; vi < vCount; vi++) {
      let nx = out[vi * 3], ny = out[vi * 3 + 1], nz = out[vi * 3 + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-12) {
        nx /= len;
        ny /= len;
        nz /= len;
      } else {
        nx = orig[vi * 3];
        ny = orig[vi * 3 + 1];
        nz = orig[vi * 3 + 2];
      }

      const g = map[vi];
      const w = groupWeight[g];
      if (w > 0.001) {
        const gx = groupNormal[g * 3], gy = groupNormal[g * 3 + 1], gz = groupNormal[g * 3 + 2];
        if (nx * gx + ny * gy + nz * gz >= creaseCos) {
          nx = nx * (1 - w) + gx * w;
          ny = ny * (1 - w) + gy * w;
          nz = nz * (1 - w) + gz * w;
          const rlen = Math.hypot(nx, ny, nz) || 1;
          nx /= rlen;
          ny /= rlen;
          nz /= rlen;
        }
      }

      out[vi * 3] = nx;
      out[vi * 3 + 1] = ny;
      out[vi * 3 + 2] = nz;
    }
  }

  // 5. Compute X-symmetric geometric cavity ambient occlusion from 1-ring surface concavity
  //    (ear concha, nostrils, orbitals, lip crease, finger webs, toe crevices, armpits, knee creases)
  const rawCavity = new Float32Array(groupCount);
  for (let g = 0; g < groupCount; g++) {
    const neighbors = adj[g];
    if (neighbors.size === 0) continue;
    const px = groupPos[g * 3], py = groupPos[g * 3 + 1], pz = groupPos[g * 3 + 2];
    const nx = geomNormal[g * 3], ny = geomNormal[g * 3 + 1], nz = geomNormal[g * 3 + 2];

    let concSum = 0;
    let maxConc = 0;
    let count = 0;
    for (const nb of neighbors) {
      const dx = groupPos[nb * 3] - px;
      const dy = groupPos[nb * 3 + 1] - py;
      const dz = groupPos[nb * 3 + 2] - pz;
      const dLen = Math.hypot(dx, dy, dz);
      if (dLen <= 1e-7) continue;
      // Positive projection onto outward normal => neighbor sits in front of tangent plane => concave cavity
      const proj = (dx * nx + dy * ny + dz * nz) / dLen;
      if (proj > 0.025) {
        concSum += proj;
        if (proj > maxConc) maxConc = proj;
      }
      count++;
    }
    if (count > 0) {
      const meanConc = concSum / count;
      rawCavity[g] = Math.min(1, meanConc * 1.45 + maxConc * 0.45);
    }
  }

  // Two gentle diffusion passes for organic cavity penumbra (zero harsh faceted triangles)
  let cavA = rawCavity;
  let cavB = new Float32Array(groupCount);
  for (let pass = 0; pass < 2; pass++) {
    for (let g = 0; g < groupCount; g++) {
      const neighbors = adj[g];
      if (neighbors.size === 0) {
        cavB[g] = cavA[g];
        continue;
      }
      let s = 0;
      for (const nb of neighbors) s += cavA[nb];
      cavB[g] = cavA[g] * 0.58 + (s / neighbors.size) * 0.42;
    }
    const tmp = cavA;
    cavA = cavB;
    cavB = tmp;
  }

  // Enforce exact X-symmetry on cavity AO via spatial hash mirror lookup
  const symCell = 0.004;
  const invSym = 1 / symCell;
  const symBuckets = new Map<string, number[]>();
  for (let g = 0; g < groupCount; g++) {
    const gx = groupPos[g * 3];
    if (gx >= -0.0015) continue;
    const key = `${Math.floor(gx * invSym)},${Math.floor(groupPos[g * 3 + 1] * invSym)},${Math.floor(groupPos[g * 3 + 2] * invSym)}`;
    let list = symBuckets.get(key);
    if (!list) {
      list = [];
      symBuckets.set(key, list);
    }
    list.push(g);
  }
  for (let g = 0; g < groupCount; g++) {
    const gx = groupPos[g * 3];
    if (gx <= 0.0015) continue;
    const mx = -gx;
    const gy = groupPos[g * 3 + 1];
    const gz = groupPos[g * 3 + 2];
    const cx = Math.floor(mx * invSym);
    const cy = Math.floor(gy * invSym);
    const cz = Math.floor(gz * invSym);
    let bestG = -1;
    let bestD2 = 0.0035 * 0.0035;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = symBuckets.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const rg = list[i];
            const ddx = groupPos[rg * 3] - mx;
            const ddy = groupPos[rg * 3 + 1] - gy;
            const ddz = groupPos[rg * 3 + 2] - gz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestG = rg;
            }
          }
        }
      }
    }
    if (bestG >= 0) {
      const avg = 0.5 * (cavA[g] + cavA[bestG]);
      cavA[g] = avg;
      cavA[bestG] = avg;
    }
  }

  // Write per-primitive RGB cavity AO colors (warm dermal bounce inside skin crevices, neutral on apparel)
  const cavityColors: Float32Array[] = primitives.map((p) => new Float32Array(p.positions.length));
  for (let pi = 0; pi < primitives.length; pi++) {
    const slot = primitives[pi].slotName;
    const isHead = slot === 'mat_head';
    const isGarment = slot === 'mat_rashguard' || slot === 'mat_shorts';
    const strength = isHead ? 0.24 : isGarment ? 0.11 : 0.19;
    const minAo = isHead ? 0.76 : isGarment ? 0.89 : 0.80;
    const map = vertToGroup[pi];
    const col = cavityColors[pi];
    for (let vi = 0; vi < map.length; vi++) {
      const c = cavA[map[vi]];
      // Soft S-curve so flat planes stay pristine 1.0 while genuine crevices carve cleanly
      const shaped = smoothstep(0.06, 0.72, c);
      const ao = Math.max(minAo, 1.0 - shaped * strength);
      if (isGarment) {
        col[vi * 3] = ao;
        col[vi * 3 + 1] = ao;
        col[vi * 3 + 2] = ao;
      } else {
        // Warm hemoglobin subsurface scattering shift inside skin cavities (avoids dull gray shadows)
        col[vi * 3] = Math.min(1.0, Math.pow(ao, 0.96));
        col[vi * 3 + 1] = Math.pow(ao, 1.08);
        col[vi * 3 + 2] = Math.pow(ao, 1.16);
      }
    }
  }

  return { normals: outNormals, cavityColors };
}

/**
 * Computes position-welded, face-area-weighted smooth vertex normals across
 * multiple mesh primitives (welding across UV & material seams within epsilon)
 * without altering topology, vertex count, positions, UVs, or skinning weights.
 */
export function computeWeldedSmoothNormals(
  primitives: NormalPrimitiveInput[],
  options: SmoothNormalOptions = {}
): Float32Array[] {
  return computeWeldedNormalsAndCavityAo(primitives, options).normals;
}

/**
 * Smooths vertex normals across all athlete mesh primitives AND bakes X-symmetric
 * geometric cavity AO into COLOR_0 in place without altering vertex count,
 * positions, indices, UVs, or skinning weights.
 */
export function smoothAthleteGeometryNormals(root: THREE.Object3D): void {
  const meshes: THREE.Mesh[] = [];
  const inputs: NormalPrimitiveInput[] = [];

  root.traverse((obj) => {
    if (!(obj instanceof THREE.SkinnedMesh || obj instanceof THREE.Mesh)) return;
    const geo = obj.geometry;
    const posAttr = geo.getAttribute('position');
    const nrmAttr = geo.getAttribute('normal');
    if (!posAttr || !nrmAttr) return;
    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const slotName = mat?.name || 'mat_skin';

    const positions = new Float32Array(posAttr.count * 3);
    const normals = new Float32Array(nrmAttr.count * 3);
    for (let i = 0; i < posAttr.count; i++) {
      positions[i * 3] = posAttr.getX(i);
      positions[i * 3 + 1] = posAttr.getY(i);
      positions[i * 3 + 2] = posAttr.getZ(i);
      normals[i * 3] = nrmAttr.getX(i);
      normals[i * 3 + 1] = nrmAttr.getY(i);
      normals[i * 3 + 2] = nrmAttr.getZ(i);
    }

    const idxAttr = geo.getIndex();
    let indices: Uint16Array | Uint32Array | null = null;
    if (idxAttr) {
      const arr = idxAttr.array;
      indices = arr instanceof Uint32Array ? new Uint32Array(arr) : new Uint16Array(arr);
    }

    meshes.push(obj);
    inputs.push({ positions, normals, indices, slotName });
  });

  if (inputs.length === 0) return;

  const { normals: smoothed, cavityColors } = computeWeldedNormalsAndCavityAo(inputs);
  for (let i = 0; i < meshes.length; i++) {
    const geo = meshes[i].geometry;
    const nrmAttr = geo.getAttribute('normal');
    const out = smoothed[i];
    for (let v = 0; v < nrmAttr.count; v++) {
      nrmAttr.setXYZ(v, out[v * 3], out[v * 3 + 1], out[v * 3 + 2]);
    }
    nrmAttr.needsUpdate = true;

    // Write calibrated X-symmetric geometric cavity AO into COLOR_0 as linear Float32 RGB
    geo.setAttribute('color', new THREE.Float32BufferAttribute(cavityColors[i], 3));
  }
}
