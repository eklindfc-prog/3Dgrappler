import { Box3, Ray, Triangle, Vector3 } from 'three';

type Face = [number, number, number];
type Node = {
  bounds: [Box3, Box3];
  left?: Node;
  right?: Node;
  faces?: Face[];
};

// Split once in bind space. Refit the same tree for each athlete on every
// sample so a bent joint can never escape its bounding box.
function build(faces: Face[], bind: Vector3[]): Node {
  const node: Node = { bounds: [new Box3(), new Box3()] };
  if (faces.length <= 6) {
    node.faces = faces;
    return node;
  }
  const box = node.bounds[0];
  for (const face of faces) for (const i of face) box.expandByPoint(bind[i]);
  const size = box.getSize(new Vector3());
  const axis = size.x > size.y ? (size.x > size.z ? 'x' : 'z') : size.y > size.z ? 'y' : 'z';
  const center = ([i, j, k]: Face) => bind[i][axis] + bind[j][axis] + bind[k][axis];
  faces.sort((a, b) => center(a) - center(b));
  const mid = faces.length >> 1;
  node.left = build(faces.slice(0, mid), bind);
  node.right = build(faces.slice(mid), bind);
  return node;
}

function refit(node: Node, points: Vector3[], side: number) {
  const box = node.bounds[side].makeEmpty();
  if (node.faces) {
    for (const f of node.faces) {
      box.expandByPoint(points[f[0]]);
      box.expandByPoint(points[f[1]]);
      box.expandByPoint(points[f[2]]);
    }
  } else {
    refit(node.left!, points, side);
    refit(node.right!, points, side);
    box.copy(node.left!.bounds[side]).union(node.right!.bounds[side]);
  }
}

export function contactTree(bind: Vector3[], faces: Face[]) {
  const root = build(faces, bind);
  const ray = new Ray(),
    hit = new Vector3(),
    normal = new Vector3();
  function cut(a: Vector3[], f: Face, b: Vector3[], g: Face) {
    for (let k = 0; k < 3; k++) {
      const p = a[f[k]],
        q = a[f[(k + 1) % 3]];
      ray.origin.copy(p);
      ray.direction.subVectors(q, p);
      if (
        ray.intersectTriangle(b[g[0]], b[g[1]], b[g[2]], false, hit) &&
        hit.distanceToSquared(p) <= ray.direction.lengthSq()
      )
        return true;
    }
    return false;
  }
  return (a: Vector3[], b: Vector3[]) => {
    refit(root, a, 0);
    refit(root, b, 1);
    const contacts: { center: Vector3; direction: Vector3; count: number }[] = [];
    const box = new Box3();
    function visit(l: Node, r: Node, splitLeft = true) {
      if (!l.bounds[0].intersectsBox(r.bounds[1])) return;
      if (!l.faces && (splitLeft || r.faces)) {
        visit(l.left!, r, false);
        visit(l.right!, r, false);
      } else if (!r.faces) {
        visit(l, r.left!);
        visit(l, r.right!);
      } else {
        for (const f of l.faces!) {
          box.makeEmpty().expandByPoint(a[f[0]]).expandByPoint(a[f[1]]).expandByPoint(a[f[2]]);
          if (!box.intersectsBox(r.bounds[1])) continue;
          for (const g of r.faces) {
            if (!cut(a, f, b, g) && !cut(b, g, a, f)) continue;
            let patch = contacts.find((p) => p.center.distanceToSquared(hit) < 0.08 ** 2);
            if (!patch) {
              patch = { center: hit.clone(), direction: new Vector3(), count: 0 };
              contacts.push(patch);
            }
            patch.center.lerp(hit, 1 / ++patch.count);
            patch.direction.add(Triangle.getNormal(b[g[0]], b[g[1]], b[g[2]], normal));
            patch.direction.sub(Triangle.getNormal(a[f[0]], a[f[1]], a[f[2]], normal));
          }
        }
      }
    }
    visit(root, root);
    return contacts;
  };
}

// Resolve only residual crossings after the joint solver. A smooth radial
// translation carries fingers and neighbouring tissue together. The slope
// vanishes at the edge so the skin joins the unaffected region continuously.
export function separateSurfaces(
  intersect: ReturnType<typeof contactTree>,
  a: Vector3[],
  b: Vector3[],
  original: Vector3[][],
  passes: number,
) {
  let patches = intersect(a, b);
  const before = patches.length;
  if (!before) return { before, after: 0, shift: 0 };
  const surfaces = [a, b];
  surfaces.forEach((points, side) => points.forEach((p, i) => original[side][i].copy(p)));
  for (let pass = 0; pass < passes && patches.length; pass++) {
    for (const patch of patches) {
      const axis = patch.direction.normalize();
      // Spread large corrections farther along the limb to avoid dimples.
      const radius = Math.min(0.3, 0.12 + 0.012 * Math.sqrt(patch.count) + 0.006 * pass);
      const depth = Math.min(0.008, 0.0005 + 0.00014 * patch.count);
      for (let side = 0; side < 2; side++) {
        const points = surfaces[side];
        for (const point of points) {
          const t = 1 - point.distanceToSquared(patch.center) / (radius * radius);
          if (t > 0) point.addScaledVector(axis, (side === 0 ? depth : -depth) * t * t);
        }
      }
    }
    patches = intersect(a, b);
  }
  let max = 0;
  surfaces.forEach((points, side) =>
    points.forEach((p, i) => {
      max = Math.max(max, p.distanceToSquared(original[side][i]));
    }),
  );
  return { before, after: patches.length, shift: Math.sqrt(max) };
}
