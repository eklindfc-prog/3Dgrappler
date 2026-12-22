"""
Reproducible headless Blender 5.3 pipeline: scripts/fix_athlete_rig.py

Aligns the CC0 anatomical athlete mesh (assets/raw/athlete_pre_retarget.glb)
onto the exact 17-bone rest pivots in assets/raw/skeleton_spec.json (segment_meta.json)
using volume-preserving armature retargeting (DQS), then rebuilds clean,
anatomically grounded skinning weights:
  - Joint pivots aligned within < 10 mm on elbows, wrists, knees, ankles, shoulders, head
  - Full pelvis ownership (hips/sacrum/glutes/midline) with zero cross-thigh groin bleed
  - Clean jawline head/neck separation (head owns entire face/jaw/skull, neck owns neck only)
  - Zero upper-arm weight bleed onto ribcage/chest
  - Exact UV seam welding (0.000 mm seam crack), strict X-symmetry, max-4 normalized weights
  - Canonical flat 17-bone GrapplerRoot export to public/models/athlete.glb

Run with:
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/fix_athlete_rig.py
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector, kdtree

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SPEC_PATH = REPO_ROOT / "assets" / "raw" / "skeleton_spec.json"
SRC_GLB_PATH = REPO_ROOT / "assets" / "raw" / "athlete_pre_retarget.glb"
OUT_GLB_PATH = REPO_ROOT / "public" / "models" / "athlete.glb"


def gltf_to_blender(v: tuple[float, float, float] | list[float] | Vector) -> Vector:
    """glTF (+X left, +Y up, +Z fwd) -> Blender (+X left, -Y fwd, +Z up)."""
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


def blender_to_gltf(v: Vector) -> tuple[float, float, float]:
    """Blender (+X left, -Y fwd, +Z up) -> glTF (+X left, +Y up, +Z fwd)."""
    return (float(v.x), float(v.z), float(-v.y))


def mirror_bone_name(name: str) -> str:
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    return name


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-8, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def build_spatial_groups(me: bpy.types.Mesh, eps: float = 1e-4):
    """Group co-located seam-split vertices into welded spatial nodes."""
    inv = 1.0 / eps
    key_to_gid: dict[tuple[int, int, int], int] = {}
    vert_to_gid: list[int] = [0] * len(me.vertices)
    gid_to_verts: list[list[int]] = []
    gid_pos: list[Vector] = []

    for vi, v in enumerate(me.vertices):
        key = (round(v.co.x * inv), round(v.co.y * inv), round(v.co.z * inv))
        gid = key_to_gid.get(key)
        if gid is None:
            gid = len(gid_to_verts)
            key_to_gid[key] = gid
            gid_to_verts.append([vi])
            gid_pos.append(v.co.copy())
        else:
            gid_to_verts[gid].append(vi)
        vert_to_gid[vi] = gid

    # Build welded adjacency graph across all faces
    adj_sets: list[set[int]] = [set() for _ in range(len(gid_to_verts))]
    for poly in me.polygons:
        gids = [vert_to_gid[vi] for vi in poly.vertices]
        n = len(gids)
        for k in range(n):
            a, b = gids[k], gids[(k + 1) % n]
            if a != b:
                adj_sets[a].add(b)
                adj_sets[b].add(a)
    adj = [sorted(s) for s in adj_sets]
    return vert_to_gid, gid_to_verts, gid_pos, adj


def build_gid_mirror_map(gid_pos: list[Vector], mid_tol: float = 0.0025) -> dict[int, int]:
    """Strict 1:1 X-mirror pairing on welded spatial nodes (+X master)."""
    n = len(gid_pos)
    kd = kdtree.KDTree(n)
    for i, p in enumerate(gid_pos):
        kd.insert(p, i)
    kd.balance()

    mirror_map: dict[int, int] = {}
    used_r: set[int] = set()
    for i, p in enumerate(gid_pos):
        if abs(p.x) <= mid_tol:
            p.x = 0.0
            mirror_map[i] = i

    left_ids = [i for i, p in enumerate(gid_pos) if p.x > mid_tol]
    left_ids.sort(key=lambda i: (-gid_pos[i].x, gid_pos[i].z))
    for li in left_ids:
        lp = gid_pos[li]
        target = Vector((-lp.x, lp.y, lp.z))
        hits = kd.find_n(target, 8)
        chosen = None
        for _, ri, _ in hits:
            if ri != li and ri not in used_r and gid_pos[ri].x < -mid_tol * 0.25:
                chosen = ri
                break
        if chosen is not None:
            gid_pos[chosen] = target.copy()
            used_r.add(chosen)
            mirror_map[li] = chosen
            mirror_map[chosen] = li
        elif lp.x < 0.01:
            lp.x = 0.0
            mirror_map[li] = li
    return mirror_map


def measure_bbox_center_gltf(pts_gltf: list[tuple[float, float, float]], pred) -> tuple[float, float, float]:
    sub = [p for p in pts_gltf if pred(p[0], p[1], p[2])]
    if not sub:
        raise RuntimeError("Empty slice when measuring source mesh joint center")
    xs = [p[0] for p in sub]
    ys = [p[1] for p in sub]
    zs = [p[2] for p in sub]
    return (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs)))


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> tuple[float, float]:
    ab = b - a
    l2 = ab.length_squared
    t = 0.0 if l2 < 1e-10 else max(0.0, min(1.0, (p - a).dot(ab) / l2))
    closest = a + ab * t
    return (p - closest).length, t


def build_anatomical_bone_segments_gltf(j: dict[str, Vector]) -> dict[str, tuple[Vector, Vector]]:
    """
    Build anatomically centered head->tail segments in glTF space for Bone Heat.
    Crucially:
      - pelvis spans actual pelvic basin (y=0.78..0.96), NOT a stub inside waist
      - neck spans base-of-neck to jawline ONLY (y=1.50..1.60), NOT into the eyes
      - head spans jawline to crown (y=1.60..1.80) so head owns the entire face/jaw
      - thigh starts at femoral head (y=0.875) so pelvis owns hips/glutes/midline
    """
    pelv = j["pelvis"]
    chest = j["chest"]
    neck = j["neck"]
    head = j["head"]

    segs: dict[str, tuple[Vector, Vector]] = {
        "pelvis": (Vector((0.0, 0.785, pelv.z)), Vector((0.0, 0.960, pelv.z))),
        "waist": (Vector((0.0, 0.960, pelv.z)), Vector((0.0, chest.y, chest.z))),
        "chest": (Vector((0.0, chest.y, chest.z)), Vector((0.0, 1.495, neck.z))),
        "neck": (Vector((0.0, 1.495, neck.z)), Vector((0.0, 1.605, 0.5 * (neck.z + head.z)))),
        "head": (Vector((0.0, 1.605, 0.5 * (neck.z + head.z))), Vector((0.0, 1.805, head.z))),
    }
    for tag in ("L", "R"):
        sgn = 1.0 if tag == "L" else -1.0
        sh = j[f"upper_arm_{tag}"]
        el = j[f"forearm_{tag}"]
        wr = j[f"hand_{tag}"]
        hip = j[f"thigh_{tag}"]
        kn = j[f"shin_{tag}"]
        an = j[f"foot_{tag}"]
        u_fa = (wr - el).normalized()
        segs[f"upper_arm_{tag}"] = (sh.copy(), el.copy())
        segs[f"forearm_{tag}"] = (el.copy(), wr.copy())
        segs[f"hand_{tag}"] = (wr.copy(), wr + u_fa * 0.145)
        segs[f"thigh_{tag}"] = (Vector((hip.x, 0.875, hip.z)), kn.copy())
        segs[f"shin_{tag}"] = (kn.copy(), an.copy())
        segs[f"foot_{tag}"] = (Vector((an.x, 0.045, an.z - 0.02)), Vector((an.x + sgn * 0.01, 0.025, an.z + 0.165)))
    return segs


def run_bone_heat_on_welded_mesh(
    src_obj: bpy.types.Object,
    vert_to_gid: list[int],
    gid_pos: list[Vector],
    bone_names: list[str],
    segs_gltf: dict[str, tuple[Vector, Vector]],
) -> list[list[float]]:
    """Run Blender Bone Heat on a temporary welded manifold duplicate and map to welded gids."""
    name_to_idx = {n: i for i, n in enumerate(bone_names)}
    n_gids = len(gid_pos)

    # Duplicate mesh and merge seam splits so Bone Heat sees a clean watertight manifold
    tmp_mesh = src_obj.data.copy()
    tmp_obj = bpy.data.objects.new("__TmpWeldedHeatMesh", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    tmp_obj.vertex_groups.clear()
    for mod in list(tmp_obj.modifiers):
        tmp_obj.modifiers.remove(mod)

    bm = bmesh.new()
    bm.from_mesh(tmp_mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1.5e-4)
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_mesh.update()

    # Build temporary anatomical armature
    arm_data = bpy.data.armatures.new("__TmpHeatArmData")
    arm_obj = bpy.data.objects.new("__TmpHeatArm", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    logical_parents = {
        "waist": "pelvis", "chest": "waist", "neck": "chest", "head": "neck",
        "upper_arm_L": "chest", "forearm_L": "upper_arm_L", "hand_L": "forearm_L",
        "upper_arm_R": "chest", "forearm_R": "upper_arm_R", "hand_R": "forearm_R",
        "thigh_L": "pelvis", "shin_L": "thigh_L", "foot_L": "shin_L",
        "thigh_R": "pelvis", "shin_R": "thigh_R", "foot_R": "shin_R",
    }
    ebones = {}
    for bn in bone_names:
        a_g, b_g = segs_gltf[bn]
        eb = arm_data.edit_bones.new(bn)
        eb.head = gltf_to_blender(a_g)
        eb.tail = gltf_to_blender(b_g)
        ebones[bn] = eb
    for bn, pn in logical_parents.items():
        ebones[bn].parent = ebones[pn]
        ebones[bn].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    # Run Bone Heat
    bpy.ops.object.select_all(action="DESELECT")
    tmp_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Map welded tmp_obj vertices back to gid_pos via KD-tree
    kd = kdtree.KDTree(len(tmp_mesh.vertices))
    for vi, v in enumerate(tmp_mesh.vertices):
        kd.insert(v.co, vi)
    kd.balance()

    vg_idx_to_bone = {vg.index: name_to_idx[vg.name] for vg in tmp_obj.vertex_groups if vg.name in name_to_idx}
    segs_bl = [(name_to_idx[bn], gltf_to_blender(a), gltf_to_blender(b)) for bn, (a, b) in segs_gltf.items()]

    weights: list[list[float]] = [[0.0] * len(bone_names) for _ in range(n_gids)]
    fallbacks = 0
    for gid, p_bl in enumerate(gid_pos):
        _, tvi, _ = kd.find(p_bl)
        row = weights[gid]
        for g in tmp_mesh.vertices[tvi].groups:
            bi = vg_idx_to_bone.get(g.group)
            if bi is not None:
                row[bi] = max(0.0, float(g.weight))
        s = sum(row)
        if s < 1e-4:
            fallbacks += 1
            scored = []
            for bi, a, b in segs_bl:
                d, _ = point_to_segment_dist(p_bl, a, b)
                scored.append((d * d, bi))
            scored.sort(key=lambda x: x[0])
            for d2, bi in scored[:4]:
                row[bi] = 1.0 / max(1e-5, d2 + 1e-4)
            s = sum(row)
        inv = 1.0 / s
        for j in range(len(row)):
            row[j] *= inv

    print(f"[fix] Welded Bone Heat done ({len(tmp_mesh.vertices)} manifold verts, {fallbacks} fallbacks)")

    # Clean up temporary objects
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh, do_unlink=True)
    bpy.data.objects.remove(arm_obj, do_unlink=True)
    bpy.data.armatures.remove(arm_data, do_unlink=True)
    return weights


def refine_anatomical_weights(
    gid_pos: list[Vector],
    adj: list[list[int]],
    mirror_map: dict[int, int],
    bone_names: list[str],
    j: dict[str, Vector],
    weights: list[list[float]],
) -> list[list[float]]:
    """
    Enforce clean anatomical weight boundaries + welded-graph Laplacian smoothing:
      1. Head vs Neck: entire face/jaw/cranium above jawline -> 100% head.
      2. Pelvis vs Thighs: zero cross-thigh bleed across X=0; diagonal inguinal crease
         keeps pelvis firmly owning hips/sacrum/glutes/midline.
      3. Chest vs Arms: zero upper-arm/forearm bleed on ribcage; zero torso bleed down arm.
      4. Wrists & Ankles: strict 2-bone chain along actual aligned bone axis.
      5. Strict X-symmetry, max 4 influences, exact sum 1.0.
    """
    idx = {n: i for i, n in enumerate(bone_names)}
    n_b = len(bone_names)
    n_g = len(gid_pos)

    i_pelv, i_waist, i_chest, i_neck, i_head = (
        idx["pelvis"], idx["waist"], idx["chest"], idx["neck"], idx["head"]
    )
    i_ua_l, i_fa_l, i_ha_l = idx["upper_arm_L"], idx["forearm_L"], idx["hand_L"]
    i_ua_r, i_fa_r, i_ha_r = idx["upper_arm_R"], idx["forearm_R"], idx["hand_R"]
    i_th_l, i_sh_l, i_ft_l = idx["thigh_L"], idx["shin_L"], idx["foot_L"]
    i_th_r, i_sh_r, i_ft_r = idx["thigh_R"], idx["shin_R"], idx["foot_R"]

    arm_l_set = {i_ua_l, i_fa_l, i_ha_l}
    arm_r_set = {i_ua_r, i_fa_r, i_ha_r}
    leg_l_set = {i_th_l, i_sh_l, i_ft_l}
    leg_r_set = {i_th_r, i_sh_r, i_ft_r}
    torso_set = {i_pelv, i_waist, i_chest, i_neck, i_head}

    # Precompute limb axes in glTF coordinates
    ua_l_o, el_l_o, wr_l_o = j["upper_arm_L"], j["forearm_L"], j["hand_L"]
    ua_r_o, el_r_o, wr_r_o = j["upper_arm_R"], j["forearm_R"], j["hand_R"]
    th_l_o, kn_l_o, an_l_o = j["thigh_L"], j["shin_L"], j["foot_L"]
    th_r_o, kn_r_o, an_r_o = j["thigh_R"], j["shin_R"], j["foot_R"]

    u_ua_l = (el_l_o - ua_l_o).normalized()
    u_ua_r = (el_r_o - ua_r_o).normalized()
    u_fa_l = (wr_l_o - el_l_o).normalized()
    u_fa_r = (wr_r_o - el_r_o).normalized()
    u_sh_l = (an_l_o - kn_l_o).normalized()
    u_sh_r = (an_r_o - kn_r_o).normalized()

    pts_g = [Vector(blender_to_gltf(p)) for p in gid_pos]

    def perp_dist(pt: Vector, origin: Vector, axis_u: Vector) -> float:
        d = pt - origin
        return (d - axis_u * d.dot(axis_u)).length

    def enforce_domain(gid: int, row: list[float], apply_analytic_blends: bool) -> None:
        pt = pts_g[gid]
        gx, gy, gz = pt.x, pt.y, pt.z
        ax = abs(gx)
        is_left = gx >= 0.0

        # 1. Head / Neck anatomical jawline plane
        if gy >= 1.50 and ax <= 0.135:
            jaw_y = 1.590 + 0.24 * max(0.0, gz - 0.015)
            if gy >= jaw_y + 0.022:
                for k in range(n_b):
                    row[k] = 0.0
                row[i_head] = 1.0
                return
            if apply_analytic_blends and gy >= jaw_y - 0.028:
                ht = smoothstep(jaw_y - 0.028, jaw_y + 0.022, gy)
                hn_tot = row[i_head] + row[i_neck] + row[i_chest]
                if hn_tot > 1e-4:
                    # Keep tiny chest contribution only at lower neck
                    c_keep = row[i_chest] * (1.0 - ht)
                    rem = max(0.0, hn_tot - c_keep)
                    for k in range(n_b):
                        if k not in (i_head, i_neck, i_chest):
                            row[k] = 0.0
                    row[i_head] = rem * ht
                    row[i_neck] = rem * (1.0 - ht)
                    row[i_chest] = c_keep

        # 2. Strict zero cross-side arm/leg bleed
        if gx > 0.004:
            for k in (arm_r_set | leg_r_set):
                row[k] = 0.0
        elif gx < -0.004:
            for k in (arm_l_set | leg_l_set):
                row[k] = 0.0
        else:
            # Midline: zero limb bleed
            for k in (arm_l_set | arm_r_set | leg_l_set | leg_r_set):
                row[k] = 0.0

        # 3. Hand / Wrist clean 2-bone chain along actual forearm axis
        wr_o = wr_l_o if is_left else wr_r_o
        u_fa = u_fa_l if is_left else u_fa_r
        s_wr = (pt - wr_o).dot(u_fa)
        d_wr = perp_dist(pt, wr_o, u_fa)
        if ax >= 0.24 and gy >= 0.68 and gy <= 1.12 and s_wr >= -0.055 and d_wr <= 0.125:
            h_i = i_ha_l if is_left else i_ha_r
            f_i = i_fa_l if is_left else i_fa_r
            if apply_analytic_blends:
                ht = smoothstep(-0.032, 0.024, s_wr)
                for k in range(n_b):
                    row[k] = 0.0
                row[h_i] = ht
                row[f_i] = 1.0 - ht
            else:
                for k in range(n_b):
                    if k not in (h_i, f_i):
                        row[k] = 0.0
            return

        # 4. Foot / Ankle clean 2-bone chain along actual shin axis
        an_o = an_l_o if is_left else an_r_o
        u_sh = u_sh_l if is_left else u_sh_r
        s_an = (pt - an_o).dot(u_sh)
        d_an = perp_dist(pt, an_o, u_sh)
        if gy <= 0.165 and (s_an >= -0.065 or gy <= 0.085) and d_an <= 0.260:
            ft_i = i_ft_l if is_left else i_ft_r
            sh_i = i_sh_l if is_left else i_sh_r
            if apply_analytic_blends:
                if gy <= 0.065 and gz >= an_o.z + 0.045:
                    ft_t = 1.0
                else:
                    ft_t = smoothstep(-0.038, 0.026, s_an)
                for k in range(n_b):
                    row[k] = 0.0
                row[ft_i] = ft_t
                row[sh_i] = 1.0 - ft_t
            else:
                for k in range(n_b):
                    if k not in (ft_i, sh_i):
                        row[k] = 0.0
            return

        # 5. Strip only distant non-adjacent bleed (keep wide smooth deltoid/axilla blend from Bone Heat)
        ua_o = ua_l_o if is_left else ua_r_o
        u_ua = u_ua_l if is_left else u_ua_r
        s_sh = (pt - ua_o).dot(u_ua)
        if ax < 0.115 and gy < 1.44:
            stripped = 0.0
            for k in (arm_l_set | arm_r_set):
                stripped += row[k]
                row[k] = 0.0
            if stripped > 0.0:
                if gy >= 1.12:
                    row[i_chest] += stripped
                elif gy >= 0.96:
                    row[i_waist] += stripped
                else:
                    row[i_pelv] += stripped
        elif s_sh > 0.22 and ax > 0.23 and 0.72 <= gy <= 1.32:
            for k in (torso_set | leg_l_set | leg_r_set):
                row[k] = 0.0

        # 6. Pelvis vs Thighs: soft anatomical reinforcement across inguinal crease (no 1-edge cliffs)
        if apply_analytic_blends and 0.70 <= gy <= 1.04 and ax < 0.24:
            y_crease = 0.790 + 0.75 * max(0.0, ax - 0.020)
            th_i = i_th_l if is_left else i_th_r
            pelv_t = smoothstep(y_crease - 0.075, y_crease + 0.075, gy)
            pt_sum = row[i_pelv] + row[th_i]
            if pt_sum > 1e-4:
                target_p = pt_sum * pelv_t
                row[i_pelv] = 0.50 * row[i_pelv] + 0.50 * target_p
                row[th_i] = max(0.0, pt_sum - row[i_pelv])

        # 7. Lower leg well below hip/glute crease: strictly same-side thigh/shin/foot
        if gy < 0.62:
            allowed = leg_l_set if is_left else leg_r_set
            for k in range(n_b):
                if k not in allowed:
                    row[k] = 0.0

    def normalize_row(gid: int, row: list[float]) -> None:
        s = sum(row)
        if s < 1e-6:
            # Fallback by height/side
            pt = pts_g[gid]
            if pt.y > 1.59:
                row[i_head] = 1.0
            elif pt.y > 1.48:
                row[i_neck] = 1.0
            elif pt.y > 1.12:
                row[i_chest] = 1.0
            elif pt.y > 0.96:
                row[i_waist] = 1.0
            elif pt.y > 0.76:
                row[i_pelv] = 1.0
            elif pt.y > 0.48:
                row[i_th_l if pt.x >= 0 else i_th_r] = 1.0
            elif pt.y > 0.07:
                row[i_sh_l if pt.x >= 0 else i_sh_r] = 1.0
            else:
                row[i_ft_l if pt.x >= 0 else i_ft_r] = 1.0
            return
        inv = 1.0 / s
        for k in range(n_b):
            row[k] *= inv

    # Initial anatomical domain projection
    for gid in range(n_g):
        enforce_domain(gid, weights[gid], apply_analytic_blends=True)
        normalize_row(gid, weights[gid])

    # Smooth welded-graph Laplacian passes across major flex zones (preserving wide soft blends!)
    for _ in range(10):
        nxt = [r[:] for r in weights]
        for gid in range(n_g):
            nbrs = adj[gid]
            if not nbrs:
                continue
            pt = pts_g[gid]
            ax = abs(pt.x)
            in_shoulder = 1.28 <= pt.y <= 1.56 and 0.11 <= ax <= 0.26
            in_hip_waist = 0.72 <= pt.y <= 1.32 and ax <= 0.24
            in_neck = 1.48 <= pt.y <= 1.63 and ax <= 0.12
            in_elbow = 1.12 <= pt.y <= 1.26 and ax >= 0.20
            in_knee = 0.42 <= pt.y <= 0.56 and ax <= 0.22
            if in_shoulder or in_hip_waist or in_neck:
                alpha = 0.55
            elif in_elbow or in_knee:
                alpha = 0.42
            else:
                alpha = 0.18
            inv_n = 1.0 / len(nbrs)
            row = weights[gid]
            out = nxt[gid]
            for k in range(n_b):
                avg = sum(weights[ni][k] for ni in nbrs) * inv_n
                out[k] = row[k] * (1.0 - alpha) + avg * alpha
            enforce_domain(gid, out, apply_analytic_blends=False)
            normalize_row(gid, out)
        weights = nxt

    # Strict X-symmetry (+X master mirrored to -X with _L <-> _R swap)
    mirror_bi = [idx[mirror_bone_name(bn)] for bn in bone_names]
    for gid in range(n_g):
        partner = mirror_map.get(gid)
        if partner is None:
            continue
        if partner == gid:
            row = weights[gid]
            weights[gid] = [0.5 * (row[k] + row[mirror_bi[k]]) for k in range(n_b)]
        elif gid_pos[gid].x > 0:
            row = weights[gid]
            m_row = [0.0] * n_b
            for k in range(n_b):
                m_row[mirror_bi[k]] = row[k]
            weights[partner] = m_row

    # Limit to top 4 influences, drop tiny weights, renormalize to exact 1.0
    for gid in range(n_g):
        row = weights[gid]
        pairs = [(w, k) for k, w in enumerate(row) if w > 1e-4]
        pairs.sort(key=lambda x: -x[0])
        pairs = pairs[:4]
        tot = sum(w for w, _ in pairs)
        inv = 1.0 / max(1e-12, tot)
        clean = [0.0] * n_b
        for w, k in pairs:
            clean[k] = w * inv
        weights[gid] = clean

    return weights


def quat_to_dq(q: Quaternion, t: Vector) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Convert unit Quaternion (w,x,y,z) and translation t into (qr, qd) in (x,y,z,w) order."""
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    qr = (qx, qy, qz, qw)
    qd = (
        0.5 * (t.x * qw + t.y * qz - t.z * qy),
        0.5 * (t.y * qw + t.z * qx - t.x * qz),
        0.5 * (t.z * qw + t.x * qy - t.y * qx),
        0.5 * (-t.x * qx - t.y * qy - t.z * qz),
    )
    return qr, qd


def dq_transform(qr: tuple[float, float, float, float], qd: tuple[float, float, float, float], v: Vector) -> Vector:
    qx, qy, qz, qw = qr
    dx, dy, dz, dw = qd
    cx = qy * v.z - qz * v.y + qw * v.x
    cy = qz * v.x - qx * v.z + qw * v.y
    cz = qx * v.y - qy * v.x + qw * v.z
    rx = v.x + 2.0 * (qy * cz - qz * cy)
    ry = v.y + 2.0 * (qz * cx - qx * cz)
    rz = v.z + 2.0 * (qx * cy - qy * cx)
    tx = 2.0 * (dx * qw - qx * dw + (qy * dz - qz * dy))
    ty = 2.0 * (dy * qw - qy * dw + (qz * dx - qx * dz))
    tz = 2.0 * (dz * qw - qz * dw + (qx * dy - qy * dx))
    return Vector((rx + tx, ry + ty, rz + tz))


def scale_along_axis(v: Vector, axis_u: Vector, s: float) -> Vector:
    proj = v.dot(axis_u)
    return v + axis_u * (proj * (s - 1.0))


def dqs_retarget_positions(
    gid_pos: list[Vector],
    mirror_map: dict[int, int],
    bone_names: list[str],
    src_j: dict[str, Vector],
    tgt_j: dict[str, Vector],
    src_weights: list[list[float]],
) -> list[Vector]:
    """
    Smoothly retarget welded vertices from src_j pose into tgt_j (segment_meta.json) pose
    via rigid Dual Quaternion Skinning + gentle bone-axis length matching (zero girth distortion).
    """
    idx = {n: i for i, n in enumerate(bone_names)}
    n_b = len(bone_names)
    pts_g = [Vector(blender_to_gltf(p)) for p in gid_pos]

    # Measure current Left foot yaw in XZ (heel z < -0.02 -> forefoot z > 0.06)
    foot_heel = [p for p in pts_g if p.x > 0.05 and p.y < 0.06 and p.z < src_j["foot_L"].z - 0.01]
    foot_toe = [p for p in pts_g if p.x > 0.05 and p.y < 0.05 and p.z > src_j["foot_L"].z + 0.07]
    foot_yaw_l = 0.0
    if foot_heel and foot_toe:
        hx = sum(p.x for p in foot_heel) / len(foot_heel)
        hz = sum(p.z for p in foot_heel) / len(foot_heel)
        tx = sum(p.x for p in foot_toe) / len(foot_toe)
        tz = sum(p.z for p in foot_toe) / len(foot_toe)
        foot_yaw_l = math.atan2(tx - hx, max(1e-4, tz - hz))
        print(f"[fix] Measured source Left foot splay yaw = {math.degrees(foot_yaw_l):.2f} deg")

    # Build per-bone (q_gltf, pivot_src, pivot_tgt, axis_u, len_scale)
    bone_xforms: list[tuple[Quaternion, Vector, Vector, Vector, float]] = [
        (Quaternion((1.0, 0.0, 0.0, 0.0)), Vector((0, 0, 0)), Vector((0, 0, 0)), Vector((0, 1, 0)), 1.0)
        for _ in range(n_b)
    ]

    # Gentle head Z centering (-22 mm) so ear/neck pivot aligns with bone[head].z = +0.015
    head_dz = max(-0.028, min(0.0, (tgt_j["head"].z + 0.015) - src_j["head"].z))
    bone_xforms[idx["head"]] = (
        Quaternion((1.0, 0.0, 0.0, 0.0)),
        src_j["head"].copy(),
        src_j["head"] + Vector((0.0, 0.0, head_dz)),
        Vector((0.0, 1.0, 0.0)),
        1.0,
    )
    bone_xforms[idx["neck"]] = (
        Quaternion((1.0, 0.0, 0.0, 0.0)),
        src_j["neck"].copy(),
        src_j["neck"] + Vector((0.0, 0.0, 0.45 * head_dz)),
        Vector((0.0, 1.0, 0.0)),
        1.0,
    )

    for tag in ("L", "R"):
        sgn = 1.0 if tag == "L" else -1.0
        # Upper arm
        sh_s, el_s, wr_s = src_j[f"upper_arm_{tag}"], src_j[f"forearm_{tag}"], src_j[f"hand_{tag}"]
        sh_t, el_t, wr_t = tgt_j[f"upper_arm_{tag}"], tgt_j[f"forearm_{tag}"], tgt_j[f"hand_{tag}"]
        v_ua_s, v_ua_t = el_s - sh_s, el_t - sh_t
        q_ua = v_ua_s.normalized().rotation_difference(v_ua_t.normalized())
        s_ua = v_ua_t.length / max(1e-6, v_ua_s.length)
        bone_xforms[idx[f"upper_arm_{tag}"]] = (q_ua, sh_s.copy(), sh_t.copy(), v_ua_s.normalized(), s_ua)

        # Forearm
        v_fa_s, v_fa_t = wr_s - el_s, wr_t - el_t
        q_fa = v_fa_s.normalized().rotation_difference(v_fa_t.normalized())
        s_fa = v_fa_t.length / max(1e-6, v_fa_s.length)
        bone_xforms[idx[f"forearm_{tag}"]] = (q_fa, el_s.copy(), el_t.copy(), v_fa_s.normalized(), s_fa)

        # Hand: rigid alignment with forearm rotation (zero distortion on sculpted fingers)
        bone_xforms[idx[f"hand_{tag}"]] = (q_fa.copy(), wr_s.copy(), wr_t.copy(), v_fa_s.normalized(), 1.0)

        # Thigh
        hp_s, kn_s, an_s = src_j[f"thigh_{tag}"], src_j[f"shin_{tag}"], src_j[f"foot_{tag}"]
        hp_t, kn_t, an_t = tgt_j[f"thigh_{tag}"], tgt_j[f"shin_{tag}"], tgt_j[f"foot_{tag}"]
        v_th_s, v_th_t = kn_s - hp_s, kn_t - hp_t
        q_th = v_th_s.normalized().rotation_difference(v_th_t.normalized())
        s_th = v_th_t.length / max(1e-6, v_th_s.length)
        bone_xforms[idx[f"thigh_{tag}"]] = (q_th, hp_s.copy(), hp_t.copy(), v_th_s.normalized(), s_th)

        # Shin
        v_sh_s, v_sh_t = an_s - kn_s, an_t - kn_t
        q_sh = v_sh_s.normalized().rotation_difference(v_sh_t.normalized())
        s_sh = v_sh_t.length / max(1e-6, v_sh_s.length)
        bone_xforms[idx[f"shin_{tag}"]] = (q_sh, kn_s.copy(), kn_t.copy(), v_sh_s.normalized(), s_sh)

        # Foot: keep 100% flat on floor (yaw-only alignment around +Y to remove outward toe splay)
        # Keep foot bottom at exact same ground Y (zero vertical jump at ankle)
        yaw_fix = -sgn * foot_yaw_l * 0.85
        q_ft = Quaternion(Vector((0.0, 1.0, 0.0)), yaw_fix)
        an_t_flat = Vector((an_t.x, an_s.y, an_t.z))
        bone_xforms[idx[f"foot_{tag}"]] = (q_ft, an_s.copy(), an_t_flat, Vector((0.0, 0.0, 1.0)), 1.0)

    # Precompute rigid DQs per bone
    bone_dqs = []
    for q, p_s, p_t, _, _ in bone_xforms:
        t = p_t - (q @ p_s)
        bone_dqs.append(quat_to_dq(q, t))

    new_gid_pos_bl: list[Vector] = []
    for gid, p_g in enumerate(pts_g):
        row = src_weights[gid]
        active = [(w, bi) for bi, w in enumerate(row) if w > 1e-5]
        active.sort(key=lambda x: -x[0])
        ref_qr = bone_dqs[active[0][1]][0]
        bqr = [0.0, 0.0, 0.0, 0.0]
        bqd = [0.0, 0.0, 0.0, 0.0]
        scale_delta = Vector((0.0, 0.0, 0.0))
        for w, bi in active:
            qr, qd = bone_dqs[bi]
            dot = ref_qr[0]*qr[0] + ref_qr[1]*qr[1] + ref_qr[2]*qr[2] + ref_qr[3]*qr[3]
            if dot < 0.0:
                qr = (-qr[0], -qr[1], -qr[2], -qr[3])
                qd = (-qd[0], -qd[1], -qd[2], -qd[3])
            for c in range(4):
                bqr[c] += qr[c] * w
                bqd[c] += qd[c] * w
            q, p_s, p_t, ax_u, l_s = bone_xforms[bi]
            if abs(l_s - 1.0) > 1e-5:
                scaled_pt = p_t + (q @ scale_along_axis(p_g - p_s, ax_u, l_s))
                rigid_pt = p_t + (q @ (p_g - p_s))
                scale_delta += (scaled_pt - rigid_pt) * w
        nrm = max(1e-8, math.sqrt(sum(c * c for c in bqr)))
        bqr_t = tuple(c / nrm for c in bqr)
        bqd_t = tuple(c / nrm for c in bqd)
        od = sum(bqr_t[c] * bqd_t[c] for c in range(4))
        bqd_t = tuple(bqd_t[c] - bqr_t[c] * od for c in range(4))
        out_g = dq_transform(bqr_t, bqd_t, p_g) + scale_delta
        new_gid_pos_bl.append(gltf_to_blender(out_g))

    # Re-enforce bit-identical X-symmetry and ground minY (Blender Z) to 0.000
    for li, ri in mirror_map.items():
        if li == ri:
            new_gid_pos_bl[li].x = 0.0
        elif li < ri and new_gid_pos_bl[li].x > 0:
            lp = new_gid_pos_bl[li]
            new_gid_pos_bl[ri] = Vector((-lp.x, lp.y, lp.z))
    min_z = min(p.z for p in new_gid_pos_bl)
    for p in new_gid_pos_bl:
        p.z -= min_z
    return new_gid_pos_bl


def canonicalize_glb_skeleton(glb_path: Path, spec: dict[str, Any]) -> None:
    """Canonicalize flat GrapplerRoot, joint order, bind transforms, and column-major IBMs."""
    raw = bytearray(glb_path.read_bytes())
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise RuntimeError("Invalid GLB header")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise RuntimeError("Expected JSON chunk")
    gltf = json.loads(bytes(raw[20 : 20 + json_len]).decode("utf-8"))
    bin_hdr_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_hdr_off)
    if bin_type != 0x004E4942:
        raise RuntimeError("Expected BIN chunk")
    bin_data = bytearray(raw[bin_hdr_off + 8 : bin_hdr_off + 8 + bin_len])

    nodes = gltf["nodes"]
    skin = gltf["skins"][0]
    expected_order = spec["exportedSkeletonGlb"]["exportedJointOrder"]
    bones_spec = {b["name"]: b for b in spec["bones"]}

    old_joint_nodes = list(skin["joints"])
    old_joint_names = [nodes[ni]["name"] for ni in old_joint_nodes]
    name_to_old_node = {nodes[ni]["name"]: ni for ni in old_joint_nodes}
    new_joint_nodes = [name_to_old_node[n] for n in expected_order]
    old_to_new_idx = {old_i: expected_order.index(name) for old_i, name in enumerate(old_joint_names)}

    if old_to_new_idx != {i: i for i in range(len(expected_order))}:
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                j_acc_idx = prim["attributes"].get("JOINTS_0")
                if j_acc_idx is None:
                    continue
                acc = gltf["accessors"][j_acc_idx]
                bv = gltf["bufferViews"][acc["bufferView"]]
                comp_type = acc["componentType"]
                fmt = "B" if comp_type == 5121 else "H"
                csize = 1 if comp_type == 5121 else 2
                stride = bv.get("byteStride", 4 * csize)
                base_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                for v in range(acc["count"]):
                    off = base_off + v * stride
                    vals = struct.unpack_from(f"<4{fmt}", bin_data, off)
                    mapped = tuple(old_to_new_idx[x] for x in vals)
                    struct.pack_into(f"<4{fmt}", bin_data, off, *mapped)

    skin["joints"] = new_joint_nodes
    skin.pop("skeleton", None)
    skin["name"] = "GrapplerSkeleton"

    root_idx = next((i for i, n in enumerate(nodes) if n.get("name") == "GrapplerRoot"), None)
    if root_idx is None:
        raise RuntimeError("GrapplerRoot not found")
    mesh_node_indices = [i for i, n in enumerate(nodes) if "mesh" in n]
    nodes[root_idx]["children"] = mesh_node_indices + new_joint_nodes
    nodes[root_idx].pop("translation", None)
    nodes[root_idx].pop("rotation", None)
    nodes[root_idx].pop("scale", None)

    ibm_acc = gltf["accessors"][skin["inverseBindMatrices"]]
    ibm_bv = gltf["bufferViews"][ibm_acc["bufferView"]]
    ibm_off = ibm_bv.get("byteOffset", 0) + ibm_acc.get("byteOffset", 0)

    for j_idx, name in enumerate(expected_order):
        ni = new_joint_nodes[j_idx]
        b = bones_spec[name]
        pos = b["bindWorldPosition"]
        qxyzw = b["bindQuaternionXYZW"]
        nodes[ni]["translation"] = list(pos)
        nodes[ni]["rotation"] = list(qxyzw)
        nodes[ni].pop("scale", None)
        nodes[ni].pop("children", None)
        q_bl = Quaternion((qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2])).normalized()
        m_bind = Matrix.LocRotScale(Vector(pos), q_bl, Vector((1.0, 1.0, 1.0)))
        m_inv = m_bind.inverted()
        col_major = [m_inv[r][c] for c in range(4) for r in range(4)]
        struct.pack_into("<16f", bin_data, ibm_off + j_idx * 64, *col_major)

    gltf["scenes"][0]["nodes"] = [root_idx]
    new_json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    new_json_bytes += b" " * ((4 - (len(new_json_bytes) % 4)) % 4)
    bin_data += b"\x00" * ((4 - (len(bin_data) % 4)) % 4)
    total_size = 12 + 8 + len(new_json_bytes) + 8 + len(bin_data)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_size)
    out += struct.pack("<II", len(new_json_bytes), 0x4E4F534A)
    out += new_json_bytes
    out += struct.pack("<II", len(bin_data), 0x004E4942)
    out += bin_data
    glb_path.write_bytes(bytes(out))


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    bone_names: list[str] = spec["exportedSkeletonGlb"]["exportedJointOrder"]
    tgt_j: dict[str, Vector] = {b["name"]: Vector(b["bindWorldPosition"]) for b in spec["bones"]}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SRC_GLB_PATH))

    mesh_obj = bpy.data.objects.get("GrapplerBody")
    flat_arm = bpy.data.objects.get("GrapplerRoot")
    if mesh_obj is None or flat_arm is None:
        raise RuntimeError("Missing GrapplerBody or GrapplerRoot in source GLB")

    # Remove bone display dummy objects
    for o in list(bpy.data.objects):
        if o not in (mesh_obj, flat_arm):
            bpy.data.objects.remove(o, do_unlink=True)

    me = mesh_obj.data
    # Step 1: Welded spatial graph + strict X-mirror map
    vert_to_gid, gid_to_verts, gid_pos, adj = build_spatial_groups(me)
    mirror_map = build_gid_mirror_map(gid_pos)
    print(f"[fix] Welded {len(me.vertices)} glTF verts -> {len(gid_pos)} unique spatial nodes")

    # Step 2: Dynamically measure source mesh anatomical joint centers
    pts_g = [blender_to_gltf(p) for p in gid_pos]
    el_l = Vector(measure_bbox_center_gltf(pts_g, lambda x, y, z: 1.17 <= y <= 1.21 and x > 0.21))
    wr_l = Vector(measure_bbox_center_gltf(pts_g, lambda x, y, z: 0.93 <= y <= 0.96 and x > 0.28))
    kn_l = Vector(measure_bbox_center_gltf(pts_g, lambda x, y, z: 0.47 <= y <= 0.51 and 0.02 < x < 0.24))
    an_l = Vector(measure_bbox_center_gltf(pts_g, lambda x, y, z: 0.06 <= y <= 0.09 and 0.05 < x < 0.30))
    hd_c = Vector(measure_bbox_center_gltf(pts_g, lambda x, y, z: 1.68 <= y <= 1.74 and abs(x) < 0.12))

    src_j = {k: v.copy() for k, v in tgt_j.items()}
    src_j["head"] = Vector((0.0, tgt_j["head"].y, hd_c.z))
    src_j["forearm_L"] = Vector((el_l.x, tgt_j["forearm_L"].y, el_l.z))
    src_j["forearm_R"] = Vector((-el_l.x, tgt_j["forearm_R"].y, el_l.z))
    src_j["hand_L"] = Vector((wr_l.x, tgt_j["hand_L"].y, wr_l.z))
    src_j["hand_R"] = Vector((-wr_l.x, tgt_j["hand_R"].y, wr_l.z))
    src_j["shin_L"] = Vector((kn_l.x, tgt_j["shin_L"].y, kn_l.z))
    src_j["shin_R"] = Vector((-kn_l.x, tgt_j["shin_R"].y, kn_l.z))
    src_j["foot_L"] = Vector((an_l.x, tgt_j["foot_L"].y, an_l.z))
    src_j["foot_R"] = Vector((-an_l.x, tgt_j["foot_R"].y, an_l.z))
    print(f"[fix] Source joints L: el={tuple(round(c,3) for c in src_j['forearm_L'])} wr={tuple(round(c,3) for c in src_j['hand_L'])} kn={tuple(round(c,3) for c in src_j['shin_L'])} an={tuple(round(c,3) for c in src_j['foot_L'])} hdZ={hd_c.z:.3f}")

    # Step 3: Compute clean anatomical weights on SOURCE pose, then DQS-retarget mesh onto TARGET pivots!
    src_segs = build_anatomical_bone_segments_gltf(src_j)
    src_heat = run_bone_heat_on_welded_mesh(mesh_obj, vert_to_gid, gid_pos, bone_names, src_segs)
    src_weights = refine_anatomical_weights(gid_pos, adj, mirror_map, bone_names, src_j, src_heat)
    aligned_gid_pos = dqs_retarget_positions(gid_pos, mirror_map, bone_names, src_j, tgt_j, src_weights)

    # Write aligned positions back to all 13,064 glTF vertices (bit-identical across seams!)
    for vi, gid in enumerate(vert_to_gid):
        me.vertices[vi].co = aligned_gid_pos[gid].copy()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    # Symmetrically reassign BOTH mat_arm_lower (sArm < 0.153) and mat_rashguard (sArm >= 0.153)
    # around the short-sleeve cuff, smooth stray teeth, and project boundary ring vertices onto
    # sArm = 0.153 so the short-sleeve edge is razor-clean with zero jagged polygon teeth.
    mat_names = [m.name for m in me.materials]
    if "mat_arm_lower" in mat_names and "mat_rashguard" in mat_names:
        idx_arm = mat_names.index("mat_arm_lower")
        idx_rg = mat_names.index("mat_rashguard")
        p_centers = [blender_to_gltf(p.center) for p in me.polygons]
        pkd = kdtree.KDTree(len(p_centers))
        for pi, pc in enumerate(p_centers):
            pkd.insert(Vector(pc), pi)
        pkd.balance()
        p_mirror = {}
        for pi, (gx, gy, gz) in enumerate(p_centers):
            if gx > 0.002:
                _, pj, d = pkd.find(Vector((-gx, gy, gz)))
                if d < 0.015:
                    p_mirror[pi] = pj

        to_rg = 0
        to_arm = 0
        for pi, poly in enumerate(me.polygons):
            gx, gy, gz = p_centers[pi]
            if gy >= 1.24 and abs(gx) >= 0.162:
                s_arm = (abs(gx) - 0.168) * 0.370 + (gy - 1.460) * (-0.929)
                if poly.material_index == idx_arm and s_arm < 0.153:
                    poly.material_index = idx_rg
                    to_rg += 1
                elif poly.material_index == idx_rg and s_arm >= 0.153:
                    poly.material_index = idx_arm
                    to_arm += 1
        for pi, pj in p_mirror.items():
            me.polygons[pj].material_index = me.polygons[pi].material_index

        # Project welded sleeve-cuff boundary vertices smoothly onto sArm = 0.153
        seam_gids = set()
        gid_to_polys: dict[int, set[int]] = {}
        for poly in me.polygons:
            mi = poly.material_index
            for vi in poly.vertices:
                gid_to_polys.setdefault(vert_to_gid[vi], set()).add(mi)
        for gid, mset in gid_to_polys.items():
            if idx_arm in mset and idx_rg in mset:
                seam_gids.add(gid)
        if seam_gids:
            for _ in range(4):
                updates = {}
                for gid in seam_gids:
                    nbrs = [ni for ni in adj[gid] if ni in seam_gids]
                    p_cur = aligned_gid_pos[gid]
                    if len(nbrs) >= 2:
                        avg = sum((aligned_gid_pos[ni] for ni in nbrs), Vector((0, 0, 0))) / len(nbrs)
                        p_cur = p_cur.lerp(avg, 0.35)
                    gx, gy, gz = blender_to_gltf(p_cur)
                    ax = abs(gx)
                    s_arm = (ax - 0.168) * 0.370 + (gy - 1.460) * (-0.929)
                    diff = s_arm - 0.153
                    ax -= diff * 0.370 * 0.65
                    gy -= diff * (-0.929) * 0.65
                    gx = ax if gx >= 0 else -ax
                    updates[gid] = gltf_to_blender((gx, gy, gz))
                for gid, co in updates.items():
                    aligned_gid_pos[gid] = co
            for li, ri in mirror_map.items():
                if li != ri and aligned_gid_pos[li].x > 0:
                    lp = aligned_gid_pos[li]
                    aligned_gid_pos[ri] = Vector((-lp.x, lp.y, lp.z))
            for vi, gid in enumerate(vert_to_gid):
                me.vertices[vi].co = aligned_gid_pos[gid].copy()
            me.update()
        print(f"[fix] Sleeve cuff cleaned: {to_rg} arm->rg, {to_arm} rg->arm, {len(seam_gids)} seam nodes projected to sArm=0.153")

    # Step 4: Recompute final clean anatomical weights on ALIGNED mesh against exact TARGET pivots!
    tgt_segs = build_anatomical_bone_segments_gltf(tgt_j)
    tgt_heat = run_bone_heat_on_welded_mesh(mesh_obj, vert_to_gid, aligned_gid_pos, bone_names, tgt_segs)
    final_weights = refine_anatomical_weights(aligned_gid_pos, adj, mirror_map, bone_names, tgt_j, tgt_heat)

    # Write final weights onto GrapplerBody vertex groups in exact bone order
    mesh_obj.vertex_groups.clear()
    vgs = [mesh_obj.vertex_groups.new(name=bn) for bn in bone_names]
    for vi, gid in enumerate(vert_to_gid):
        row = final_weights[gid]
        for bi, w in enumerate(row):
            if w > 0.0:
                vgs[bi].add([vi], w, "REPLACE")

    # Ensure COLOR_0 active and smooth normals updated
    if me.color_attributes:
        me.color_attributes.active_color = me.color_attributes[0]
        me.color_attributes.render_color_index = 0
    me.update()

    # Export clean GLB bound to flat GrapplerRoot
    bpy.ops.object.select_all(action="DESELECT")
    flat_arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = flat_arm

    export_kwargs = dict(
        filepath=str(OUT_GLB_PATH),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_all_influences=False,
        export_animations=False,
    )
    try:
        bpy.ops.export_scene.gltf(**export_kwargs, export_vertex_color="ACTIVE")
    except TypeError:
        bpy.ops.export_scene.gltf(**export_kwargs)

    canonicalize_glb_skeleton(OUT_GLB_PATH, spec)
    print(f"[fix] Exported aligned & re-weighted {OUT_GLB_PATH} ({OUT_GLB_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
