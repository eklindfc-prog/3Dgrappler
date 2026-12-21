"""
Phase 1 reproducible headless Blender 5.3 pipeline: scripts/build_athlete_glb.py

Reads:
  - assets/raw/skeleton_spec.json
  - assets/raw/rigging_blueprint.json
  - assets/raw/current_skeleton.glb
  - assets/raw/human-base-meshes-bundle-v1.4.1/.../human_base_meshes_bundle.blend

Produces:
  - public/models/athlete.glb (clean level-0 quad cage, 8 exact material slots,
    TEXCOORD_0 in [0, 1], neutral white COLOR_0, strict X-symmetry, normalized
    max-4 skin weights bound to the exact 17 flat GrapplerRoot joints).

Run with:
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/build_athlete_glb.py
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector, kdtree


# ---------------------------------------------------------------------------
# Paths & Blueprint loading
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SPEC_PATH = REPO_ROOT / "assets" / "raw" / "skeleton_spec.json"
BLUEPRINT_PATH = REPO_ROOT / "assets" / "raw" / "rigging_blueprint.json"
CURRENT_SKEL_PATH = REPO_ROOT / "assets" / "raw" / "current_skeleton.glb"
OUT_GLB_PATH = REPO_ROOT / "public" / "models" / "athlete.glb"
OUT_NORMAL_MAP_PATH = REPO_ROOT / "public" / "assets" / "textures" / "athlete_normal.png"

MATERIAL_SLOTS_ORDER = [
    "mat_head",
    "mat_rashguard",
    "mat_shorts",
    "mat_arm_lower",
    "mat_leg_lower",
    "mat_skin",
    "mat_palm",
    "mat_sole",
]

# Logical child hint for tail placement when building the temporary anatomical armature
LOGICAL_TAIL_CHILD = {
    "pelvis": "waist",
    "waist": "chest",
    "chest": "neck",
    "neck": "head",
    "upper_arm_L": "forearm_L",
    "forearm_L": "hand_L",
    "upper_arm_R": "forearm_R",
    "forearm_R": "hand_R",
    "thigh_L": "shin_L",
    "shin_L": "foot_L",
    "thigh_R": "shin_R",
    "shin_R": "foot_R",
}

DEFAULT_TAIL_OFFSET_GLTF = {
    "head": (0.0, 0.14, 0.0),
    "hand_L": (0.04, -0.14, 0.04),
    "hand_R": (-0.04, -0.14, 0.04),
    "foot_L": (0.0, -0.04, 0.15),
    "foot_R": (0.0, -0.04, 0.15),
}


def gltf_to_blender(v: tuple[float, float, float] | list[float]) -> Vector:
    """glTF (+X left, +Y up, +Z fwd) -> Blender (+X left, -Y fwd, +Z up)."""
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


def blender_to_gltf(v: Vector) -> tuple[float, float, float]:
    """Blender (+X left, -Y fwd, +Z up) -> glTF (+X left, +Y up, +Z fwd)."""
    return (v.x, v.z, -v.y)


def mirror_bone_name(name: str) -> str:
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    return name


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# Mesh extraction, alignment, symmetry & pose match
# ---------------------------------------------------------------------------

def append_source_mesh(blend_path: Path, obj_name: str) -> bpy.types.Object:
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        if obj_name not in data_from.objects:
            raise RuntimeError(f"Object '{obj_name}' not found in {blend_path}")
        data_to.objects = [obj_name]

    obj = data_to.objects[0]
    if obj is None:
        raise RuntimeError(f"Failed to append '{obj_name}'")
    bpy.context.scene.collection.objects.link(obj)
    obj.name = "GrapplerBody"
    obj.data.name = "GrapplerBodyMesh"

    # Keep Multires modifier intact temporarily so we can bake Level 3 -> Level 0 normals
    multires_mod = None
    for mod in list(obj.modifiers):
        if mod.type == "MULTIRES":
            multires_mod = mod
        else:
            obj.modifiers.remove(mod)

    # Clear animation/drivers/asset metadata/materials
    if obj.animation_data:
        obj.animation_data_clear()
    obj.data.materials.clear()
    obj.vertex_groups.clear()

    # Bake object world transform directly into vertices and reset object matrix
    # (Temporarily disable Multires during transform apply? No, transform_apply preserves Multires.)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def center_scale_and_align_mesh(obj: bpy.types.Object, target_height: float, shoulder_delta_deg: float) -> dict[str, int]:
    me = obj.data
    verts = me.vertices

    # 1. Measure exact source bounds
    xs = [v.co.x for v in verts]
    zs = [v.co.z for v in verts]
    cx = 0.5 * (min(xs) + max(xs))
    z0 = min(zs)
    h = max(zs) - z0
    scale = target_height / h

    # 2. Center X, ground feet at Z=0, scale uniformly to target_height (1.8220 m)
    for v in verts:
        v.co.x = (v.co.x - cx) * scale
        v.co.y = v.co.y * scale
        v.co.z = (v.co.z - z0) * scale

    # 3. Strict X-symmetry snapping via 1:1 KD-tree pairing (+X is canonical master)
    #    First snap exact midline vertices to x=0, then mirror +X onto closest -X partner.
    #    NOTE: Preserve exact quad topology (no remesh/decimation).
    kd = kdtree.KDTree(len(verts))
    for i, v in enumerate(verts):
        kd.insert(v.co, i)
    kd.balance()

    mid_tol = 0.0025
    snapped_mid = 0
    mirrored_pairs = 0
    used_right = set()
    # Record explicit mirror pair map (left_idx <-> right_idx) for weight symmetry too
    mirror_map: dict[int, int] = {}

    for i, v in enumerate(verts):
        if abs(v.co.x) <= mid_tol:
            v.co.x = 0.0
            mirror_map[i] = i
            snapped_mid += 1

    # Match every +X vertex to its unique nearest -X vertex
    left_indices = [i for i, v in enumerate(verts) if v.co.x > mid_tol]
    left_indices.sort(key=lambda i: (-verts[i].co.x, verts[i].co.z))

    for li in left_indices:
        lv = verts[li].co
        target = Vector((-lv.x, lv.y, lv.z))
        # Search k nearest in case two vertices sit close near seams
        hits = kd.find_n(target, 8)
        chosen = None
        for _, ri, _ in hits:
            if ri != li and ri not in used_right and verts[ri].co.x < -mid_tol * 0.25:
                chosen = ri
                break
        if chosen is not None:
            verts[chosen].co = target.copy()
            used_right.add(chosen)
            mirror_map[li] = chosen
            mirror_map[chosen] = li
            mirrored_pairs += 1
        else:
            # Fallback: snap unmatched vertex near midline to x=0 if tiny
            if lv.x < 0.01:
                verts[li].co.x = 0.0
                mirror_map[li] = li
                snapped_mid += 1

    # 3b. Fill/smooth the deeply recessed closed eye-socket cups into clean, sculptural
    #     closed-eyelid contours (zero holes, zero dark eye pits, zero sharp rim highlights,
    #     zero painted irises, zero extra tris/draw calls, 100% X-symmetric).
    eye_moved: set[int] = set()
    for i, v in enumerate(verts):
        gx, gy, gz = blender_to_gltf(v.co)
        ax = abs(gx)
        if 0.017 <= ax <= 0.053 and 1.682 <= gy <= 1.716 and gz >= 0.105:
            ex = (ax - 0.034) / 0.0175
            ey = (gy - 1.699) / 0.0145
            r2 = ex * ex + ey * ey
            if r2 < 1.15:
                # Follow natural orbital curve across X (medial canthus forward, lateral swept back)
                plane_z = 0.1415 - (ax - 0.020) * 0.34
                lid_swell = 0.0022 * max(0.0, 1.0 - r2)
                target_z = plane_z + lid_swell
                if gz < target_z:
                    # Smoothly bring deep socket cup forward onto closed-eyelid surface
                    falloff = 1.0 - max(0.0, min(1.0, (r2 - 0.70) / 0.45))
                    new_gz = gz + (target_z - gz) * falloff
                    v.co.y = -new_gz
                    eye_moved.add(i)

    # Relax moved socket vertices AND expand outward by 3 vertex rings (8 passes)
    # to fully soften the raised outer eyelid ridge so the orbits read as clean,
    # softly recessed sculptural eye sockets — zero pasted-oval rim.
    if eye_moved:
        bm_e = bmesh.new()
        bm_e.from_mesh(me)
        bm_e.verts.ensure_lookup_table()
        ring_dist: dict[int, int] = {vi: 0 for vi in eye_moved}
        frontier = set(eye_moved)
        for ring in range(1, 4):
            nxt: set[int] = set()
            for vi in frontier:
                for e in bm_e.verts[vi].link_edges:
                    ov = e.other_vert(bm_e.verts[vi]).index
                    if ov not in ring_dist:
                        ring_dist[ov] = ring
                        nxt.add(ov)
            frontier = nxt
        eye_nbrs = {
            vi: [e.other_vert(bm_e.verts[vi]).index for e in bm_e.verts[vi].link_edges]
            for vi in ring_dist
        }
        bm_e.free()
        alpha_by_ring = {0: 0.65, 1: 0.50, 2: 0.36, 3: 0.22}
        for _ in range(8):
            updates: dict[int, Vector] = {}
            for vi, nbrs in eye_nbrs.items():
                if not nbrs:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for ni in nbrs:
                    avg += verts[ni].co
                avg /= len(nbrs)
                alpha = alpha_by_ring[ring_dist[vi]]
                updates[vi] = verts[vi].co.lerp(avg, alpha)
            for vi, co in updates.items():
                verts[vi].co = co
        for li, ri in list(mirror_map.items()):
            if li < ri and verts[li].co.x > 0:
                lv = verts[li].co
                verts[ri].co = Vector((-lv.x, lv.y, lv.z))
        obj["__eye_socket_verts"] = json.dumps(sorted(ring_dist.keys()))
        print(f"[build] Smoothed closed eye sockets + 3 outer rim rings ({len(eye_moved)} inner, {len(ring_dist)} total verts)")

    # 3c. Subtle, symmetric ~18° athletic finger curl (MCP/PIP flexion) so hands read
    #     as natural relaxed grappling fists/grips instead of stiffly splayed fingers.
    curl_verts = 0
    for i, v in enumerate(verts):
        gx, gy, gz = blender_to_gltf(v.co)
        ax = abs(gx)
        # Fingers extend down below knuckles (y < 0.895, |x| > 0.33, slightly forward)
        if ax >= 0.330 and gy <= 0.895 and gy >= 0.720:
            # Progressive flexion: 0 at knuckle base (y=0.895) -> ~18 deg curl at tips (y=0.790)
            t = max(0.0, min(1.0, (0.895 - gy) / 0.105))
            angle = math.radians(18.0) * (t * t)
            # Pivot at knuckle plane (y=0.895) curling fingers inward toward body midline (-sgn*X)
            # and slightly forward (+Z) like a natural athletic semi-closed hand
            sgn = 1.0 if gx >= 0 else -1.0
            dy = gy - 0.895
            inward_x = -sgn * math.sin(angle) * abs(dy) * 0.82
            fwd_z = math.sin(angle) * abs(dy) * 0.32
            new_gy = 0.895 + dy * math.cos(angle)
            v.co = gltf_to_blender((gx + inward_x, new_gy, gz + fwd_z))
            curl_verts += 1
    for li, ri in list(mirror_map.items()):
        if li < ri and verts[li].co.x > 0:
            lv = verts[li].co
            verts[ri].co = Vector((-lv.x, lv.y, lv.z))
    print(f"[build] Applied ~18 deg athletic finger curl ({curl_verts} verts)")

    # 4. Abduct arms symmetrically outward by shoulder_delta_deg (~3.29 deg)
    #    Pivot at glTF upper_arm_L/R = (+/-0.168, 1.460, 0) -> Blender (+/-0.168, 0.0, 1.460)
    #    In Blender (+X left, -Y fwd, +Z up), raising +X arm outward toward +X rotates around +Y axis
    #    by -theta (since rot_Y(-theta) maps (0,0,-1) -> (+sin theta, 0, -cos theta)!).
    theta = math.radians(shoulder_delta_deg)
    pivot_l = Vector((0.168, 0.0, 1.460))
    pivot_r = Vector((-0.168, 0.0, 1.460))
    rot_l = Matrix.Rotation(-theta, 3, "Y")
    rot_r = Matrix.Rotation(theta, 3, "Y")

    def smoothstep(e0: float, e1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - e0) / max(1e-8, e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    for v in verts:
        ax = abs(v.co.x)
        # Only influence lateral arm/shoulder region well clear of torso sides
        if ax < 0.145 or v.co.z < 0.72 or v.co.z > 1.60:
            continue
        # Smooth ramp across deltoid (|x| 0.155 -> 0.235) and vertical arm band (z 1.49 -> 1.38)
        # Zero influence on torso/ribs below shoulder (where arm is separated cleanly for |x| >= 0.215)
        w_lat = smoothstep(0.165, 0.245, ax)
        w_hip_clear = smoothstep(0.75, 0.85, v.co.z)
        # Exclude lower ribcage where |x| < 0.22 and z < 1.35
        w_arm_sep = smoothstep(0.195, 0.235, ax) if v.co.z < 1.34 else 1.0
        w = w_lat * w_hip_clear * w_arm_sep
        if w <= 1e-4:
            continue
        if v.co.x > 0:
            rotated = pivot_l + rot_l @ (v.co - pivot_l)
            v.co = v.co.lerp(rotated, w)
        else:
            rotated = pivot_r + rot_r @ (v.co - pivot_r)
            v.co = v.co.lerp(rotated, w)

    # Re-enforce exact bit-identical X-symmetry after arm rotation & re-ground feet Z=0
    for li, ri in list(mirror_map.items()):
        if li < ri and verts[li].co.x > 0:
            lv = verts[li].co
            verts[ri].co = Vector((-lv.x, lv.y, lv.z))
    new_z0 = min(v.co.z for v in verts)
    for v in verts:
        v.co.z -= new_z0

    # Set smooth shading on all faces
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()



    # Store mirror map on object as JSON string for deterministic weight mirroring
    obj["__mirror_map"] = json.dumps({str(k): v for k, v in mirror_map.items()})

    return {
        "verts": len(verts),
        "polys": len(me.polygons),
        "snapped_mid": snapped_mid,
        "mirrored_pairs": mirrored_pairs,
        "scale_applied": scale,
        "center_x_removed": cx,
        "z0_removed": z0,
    }


def verify_and_log_bounds(obj: bpy.types.Object) -> None:
    ws = [obj.matrix_world @ v.co for v in obj.data.vertices]
    xs = [p.x for p in ws]
    ys = [p.y for p in ws]
    zs = [p.z for p in ws]
    print(
        f"[build] Aligned mesh bounds (Blender Z-up): "
        f"X:[{min(xs):.4f}, {max(xs):.4f}] (center={0.5*(min(xs)+max(xs)):.5f}) "
        f"Y:[{min(ys):.4f}, {max(ys):.4f}] "
        f"Z:[{min(zs):.4f}, {max(zs):.4f}] (height={max(zs)-min(zs):.4f} m)"
    )


# ---------------------------------------------------------------------------
# UV repack [0, 1] and neutral COLOR_0 initialization
# ---------------------------------------------------------------------------

def repack_uvs_and_init_color(obj: bpy.types.Object) -> None:
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers[0]
    uv_layer.name = "UVMap"
    me.uv_layers.active = uv_layer

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")

    # Pack UDIM islands cleanly into single [0, 1] tile
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.004, scale=True)
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.004)

    bpy.ops.object.mode_set(mode="OBJECT")

    # Ensure UVs are strictly inside [0.002, 0.998] (re-fetch active layer after mode switch)
    me.update()


    uv_data = me.uv_layers.active.data
    coords = [0.0] * (len(uv_data) * 2)
    uv_data.foreach_get("uv", coords)
    us = coords[0::2]
    vs = coords[1::2]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    print(f"[build] Packed UV raw bounds: U:[{u_min:.4f},{u_max:.4f}] V:[{v_min:.4f},{v_max:.4f}]")

    if (u_max - u_min) > 1e-4 and (v_max - v_min) > 1e-4 and (
        u_min < 0.001 or u_max > 0.999 or v_min < 0.001 or v_max > 0.999
    ):
        u_span = u_max - u_min
        v_span = v_max - v_min
        pad = 0.004
        scale_uv = 1.0 - 2.0 * pad
        for i in range(0, len(coords), 2):
            coords[i] = pad + ((coords[i] - u_min) / u_span) * scale_uv
            coords[i + 1] = pad + ((coords[i + 1] - v_min) / v_span) * scale_uv
        uv_data.foreach_set("uv", coords)
        us2 = coords[0::2]
        vs2 = coords[1::2]
        print(f"[build] Normalized UV bounds: U:[{min(us2):.4f},{max(us2):.4f}] V:[{min(vs2):.4f},{max(vs2):.4f}]")

    # Initialize neutral white COLOR_0 vertex color attribute (required by vertexColors: true)
    while me.color_attributes:
        me.color_attributes.remove(me.color_attributes[0])
    col_attr = me.color_attributes.new(name="COLOR_0", type="BYTE_COLOR", domain="CORNER")
    white = (1.0, 1.0, 1.0, 1.0)
    col_attr.data.foreach_set("color", white * len(col_attr.data))
    me.color_attributes.active_color = col_attr
    me.color_attributes.render_color_index = 0
    me.update()


def bake_multires_normal_map(obj: bpy.types.Object, out_png: Path, size: int = 1024) -> None:
    """
    Bakes a 1024x1024 tangent-space normal map from Multires Level 3 onto the
    packed [0, 1] UV of Level 0, then removes the Multires modifier so WebGL keeps
    the clean ~21,160-tri quad cage while gaining fine neck/deltoid/clavicle/face relief.
    """
    multires = next((m for m in obj.modifiers if m.type == "MULTIRES"), None)
    if multires is None:
        print("[build] No Multires modifier present; skipping normal bake")
        return

    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.margin = 8
    scene.render.bake.margin_type = "EXTEND"

    # Temporary bake material & target image
    bake_img = bpy.data.images.new(name="AthleteMultiresNormal", width=size, height=size, alpha=False, float_buffer=False)
    bake_img.colorspace_settings.name = "Non-Color"
    # Initialize to neutral tangent-space normal (0.5, 0.5, 1.0)
    neutral = [0.5, 0.5, 1.0, 1.0] * (size * size)
    bake_img.pixels.foreach_set(neutral)

    temp_mat = bpy.data.materials.new(name="__BakeNormalMat")
    if bpy.app.version < (5, 0, 0):
        temp_mat.use_nodes = True
    nt = temp_mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = bake_img
    tex_node.select = True
    nt.nodes.active = tex_node

    obj.data.materials.clear()
    obj.data.materials.append(temp_mat)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Ensure Level 0 is viewport base and Level 3 is render target for Multires bake
    multires.levels = 0
    multires.sculpt_levels = 0
    multires.render_levels = min(3, getattr(multires, "total_levels", 3))
    scene.render.bake.use_clear = False
    scene.render.bake.normal_space = "TANGENT"
    # True Multires L3 -> L0 bake via scene.render.bake (Blender 5.x API)
    baked = False
    try:
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.use_multires = True
        bpy.ops.object.bake(type="NORMAL")
        baked = True
        print(f"[build] True Multires normal bake succeeded (L{multires.render_levels} -> L0, {size}x{size})")
    except Exception as exc:
        print(f"[build] True Multires bake failed ({exc}), trying direct L3 normal bake")
        try:
            scene.render.bake.use_multires = False
            multires.levels = min(3, getattr(multires, "total_levels", 3))
            bpy.ops.object.bake(type="NORMAL")
            baked = True
        except Exception as exc2:
            print(f"[build] Normal bake fallback failed ({exc2}); continuing without baked map")
    finally:
        scene.render.bake.use_multires = False

    if baked:
        # Exact per-polygon UV mask for smoothed eye sockets + outer eyelid rim rings,
        # completely immune to split UV islands or seams. Smoothly feathers the sharp L3
        # sculpted eyelid rims toward flat neutral tangent normal (0.5, 0.5, 1.0).
        import numpy as np

        pix_arr = np.empty(size * size * 4, dtype=np.float32)
        bake_img.pixels.foreach_get(pix_arr)
        pix_arr = pix_arr.reshape((size, size, 4))

        # Soft-clamp extreme UV-border outlier spikes first
        rx = pix_arr[:, :, 0] - 0.5
        ry = pix_arr[:, :, 1] - 0.5
        rz = pix_arr[:, :, 2] - 0.5
        bad = (rz < 0.05) | ((rx * rx + ry * ry) > 0.22)
        pix_arr[:, :, 0] = np.where(bad, 0.5 + np.clip(rx * 0.45, -0.35, 0.35), pix_arr[:, :, 0])
        pix_arr[:, :, 1] = np.where(bad, 0.5 + np.clip(ry * 0.45, -0.35, 0.35), pix_arr[:, :, 1])
        pix_arr[:, :, 2] = np.where(bad, np.maximum(0.82, pix_arr[:, :, 2]), pix_arr[:, :, 2])

        eye_mask = np.zeros((size, size), dtype=np.float32)
        masked_polys = 0
        if "__eye_socket_verts" in obj:
            eye_vert_set = set(json.loads(obj["__eye_socket_verts"]))
            me_uv = obj.data
            uv_layer = me_uv.uv_layers.active.data if me_uv.uv_layers.active else None
            if uv_layer:
                for poly in me_uv.polygons:
                    if not any(vi in eye_vert_set for vi in poly.vertices):
                        continue
                    pts = [uv_layer[li].uv for li in poly.loop_indices]
                    if len(pts) < 3:
                        continue
                    us = [p[0] for p in pts]
                    vs = [p[1] for p in pts]
                    # Guard against degenerate UV-seam-spanning quads
                    if (max(us) - min(us)) > 0.20 or (max(vs) - min(vs)) > 0.20:
                        continue
                    x0 = max(0, int(math.floor(min(us) * size)) - 2)
                    x1 = min(size - 1, int(math.ceil(max(us) * size)) + 2)
                    y0 = max(0, int(math.floor(min(vs) * size)) - 2)
                    y1 = min(size - 1, int(math.ceil(max(vs) * size)) + 2)
                    # Rasterize polygon fan triangles onto eye_mask
                    ax0, ay0 = pts[0][0] * size, pts[0][1] * size
                    for ti in range(1, len(pts) - 1):
                        bx, by = pts[ti][0] * size, pts[ti][1] * size
                        cx, cy = pts[ti + 1][0] * size, pts[ti + 1][1] * size
                        denom = (by - cy) * (ax0 - cx) + (cx - bx) * (ay0 - cy)
                        if abs(denom) < 1e-6:
                            continue
                        inv_d = 1.0 / denom
                        gy_idx, gx_idx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
                        px_f = gx_idx + 0.5
                        py_f = gy_idx + 0.5
                        l1 = ((by - cy) * (px_f - cx) + (cx - bx) * (py_f - cy)) * inv_d
                        l2 = ((cy - ay0) * (px_f - cx) + (ax0 - cx) * (py_f - cy)) * inv_d
                        l3 = 1.0 - l1 - l2
                        inside = (l1 >= -0.05) & (l2 >= -0.05) & (l3 >= -0.05)
                        eye_mask[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                            eye_mask[y0 : y1 + 1, x0 : x1 + 1], inside.astype(np.float32)
                        )
                    masked_polys += 1

        # Expand mask outward (dilate margin ~8 px) to cover UV bake margin ring around eye rims,
        # then soften smoothly with 3 separable box-blur passes.
        if masked_polys > 0:
            dilated = eye_mask.copy()
            for _ in range(10):
                d_new = dilated.copy()
                d_new[1:, :] = np.maximum(d_new[1:, :], dilated[:-1, :])
                d_new[:-1, :] = np.maximum(d_new[:-1, :], dilated[1:, :])
                d_new[:, 1:] = np.maximum(d_new[:, 1:], dilated[:, :-1])
                d_new[:, :-1] = np.maximum(d_new[:, :-1], dilated[:, 1:])
                dilated = d_new
            feather = dilated
            for _ in range(3):
                # 1D box blur kernel width 9 (radius 4) along X then Y
                acc = np.zeros_like(feather)
                for k in range(-4, 5):
                    acc += np.roll(feather, k, axis=1)
                feather = acc / 9.0
                acc = np.zeros_like(feather)
                for k in range(-4, 5):
                    acc += np.roll(feather, k, axis=0)
                feather = acc / 9.0
            # Keep solid interior at full 1.0 neutral while edges taper smoothly
            w = np.clip(feather * 1.4, 0.0, 1.0)
            w = np.maximum(w, dilated * 0.92)
            # Zero out outer border wraparound if any
            pix_arr[:, :, 0] = pix_arr[:, :, 0] * (1.0 - w) + 0.5 * w
            pix_arr[:, :, 1] = pix_arr[:, :, 1] * (1.0 - w) + 0.5 * w
            pix_arr[:, :, 2] = pix_arr[:, :, 2] * (1.0 - w) + 1.0 * w
            n_full = int(np.sum(w > 0.5))
            print(f"[build] Feathered {masked_polys} eye-socket/rim polygons ({n_full} px > 0.5) to flat neutral normal")
        else:
            print("[build] WARNING: 0 eye-socket polygons matched UV mask!")

        bake_img.pixels.foreach_set(pix_arr.ravel())
        bake_img.filepath_raw = str(out_png)
        bake_img.file_format = "PNG"
        bake_img.save()
        print(f"[build] Saved baked normal map: {out_png} ({out_png.stat().st_size} bytes)")

    # Clean up temporary bake state & remove Multires modifier
    obj.data.materials.clear()
    bpy.data.materials.remove(temp_mat, do_unlink=True)
    bpy.data.images.remove(bake_img, do_unlink=True)
    obj.modifiers.remove(multires)


# ---------------------------------------------------------------------------
# Exact 8 Material Slots assignment (symmetric vBindPos cutlines)
# ---------------------------------------------------------------------------

def assign_8_material_slots(obj: bpy.types.Object) -> dict[str, int]:
    me = obj.data
    me.materials.clear()

    slot_colors = {
        "mat_head": (0.745, 0.518, 0.388, 1.0),
        "mat_rashguard": (0.118, 0.345, 0.722, 1.0),
        "mat_shorts": (0.114, 0.141, 0.188, 1.0),
        "mat_arm_lower": (0.745, 0.518, 0.388, 1.0),
        "mat_leg_lower": (0.745, 0.518, 0.388, 1.0),
        "mat_skin": (0.745, 0.518, 0.388, 1.0),
        "mat_palm": (0.824, 0.651, 0.541, 1.0),
        "mat_sole": (0.490, 0.341, 0.259, 1.0),
    }

    slot_to_idx: dict[str, int] = {}
    for idx, slot_name in enumerate(MATERIAL_SLOTS_ORDER):
        mat = bpy.data.materials.new(name=slot_name)
        if bpy.app.version < (5, 0, 0):
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
        if bsdf:
            bsdf.inputs["Base Color"].default_value = slot_colors[slot_name]
            bsdf.inputs["Roughness"].default_value = 0.85 if slot_name in ("mat_rashguard", "mat_shorts") else 0.58
            bsdf.inputs["Metallic"].default_value = 0.0
        me.materials.append(mat)
        slot_to_idx[slot_name] = idx

    # Build strict X-symmetric classification per polygon using glTF bind-pose coords
    # (ax = abs(x), y = blender_z, z = -blender_y, normal n = (nx, nz, -ny)).
    counts = {s: 0 for s in MATERIAL_SLOTS_ORDER}
    # First classify each polygon independently
    poly_slots: list[str] = []
    poly_centers: list[tuple[float, float, float]] = []

    for poly in me.polygons:
        c_bl = poly.center
        n_bl = poly.normal
        gx, gy, gz = blender_to_gltf(c_bl)
        gnx, gny, gnz = blender_to_gltf(n_bl)
        ax = abs(gx)
        poly_centers.append((gx, gy, gz))

        # Short-sleeve cuff plane along upper arm axis from sceneCore.ts
        s_arm = (ax - 0.168) * 0.370 + (gy - 1.460) * (-0.929)

        # Hide the mat_skin <-> mat_rashguard polygon seam strictly INSIDE the 28 mm
        # dark ribbed crew-neck collar band (centered at collar_y - 0.014).
        # The ENTIRE visible neck above the collar line is now 100% pure mat_skin,
        # making a skin-material zigzag seam structurally impossible!
        collar_y = 1.538 - 0.022 * max(0.0, min(1.0, (gz + 0.02) / 0.10))
        in_collar_opening = gy > (collar_y - 0.010) and ax < 0.118

        # Priority 1: mat_head (head above jaw/nape loop)
        if gy >= 1.595 and ax <= 0.105:
            slot = "mat_head"
        # Priority 7: mat_sole (plantar foot faces contacting mat)
        elif gy <= 0.024 and gny < -0.50:
            slot = "mat_sole"
        # Priority 6: mat_palm (palmar side of hands & inner fingers)
        elif gy < 0.960 and ax >= 0.310 and (gnx * (-1.0 if gx >= 0 else 1.0) > 0.35 or gnz > 0.55) and gz > 0.015:
            slot = "mat_palm"
        # Priority 2: mat_rashguard (torso up to mid-collar band & short sleeves to sArm=0.153 cuff)
        elif (
            (gy >= 1.026 and not in_collar_opening and gy <= 1.545 and ax <= 0.215)
            or (ax > 0.155 and gy >= 1.240 and gy <= 1.545 and s_arm <= 0.153)
        ):
            slot = "mat_rashguard"
        # Priority 3: mat_shorts (waistband to mid-thigh hem)
        elif gy >= 0.660 and gy < 1.026 and ax <= 0.235:
            slot = "mat_shorts"
        # Priority 4: mat_arm_lower (below short sleeve cuff to wrist)
        elif ax >= 0.180 and gy >= 0.969 and gy < 1.380 and s_arm > 0.153:
            slot = "mat_arm_lower"
        # Priority 5: mat_leg_lower (below shorts hem to ankle)
        elif gy >= 0.106 and gy < 0.660 and ax <= 0.220:
            slot = "mat_leg_lower"
        # Priority 8: mat_skin (neck, dorsal hands, ankles, dorsal feet)
        else:
            slot = "mat_skin"

        poly_slots.append(slot)

    # 2-pass majority-vote smoothing across shared edges to eliminate stray teeth/spikes
    bm_m = bmesh.new()
    bm_m.from_mesh(me)
    bm_m.faces.ensure_lookup_table()
    face_nbrs = [
        [lf.index for e in f.edges for lf in e.link_faces if lf.index != f.index]
        for f in bm_m.faces
    ]
    bm_m.free()

    # Precompute symmetric partner face index
    pkd = kdtree.KDTree(len(poly_centers))
    for i, c in enumerate(poly_centers):
        pkd.insert(c, i)
    pkd.balance()
    face_mirror = {}
    for i, (gx, gy, gz) in enumerate(poly_centers):
        if gx > 0.002:
            _, j, d = pkd.find((-gx, gy, gz))
            if d < 0.015:
                face_mirror[i] = j

    def enforce_face_sym(slots_list: list[str]) -> None:
        for i, j in face_mirror.items():
            slots_list[j] = slots_list[i]

    enforce_face_sym(poly_slots)
    for _ in range(2):
        next_slots = list(poly_slots)
        for fi, nbrs in enumerate(face_nbrs):
            if not nbrs:
                continue
            cur = poly_slots[fi]
            # Never erase small intentional slots (palm/sole/head)
            vote: dict[str, int] = {}
            for ni in nbrs:
                s = poly_slots[ni]
                vote[s] = vote.get(s, 0) + 1
            best_s, best_c = max(vote.items(), key=lambda kv: kv[1])
            cur_c = vote.get(cur, 0)
            # Only flip isolated/protruding teeth (3+ of 4 neighbors agree on another slot)
            if best_s != cur and best_c >= 3 and cur_c <= 1:
                next_slots[fi] = best_s
        enforce_face_sym(next_slots)
        poly_slots = next_slots

    # Project garment seam rings ONLY for sleeve cuff, waist, and shorts hem.
    # Deliberately EXCLUDE the neck/collar seam from vertex dragging so the neck stays
    # 100% ripple-free and smooth; sceneCore.ts draws the exact fwidth()-sharp crew neck!
    garment_seam_pairs = {
        frozenset(("mat_rashguard", "mat_arm_lower")),
        frozenset(("mat_rashguard", "mat_shorts")),
        frozenset(("mat_shorts", "mat_leg_lower")),
    }
    bm_f = bmesh.new()
    bm_f.from_mesh(me)
    bm_f.edges.ensure_lookup_table()
    bm_f.verts.ensure_lookup_table()
    seam_nbrs: dict[int, list[int]] = {}
    sleeve_verts: set[int] = set()
    waist_verts: set[int] = set()
    hem_verts: set[int] = set()
    garment_seam_verts: set[int] = set()
    for e in bm_f.edges:
        if len(e.link_faces) != 2:
            continue
        pair = frozenset((poly_slots[e.link_faces[0].index], poly_slots[e.link_faces[1].index]))
        if pair in garment_seam_pairs:
            v0, v1 = e.verts[0].index, e.verts[1].index
            seam_nbrs.setdefault(v0, []).append(v1)
            seam_nbrs.setdefault(v1, []).append(v0)
            garment_seam_verts.add(v0)
            garment_seam_verts.add(v1)
            if pair == frozenset(("mat_rashguard", "mat_arm_lower")):
                sleeve_verts.update((v0, v1))
            elif pair == frozenset(("mat_rashguard", "mat_shorts")):
                waist_verts.update((v0, v1))
            elif pair == frozenset(("mat_shorts", "mat_leg_lower")):
                hem_verts.update((v0, v1))

    # Track upper-neck collar vertices so outward garment relief fades smoothly to 0 on the neck
    neck_boundary_verts: set[int] = set()
    for e in bm_f.edges:
        if len(e.link_faces) != 2:
            continue
        pair = frozenset((poly_slots[e.link_faces[0].index], poly_slots[e.link_faces[1].index]))
        if pair == frozenset(("mat_rashguard", "mat_skin")):
            neck_boundary_verts.update((e.verts[0].index, e.verts[1].index))

    # Determine interior garment vertices (rashguard / shorts) for subtle fabric relief (excluding neck!)
    garment_slots = {"mat_rashguard", "mat_shorts"}
    vert_slots: dict[int, set[str]] = {}
    for f in bm_f.faces:
        s = poly_slots[f.index]
        for v in f.verts:
            vert_slots.setdefault(v.index, set()).add(s)
    bm_f.free()

    # Analytical seam projection + 5-pass tangential smoothing (sleeve cuff, waist, hem only)
    mirror_map: dict[int, int] = {int(k): int(v) for k, v in json.loads(obj["__mirror_map"]).items()}
    verts = me.vertices
    for _ in range(5):
        updates: dict[int, Vector] = {}
        for vi, nbrs in seam_nbrs.items():
            if len(nbrs) < 2:
                continue
            avg = Vector((0.0, 0.0, 0.0))
            for ni in nbrs:
                avg += verts[ni].co
            avg /= len(nbrs)
            p = verts[vi].co
            nx = 0.0 if abs(p.x) < 1e-4 else p.x * 0.45 + avg.x * 0.55
            ny = p.y * 0.45 + avg.y * 0.55
            nz = p.z * 0.45 + avg.z * 0.55

            gx, gy, gz = nx, nz, -ny
            ax = abs(gx)
            if vi in sleeve_verts:
                s_arm = (ax - 0.168) * 0.370 + (gy - 1.460) * (-0.929)
                diff = s_arm - 0.153
                ax -= diff * 0.370 * 0.55
                gy -= diff * (-0.929) * 0.55
                gx = ax if gx >= 0 else -ax
            elif vi in waist_verts:
                gy = gy * 0.35 + 1.026 * 0.65
            elif vi in hem_verts:
                gy = gy * 0.35 + 0.660 * 0.65

            updates[vi] = Vector((gx, -gz, gy))
        for vi, co in updates.items():
            verts[vi].co = co
        for li, ri in mirror_map.items():
            if li < ri and verts[li].co.x > 0:
                lv = verts[li].co
                verts[ri].co = Vector((-lv.x, lv.y, lv.z))

    # Subtle ~1.0 mm outward garment thickness relief (smoothly faded to 0 above y=1.500 so neck stays pristine)
    me.update()
    relief_count = 0
    for vi, v in enumerate(verts):
        if vi in neck_boundary_verts:
            continue
        vslots = vert_slots.get(vi)
        if not vslots:
            continue
        gx, gy, gz = blender_to_gltf(v.co)
        collar_y = 1.538 - 0.022 * max(0.0, min(1.0, (gz + 0.02) / 0.10))
        if gy >= collar_y:
            continue
        is_garment_only = vslots.issubset(garment_slots)
        is_garment_seam = vi in garment_seam_verts
        if is_garment_only and not is_garment_seam:
            fade = max(0.0, min(1.0, (collar_y - gy) / 0.020))
            v.co += v.normal * (0.0010 * fade)
            relief_count += 1
        elif is_garment_seam:
            v.co += v.normal * 0.00048
    for li, ri in mirror_map.items():
        if li < ri and verts[li].co.x > 0:
            lv = verts[li].co
            verts[ri].co = Vector((-lv.x, lv.y, lv.z))
    print(f"[build] Applied smooth garment relief ({relief_count} interior, {len(garment_seam_verts)} beveled seam verts; neck kept clean)")

    # Ensure every single slot has at least 1 face (fail fast if any cutline missed!)
    for i, poly in enumerate(me.polygons):
        s = poly_slots[i]
        poly.material_index = slot_to_idx[s]
        counts[s] += 1

    print("[build] Material slot face counts:", json.dumps(counts))
    missing = [s for s, c in counts.items() if c == 0]
    if missing:
        raise RuntimeError(f"Material slots with 0 faces: {missing}")
    me.update()


    return counts


# ---------------------------------------------------------------------------
# Stage 1: Temporary anatomical armature -> Automatic Weights -> Smooth/Clean
# ---------------------------------------------------------------------------

def build_temp_anatomical_armature(spec: dict[str, Any]) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("TempAnatomicalArmatureData")
    arm_obj = bpy.data.objects.new("TempAnatomicalArmature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_by_name = {b["name"]: b for b in spec["bones"]}
    ebones: dict[str, bpy.types.EditBone] = {}

    for b in spec["bones"]:
        name = b["name"]
        head = gltf_to_blender(b["bindWorldPosition"])
        child_name = LOGICAL_TAIL_CHILD.get(name)
        if child_name and child_name in bones_by_name:
            tail = gltf_to_blender(bones_by_name[child_name]["bindWorldPosition"])
            if (tail - head).length < 0.03:
                # pelvis -> waist sit at same rest origin (0, 0.92, 0); offset pelvis tail slightly up/back
                tail = head + Vector((0.0, 0.0, 0.09))
        else:
            off_g = DEFAULT_TAIL_OFFSET_GLTF.get(name, (0.0, 0.1, 0.0))
            tail = head + gltf_to_blender(off_g)

        eb = arm_data.edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        ebones[name] = eb

    # Wire logical anatomical parent hierarchy (do NOT use connected=True to keep exact rest joints)
    for b in spec["bones"]:
        parent_name = b.get("logicalAnatomicalParent")
        if parent_name and parent_name in ebones:
            ebones[b["name"]].parent = ebones[parent_name]
            ebones[b["name"]].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def compute_distance_fallback_weights(
    v_bl: Vector, bone_segments: list[tuple[str, Vector, Vector]]
) -> dict[str, float]:
    """Smooth inverse-distance-squared fallback if Automatic Weights misses a vertex."""
    scored = []
    for name, a, b in bone_segments:
        ab = b - a
        l2 = ab.length_squared
        t = 0.0 if l2 < 1e-8 else max(0.0, min(1.0, (v_bl - a).dot(ab) / l2))
        closest = a + ab * t
        d2 = (v_bl - closest).length_squared
        scored.append((d2, name))
    scored.sort(key=lambda x: x[0])
    top = scored[:4]
    ws = {}
    for d2, name in top:
        ws[name] = 1.0 / max(1e-5, d2 + 1e-4)
    total = sum(ws.values())
    return {k: v / total for k, v in ws.items()}


def bind_and_refine_weights(mesh_obj: bpy.types.Object, temp_arm: bpy.types.Object, spec: dict[str, Any]) -> None:
    bone_names = spec["exportedSkeletonGlb"]["exportedJointOrder"]
    name_to_idx = {n: i for i, n in enumerate(bone_names)}
    mirror_map: dict[int, int] = {int(k): int(v) for k, v in json.loads(mesh_obj["__mirror_map"]).items()}

    # Build segment list for fallback weights
    bone_segments: list[tuple[str, Vector, Vector]] = []
    for eb in temp_arm.data.bones:
        bone_segments.append((eb.name, eb.head_local.copy(), eb.tail_local.copy()))

    # Automatic Weights (Bone Heat)
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    temp_arm.select_set(True)
    bpy.context.view_layer.objects.active = temp_arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Read vertex groups into dense Python array [num_verts][17]
    me = mesh_obj.data
    n_verts = len(me.vertices)
    vg_by_name = {vg.name: vg.index for vg in mesh_obj.vertex_groups}
    weights: list[list[float]] = [[0.0] * len(bone_names) for _ in range(n_verts)]

    unweighted_before = 0
    for vi, v in enumerate(me.vertices):
        row = weights[vi]
        for g in v.groups:
            # Find matching bone name
            for bn, vg_idx in vg_by_name.items():
                if g.group == vg_idx and bn in name_to_idx:
                    row[name_to_idx[bn]] = max(0.0, float(g.weight))
                    break
        s = sum(row)
        if s < 1e-4:
            unweighted_before += 1
            fb = compute_distance_fallback_weights(v.co, bone_segments)
            for bn, fw in fb.items():
                row[name_to_idx[bn]] = fw
            s = sum(row)
        inv = 1.0 / s
        for j in range(len(row)):
            row[j] *= inv

    print(f"[build] Bone Heat completed: fallback used for {unweighted_before} vertices")

    # Clean hands/wrists and feet/ankles projected along each limb's ACTUAL bone axis
    # (prevents diagonal pinching from horizontal world-Y bands and eliminates cross-limb bleed).
    bones_by_name = {b["name"]: b for b in spec["bones"]}
    hand_l = name_to_idx["hand_L"]
    fore_l = name_to_idx["forearm_L"]
    hand_r = name_to_idx["hand_R"]
    fore_r = name_to_idx["forearm_R"]
    foot_l = name_to_idx["foot_L"]
    shin_l = name_to_idx["shin_L"]
    foot_r = name_to_idx["foot_R"]
    shin_r = name_to_idx["shin_R"]

    def bone_axis(p_name: str, c_name: str) -> tuple[Vector, Vector]:
        p_pos = Vector(bones_by_name[p_name]["bindWorldPosition"])
        c_pos = Vector(bones_by_name[c_name]["bindWorldPosition"])
        return c_pos, (c_pos - p_pos).normalized()

    wrist_l_pos, fa_l_axis = bone_axis("forearm_L", "hand_L")
    wrist_r_pos, fa_r_axis = bone_axis("forearm_R", "hand_R")
    ankle_l_pos, sh_l_axis = bone_axis("shin_L", "foot_L")
    ankle_r_pos, sh_r_axis = bone_axis("shin_R", "foot_R")

    def smoothstep(e0: float, e1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - e0) / max(1e-8, e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    def perp_dist_to_ray(pt: Vector, origin: Vector, axis_u: Vector) -> float:
        d = pt - origin
        return (d - axis_u * d.dot(axis_u)).length

    wrist_zone: set[int] = set()
    ankle_zone: set[int] = set()

    for vi, v in enumerate(me.vertices):
        gx, gy, gz = blender_to_gltf(v.co)
        pt_g = Vector((gx, gy, gz))
        ax = abs(gx)
        row = weights[vi]

        is_left = gx >= 0.0
        w_pos, fa_axis = (wrist_l_pos, fa_l_axis) if is_left else (wrist_r_pos, fa_r_axis)
        s_wrist = (pt_g - w_pos).dot(fa_axis)
        d_wrist = perp_dist_to_ray(pt_g, w_pos, fa_axis)

        a_pos, sh_axis = (ankle_l_pos, sh_l_axis) if is_left else (ankle_r_pos, sh_r_axis)
        s_ankle = (pt_g - a_pos).dot(sh_axis)
        d_ankle = perp_dist_to_ray(pt_g, a_pos, sh_axis)

        # Hands & wrists: clean forearm/hand-only blend along actual forearm->hand bone axis
        if ax >= 0.255 and s_wrist >= -0.055 and gy >= 0.700 and d_wrist <= 0.115:
            h_idx = hand_l if is_left else hand_r
            f_idx = fore_l if is_left else fore_r
            hand_t = smoothstep(-0.028, 0.026, s_wrist)
            for j in range(len(row)):
                row[j] = 0.0
            row[h_idx] = hand_t
            row[f_idx] = 1.0 - hand_t
            wrist_zone.add(vi)

        # Feet & ankles: clean shin/foot-only blend along actual shin->foot bone axis
        # (toes/forefoot stay 100% foot; zero cross-leg bleed)
        elif gy <= 0.145 and (s_ankle >= -0.065 or gy <= 0.085) and d_ankle <= 0.240:
            ft_idx = foot_l if is_left else foot_r
            sh_idx = shin_l if is_left else shin_r
            if gy <= 0.075 and gz >= 0.055:
                foot_t = 1.0
            else:
                foot_t = smoothstep(-0.036, 0.028, s_ankle)
            for j in range(len(row)):
                row[j] = 0.0
            row[ft_idx] = foot_t
            row[sh_idx] = 1.0 - foot_t
            ankle_zone.add(vi)

    # Build mesh adjacency for smooth deltoid/shoulder & hip/groin transitions
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    adj: list[list[int]] = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    bm.free()

    # Track bone indices per side to enforce zero cross-limb bleed during smoothing
    arm_l_set = {name_to_idx["upper_arm_L"], fore_l, hand_l}
    arm_r_set = {name_to_idx["upper_arm_R"], fore_r, hand_r}
    leg_l_set = {name_to_idx["thigh_L"], shin_l, foot_l}
    leg_r_set = {name_to_idx["thigh_R"], shin_r, foot_r}

    # Widen smooth weight blend across pelvis/waist/chest (8 passes) to prevent waist pinching in axial twists
    for _ in range(8):
        next_w = [r[:] for r in weights]
        for vi, v in enumerate(me.vertices):
            gx, gy, gz = blender_to_gltf(v.co)
            ax = abs(gx)
            in_shoulder = 1.24 <= gy <= 1.56 and 0.10 <= ax <= 0.29
            in_torso_twist = 0.76 <= gy <= 1.40 and ax <= 0.24
            in_hip = 0.76 <= gy <= 1.06 and ax <= 0.24
            in_neck = 1.48 <= gy <= 1.66 and ax <= 0.12
            if vi in wrist_zone or vi in ankle_zone:
                alpha = 0.22
            elif in_shoulder or in_torso_twist or in_hip or in_neck:
                alpha = 0.62
            else:
                alpha = 0.18
            nbrs = adj[vi]
            if not nbrs:
                continue
            inv_n = 1.0 / len(nbrs)
            row = weights[vi]
            out = next_w[vi]
            for j in range(len(bone_names)):
                avg = sum(weights[ni][j] for ni in nbrs) * inv_n
                out[j] = row[j] * (1.0 - alpha) + avg * alpha
            # Prevent any cross-limb bleed at wrist/ankle zones
            if vi in wrist_zone:
                allowed = {fore_l, hand_l} if gx >= 0.0 else {fore_r, hand_r}
                for j in range(len(bone_names)):
                    if j not in allowed:
                        out[j] = 0.0
                s_tot = sum(out)
                if s_tot > 1e-6:
                    for j in allowed:
                        out[j] /= s_tot
            elif vi in ankle_zone:
                allowed = {shin_l, foot_l} if gx >= 0.0 else {shin_r, foot_r}
                for j in range(len(bone_names)):
                    if j not in allowed:
                        out[j] = 0.0
                s_tot = sum(out)
                if s_tot > 1e-6:
                    for j in allowed:
                        out[j] /= s_tot
            elif gy < 0.60 and ax > 0.04:
                # Zero stray cross-leg bleed along lower legs/knees
                ban = leg_r_set | arm_l_set | arm_r_set if gx >= 0.0 else leg_l_set | arm_l_set | arm_r_set
                for j in ban:
                    out[j] = 0.0
                s_tot = sum(out)
                if s_tot > 1e-6:
                    inv_s = 1.0 / s_tot
                    for j in range(len(bone_names)):
                        out[j] *= inv_s
        weights = next_w

    # Enforce strict X-symmetry on weights (+X side mirrored to -X with _L <-> _R swap)
    mirror_bone_idx = [name_to_idx[mirror_bone_name(bn)] for bn in bone_names]
    for vi, v in enumerate(me.vertices):
        partner = mirror_map.get(vi)
        if partner is None:
            continue
        if partner == vi:
            # Midline vertex: average with its own L/R mirror so midline is strictly symmetric
            row = weights[vi]
            sym = [0.5 * (row[j] + row[mirror_bone_idx[j]]) for j in range(len(bone_names))]
            weights[vi] = sym
        elif v.co.x > 0:
            row = weights[vi]
            m_row = [0.0] * len(bone_names)
            for j in range(len(bone_names)):
                m_row[mirror_bone_idx[j]] = row[j]
            weights[partner] = m_row

    # Limit Total (4), drop tiny weights, and Normalize All to exact sum 1.0
    for vi in range(n_verts):
        row = weights[vi]
        pairs = [(w, j) for j, w in enumerate(row) if w > 1e-4]
        if not pairs:
            fb = compute_distance_fallback_weights(me.vertices[vi].co, bone_segments)
            pairs = [(w, name_to_idx[bn]) for bn, w in fb.items()]
        pairs.sort(key=lambda x: -x[0])
        pairs = pairs[:4]
        total = sum(w for w, _ in pairs)
        inv = 1.0 / total
        new_row = [0.0] * len(bone_names)
        for w, j in pairs:
            new_row[j] = w * inv
        weights[vi] = new_row

    # Re-write vertex groups cleanly in exact exportedJointOrder
    mesh_obj.parent = None
    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            mesh_obj.modifiers.remove(mod)
    mesh_obj.vertex_groups.clear()

    new_vgs = [mesh_obj.vertex_groups.new(name=bn) for bn in bone_names]
    for vi in range(n_verts):
        for j, w in enumerate(weights[vi]):
            if w > 0.0:
                new_vgs[j].add([vi], w, "REPLACE")


# ---------------------------------------------------------------------------
# Stage 2: Import current_skeleton.glb, remove anchor, rebind flat GrapplerRoot
# ---------------------------------------------------------------------------

def import_flat_skeleton_and_rebind(
    mesh_obj: bpy.types.Object, temp_arm: bpy.types.Object, skel_glb: Path, spec: dict[str, Any]
) -> bpy.types.Object:
    # Remove temporary anatomical armature
    bpy.data.objects.remove(temp_arm, do_unlink=True)

    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(skel_glb))
    imported = [o for o in bpy.data.objects if o not in before_objs]

    flat_arm = None
    for o in imported:
        if o.type == "ARMATURE":
            flat_arm = o
        elif o.type == "MESH":
            # Remove degenerate 1-triangle skeleton_bind_anchor mesh
            bpy.data.objects.remove(o, do_unlink=True)

    if flat_arm is None:
        raise RuntimeError("No ARMATURE found after importing current_skeleton.glb")

    flat_arm.name = "GrapplerRoot"
    flat_arm.data.name = "GrapplerSkeleton"

    # Parent mesh to flat armature with ARMATURE modifier (preserving exact vertex groups)
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    mesh_obj.parent = flat_arm
    mesh_obj.matrix_parent_inverse = flat_arm.matrix_world.inverted()

    arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = flat_arm
    arm_mod.use_vertex_groups = True

    # Verify all 17 bones exist and have zero parent bones
    expected_order = spec["exportedSkeletonGlb"]["exportedJointOrder"]
    actual_bones = set(flat_arm.data.bones.keys())
    if actual_bones != set(expected_order):
        raise RuntimeError(f"Imported skeleton bones mismatch: {actual_bones ^ set(expected_order)}")
    nested = [b.name for b in flat_arm.data.bones if b.parent is not None]
    if nested:
        raise RuntimeError(f"Expected flat hierarchy, found nested bones: {nested}")

    return flat_arm


# ---------------------------------------------------------------------------
# glTF Binary post-verification & exact joint/bind-pose canonicalization
# ---------------------------------------------------------------------------

def canonicalize_glb_skeleton(glb_path: Path, spec: dict[str, Any]) -> None:
    """
    Ensures the exported GLB matches skeleton_spec.json 1:1 on:
      - GrapplerRoot node name and flat direct-child hierarchy
      - Exact skins[0].joints ordering (pelvis..foot_R)
      - Exact bind-pose bone translation/rotation/scale & inverseBindMatrices
        (mathematically guarantees boneWorldMatrix * IBM == Identity at rest pose
         and exact local-axis parity with Three.js poseSolver.ts!)
      - Remaps JOINTS_0 indices if Blender reordered skin.joints on export.
    """
    raw = bytearray(glb_path.read_bytes())
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise RuntimeError("Invalid exported GLB header")

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise RuntimeError("First GLB chunk must be JSON")
    json_bytes = bytes(raw[20 : 20 + json_len])
    gltf = json.loads(json_bytes.decode("utf-8"))

    bin_hdr_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_hdr_off)
    if bin_type != 0x004E4942:
        raise RuntimeError("Second GLB chunk must be BIN")
    bin_data = bytearray(raw[bin_hdr_off + 8 : bin_hdr_off + 8 + bin_len])

    nodes = gltf["nodes"]
    skin = gltf["skins"][0]
    expected_order = spec["exportedSkeletonGlb"]["exportedJointOrder"]
    bones_spec = {b["name"]: b for b in spec["bones"]}

    # Map current joint index -> bone name
    old_joint_nodes = list(skin["joints"])
    old_joint_names = [nodes[ni]["name"] for ni in old_joint_nodes]

    # Build remapping: old_skin_joint_idx -> canonical_skin_joint_idx
    name_to_old_node = {nodes[ni]["name"]: ni for ni in old_joint_nodes}
    new_joint_nodes = [name_to_old_node[n] for n in expected_order]
    old_to_new_idx = {old_i: expected_order.index(name) for old_i, name in enumerate(old_joint_names)}

    if old_to_new_idx != {i: i for i in range(len(expected_order))}:
        print("[build] Remapping JOINTS_0 indices to match canonical exportedJointOrder")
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

    # Find GrapplerRoot node and ensure exact flat children list (mesh + 17 joints)
    root_idx = None
    for idx, n in enumerate(nodes):
        if n.get("name") == "GrapplerRoot":
            root_idx = idx
            break
    if root_idx is None:
        raise RuntimeError("GrapplerRoot node not found in exported GLB")

    mesh_node_indices = [idx for idx, n in enumerate(nodes) if "mesh" in n]
    nodes[root_idx]["children"] = mesh_node_indices + new_joint_nodes
    nodes[root_idx].pop("translation", None)
    nodes[root_idx].pop("rotation", None)
    nodes[root_idx].pop("scale", None)

    # Set exact bind-pose transforms on each bone node and write exact column-major IBM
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

        # Blender Quaternion takes (w, x, y, z)
        q_bl = Quaternion((qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2])).normalized()
        m_bind = Matrix.LocRotScale(Vector(pos), q_bl, Vector((1.0, 1.0, 1.0)))
        m_inv = m_bind.inverted()
        # glTF stores MAT4 in column-major order
        col_major = [m_inv[r][c] for c in range(4) for r in range(4)]
        struct.pack_into("<16f", bin_data, ibm_off + j_idx * 64, *col_major)

    # Also verify exact JSON primitive count & material order
    gltf["scenes"][0]["nodes"] = [root_idx]

    # Re-pack GLB with 4-byte alignment padding
    new_json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(new_json_bytes) % 4)) % 4
    new_json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_data) % 4)) % 4
    bin_data += b"\x00" * bin_pad

    total_size = 12 + 8 + len(new_json_bytes) + 8 + len(bin_data)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_size)
    out += struct.pack("<II", len(new_json_bytes), 0x4E4F534A)
    out += new_json_bytes
    out += struct.pack("<II", len(bin_data), 0x004E4942)
    out += bin_data
    glb_path.write_bytes(bytes(out))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    blueprint = json.loads(BLUEPRINT_PATH.read_text(encoding="utf-8"))

    blend_path = REPO_ROOT / blueprint["inputs"]["sourceBlend"]
    obj_name = blueprint["inputs"]["sourceObjectName"]
    target_height = float(blueprint["transform"]["targetDimensionsGltf"]["totalHeightM"])
    shoulder_delta = float(blueprint["transform"]["shoulderAlignment"]["deltaDeg"])

    OUT_GLB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"[build] Blender {bpy.app.version_string}")
    print(f"[build] Source: {blend_path} -> {obj_name}")

    clear_scene()
    mesh_obj = append_source_mesh(blend_path, obj_name)

    align_stats = center_scale_and_align_mesh(mesh_obj, target_height, shoulder_delta)
    print("[build] Alignment stats:", json.dumps(align_stats))
    verify_and_log_bounds(mesh_obj)

    repack_uvs_and_init_color(mesh_obj)
    bake_multires_normal_map(mesh_obj, OUT_NORMAL_MAP_PATH, size=1024)
    assign_8_material_slots(mesh_obj)

    temp_arm = build_temp_anatomical_armature(spec)
    bind_and_refine_weights(mesh_obj, temp_arm, spec)
    flat_arm = import_flat_skeleton_and_rebind(mesh_obj, temp_arm, CURRENT_SKEL_PATH, spec)

    # Select ONLY GrapplerRoot armature and GrapplerBody mesh for clean export
    bpy.ops.object.select_all(action="DESELECT")
    flat_arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = flat_arm

    # Export clean glTF 2.0 binary (no animations, Y-up, normals, UV, COLOR_0, skinning)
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
        export_yup_compat=False if False else True,
    )
    export_kwargs.pop("export_yup_compat", None)
    # Blender 4.2+ / 5.3 vertex color export parameter
    try:
        bpy.ops.export_scene.gltf(**export_kwargs, export_vertex_color="ACTIVE")
    except TypeError:
        bpy.ops.export_scene.gltf(**export_kwargs)

    canonicalize_glb_skeleton(OUT_GLB_PATH, spec)

    size_bytes = OUT_GLB_PATH.stat().st_size
    print(f"[build] Exported {OUT_GLB_PATH} ({size_bytes} bytes)")


if __name__ == "__main__":
    main()
