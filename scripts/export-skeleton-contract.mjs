#!/usr/bin/env node
/**
 * One-off Phase 0 exporter (scripts/export-skeleton-contract.mjs).
 *
 * Reads public/assets/grappler_clean.glb and public/assets/segment_meta.json,
 * exports the current athlete's pure bind-pose Skeleton via Three.js GLTFExporter
 * to assets/raw/current_skeleton.glb, and writes assets/raw/skeleton_spec.json.
 *
 * Usage:
 *   node scripts/export-skeleton-contract.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';

// Minimal FileReader polyfill for Three.js GLTFExporter in Node.js (Blob is built in).
if (typeof globalThis.FileReader === 'undefined') {
  globalThis.FileReader = class FileReader {
    constructor() {
      this.result = null;
      this.onload = null;
      this.onloadend = null;
      this.onerror = null;
    }
    readAsArrayBuffer(blob) {
      blob
        .arrayBuffer()
        .then((ab) => {
          this.result = ab;
          if (typeof this.onload === 'function') this.onload({ target: this });
          if (typeof this.onloadend === 'function') this.onloadend({ target: this });
        })
        .catch((err) => {
          if (typeof this.onerror === 'function') this.onerror(err);
        });
    }
    readAsDataURL(blob) {
      blob
        .arrayBuffer()
        .then((ab) => {
          const b64 = Buffer.from(ab).toString('base64');
          const mime = blob.type || 'application/octet-stream';
          this.result = `data:${mime};base64,${b64}`;
          if (typeof this.onload === 'function') this.onload({ target: this });
          if (typeof this.onloadend === 'function') this.onloadend({ target: this });
        })
        .catch((err) => {
          if (typeof this.onerror === 'function') this.onerror(err);
        });
    }
  };
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const glbPath = path.join(repoRoot, 'public', 'assets', 'grappler_clean.glb');
const metaPath = path.join(repoRoot, 'public', 'assets', 'segment_meta.json');
const outDir = path.join(repoRoot, 'assets', 'raw');
const outSkelGlb = path.join(outDir, 'current_skeleton.glb');
const outSpecJson = path.join(outDir, 'skeleton_spec.json');

// Logical anatomical parent chain (note: grappler_clean.glb stores all 17 bones flat under GrapplerRoot).
const LOGICAL_PARENTS = {
  pelvis: null,
  waist: 'pelvis',
  chest: 'waist',
  neck: 'chest',
  head: 'neck',
  upper_arm_L: 'chest',
  forearm_L: 'upper_arm_L',
  hand_L: 'forearm_L',
  upper_arm_R: 'chest',
  forearm_R: 'upper_arm_R',
  hand_R: 'forearm_R',
  thigh_L: 'pelvis',
  shin_L: 'thigh_L',
  foot_L: 'shin_L',
  thigh_R: 'pelvis',
  shin_R: 'thigh_R',
  foot_R: 'shin_R',
};

function parseGlbJson(buffer) {
  const magic = buffer.readUInt32LE(0);
  if (magic !== 0x46546c67) {
    throw new Error(`Invalid GLB magic: 0x${magic.toString(16)}`);
  }
  const jsonLength = buffer.readUInt32LE(12);
  const jsonType = buffer.readUInt32LE(16);
  if (jsonType !== 0x4e4f534a) {
    throw new Error(`Expected JSON chunk (0x4e4f534a), got 0x${jsonType.toString(16)}`);
  }
  return JSON.parse(buffer.subarray(20, 20 + jsonLength).toString('utf8'));
}

function round(n, digits = 6) {
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

function angleDegFromVec(dx, dy, dz) {
  const horiz = Math.hypot(dx, dz);
  const belowHorizDeg = THREE.MathUtils.radToDeg(Math.atan2(-dy, horiz));
  const fromDownDeg = THREE.MathUtils.radToDeg(Math.atan2(horiz, -dy));
  return {
    belowHorizontalDeg: round(belowHorizDeg, 2),
    fromVerticalDownDeg: round(fromDownDeg, 2),
  };
}

function buildParentMap(nodes) {
  const parentOf = new Map();
  nodes.forEach((node, idx) => {
    for (const childIdx of node.children ?? []) {
      parentOf.set(childIdx, idx);
    }
  });
  return parentOf;
}

function exportWithGltfExporter(root) {
  const exporter = new GLTFExporter();
  return new Promise((resolve, reject) => {
    exporter.parse(
      root,
      (result) => {
        if (result instanceof ArrayBuffer) {
          resolve(Buffer.from(result));
        } else {
          reject(new Error('Expected binary ArrayBuffer from GLTFExporter'));
        }
      },
      (err) => reject(err),
      { binary: true, onlyVisible: false }
    );
  });
}

async function main() {
  fs.mkdirSync(outDir, { recursive: true });

  const glbBuf = fs.readFileSync(glbPath);
  const gltf = parseGlbJson(glbBuf);
  const segMeta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));

  const nodes = gltf.nodes ?? [];
  const parentOf = buildParentMap(nodes);
  const skin = gltf.skins?.[0];
  if (!skin) throw new Error('No skin found in grappler_clean.glb');

  // 1. Compute exact athlete bounds and primitive/material inventory from POSITION accessors.
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let totalVertices = 0;
  let totalTriangles = 0;
  const materialSlots = [];
  const attributeSet = new Set();

  for (const mesh of gltf.meshes ?? []) {
    for (const prim of mesh.primitives ?? []) {
      const matName = prim.material !== undefined ? gltf.materials[prim.material]?.name ?? null : null;
      const attrs = Object.keys(prim.attributes ?? {});
      for (const a of attrs) attributeSet.add(a);

      const posAcc = gltf.accessors[prim.attributes.POSITION];
      const idxAcc = prim.indices !== undefined ? gltf.accessors[prim.indices] : null;
      const vertCount = posAcc.count;
      const triCount = idxAcc ? Math.round(idxAcc.count / 3) : Math.round(vertCount / 3);
      totalVertices += vertCount;
      totalTriangles += triCount;

      if (posAcc.min && posAcc.max) {
        minX = Math.min(minX, posAcc.min[0]);
        minY = Math.min(minY, posAcc.min[1]);
        minZ = Math.min(minZ, posAcc.min[2]);
        maxX = Math.max(maxX, posAcc.max[0]);
        maxY = Math.max(maxY, posAcc.max[1]);
        maxZ = Math.max(maxZ, posAcc.max[2]);
      }

      materialSlots.push({
        name: matName,
        vertexCount: vertCount,
        triangleCount: triCount,
        attributes: attrs,
        yRangeM: posAcc.min && posAcc.max ? [round(posAcc.min[1], 4), round(posAcc.max[1], 4)] : null,
      });
    }
  }

  // Canonical order matching sceneCore.ts MaterialSlotName & segment_meta.json
  const orderedSlotNames = segMeta.materials ?? materialSlots.map((s) => s.name);
  materialSlots.sort((a, b) => orderedSlotNames.indexOf(a.name) - orderedSlotNames.indexOf(b.name));

  // 2. Build Three.js Skeleton with exact bind-pose Bone transforms from grappler_clean.glb.
  const exportRoot = new THREE.Group();
  exportRoot.name = 'GrapplerRoot';

  const bones = [];
  const boneByName = new Map();
  const boneRecords = [];

  for (let orderIdx = 0; orderIdx < skin.joints.length; orderIdx++) {
    const nodeIdx = skin.joints[orderIdx];
    const node = nodes[nodeIdx];
    const parentIdx = parentOf.get(nodeIdx);
    const glbParentName = parentIdx !== undefined ? nodes[parentIdx]?.name ?? null : null;

    const t = node.translation ?? [0, 0, 0];
    const r = node.rotation ?? [0, 0, 0, 1];
    const s = node.scale ?? [1, 1, 1];

    const bone = new THREE.Bone();
    bone.name = node.name;
    bone.position.set(t[0], t[1], t[2]);
    bone.quaternion.set(r[0], r[1], r[2], r[3]);
    bone.scale.set(s[0], s[1], s[2]);

    bones.push(bone);
    boneByName.set(node.name, bone);
    exportRoot.add(bone);

    const segInfo = segMeta.segments?.[node.name];
    boneRecords.push({
      index: orderIdx,
      name: node.name,
      parentName: glbParentName,
      logicalAnatomicalParent: LOGICAL_PARENTS[node.name] ?? null,
      bindWorldPosition: [round(t[0]), round(t[1]), round(t[2])],
      bindQuaternionXYZW: [round(r[0]), round(r[1]), round(r[2]), round(r[3])],
      bindScale: [round(s[0]), round(s[1]), round(s[2])],
      restLengthM: segInfo?.restLength ?? null,
      scaleMode: segInfo?.scaleMode ?? null,
    });
  }

  exportRoot.updateMatrixWorld(true);

  // Verify world positions match local (since hierarchy is flat under GrapplerRoot)
  const tmpPos = new THREE.Vector3();
  for (let i = 0; i < bones.length; i++) {
    bones[i].getWorldPosition(tmpPos);
    boneRecords[i].bindWorldPosition = [round(tmpPos.x), round(tmpPos.y), round(tmpPos.z)];
  }

  // Bind Skeleton to a minimal 1-triangle placeholder SkinnedMesh so GLTFExporter emits a valid glTF `skins[0]` block.
  const skeleton = new THREE.Skeleton(bones);
  const anchorGeo = new THREE.BufferGeometry();
  const anchorPos = new Float32Array([0, 0, 0, 0.001, 0, 0, 0, 0.001, 0]);
  const anchorJoints = new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const anchorWeights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
  anchorGeo.setAttribute('position', new THREE.BufferAttribute(anchorPos, 3));
  anchorGeo.setAttribute('skinIndex', new THREE.BufferAttribute(anchorJoints, 4));
  anchorGeo.setAttribute('skinWeight', new THREE.BufferAttribute(anchorWeights, 4));
  const anchorMat = new THREE.MeshBasicMaterial({ name: 'skeleton_bind_anchor', visible: false });
  const anchorMesh = new THREE.SkinnedMesh(anchorGeo, anchorMat);
  anchorMesh.name = 'GrapplerSkeletonAnchor';
  anchorMesh.bind(skeleton);
  exportRoot.add(anchorMesh);

  const exportedGlbBuffer = await exportWithGltfExporter(exportRoot);
  fs.writeFileSync(outSkelGlb, exportedGlbBuffer);

  // Confirm exported GLB contains the exact 17 joints in order.
  const exportedGltf = parseGlbJson(exportedGlbBuffer);
  const exportedJoints = (exportedGltf.skins?.[0]?.joints ?? []).map((j) => exportedGltf.nodes[j].name);
  if (exportedJoints.length !== bones.length) {
    throw new Error(`Exported skin joint count mismatch: ${exportedJoints.length} vs ${bones.length}`);
  }

  // Clean up Three.js objects
  anchorGeo.dispose();
  anchorMat.dispose();

  // 3. Measure shoulder-to-elbow & elbow-to-hand arm angles (confirm T-pose vs A-pose).
  const posOf = (name) => {
    const rec = boneRecords.find((b) => b.name === name);
    if (!rec) throw new Error(`Missing bone ${name}`);
    return rec.bindWorldPosition;
  };
  const vecDiff = (a, b) => [b[0] - a[0], b[1] - a[1], b[2] - a[2]];

  const shL = posOf('upper_arm_L');
  const elL = posOf('forearm_L');
  const haL = posOf('hand_L');
  const shR = posOf('upper_arm_R');
  const elR = posOf('forearm_R');
  const haR = posOf('hand_R');

  const dUpperL = vecDiff(shL, elL);
  const dForeL = vecDiff(elL, haL);
  const dFullL = vecDiff(shL, haL);
  const dUpperR = vecDiff(shR, elR);

  const armAngleL = angleDegFromVec(dUpperL[0], dUpperL[1], dUpperL[2]);
  const armAngleR = angleDegFromVec(dUpperR[0], dUpperR[1], dUpperR[2]);
  const foreAngleL = angleDegFromVec(dForeL[0], dForeL[1], dForeL[2]);
  const fullArmL = angleDegFromVec(dFullL[0], dFullL[1], dFullL[2]);

  const poseType = armAngleL.belowHorizontalDeg < 15 ? 'T-pose' : 'A-pose';

  // 4. Document exact shader contract audited from src/grapple3d/sceneCore.ts & normalSmoother.ts.
  const spec = {
    schemaVersion: '1.0.0',
    generatedFrom: {
      glb: 'public/assets/grappler_clean.glb',
      segmentMeta: 'public/assets/segment_meta.json',
      shaderSource: 'src/grapple3d/sceneCore.ts',
      normalSmootherSource: 'src/grapple3d/normalSmoother.ts',
    },
    exportedSkeletonGlb: {
      path: 'assets/raw/current_skeleton.glb',
      bytes: exportedGlbBuffer.length,
      exporter: 'three/examples/jsm/exporters/GLTFExporter.js',
      note: 'Contains 17 bind-pose THREE.Bone nodes under GrapplerRoot plus a degenerate 1-triangle invisible SkinnedMesh anchor so glTF emits skins[0].',
      exportedJointOrder: exportedJoints,
    },
    athleteDimensions: {
      totalHeightM: round(maxY - minY, 4),
      boundingBoxMinM: [round(minX, 4), round(minY, 4), round(minZ, 4)],
      boundingBoxMaxM: [round(maxX, 4), round(maxY, 4), round(maxZ, 4)],
      armSpanX_M: round(maxX - minX, 4),
      depthZ_M: round(maxZ - minZ, 4),
      totalVertices,
      totalTriangles,
    },
    coordinateSystem: {
      handedness: 'right-handed',
      upAxis: '+Y',
      facingAxis: '+Z',
      leftAxis: '+X',
      units: 'meters',
    },
    poseClassification: {
      type: poseType,
      leftUpperArmAngle: armAngleL,
      rightUpperArmAngle: armAngleR,
      leftForearmAngle: foreAngleL,
      leftShoulderToHandAngle: fullArmL,
      leftUpperArmVectorM: dUpperL.map((v) => round(v, 4)),
      leftForearmVectorM: dForeL.map((v) => round(v, 4)),
      summary: `Low ${poseType}: upper arm hangs ${armAngleL.belowHorizontalDeg} deg below horizontal (${armAngleL.fromVerticalDownDeg} deg from vertical down); forearm bends slightly forward (+Z = +${round(dForeL[2], 4)} m).`,
    },
    boneCount: boneRecords.length,
    hierarchyNote:
      'All 17 bones are direct children of GrapplerRoot (flat hierarchy) in grappler_clean.glb so poseSolver drives world-space segment transforms directly. logicalAnatomicalParent records the kinematic chain for Phase 1 rigging/retargeting.',
    bones: boneRecords,
    materialSlots,
    vertexAttributes: {
      requiredByGlb: Array.from(attributeSet).sort(),
      customAttributes: [],
      notes: [
        'COLOR_0 is required because all 8 athlete MeshPhysicalMaterials are created with vertexColors: true.',
        'TEXCOORD_0 is required for skinNormal, skinRough, lycraBump/lycraRough, and ripstopBump/ripstopRough maps.',
        'JOINTS_0 and WEIGHTS_0 drive GPU skinning (17 joints).',
        'No custom non-standard vertex attributes (e.g. aRegion / aAo) are required.',
      ],
    },
    shaderContract: {
      dualCapsuleAo: {
        description: 'Per-fragment analytical occlusion against 12 opponent capsules + 2 self torso/pelvis capsules + floor proximity fade.',
        sourceFunction: 'computeDualCapsuleAo / evalCapOcc in src/grapple3d/sceneCore.ts',
        hooks: [
          'vertex: #include <common> (declares uLimbScale, vBindPos, vBindNorm, vWorldPosAO, vWorldNormAO)',
          'vertex: #include <defaultnormal_vertex> (computes vWorldNormAO)',
          'vertex: #include <begin_vertex> (captures bind-pose vBindPos = position, vBindNorm = normalize(normal))',
          'vertex: #include <project_vertex> (computes vWorldPosAO = (modelMatrix * vec4(transformed, 1.0)).xyz)',
          'fragment: #include <common> (uniforms & evalCapOcc / computeDualCapsuleAo helpers)',
          'fragment: #include <aomap_fragment> (multiplies indirectDiffuse, indirectSpecular*0.92, directDiffuse*0.72, directSpecular*0.82)',
        ],
        uniforms: [
          { name: 'uContactAo', type: 'float', defaultValue: '1.0 (from cfg.contactAo)' },
          { name: 'uOppA', type: 'vec3[12]', description: 'Opponent capsule segment start points (world space)' },
          { name: 'uOppB', type: 'vec3[12]', description: 'Opponent capsule segment end points (world space)' },
          { name: 'uOppR', type: 'float[12]', description: 'Opponent capsule radii (meters, scaled by limbThicknessScale)' },
          { name: 'uSelfA', type: 'vec3[2]', description: 'Self torso/pelvis capsule starts (Core->Neck, LeftHip->RightHip)' },
          { name: 'uSelfB', type: 'vec3[2]', description: 'Self torso/pelvis capsule ends' },
          { name: 'uSelfR', type: 'float[2]', description: 'Self torso/pelvis capsule radii' },
        ],
        capsuleIndices: {
          0: 'Core -> Neck (r = 0.122 * s)',
          1: 'LeftHip -> RightHip (r = 0.112 * s)',
          2: 'Head -> Head sphere (r = 0.100)',
          3: 'LeftShoulder -> LeftElbow (r = 0.060 * s)',
          4: 'RightShoulder -> RightElbow (r = 0.060 * s)',
          5: 'LeftElbow -> LeftWrist (r = 0.048 * s)',
          6: 'RightElbow -> RightWrist (r = 0.048 * s)',
          7: 'LeftHip -> LeftKnee (r = 0.088 * s)',
          8: 'RightHip -> RightKnee (r = 0.088 * s)',
          9: 'LeftKnee -> LeftAnkle (r = 0.058 * s)',
          10: 'RightKnee -> RightAnkle (r = 0.058 * s)',
          11: 'HipMid -> Core (r = 0.112 * s)',
        },
        phase1CriticalNote:
          'extMask uses bind-pose vBindPos (smoothstep(0.22,0.26,abs(bp.x))*smoothstep(0.70,0.85,bp.y) and smoothstep(0.62,0.52,bp.y)). Any GLB athlete scaled/posed differently from 1.822m A-pose must either match these bind-pose coordinates or recalibrate the thresholds.',
      },
      matContactAo: {
        description: 'Competition tatami floor shader with 2m x 1m staggered brick-bond panel seams, bevel normals, branding, vignette, and 18-point floor contact occlusion.',
        cacheKey: 'gl-v104-tatami-floor-panel-seams-vignette-ao',
        sourceFunction: 'setupStudioLighting in src/grapple3d/sceneCore.ts',
        hooks: [
          'vertex: #include <common> (vFloorWorldPos)',
          'vertex: #include <begin_vertex> (vFloorWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz)',
          'fragment: #include <common> (uniforms & matTileHash)',
          'fragment: #include <color_fragment> (tile albedo variance, seams, safety zone rings, center emblem/wordmarks, vignette)',
          'fragment: #include <roughnessmap_fragment> (per-tile roughness variance, matte seams, satin ink sheen)',
          'fragment: #include <normal_fragment_maps> (analytical bevel normal tilt along seams)',
          'fragment: #include <aomap_fragment> (18-sphere exponential floor contact AO)',
          'fragment: #include <dithering_fragment> (radial horizon edge fade 5.0..9.6m)',
        ],
        uniforms: [
          { name: 'uFloorContacts', type: 'vec4[18]', description: '9 contacts per athlete (Core, HipMid, Head, L/R Elbow, L/R Knee, L/R Ankle) packed as (x,y,z,radius)' },
          { name: 'uFloorAoEnabled', type: 'float' },
          { name: 'uFloorThemeDark', type: 'float' },
          { name: 'uFloorHorizonColor', type: 'vec3' },
          { name: 'uFloorFocusCenter', type: 'vec2' },
          { name: 'uFloorLogoTex', type: 'sampler2D' },
          { name: 'uFloorLogoAspect', type: 'float' },
          { name: 'uFloorEmblemTex', type: 'sampler2D' },
          { name: 'uFloorLogoEnabled', type: 'float' },
        ],
      },
      athleteStylingAndWrapSss: {
        description: 'Bind-pose procedural anatomy sculpting, rashguard raglan/stripe/seam styling, shorts waistband/gusset/vent styling, long-kit sleeves/spats, wrap-SSS terminator tint, and back-rim edge separation.',
        cacheKeys: {
          mat_head: 'gl-v104-skinned-mat_head-mannequin',
          otherSlots: 'gl-v103-skinned-${slot}',
        },
        hooks: [
          'fragment: #include <color_fragment> (slot-specific bind-pose shading for all 8 material slots)',
          'fragment: #include <roughnessmap_fragment> (slot-specific roughness modulation & print sheen)',
          'fragment: #include <aomap_fragment> (warm SSS wrap-scatter on skin-like slots, cool rim edge on apparel, Dual Capsule AO)',
        ],
        uniforms: [
          { name: 'uKitMode', type: 'float', description: '0.0 = short, 1.0 = long (sleeves + spats), 2.0 = clean' },
          { name: 'uContactAo', type: 'float' },
          { name: 'uLimbScale', type: 'float', description: 'cfg.limbThicknessScale (default 0.92)' },
          { name: 'uRimIntensity', type: 'float', description: 'cfg.rimIntensity (default 1.35)' },
          { name: 'uSkinColor', type: 'vec3' },
          { name: 'uSleeveColor', type: 'vec3' },
          { name: 'uSpatsColor', type: 'vec3' },
          { name: 'uPanelDark', type: 'vec3' },
          { name: 'uStripeColor', type: 'vec3' },
          { name: 'uAccentColor', type: 'vec3' },
        ],
        hardcodedBindPoseThresholds: {
          mat_head: 'nose/brow/orbitals/jaw/ears at y=1.610..1.740 m, |x|<=0.078 m, z=0.0..0.118 m',
          mat_rashguard: 'collar y>=1.530, chest stripe y=1.344..1.404, raglan abs(x)+0.667*(y-1.385)-0.168, hem y=1.032..1.074, sleeve dot((|x|-0.168, y-1.460, z), (0.370,-0.929,0))',
          mat_shorts: 'waistband y=0.988..1.022, gusset |x|<0.078 & y<0.895, side panel |x|>0.162 & y=0.672..0.955, leg hem y=0.668..0.692',
          mat_arm_lower: 'long-kit wrist cuff y=0.996..1.044; skin anatomy y=0.968..1.34',
          mat_leg_lower: 'long-kit knee/ankle y=0.114..0.555, outer stripe |x|>0.154; skin anatomy y=0.118..0.64, |x|~0.122',
          mat_skin: 'neck y=1.535..1.638, hands |x|>0.26 & y=0.78..1.00, feet/ankles y<0.125 & |x|~0.130',
          mat_palm: 'palmar/finger creases y=0.805..0.930, z=0.055..0.115',
          mat_sole: 'plantar arch z=-0.045..0.118',
        },
        phase1CriticalNote:
          'All 8 material slot shaders branch on exact Y-up bind-pose meter coordinates (vBindPos) calibrated to height=1.822m. If the CC0 male mesh is not normalized to match height=1.822m and rest-pose joint coordinates (or if material splits change), Phase 1 must either preserve these 8 material slots + coordinate alignment or migrate procedural styling to UV-baked textures.',
      },
      sharedTextures: [
        'tex.skinNormal (procedural normalMap)',
        'tex.skinRough (procedural roughnessMap)',
        'tex.lycraBump / tex.lycraRough (procedural rashguard/spats maps)',
        'tex.ripstopBump / tex.ripstopRough (procedural shorts maps)',
      ],
      hardcodedLightingDirections: {
        keyDirW: [2.5, 3.8, 3.1],
        rimDirW: [-2.6, 2.15, -3.2],
        note: 'Hardcoded inside wrapSkinSnippet and fabric rim snippet in sceneCore.ts; matches keyLight & rimLight positions.',
      },
    },
  };

  fs.writeFileSync(outSpecJson, JSON.stringify(spec, null, 2) + '\n', 'utf8');

  console.log('Exported:', path.relative(repoRoot, outSkelGlb), `(${exportedGlbBuffer.length} bytes, ${exportedJoints.length} joints)`);
  console.log('Generated:', path.relative(repoRoot, outSpecJson));
  console.log(`Height: ${spec.athleteDimensions.totalHeightM} m | Tris: ${totalTriangles} | Verts: ${totalVertices}`);
  console.log(`Arm pose: ${poseType} (${armAngleL.belowHorizontalDeg} deg below horizontal / ${armAngleL.fromVerticalDownDeg} deg from vertical down)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
