import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  CAMERA_GUARD_CONFIG,
  computeSafeMaxPolarAngle,
  createCameraCapsulePool,
  enforceCameraClearance,
  updateCameraCapsulePool,
} from '../src/grapple3d/cameraGuard';
import { DecodedFrame, PlayerJoints } from '../src/grapple3d/decoder';

function makeStandingPlayer(offsetX: number, offsetZ: number): PlayerJoints {
  const v = (x: number, y: number, z: number) => new THREE.Vector3(x + offsetX, y, z + offsetZ);
  return {
    LeftAnkle: v(-0.12, 0.08, 0),
    RightAnkle: v(0.12, 0.08, 0),
    LeftKnee: v(-0.12, 0.50, 0),
    RightKnee: v(0.12, 0.50, 0),
    LeftHip: v(-0.10, 0.92, 0),
    RightHip: v(0.10, 0.92, 0),
    Core: v(0, 1.16, 0),
    Neck: v(0, 1.54, 0),
    Head: v(0, 1.72, 0),
    LeftShoulder: v(-0.20, 1.48, 0),
    RightShoulder: v(0.20, 1.48, 0),
    LeftElbow: v(-0.30, 1.22, 0.04),
    RightElbow: v(0.30, 1.22, 0.04),
    LeftWrist: v(-0.34, 0.96, 0.08),
    RightWrist: v(0.34, 0.96, 0.08),
    LeftHand: v(-0.35, 0.88, 0.09),
    RightHand: v(0.35, 0.88, 0.09),
    LeftFoot: v(-0.12, 0.02, 0.10),
    RightFoot: v(0.12, 0.02, 0.10),
  };
}

test('camera guard configuration uses safe near-plane, minDistance, and above-mat polar clamp', () => {
  assert.ok(CAMERA_GUARD_CONFIG.near >= 0.05 && CAMERA_GUARD_CONFIG.near <= 0.08);
  assert.ok(CAMERA_GUARD_CONFIG.minDistance >= 0.55 && CAMERA_GUARD_CONFIG.minDistance <= 0.85);
  assert.ok(CAMERA_GUARD_CONFIG.maxPolarAngle < Math.PI / 2);
  assert.ok(CAMERA_GUARD_CONFIG.maxPolarAngle >= Math.PI / 2 - 0.08);
  assert.ok(CAMERA_GUARD_CONFIG.minCameraY > CAMERA_GUARD_CONFIG.near);
  assert.equal(computeSafeMaxPolarAngle(0.45, 0.9), CAMERA_GUARD_CONFIG.maxPolarAngle);
  const lowPhi = computeSafeMaxPolarAngle(0.03, 0.65);
  assert.ok(0.03 + 0.65 * Math.cos(lowPhi) >= CAMERA_GUARD_CONFIG.minCameraY - 1e-6);
});

test('enforceCameraClearance pushes camera cleanly outside an athlete shoulder/torso capsule along orbit ray', () => {
  const frame: DecodedFrame = [makeStandingPlayer(0, 0), makeStandingPlayer(0, -0.58)];
  const pool = createCameraCapsulePool();
  const count = updateCameraCapsulePool(pool, frame, 0.92);
  assert.equal(count, 24);

  // Target is between the two torsos; orbiting backward puts camera straight inside Player 1's shoulder/torso at z = -0.66
  const target = new THREE.Vector3(0, 1.48, 0.0);
  const camPos = new THREE.Vector3(0, 1.48, -0.66);

  const res = enforceCameraClearance(camPos, target, pool, count);
  assert.equal(res.adjusted, true);
  assert.ok(camPos.z < -0.78, `Expected camera pushed behind Player 1 shoulder, got z=${camPos.z}`);
  assert.ok(Math.abs(camPos.x) < 1e-5, 'Push-out must stay strictly on the orbit ray (zero sideways jump)');

  // Verify final camera position clears ALL 24 capsules by surfaceClearance
  for (let i = 0; i < count; i++) {
    const cap = pool[i];
    const a = new THREE.Vector3(cap.ax, cap.ay, cap.az);
    const b = new THREE.Vector3(cap.bx, cap.by, cap.bz);
    const closest = new THREE.Vector3();
    if (a.distanceToSquared(b) < 1e-10) {
      closest.copy(a);
    } else {
      new THREE.Line3(a, b).closestPointToPoint(camPos, true, closest);
    }
    const dist = camPos.distanceTo(closest);
    assert.ok(
      dist >= cap.r + CAMERA_GUARD_CONFIG.surfaceClearance - 1e-3,
      `Capsule ${i} violated clearance: ${dist} < ${cap.r + CAMERA_GUARD_CONFIG.surfaceClearance}`
    );
  }
});

test('enforceCameraClearance enforces minDistance and mat floor height without disturbing clear framing', () => {
  const frame: DecodedFrame = [makeStandingPlayer(0, 0), makeStandingPlayer(0.4, 0.1)];
  const pool = createCameraCapsulePool();
  const count = updateCameraCapsulePool(pool, frame, 0.92);

  // Clear mid-range view stays completely untouched
  const target = new THREE.Vector3(0.2, 0.9, 0.05);
  const clearCam = new THREE.Vector3(1.85, 1.75, -1.80);
  const clearBefore = clearCam.clone();
  const clearRes = enforceCameraClearance(clearCam, target, pool, count);
  assert.equal(clearRes.adjusted, false);
  assert.ok(clearCam.distanceTo(clearBefore) < 1e-9);

  // Over-zoomed camera inside minDistance gets pushed to at least minDistance
  const zoomedCam = new THREE.Vector3(0.2, 2.0, 0.05 - 0.20);
  const zoomRes = enforceCameraClearance(zoomedCam, new THREE.Vector3(0.2, 2.0, 0.05), pool, count);
  assert.equal(zoomRes.adjusted, true);
  assert.ok(zoomRes.distance >= CAMERA_GUARD_CONFIG.minDistance - 1e-6);

  // Camera dipped below mat gets clamped above minCameraY
  const lowCam = new THREE.Vector3(1.5, 0.02, -1.5);
  const lowRes = enforceCameraClearance(lowCam, new THREE.Vector3(0, 0.1, 0), pool, count);
  assert.equal(lowRes.adjusted, true);
  assert.ok(lowCam.y >= CAMERA_GUARD_CONFIG.minCameraY);
});
