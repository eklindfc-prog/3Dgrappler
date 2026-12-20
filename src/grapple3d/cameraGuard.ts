import * as THREE from 'three';
import { DecodedFrame, PlayerJoints } from './decoder';

export interface CameraGuardConfig {
  near: number;
  far: number;
  minDistance: number;
  maxDistance: number;
  minPolarAngle: number;
  maxPolarAngle: number;
  minCameraY: number;
  surfaceClearance: number;
}

export const CAMERA_GUARD_CONFIG: CameraGuardConfig = {
  near: 0.06,
  far: 42,
  minDistance: 0.65,
  maxDistance: 6.5,
  minPolarAngle: 0.06,
  maxPolarAngle: Math.PI / 2 - 0.04,
  minCameraY: 0.10,
  surfaceClearance: 0.125,
};

export interface BodyCapsule {
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  r: number;
}

export const CAMERA_GUARD_CAPSULE_COUNT = 24;

export function createCameraCapsulePool(): BodyCapsule[] {
  return Array.from({ length: CAMERA_GUARD_CAPSULE_COUNT }, () => ({
    ax: 0,
    ay: -10,
    az: 0,
    bx: 0,
    by: -10,
    bz: 0,
    r: 0,
  }));
}

function writeCap(out: BodyCapsule, a: THREE.Vector3, b: THREE.Vector3, r: number): void {
  out.ax = a.x;
  out.ay = a.y;
  out.az = a.z;
  out.bx = b.x;
  out.by = b.y;
  out.bz = b.z;
  out.r = r;
}

function fillPlayerCapsules(pool: BodyCapsule[], offset: number, pl: PlayerJoints, s: number): void {
  writeCap(pool[offset + 0], pl.Core, pl.Neck, 0.135 * s);
  writeCap(pool[offset + 1], pl.LeftShoulder, pl.RightShoulder, 0.095 * s);
  writeCap(pool[offset + 2], pl.LeftHip, pl.RightHip, 0.122 * s);
  writeCap(pool[offset + 3], pl.Head, pl.Head, 0.108);
  writeCap(pool[offset + 4], pl.LeftShoulder, pl.LeftElbow, 0.062 * s);
  writeCap(pool[offset + 5], pl.RightShoulder, pl.RightElbow, 0.062 * s);
  writeCap(pool[offset + 6], pl.LeftElbow, pl.LeftWrist, 0.050 * s);
  writeCap(pool[offset + 7], pl.RightElbow, pl.RightWrist, 0.050 * s);
  writeCap(pool[offset + 8], pl.LeftHip, pl.LeftKnee, 0.090 * s);
  writeCap(pool[offset + 9], pl.RightHip, pl.RightKnee, 0.090 * s);
  writeCap(pool[offset + 10], pl.LeftKnee, pl.LeftAnkle, 0.060 * s);
  writeCap(pool[offset + 11], pl.RightKnee, pl.RightAnkle, 0.060 * s);
}

/**
 * Updates a pre-allocated pool of 24 athlete body capsules from the current
 * grappling frame with zero per-frame object allocations.
 */
export function updateCameraCapsulePool(
  pool: BodyCapsule[],
  frame: DecodedFrame | null,
  limbThicknessScale = 0.92
): number {
  if (!frame) return 0;
  fillPlayerCapsules(pool, 0, frame[0], limbThicknessScale);
  fillPlayerCapsules(pool, 12, frame[1], limbThicknessScale);
  return 24;
}

export interface CameraClearanceResult {
  adjusted: boolean;
  distance: number;
}

/**
 * Returns the maximum OrbitControls polar angle that stays strictly above both
 * the horizon clamp (Math.PI / 2 - 0.04) and the mat near-plane floor height.
 */
export function computeSafeMaxPolarAngle(
  targetY: number,
  orbitDistance: number,
  cfg: CameraGuardConfig = CAMERA_GUARD_CONFIG
): number {
  const neededY = cfg.minCameraY - targetY;
  if (neededY <= 0) return cfg.maxPolarAngle;
  const cosPhi = Math.min(0.95, neededY / Math.max(cfg.minDistance, orbitDistance));
  return Math.min(cfg.maxPolarAngle, Math.acos(cosPhi));
}

/**
 * Enforces safe orbit bounds and analytically slides the camera outward along
 * its current orbit ray if a close-up orbit would clip inside any athlete
 * shoulder, torso, head, or limb capsule, or dip into the mat near-plane.
 */
export function enforceCameraClearance(
  camPos: THREE.Vector3,
  target: THREE.Vector3,
  capsules: BodyCapsule[],
  capsuleCount: number,
  cfg: CameraGuardConfig = CAMERA_GUARD_CONFIG
): CameraClearanceResult {
  let rx = camPos.x - target.x;
  let ry = camPos.y - target.y;
  let rz = camPos.z - target.z;
  let dist = Math.hypot(rx, ry, rz);
  let adjusted = false;

  let dx: number;
  let dy: number;
  let dz: number;
  if (dist > 1e-5) {
    dx = rx / dist;
    dy = ry / dist;
    dz = rz / dist;
  } else {
    dx = 0;
    dy = 0.45;
    dz = -0.89302855;
    dist = cfg.minDistance;
    adjusted = true;
  }

  if (dist < cfg.minDistance) {
    dist = cfg.minDistance;
    adjusted = true;
  } else if (dist > cfg.maxDistance) {
    dist = cfg.maxDistance;
    adjusted = true;
  }

  for (let pass = 0; pass < 4; pass++) {
    const px = target.x + dx * dist;
    const py = target.y + dy * dist;
    const pz = target.z + dz * dist;
    let pushed = false;

    for (let i = 0; i < capsuleCount; i++) {
      const cap = capsules[i];
      if (cap.r <= 0) continue;
      const safeR = cap.r + cfg.surfaceClearance;

      const bax = cap.bx - cap.ax;
      const bay = cap.by - cap.ay;
      const baz = cap.bz - cap.az;
      const baLenSq = bax * bax + bay * bay + baz * baz;
      let h = 0;
      if (baLenSq > 1e-8) {
        h = ((px - cap.ax) * bax + (py - cap.ay) * bay + (pz - cap.az) * baz) / baLenSq;
        if (h < 0) h = 0;
        else if (h > 1) h = 1;
      }

      const qx = cap.ax + bax * h;
      const qy = cap.ay + bay * h;
      const qz = cap.az + baz * h;

      const mx = px - qx;
      const my = py - qy;
      const mz = pz - qz;
      const dSq = mx * mx + my * my + mz * mz;

      if (dSq < safeR * safeR) {
        // Exact analytical forward exit distance along +dir from sphere (q, safeR)
        const bProj = mx * dx + my * dy + mz * dz;
        const c = dSq - safeR * safeR;
        const disc = Math.max(0, bProj * bProj - c);
        const step = -bProj + Math.sqrt(disc) + 0.004;
        const nextDist = Math.min(cfg.maxDistance, dist + Math.max(0.005, step));
        if (nextDist > dist + 1e-6) {
          dist = nextDist;
          adjusted = true;
          pushed = true;
          break;
        }
      }
    }

    if (!pushed) break;
  }

  let finalX = target.x + dx * dist;
  let finalY = target.y + dy * dist;
  let finalZ = target.z + dz * dist;

  if (finalY < cfg.minCameraY) {
    finalY = cfg.minCameraY;
    adjusted = true;
  }

  if (adjusted) {
    camPos.set(finalX, finalY, finalZ);
  }

  return {
    adjusted,
    distance: Math.hypot(camPos.x - target.x, camPos.y - target.y, camPos.z - target.z),
  };
}
