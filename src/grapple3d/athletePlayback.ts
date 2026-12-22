import { DecodedFrame, JOINT_NAMES, mirrorFrame } from './decoder';
import { interpolateFramesCatmullRom, solvePlayerPose } from './poseSolver';
import { resolveFrameCollisions } from './collisionSolver';
import { refitContact, sampleContact } from './athleteContact';
import { supportHeight } from './supportHeight';
import type { LoadedGrapplerAsset } from './sceneCore';

const fallbackFrames = new WeakMap<DecodedFrame[], { scale: number; solved: DecodedFrame[] }>();
function preparedFallback(frames: DecodedFrame[], scale: number) {
  let entry = fallbackFrames.get(frames);
  if (!entry || entry.scale !== scale) {
    entry = { scale, solved: frames.map((f) => resolveFrameCollisions(f, scale, 9)) };
    fallbackFrames.set(frames, entry);
  }
  return entry.solved;
}
export function sampleAthletes(
  frames: DecodedFrame[],
  time: number,
  asset: Pick<LoadedGrapplerAsset, 'meta' | 'templateRoot' | 'isGlbAthlete'>,
  scale: number,
  antiClip: boolean,
  mirror: boolean,
) {
  const fit = antiClip && asset.isGlbAthlete;
  const input = antiClip && !fit ? preparedFallback(frames, scale) : frames;
  let frame = fit
    ? sampleContact(frames, time, asset.meta.segments, scale)
    : interpolateFramesCatmullRom(input, time);
  if (!fit && antiClip && frames.length > 1) frame = resolveFrameCollisions(frame, scale, 4);
  if (mirror) frame = mirrorFrame(frame);
  if (fit) return groundAthletes(frame, asset, scale);
  const poses = frame.map((p) =>
    solvePlayerPose(p, asset.meta.segments, scale, { limitAnkleForContact: true }),
  );
  return { frame, poses };
}

export function groundAthletes(
  frame: DecodedFrame,
  asset: Pick<LoadedGrapplerAsset, 'meta' | 'templateRoot'>,
  scale: number,
) {
  const measure = (input: DecodedFrame, passes = 28) => {
    const poses = input.map((p) =>
      solvePlayerPose(p, asset.meta.segments, scale, { limitAnkleForContact: true }),
    );
    const contact = supportHeight(asset.templateRoot, asset.meta, poses, passes);
    return { poses, ...contact };
  };
  // Stop the first pass early on deep intersections. Distributing large
  // displacements over the joint chain preserves the shape of the limb.
  let result = measure(frame, 4);
  const initial = result.before;
  const source = frame;
  function tryPose(candidate: DecodedFrame) {
    const next = measure(candidate);
    if (next.after < result.after || (next.after === result.after && next.shift < result.shift)) {
      frame = candidate;
      result = next;
    }
  }
  if (result.shift > 0.012 || result.after) {
    const candidate = refitContact(source, asset.meta.segments, scale, result.after ? 0.045 : result.shift);
    tryPose(candidate);
    if (result.after || result.shift > 0.035) {
      const second = refitContact(candidate, asset.meta.segments, scale, 0.045);
      tryPose(second);
      if (result.after || result.shift > 0.04) {
        tryPose(refitContact(second, asset.meta.segments, scale, 0.045));
      }
    }
    if (result.after) tryPose(source);
  }
  const { poses, min, shift, after: remaining } = result;
  if (Number.isFinite(min)) {
    // Only a common translation preserves every contact and the rig lengths.
    const dy = 0.001 - min;
    for (const player of frame) for (const key of JOINT_NAMES) player[key].y += dy;
    for (const pose of poses) for (const bone of Object.values(pose)) bone.position.y += dy;
  }
  return { frame, poses, initial, remaining, shift, min };
}
