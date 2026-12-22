import { DecodedFrame, JOINT_NAMES, mirrorFrame } from './decoder';
import { interpolateFramesCatmullRom, solvePlayerPose } from './poseSolver';
import { resolveFrameCollisions } from './collisionSolver';
import { sampleContact } from './athleteContact';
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
  const poses = frame.map((p) => solvePlayerPose(p, asset.meta.segments, scale, { limitAnkleForContact: true }));
  if (fit) {
    const min = supportHeight(asset.templateRoot, asset.meta, poses);
    if (Number.isFinite(min)) {
      // Only a common translation preserves every contact and the rig lengths.
      const dy = 0.001 - min;
      for (const player of frame) for (const key of JOINT_NAMES) player[key].y += dy;
      for (const pose of poses) for (const bone of Object.values(pose)) bone.position.y += dy;
    }
  }
  return { frame, poses };
}
