import { Vector3, MathUtils, Quaternion, Line3 } from 'three';
import { DecodedFrame, JointName, PlayerJoints, JOINT_NAMES } from './decoder';
import {
  solvePlayerPose,
  SegmentMetaFile,
  SolvedPlayerPose,
  interpolateFramesCatmullRom,
} from './poseSolver';
import { resolveFrameCollisions } from './collisionSolver';

type Meta = SegmentMetaFile['segments'];
type Probe = { bone: string; local: Vector3; radius: number; a: JointName; b: JointName; t: number };

// Local centres follow the skinned athlete's bone axes. In particular the belly,
// calf and face are offset from the line between the source markers.
function contactModel() {
  const probes: Probe[] = [];
  function add(
    bone: string,
    a: JointName,
    b: JointName,
    t: number,
    x: number,
    y: number,
    z: number,
    radius: number,
  ) {
    probes.push({ bone, a, b, t, local: new Vector3(x, y, z).multiplyScalar(0.001), radius: radius * 0.001 });
  }
  add('head', 'Head', 'Head', 0, 0, 10, 5, 119);
  add('head', 'Head', 'Head', 0, 0, -58, 83, 78);
  add('neck', 'Neck', 'Head', 0.25, 0, 30, 10, 104);
  add('chest', 'Neck', 'Neck', 0, 0, 320, -34, 113);
  for (const [side, tag, sign] of [
    ['Left', 'L', 1],
    ['Right', 'R', -1],
  ] as const) {
    const hip = `${side}Hip` as const,
      shoulder = `${side}Shoulder` as const;
    const knee = `${side}Knee` as const,
      ankle = `${side}Ankle` as const;
    const elbow = `${side}Elbow` as const,
      wrist = `${side}Wrist` as const;
    add('pelvis', hip, 'Core', 0, sign * 63, 0, 10, 140);
    for (const y of [83, 180]) add('waist', hip, 'Core', y / 245, sign * 53, y, 29, 133);
    for (const y of [35, 135, 222, 273])
      add('chest', 'Core', 'Neck', y / 375, sign * 59, y, 17, y < 230 ? 149 : 124);
    add('chest', 'Core', 'Neck', 0.44, sign * 110, 155, 73, 102);
    for (const y of [145, 217]) add('chest', 'Core', 'Neck', y / 375, sign * 133, y, -38, 94);
    add('chest', shoulder, 'Neck', 0.5, sign * 76, 315, -5, 122);
    add('upper_arm_' + tag, shoulder, elbow, 0, 0, 0, 3, 110);
    for (const y of [70, 140, 210, 270])
      add('upper_arm_' + tag, shoulder, elbow, y / 290, sign * 10, y, 0, y < 150 ? 89 : 76);
    for (const y of [30, 100, 170, 235])
      add('forearm_' + tag, elbow, wrist, y / 261, sign * 13, y, -9, y < 150 ? 69 : 56);
    for (const x of [-20, 32])
      for (const y of [45, 112]) add('hand_' + tag, wrist, wrist, 0, sign * x, y, 10, 54);
    for (const y of [65, 140, 215, 290, 360, 420])
      add('thigh_' + tag, hip, knee, y / 433, sign * 10, y, 24, y < 240 ? 120 : y < 340 ? 95 : 77);
    for (const y of [42, 115, 190, 265, 340, 408])
      add('shin_' + tag, knee, ankle, y / 426, 0, y, -28, y < 240 ? 74 : 61);
    for (const z of [-29, 32, 93, 145]) add('foot_' + tag, ankle, ankle, 0, sign * 10, -32, z, 64);
  }
  return probes;
}
const model = contactModel();

// Only independent regions should repel. The shoulder cap must still
// overlap its socket and the forearm must remain connected to the elbow.
const selfPairs: [number, number][] = [];
model.forEach((a, i) => {
  const hand = a.bone.startsWith('hand');
  const forearm = a.bone.startsWith('forearm');
  const upper = a.bone.startsWith('upper_arm');
  if (!hand && !forearm && !upper) return;
  model.forEach((b, j) => {
    if (
      (b.bone === 'head' && (!upper || a.t > 0.5)) ||
      (!upper && ['chest', 'neck', 'waist', 'pelvis'].includes(b.bone)) ||
      (upper && a.t > 0.46 && (b.bone === 'chest' || b.bone === 'waist')) ||
      (!upper && /^(thigh|shin|foot)/.test(b.bone)) ||
      (hand && b.bone.startsWith('forearm') && a.a !== b.b) ||
      (hand && b.bone.startsWith('hand') && a.a !== b.a && j < i)
    )
      selfPairs.push([i, j]);
  });
});

function volumes(pose: SolvedPlayerPose) {
  const result = model.map(({ bone, local, radius, a, b, t }) => {
    const tf = pose[bone];
    const center = local.clone().multiply(tf.scale).applyQuaternion(tf.quaternion).add(tf.position);
    return { center, radius: radius * tf.scale.x, a, b, t };
  });
  // The sleeve blends into the ribcage across the armpit.
  for (const [side, tag, sign] of [
    ['Left', 'L', 1],
    ['Right', 'R', -1],
  ] as const) {
    const arm = pose['upper_arm_' + tag];
    for (const z of [-0.048, 0.025, 0.085]) {
      const chest = new Vector3(sign * 0.15, 0.17, z)
        .multiply(pose.chest.scale)
        .applyQuaternion(pose.chest.quaternion)
        .add(pose.chest.position);
      const sleeve = new Vector3(sign * 0.02, 0.135, z)
        .multiply(arm.scale)
        .applyQuaternion(arm.quaternion)
        .add(arm.position);
      result.push({
        center: chest.lerp(sleeve, 0.55),
        radius: 0.087 * arm.scale.x,
        a: `${side}Shoulder`,
        b: `${side}Elbow`,
        t: 0.22,
      });
    }
  }
  return result;
}

function move(p: PlayerJoints, k: JointName, delta: Vector3, amount: number) {
  p[k].addScaledVector(delta, amount);
  // Preserve the local hand and foot markers as their pivots move.
  for (const s of ['Left', 'Right'] as const) {
    if (k === s + 'Wrist') {
      p[`${s}Hand`].addScaledVector(delta, amount);
      p[`${s}Fingers`].addScaledVector(delta, amount);
    } else if (k === s + 'Ankle') {
      p[`${s}Heel`].addScaledVector(delta, amount);
      p[`${s}Toe`].addScaledVector(delta, amount);
    }
  }
}

function constrainLengths(p: PlayerJoints, pose: SolvedPlayerPose, meta: Meta) {
  const delta = new Vector3();
  function limit(origin: Vector3, end: JointName, bone: string, parent?: JointName) {
    delta.subVectors(p[end], origin);
    const length = delta.length();
    if (length < 1e-6) return;
    const target = meta[bone].restLength;
    const error = length - Math.max(0.96 * target, Math.min(1.04 * target, length));
    const share = parent ? 0.4 : 0;
    move(p, end, delta, (-(1 - share) * error) / length);
    if (parent) move(p, parent, delta, (share * error) / length);
  }
  const hips = p.LeftHip.clone().add(p.RightHip).multiplyScalar(0.5);
  limit(hips, 'Core', 'waist');
  for (const part of ['Hip', 'Shoulder'] as const) {
    const l = p[`Left${part}`],
      r = p[`Right${part}`];
    delta.subVectors(l, r);
    const vertical =
      part === 'Hip' ? p.Core.clone().sub(hips).normalize() : p.Neck.clone().sub(p.Core).normalize();
    const lateral = delta.clone().addScaledVector(vertical, -delta.dot(vertical));
    if (lateral.lengthSq() > 1e-8) {
      delta.subVectors(lateral.setLength(part === 'Hip' ? 0.228 : 0.336), delta).multiplyScalar(0.5);
      l.add(delta);
      r.sub(delta);
    }
  }
  limit(p.Core, 'Neck', 'chest', 'Core');
  // Limit lateral neck bend in chest space so a shoulder cannot enter the jaw.
  const chest = pose.chest.quaternion;
  delta.subVectors(p.Head, p.Neck).applyQuaternion(chest.clone().invert());
  delta.x = Math.max(-0.075, Math.min(0.075, delta.x));
  delta.y = Math.max(0.083, delta.y);
  p.Head.copy(delta.applyQuaternion(chest)).add(p.Neck);
  limit(p.Neck, 'Head', 'neck', 'Neck');
  for (const [s, t] of [
    ['Left', 'L'],
    ['Right', 'R'],
  ] as const) {
    limit(p[`${s}Hip`], `${s}Knee`, 'thigh_' + t, `${s}Hip`);
    limit(p[`${s}Knee`], `${s}Ankle`, 'shin_' + t, `${s}Knee`);
    const thigh = p[`${s}Knee`].clone().sub(p[`${s}Hip`]);
    const up = p.Core.clone().sub(hips).normalize();
    const outward = p[`${s}Hip`].clone().sub(hips).normalize();
    const cross = thigh.dot(outward);
    if (cross < -0.125) {
      const offset = outward.multiplyScalar(-0.125 - cross);
      p[`${s}Knee`].add(offset);
      move(p, `${s}Ankle`, offset, 0.55);
      thigh.add(offset);
    }
    const projection = thigh.dot(up);
    if (projection > 0.145) {
      // Preserve hip clearance in deep flexion without straightening the knee.
      const bend = thigh
        .addScaledVector(up, -projection)
        .normalize()
        .multiplyScalar(0.405)
        .addScaledVector(up, 0.145);
      const shift = bend.add(p[`${s}Hip`]).sub(p[`${s}Knee`]);
      p[`${s}Knee`].add(shift);
      move(p, `${s}Ankle`, shift, 0.6);
    }
    const heel = p[`${s}Ankle`],
      hip = p[`${s}Hip`];
    delta.subVectors(heel, hip);
    const folded = delta.length();
    if (folded > 1e-6 && folded < 0.23) move(p, `${s}Ankle`, delta, (0.23 - folded) / folded);
    const socket = pose['upper_arm_' + t].position;
    // Keep an extended arm behind the body on its own side of the
    // ribcage. Forward reach across the chest remains unrestricted.
    const elbow = p[`${s}Elbow`];
    const side = s === 'Left' ? 1 : -1;
    delta.subVectors(elbow, socket).applyQuaternion(pose.chest.quaternion.clone().invert());
    delta.z = Math.max(-0.145, delta.z);
    if (side * delta.x < -0.055) delta.x = -0.055 * side;
    if (delta.z < 0 && side * delta.x < 0.05) {
      const blend = Math.min(1, -delta.z / 0.1);
      delta.x += (side * 0.05 - delta.x) * blend;
    }
    elbow.copy(delta.applyQuaternion(pose.chest.quaternion)).add(socket);
    // At full flexion allow room for the biceps and forearm to meet.
    const wrist = p[`${s}Wrist`];
    delta.subVectors(wrist, socket);
    const reach = delta.length();
    if (reach > 1e-6 && reach < 0.208) move(p, `${s}Wrist`, delta, (0.208 - reach) / reach);
    limit(socket, `${s}Elbow`, 'upper_arm_' + t);
    limit(p[`${s}Elbow`], `${s}Wrist`, 'forearm_' + t, `${s}Elbow`);
  }
}

// Follow the original hand-fighting contacts before separation displaces
// the markers. Release continuously as a wrist leaves the grip.
function preserveGrips(frame: DecodedFrame, source: DecodedFrame, strength: number) {
  const delta = new Vector3();
  for (const i of [0, 1] as const) {
    const p = frame[i],
      ref = source[i],
      other = frame[1 - i];
    const distance = ref.LeftWrist.distanceTo(ref.RightWrist);
    const grip = 1 - MathUtils.smoothstep(distance, 0.16, 0.29);
    delta.subVectors(p.LeftWrist, p.RightWrist);
    const gap = delta.length();
    if (gap > distance && grip > 0) {
      delta.multiplyScalar(((gap - distance) / gap) * 0.22 * grip * strength);
      move(p, 'LeftWrist', delta, -1);
      move(p, 'RightWrist', delta, 1);
    }
    for (const side of ['Left', 'Right'] as const) {
      const hand = `${side}Hand` as const;
      for (const wrist of ['LeftWrist', 'RightWrist'] as const) {
        const d = ref[hand].distanceTo(source[1 - i][wrist]);
        const contact = 1 - MathUtils.smoothstep(d, 0.07, 0.155);
        if (!contact) continue;
        delta.subVectors(other[wrist], p[hand]);
        const reach = delta.length();
        if (reach <= 0.082) continue;
        delta.multiplyScalar(((reach - 0.082) / reach) * contact * strength);
        move(p, `${side}Wrist`, delta, 0.24);
        move(other, wrist, delta, -0.09);
      }
    }
  }
  delta.subVectors(frame[1].Core, frame[0].Core);
  const span = delta.length(),
    rest = source[1].Core.distanceTo(source[0].Core);
  if (span > rest && rest < 0.65) {
    delta.multiplyScalar((0.065 * strength * (span - rest)) / span);
    for (const k of JOINT_NAMES) {
      frame[0][k].add(delta);
      frame[1][k].sub(delta);
    }
  }
}

function fitContact(
  frame: DecodedFrame,
  meta: Meta,
  scale: number,
  passes = 32,
  source?: DecodedFrame,
  supportMode: 'none' | 'mat' | 'motion' = 'none',
) {
  const delta = new Vector3();
  // Select the deepest constraint per joint so dense contact doesn't
  // multiply the impulse by the number of overlapping samples.
  function push(v: Vector3, weight: number) {
    if (v.lengthSq() < delta.lengthSq() * weight * weight) v.copy(delta).multiplyScalar(weight);
  }
  const offsets = frame.map(
    () => Object.fromEntries(JOINT_NAMES.map((k) => [k, new Vector3()])) as PlayerJoints,
  );
  // Repeated projection can roll a grounded athlete onto their head. Keep
  // the trunk near its recorded orientation while allowing both athletes
  // to share the translation needed to make space for the thicker meshes.
  const support = supportMode === 'motion' ? 1 : supportMode === 'mat' && source
    ? Math.max(...source.map((p) => 1 - MathUtils.smoothstep(Math.max(p.Core.y, p.Head.y), 0.18, 0.24)))
    : 0;
  for (let pass = 0; pass < passes; pass++) {
    if (source && pass < passes - 6) preserveGrips(frame, source, Math.min(1, (passes - pass - 6) / 6));
    const poses = frame.map((p) => solvePlayerPose(p, meta, scale, { limitAnkleForContact: true }));
    const [left, right] = poses.map(volumes);
    for (const o of offsets) for (const k of JOINT_NAMES) o[k].set(0, 0, 0);
    for (const [j, body] of [left, right].entries()) {
      for (const [ia, ib] of selfPairs) {
        const a = body[ia],
          b = body[ib];
        const min = (a.radius + b.radius) * 0.95;
        const d2 = a.center.distanceToSquared(b.center);
        if (d2 >= min * min || d2 < 1e-12) continue;
        const d = Math.sqrt(d2);
        delta.subVectors(a.center, b.center).multiplyScalar(((min - d) / d) * 0.65);
        if (a.a.endsWith('Shoulder')) push(offsets[j][a.b], 1);
        else {
          push(offsets[j][a.a], 1 - a.t);
          push(offsets[j][a.b], a.t);
        }
      }
    }
    for (const a of left)
      for (const b of right) {
        const d2 = a.center.distanceToSquared(b.center);
        if (d2 >= (a.radius + b.radius + 0.016) ** 2 || d2 < 1e-12) continue;
        const wristPair = a.a.endsWith('Wrist') && b.a.endsWith('Wrist');
        const legArm =
          (a.a.endsWith('Knee') && b.a.endsWith('Shoulder')) ||
          (b.a.endsWith('Knee') && a.a.endsWith('Shoulder'));
        const distal = (k: string) => k.endsWith('Elbow') || k.endsWith('Wrist');
        const sleeveMargin = !source && distal(a.a) && distal(b.a) ? 0.014 : 0;
        const min = a.radius + b.radius + (wristPair ? 0.009 : legArm ? 0.016 : 0) + sleeveMargin;
        const d = Math.sqrt(d2);
        if (d >= min) continue;
        delta.subVectors(a.center, b.center).multiplyScalar(((min - d) / d) * 0.5);
        push(offsets[0][a.a], 1 - a.t);
        push(offsets[0][a.b], a.t);
        push(offsets[1][b.a], b.t - 1);
        push(offsets[1][b.b], -b.t);
      }
    frame.forEach((p, i) => {
      const o = offsets[i];
      // Carry pressure on the shoulder socket into the trunk. Moving the
      // shoulder marker alone would rotate the chest around a fixed spine.
      const trunk = o.LeftShoulder.clone().add(o.RightShoulder).add(o.Neck).add(o.Core).multiplyScalar(0.35);
      for (const k of ['LeftShoulder', 'RightShoulder', 'Neck', 'Core', 'Head'] as const) p[k].add(trunk);
      for (const k of JOINT_NAMES) move(p, k, o[k], 0.65);
      const axis = p.Neck.clone().sub(p.Core);
      const center = p.Core.clone().addScaledVector(axis, 0.79);
      const shift = center.sub(p.LeftShoulder.clone().lerp(p.RightShoulder, 0.5));
      p.LeftShoulder.add(shift);
      p.RightShoulder.add(shift);
      if (source && support) {
        const ref = source[i];
        const drift = p.Core.clone().sub(ref.Core).clampLength(0, 0.12);
        for (const k of JOINT_NAMES) {
          const trunk =
            k === 'Core' || k === 'Neck' || k === 'Head' || k.endsWith('Hip') || k.endsWith('Shoulder');
          p[k].lerp(delta.copy(ref[k]).add(drift), support * (trunk ? 0.24 : 0.042));
        }
      }
      constrainLengths(p, poses[i], meta);
    });
  }
  return frame;
}

// A spline through safe poses can still cut inside a curved path. Refit
// the joint chain before asking the skin to absorb a deep collision.
export function refitContact(frame: DecodedFrame, meta: Meta, scale: number, penetration: number) {
  const result = frame.map((player) =>
    Object.fromEntries(JOINT_NAMES.map((key) => [key, player[key].clone()])),
  ) as DecodedFrame;
  const passes = Math.round(16 + 48 * MathUtils.smoothstep(penetration, 0.025, 0.045));
  fitContact(result, meta, scale, passes, frame);
  const weight = MathUtils.smoothstep(penetration, 0.012, 0.045);
  for (const j of [0, 1] as const)
    for (const key of JOINT_NAMES) result[j][key].lerp(frame[j][key], 1 - weight);
  return result;
}

// Cache a uniform track independent of playback speed, seeking or render rate.
// A cubic B-spline damps contact jitter without overshooting the samples.
const steps = 8;
const tracks = new WeakMap<
  DecodedFrame[],
  { anchored: boolean; meta: Meta; scale: number; samples: Map<number, DecodedFrame>; refined: Map<number, DecodedFrame> }
>();
// A change of contact side can flip a torso even when neither endpoint
// intersects. Compare displacement with the source, not a speed limit on
// the technique itself. Choose one continuous solution for the whole clip.
function prepareTrack(frames: DecodedFrame[], meta: Meta, scale: number) {
  const existing = tracks.get(frames);
  if (existing && existing.meta === meta && existing.scale === scale) return;
  const entry = { anchored: false, meta, scale, samples: new Map(), refined: new Map() };
  tracks.set(frames, entry);
  if (frames.length < 2) return;
  let previous: Vector3[] | undefined;
  for (let n = 0; n <= 2 * (frames.length - 1); n++) {
    const raw = interpolateFramesCatmullRom(frames, n / 2);
    const solved = solveContact(frames, n / 2, meta, scale);
    const errors = solved.flatMap((p, i) => [
      p.Core.clone().sub(raw[i].Core),
      p.Head.clone().sub(raw[i].Head),
    ]);
    // An extra 40 cm in half a source interval is an entire torso length.
    if (previous && errors.some((v, i) => v.distanceTo(previous![i]) > 0.4)) {
      entry.anchored = true;
      entry.samples.clear();
      entry.refined.clear();
      break;
    }
    previous = errors;
  }
}

// Interpolate adjacent solved samples instead of choosing a new repulsion
// direction every render. This keeps seeking and playback on the same path.
export function sampleContact(frames: DecodedFrame[], time: number, meta: Meta, scale: number) {
  prepareTrack(frames, meta, scale);
  const rate = steps * 2;
  const x = MathUtils.clamp(time, 0, frames.length - 1) * rate;
  const i = Math.floor(x);
  const a = solveContact(frames, i / rate, meta, scale);
  if (x === i) return a;
  const b = solveContact(frames, (i + 1) / rate, meta, scale);
  for (const j of [0, 1] as const) for (const key of JOINT_NAMES) a[j][key].lerp(b[j][key], x - i);
  // Check relative travel as well as end point clearance: two wrists
  // can exchange sides in a single interval.
  correctArc(a, b, x - i, meta, scale);
  return a;
}
function correctArc(frame: DecodedFrame, end: DecodedFrame, t: number, meta: Meta, scale: number) {
  const poses = frame.map((p) => solvePlayerPose(p, meta, scale, { limitAnkleForContact: true }));
  const strength = 4 * t * (1 - t);
  const [p, q] = frame;
  for (const s of ['Left', 'Right'] as const) {
    const wrist = `${s}Wrist` as const,
      elbow = `${s}Elbow` as const;
    const travel = p[wrist]
      .clone()
      .sub(end[0][wrist])
      .sub(q[wrist])
      .add(end[1][wrist])
      .divideScalar(1 - t);
    const sweeping = MathUtils.smoothstep(travel.length(), 0.1, 0.18);
    if (!sweeping) continue;
    const diff = p[wrist].clone().sub(q[wrist]);
    travel.normalize();
    diff.addScaledVector(travel, -diff.dot(travel));
    const d = diff.length();
    if (d < 1e-6 || d > 0.17) continue;
    // Use the common normal to the passing forearm and the sweep.
    const normal = p[wrist].clone().sub(p[elbow]).cross(travel).normalize();
    if (normal.dot(diff) < 0) normal.negate();
    normal.multiplyScalar(0.72 * (0.17 - d) * strength * sweeping);
    move(p, wrist, normal, 0.78);
    move(p, elbow, normal, 0.85);
    move(q, wrist, normal, -1);
    move(q, elbow, normal, -0.55);
  }
  for (const [j, p] of frame.entries()) {
    // Leave room for the wrist at the inside of a folded leg. Carry
    // the foot with the calf to preserve the ankle angle.
    for (const [side, tag] of [
      ['Left', 'L'],
      ['Right', 'R'],
    ] as const) {
      const hand = poses[j]['hand_' + tag];
      const heelOfPalm = new Vector3(0, 0, 0.02).applyQuaternion(hand.quaternion).add(hand.position);
      const shin = new Line3(p[`${side}Knee`], p[`${side}Ankle`]);
      const away = shin.closestPointToPoint(heelOfPalm, true, new Vector3()).sub(heelOfPalm);
      const clearance = away.length();
      if (clearance < 0.096 && clearance > 1e-6) {
        away.multiplyScalar((strength * (0.096 - clearance)) / clearance);
        move(p, `${side}Knee`, away, 1);
        move(p, `${side}Ankle`, away, 1);
      }
    }
    const l = poses[j].hand_L,
      r = poses[j].hand_R;
    const center = (hand: typeof l) =>
      new Vector3(0, 0.097, 0.022).applyQuaternion(hand.quaternion).add(hand.position);
    const delta = center(l).sub(center(r));
    const gap = delta.length();
    if (gap > 1e-6 && gap < 0.13) {
      delta.multiplyScalar((Math.min(0.006, (0.13 - gap) * 0.28) * strength) / gap);
      move(p, 'LeftWrist', delta, 1);
      move(p, 'RightWrist', delta, -1);
    }
  }
}
function solveContact(frames: DecodedFrame[], time: number, meta: Meta, scale: number) {
  const entry = tracks.get(frames)!;
  const track = entry.samples;
  const end = (frames.length - 1) * steps;
  function solveSample(index: number) {
    const i = Math.max(0, Math.min(end, index));
    let frame = track.get(i);
    if (!frame) {
      const raw = interpolateFramesCatmullRom(frames, i / steps);
      frame = resolveFrameCollisions(raw, scale, 4);
      // Continue the preceding contact branch so an encircling arm cannot
      // switch sides of an obstacle as the closest contact changes.
      const prev = track.get(i - 1);
      if (prev)
        for (const j of [0, 1] as const)
          for (const k of JOINT_NAMES) {
            frame[j][k].lerp(prev[j][k], 0.58);
          }
      fitContact(frame, meta, scale, 36, raw, entry.anchored ? 'motion' : 'mat');
      track.set(i, frame);
    }
    return frame;
  }
  function sample(index: number) {
    const i = Math.max(0, Math.min(end, index));
    let frame = refined.get(i);
    if (!frame) {
      const base = solveSample(i);
      frame = base.map((player) =>
        Object.fromEntries(JOINT_NAMES.map((k) => [k, player[k].clone()])),
      ) as DecodedFrame;
      fitContact(frame, meta, scale, 14);
      closeReach(frame, interpolateFramesCatmullRom(frames, i / steps), meta, scale);
      refined.set(i, frame);
    }
    return frame;
  }
  const refined = entry.refined;
  const x = Math.max(0, Math.min(end, time * steps));
  const i = Math.floor(x),
    t = x - i,
    u = 1 - t;
  for (let n = track.size; n <= Math.min(i + 2, end); n++) sample(n);
  const samples = [sample(i - 1), sample(i), sample(i + 1), sample(i + 2)];
  const weights = [
    u ** 3 / 6,
    (4 - 6 * t * t + 3 * t ** 3) / 6,
    (4 - 6 * u * u + 3 * u ** 3) / 6,
    t ** 3 / 6,
  ];
  const out: DecodedFrame = [{} as PlayerJoints, {} as PlayerJoints];
  out.forEach((p, j) => {
    for (const k of JOINT_NAMES) {
      p[k] = new Vector3();
      samples.forEach((f, n) => p[k].addScaledVector(f[j][k], weights[n]));
    }
  });
  for (const player of out)
    for (let n = 0; n < 3; n++) constrainLengths(player, solvePlayerPose(player, meta, scale, { limitAnkleForContact: true }), meta);
  steerWrists(out, meta, scale);
  separateSweeps(out, meta, scale);
  return out;
}

// Route the wrists around each other when a grip changes sides. A
// wrist-only repulsion can flip its normal at the instant palms cross.
function steerWrists(frame: DecodedFrame, meta: Meta, scale: number) {
  const poses = frame.map((p) => solvePlayerPose(p, meta, scale, { limitAnkleForContact: true }));
  const sides = ['Left', 'Right'] as const;
  const palm = (i: number, j: number) => {
    const hand = poses[i][j ? 'hand_R' : 'hand_L'];
    return new Vector3(0, 0.085, 0.01).applyQuaternion(hand.quaternion).add(hand.position);
  };
  sides.forEach((s, j) =>
    sides.forEach((t, k) => {
      const a = frame[0][`${s}Wrist`],
        b = frame[1][`${t}Wrist`];
      const diff = a.clone().sub(b);
      const tips = palm(0, j).sub(palm(1, k));
      const span = diff.length();
      const gap = tips.length();
      const fingertips = (i: number, j: number) => {
        const hand = poses[i][j ? 'hand_R' : 'hand_L'];
        return new Vector3(0, 0.122, 0.049).applyQuaternion(hand.quaternion).add(hand.position);
      };
      const tipGap = Math.min(
        fingertips(0, j).distanceTo(palm(1, k)),
        fingertips(1, k).distanceTo(palm(0, j)),
      );
      const shortfall = Math.max(
        0.139 - span,
        0.128 - gap,
        (0.106 - tipGap) * MathUtils.smoothstep(span, 0.155, 0.19),
        0,
      );
      if (shortfall <= 0) return;
      const axis = diff.clone().normalize().add(tips.clone().normalize()).normalize();
      const correction = axis.multiplyScalar(shortfall * 0.62);
      move(frame[0], `${s}Wrist`, correction, 1);
      move(frame[1], `${t}Wrist`, correction, -1);
      move(frame[0], `${s}Elbow`, correction, 0.45);
      move(frame[1], `${t}Elbow`, correction, -0.45);
    }),
  );
}

// Bring the two halves of the grip together by rotating around the
// shoulders. Rotating the entire chain preserves elbow angle and reach.
function closeReach(frame: DecodedFrame, source: DecodedFrame, meta: Meta, scale: number) {
  const poses = frame.map((p) => solvePlayerPose(p, meta, scale, { limitAnkleForContact: true }));
  const palms = poses.map((p) =>
    ['L', 'R'].map((tag) => {
      const hand = p['hand_' + tag];
      return new Vector3(0, 0.085, 0.01).applyQuaternion(hand.quaternion).add(hand.position);
    }),
  );
  const sides = ['Left', 'Right'] as const;
  const bodies = poses.map(volumes);
  frame.forEach((p, i) => {
    const ref = source[i];
    sides.forEach((s, j) => {
      const palm = palms[i][j],
        offset = new Vector3();
      const offer = (target: Vector3, weight: number) => {
        const d = target.distanceTo(palm);
        if (d <= 0.108 || weight === 0) return;
        offset.addScaledVector(target.clone().sub(palm), (weight * Math.min(0.065, d - 0.108)) / d);
      };
      offer(palms[i][1 - j], 1 - MathUtils.smoothstep(ref.LeftHand.distanceTo(ref.RightHand), 0.095, 0.2));
      sides.forEach((other, k) => {
        const recorded = ref[`${s}Hand`].distanceTo(source[1 - i][`${other}Hand`]);
        const target = palms[1 - i][k];
        const w =
          (1 - MathUtils.smoothstep(recorded, 0.1, 0.21)) *
          (1 - MathUtils.smoothstep(palm.distanceTo(target), 0.18, 0.26));
        offer(target, w);
      });
      const socket = poses[i][j ? 'upper_arm_R' : 'upper_arm_L'].position;
      const arm = palm.clone().sub(socket);
      offset.clampLength(0, 0.052);
      const turn = new Quaternion().setFromUnitVectors(arm.clone().normalize(), arm.add(offset).normalize());
      // Limit the closing arc against the other hand, forearms and the
      // opponent. A grip may release, but may never jump through a wrist.
      let room = 1;
      const moving = bodies[i].filter((a) => a.a === s + 'Wrist' || a.a === s + 'Elbow');
      for (const a of moving) {
        const travel = a.center.clone().sub(socket).applyQuaternion(turn).add(socket).sub(a.center);
        for (const [k, body] of bodies.entries())
          for (const b of body) {
            if (k === i && (b.a.startsWith(s) || (!b.a.endsWith('Elbow') && !b.a.endsWith('Wrist'))))
              continue;
            const normal = b.center.clone().sub(a.center);
            const length = normal.length();
            const toward = normal.dot(travel);
            if (toward <= 0) continue;
            const padding = (a.radius + b.radius) * (k === i ? 0.96 : 0.81);
            room = Math.min(room, Math.max(0, ((length - padding) * length) / (toward + 0.0001 * length)));
          }
      }
      turn.slerp(new Quaternion(), 1 - room);
      for (const a of moving) a.center.sub(socket).applyQuaternion(turn).add(socket);
      for (const joint of ['Elbow', 'Wrist', 'Hand', 'Fingers'] as const)
        p[`${s}${joint}`].sub(socket).applyQuaternion(turn).add(socket);
    });
  });
}

// Swept elbows can cut inside a curved path between two contact samples.
// Project the mid-arc clearance smoothly, sharing the motion over the chain.
function separateSweeps(frame: DecodedFrame, meta: Meta, scale: number) {
  const pair = frame.map((p) => volumes(solvePlayerPose(p, meta, scale, { limitAnkleForContact: true })));
  const normal = new Vector3();
  for (const i of [0, 1] as const) {
    const p = frame[i],
      q = frame[1 - i];
    for (const side of ['Left', 'Right'] as const) {
      const elbow = `${side}Elbow` as const,
        wrist = `${side}Wrist` as const;
      const armShift = new Vector3(),
        headShift = new Vector3(),
        legShift = new Vector3();
      let leg: JointName | undefined;
      for (const a of pair[i]) {
        if (a.a !== elbow && !(a.b === elbow && a.t > 0.45)) continue;
        for (const b of pair[1 - i]) {
          const head = b.a === 'Head',
            shin = b.a.endsWith('Knee'),
            hand = b.a.endsWith('Wrist');
          if (!head && !shin && !hand) continue;
          const min = a.radius + b.radius + (head ? 0.006 : shin ? 0.008 : 0);
          const d2 = a.center.distanceToSquared(b.center);
          if (d2 >= min * min || d2 < 1e-10) continue;
          const d = Math.sqrt(d2);
          const target = head ? headShift : shin ? legShift : armShift;
          if (target.lengthSq() < (min - d) ** 2) {
            target.subVectors(a.center, b.center).multiplyScalar((min - d) / d);
            if (shin) leg = b.a;
          }
        }
      }
      if (leg) {
        const s = leg.startsWith('Left') ? 'Left' : 'Right';
        move(q, `${s}Knee`, legShift, -0.32);
        move(q, `${s}Ankle`, legShift, -0.5);
      }
      move(q, 'Head', headShift, -0.55);
      move(q, 'Neck', headShift, -0.35);
      normal
        .copy(armShift)
        .multiplyScalar(0.8)
        .addScaledVector(headShift, 0.52)
        .addScaledVector(legShift, 0.58);
      move(p, elbow, normal, 1);
      move(p, wrist, normal, 0.78);
    }
  }
}
