import * as THREE from 'three';

export const ALPHABET = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';

export const JOINT_NAMES = [
  'LeftToe', 'RightToe', 'LeftHeel', 'RightHeel', 'LeftAnkle', 'RightAnkle',
  'LeftKnee', 'RightKnee', 'LeftHip', 'RightHip', 'LeftShoulder', 'RightShoulder',
  'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist', 'LeftHand', 'RightHand',
  'LeftFingers', 'RightFingers', 'Core', 'Neck', 'Head',
] as const;

export type JointName = (typeof JOINT_NAMES)[number];
export type PlayerJoints = Record<JointName, THREE.Vector3>;
export type DecodedFrame = [PlayerJoints, PlayerJoints];

export interface GrappleClip {
  id: string;
  name: string;
  type: 'position' | 'transition';
  line: number;
  tags?: string[];
  frames: string[];
}

export interface GrappleDataset {
  source: string;
  commit: string;
  fps: number;
  joints: string[];
  cases: GrappleClip[];
}

function decode2(tok: string): number {
  const a = ALPHABET.indexOf(tok[0]);
  const b = ALPHABET.indexOf(tok[1]);
  if (a < 0 || b < 0) return 0;
  return (62 * a + b) / 1000.0;
}

/**
 * Native right-handed GrappleMap decoder (X, Y, Z without axis-swapping reflection).
 */
export function decodeFrameString(fstr: string): DecodedFrame {
  if (typeof fstr !== 'string' || fstr.length !== 276) {
    throw new Error(
      `Invalid GrappleMap frame string: expected 276 characters, got ${typeof fstr === 'string' ? fstr.length : typeof fstr}`
    );
  }
  const players: PlayerJoints[] = [];
  for (let p = 0; p < 2; p++) {
    const map = {} as PlayerJoints;
    for (let j = 0; j < 23; j++) {
      const base = 6 * (23 * p + j);
      const x = decode2(fstr.slice(base, base + 2)) - 2.0;
      const y = decode2(fstr.slice(base + 2, base + 4));
      const z = decode2(fstr.slice(base + 4, base + 6)) - 2.0;
      map[JOINT_NAMES[j]] = new THREE.Vector3(x, y, z);
    }
    players.push(map);
  }
  return [players[0], players[1]];
}

export function mirrorPlayerJoints(jm: PlayerJoints): PlayerJoints {
  const out = {} as PlayerJoints;
  for (const name of JOINT_NAMES) {
    let target: JointName = name;
    if (name.startsWith('Left')) target = ('Right' + name.slice(4)) as JointName;
    else if (name.startsWith('Right')) target = ('Left' + name.slice(5)) as JointName;
    const v = jm[name];
    out[target] = new THREE.Vector3(-v.x, v.y, v.z);
  }
  return out;
}

export function mirrorFrame(frame: DecodedFrame): DecodedFrame {
  return [mirrorPlayerJoints(frame[0]), mirrorPlayerJoints(frame[1])];
}

export function parseGrappleMapFile(rawText: string, maxEntries = 3000): GrappleClip[] {
  const trimmedAll = rawText.trim();
  if (trimmedAll.startsWith('{') || trimmedAll.startsWith('[')) {
    try {
      const parsed = JSON.parse(trimmedAll) as Record<string, unknown>;
      const list = (parsed.cases ?? parsed.clips ?? (Array.isArray(parsed) ? parsed : [])) as Array<Record<string, unknown>>;
      const out: GrappleClip[] = [];
      for (let i = 0; i < list.length && out.length < maxEntries; i++) {
        const item = list[i];
        const frames = Array.isArray(item.frames)
          ? item.frames.filter((f): f is string => typeof f === 'string' && f.length === 276)
          : [];
        if (frames.length === 0) continue;
        out.push({
          id: typeof item.id === 'string' ? item.id : `json_${i + 1}`,
          name: typeof item.name === 'string' ? item.name : `Clip #${i + 1}`,
          type: frames.length > 1 ? 'transition' : 'position',
          line: typeof item.line === 'number' ? item.line : i + 1,
          tags: Array.isArray(item.tags) ? item.tags.map(String) : undefined,
          frames,
        });
      }
      if (out.length > 0) return out;
    } catch {
      // Fall through to plain-text parser
    }
  }

  const lines = rawText.split(/\r?\n/);
  const clips: GrappleClip[] = [];
  const exactFrameRe = /^[a-zA-Z0-9]{276}$/;
  const tokenFrameRe = /\b([a-zA-Z0-9]{276})\b/;
  const structuralHeaderRe = /^(position|transition|tags?|properties|props|from|to|id|mirror|reverse)\b/i;

  let curFrames: string[] = [];
  let curLabel = '';
  let curTags: string[] = [];
  let curStartLine = 1;

  const flush = () => {
    if (curFrames.length > 0) {
      const idx = clips.length + 1;
      const isTrans = curFrames.length > 1;
      clips.push({
        id: `gm_${curStartLine}_${idx}`,
        name: curLabel || `${isTrans ? 'Transition' : 'Position'} #${idx} (L${curStartLine})`,
        type: isTrans ? 'transition' : 'position',
        line: curStartLine,
        tags: curTags.length > 0 ? curTags : undefined,
        frames: curFrames,
      });
    }
    curFrames = [];
    curLabel = '';
    curTags = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      flush();
      if (clips.length >= maxEntries) break;
      continue;
    }
    if (exactFrameRe.test(trimmed)) {
      if (curFrames.length === 0) curStartLine = i + 1;
      curFrames.push(trimmed);
      continue;
    }
    const embedded = tokenFrameRe.exec(trimmed);
    if (embedded) {
      if (curFrames.length === 0) curStartLine = i + 1;
      curFrames.push(embedded[1]);
      continue;
    }
    if (/^tags?[:\s]/i.test(trimmed)) {
      curTags = trimmed.replace(/^tags?[:\s]+/i, '').trim().split(/[\s,]+/).filter(Boolean);
    } else if (!trimmed.startsWith('#') && !trimmed.startsWith('//') && trimmed.length < 140) {
      if (curFrames.length > 0) {
        flush();
        if (clips.length >= maxEntries) break;
      }
      if (!curLabel && !structuralHeaderRe.test(trimmed)) {
        curLabel = trimmed.replace(/^(name|description|title)[:\s]+/i, '').trim();
      }
    }
  }
  flush();
  return clips;
}
