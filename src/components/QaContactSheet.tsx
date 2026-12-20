import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { resolveFrameCollisions } from '../grapple3d/collisionSolver';
import { Grapple3DConfig } from '../grapple3d/config';
import { DecodedFrame, decodeFrameString, GrappleClip, mirrorFrame } from '../grapple3d/decoder';
import { computeFrameCentroid, interpolateFramesCatmullRom, solvePlayerPose } from '../grapple3d/poseSolver';
import { createFighterRig, LoadedGrapplerAsset, setupStudioLighting } from '../grapple3d/sceneCore';

interface Props {
  asset: LoadedGrapplerAsset;
  clips: GrappleClip[];
  config: Grapple3DConfig;
}

interface QaPanel {
  label: string;
  mode: 'rest' | 'pose';
  clipId?: string;
  frame?: number;
  mirror?: boolean;
  camOffset: [number, number, number];
  lookOffset?: [number, number, number];
  closeupJoint?: 'Head';
}

const PANEL_W = 600;
const PANEL_H = 420;
const COLS = 4;
const ROWS = 3;
const HEADER_H = 34;

export const QaContactSheet: React.FC<Props> = ({ asset, clips, config }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [debugAxes, setDebugAxes] = useState(false);
  const [rendering, setRendering] = useState(true);

  useEffect(() => {
    const outCanvas = canvasRef.current;
    if (!outCanvas) return;
    setRendering(true);

    const totalW = COLS * PANEL_W;
    const totalH = ROWS * (PANEL_H + HEADER_H);
    outCanvas.width = totalW;
    outCanvas.height = totalH;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#0e1116';
    ctx.fillRect(0, 0, totalW, totalH);

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setSize(PANEL_W, PANEL_H);
    renderer.setPixelRatio(1);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, PANEL_W / PANEL_H, 0.05, 50);
    const studio = setupStudioLighting(renderer, scene, config);

    const rig0 = createFighterRig(asset, 0, config);
    const rig1 = createFighterRig(asset, 1, config);
    rig0.setDebugAxes(debugAxes);
    rig1.setDebugAxes(debugAxes);
    scene.add(rig0.group, rig1.group);

    const byId = new Map<string, DecodedFrame[]>();
    for (const c of clips) byId.set(c.id, c.frames.map(decodeFrameString));
    const getFrames = (id: string) => byId.get(id) ?? byId.get(clips[0]?.id ?? '') ?? [];

    const panels: QaPanel[] = [
      { label: '1. Pro No-Gi Athlete — Front', mode: 'rest', camOffset: [0, 0.96, 2.95], lookOffset: [0, 0.92, 0] },
      { label: '2. Head, Collar & Barefoot Foot', mode: 'rest', camOffset: [0.38, 1.66, 0.65], lookOffset: [0, 1.60, 0.02] },
      { label: '3. Pro No-Gi Athlete — Back', mode: 'rest', camOffset: [0, 0.96, -2.95], lookOffset: [0, 0.92, 0] },
      { label: '4. Back Control (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, camOffset: [1.35, 1.05, -1.55] },
      { label: '5. Pre-Web (L4607 f3)', mode: 'pose', clipId: 'back_to_pre_web', frame: 3, camOffset: [1.35, 1.05, -1.55] },
      { label: '6. Spiderweb Leg Swing (L4626 f3)', mode: 'pose', clipId: 'to_spider_web', frame: 3, camOffset: [-1.45, 1.15, 1.55] },
      { label: '7. Trap Far Arm (L4679 f2)', mode: 'pose', clipId: 'trap_far_arm', frame: 2, camOffset: [1.55, 1.05, -1.45] },
      { label: '8. Grip & Head Close-Up (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, camOffset: [0.65, 0.52, -0.78], closeupJoint: 'Head' },
      { label: '9. Parity: NORMAL (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, mirror: false, camOffset: [0.2, 1.45, -1.95] },
      { label: '10. Parity: MIRROR (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, mirror: true, camOffset: [0.2, 1.45, -1.95] },
      { label: '11. Spiderweb Seq f1.5', mode: 'pose', clipId: 'to_spider_web', frame: 1.5, camOffset: [-1.45, 1.15, 1.55] },
      { label: '12. Spiderweb Seq f5.5', mode: 'pose', clipId: 'to_spider_web', frame: 5.5, camOffset: [-1.45, 1.15, 1.55] },
    ];

    panels.forEach((p, idx) => {
      const col = idx % COLS;
      const row = Math.floor(idx / COLS);
      const x = col * PANEL_W;
      const y = row * (PANEL_H + HEADER_H);

      if (p.mode === 'rest') {
        rig0.group.visible = true;
        rig1.group.visible = false;
        rig0.applyRestPose();
        camera.position.set(p.camOffset[0], p.camOffset[1], p.camOffset[2]);
        const lo: [number, number, number] = p.lookOffset ?? [0, 0.9, 0];
        camera.lookAt(lo[0], lo[1], lo[2]);
      } else {
        rig0.group.visible = true;
        rig1.group.visible = true;
        const frames = getFrames(p.clipId ?? '');
        if (frames.length > 0) {
          let live = interpolateFramesCatmullRom(frames, p.frame ?? 0);
          if (config.antiClip) live = resolveFrameCollisions(live, config.limbThicknessScale, 9);
          if (p.mirror) live = mirrorFrame(live);
          rig0.applyPose(solvePlayerPose(live[0], asset.meta.segments, config.limbThicknessScale));
          rig1.applyPose(solvePlayerPose(live[1], asset.meta.segments, config.limbThicknessScale));
          const target = p.closeupJoint === 'Head'
            ? live[0].Head.clone().add(live[1].Head).multiplyScalar(0.5)
            : computeFrameCentroid(live);
          camera.position.set(
            target.x + p.camOffset[0],
            Math.max(0.25, target.y + p.camOffset[1]),
            target.z + p.camOffset[2]
          );
          camera.lookAt(target);
        }
      }

      renderer.render(scene, camera);

      ctx.fillStyle = '#161b23';
      ctx.fillRect(x, y, PANEL_W, HEADER_H);
      ctx.fillStyle = '#f3f5f8';
      ctx.font = '600 14px "Plus Jakarta Sans", Inter, system-ui, sans-serif';
      ctx.fillText(p.label, x + 14, y + 22);

      ctx.drawImage(renderer.domElement, x, y + HEADER_H, PANEL_W, PANEL_H);
      ctx.strokeStyle = '#26303d';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, PANEL_W - 2, PANEL_H + HEADER_H - 2);
    });

    rig0.dispose();
    rig1.dispose();
    studio.dispose();
    renderer.dispose();
    setRendering(false);
  }, [asset, clips, config, debugAxes]);

  const exportPng = () => {
    const c = canvasRef.current;
    if (!c) return;
    const a = document.createElement('a');
    a.download = `grappling-lab-3d-v6-hd-qa${debugAxes ? '-axes' : ''}.png`;
    a.href = c.toDataURL('image/png');
    a.click();
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100%', height: '100%', background: '#0e1116' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '10px 16px', background: '#141920', borderBottom: '1px solid #252f3c' }}>
        <button
          onClick={exportPng}
          disabled={rendering}
          style={{ padding: '8px 14px', borderRadius: 6, border: '1px solid #3b82f6', background: '#2563eb', color: '#fff', fontWeight: 600, fontSize: 13, cursor: 'pointer' }}
        >
          Export HD QA PNG (2400×1362)
        </button>
        <button
          onClick={() => setDebugAxes(!debugAxes)}
          style={{ padding: '8px 12px', borderRadius: 6, border: '1px solid #2e3947', background: debugAxes ? '#243a54' : '#1b222c', color: '#f3f5f8', fontSize: 12, fontWeight: 600, cursor: 'pointer' }}
        >
          Debug Axes: {debugAxes ? 'ON' : 'OFF'}
        </button>
        <span style={{ fontSize: 12, color: '#93a2b4' }}>
          {rendering ? 'Rendering 12-panel HD v6 QA sheet...' : `12 HD panels ready · Kit ${config.kitStyle.toUpperCase()} · Anti-Clip ${config.antiClip ? 'ON' : 'OFF'}`}
        </span>
      </div>
      <div style={{ flex: 1, overflow: 'auto', padding: 16, display: 'flex', justifyContent: 'center', alignItems: 'flex-start' }}>
        <canvas ref={canvasRef} style={{ maxWidth: '100%', height: 'auto', borderRadius: 8, boxShadow: '0 8px 30px rgba(0,0,0,0.45)' }} />
      </div>
    </div>
  );
};
