import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { CAMERA_GUARD_CONFIG } from '../grapple3d/cameraGuard';
import { resolveFrameCollisions } from '../grapple3d/collisionSolver';
import { Grapple3DConfig } from '../grapple3d/config';
import { DecodedFrame, decodeFrameString, GrappleClip, mirrorFrame } from '../grapple3d/decoder';
import { computeFrameCentroid, interpolateFramesCatmullRom, solvePlayerPose } from '../grapple3d/poseSolver';
import { createFighterRig, FighterRigInstance, LoadedGrapplerAsset, setupStudioLighting, StudioRig } from '../grapple3d/sceneCore';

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
const HEADER_H = 36;

const QA_PANELS: QaPanel[] = [
  { label: '1. Seamless Skinned Athlete — Front', mode: 'rest', camOffset: [0, 0.96, 2.95], lookOffset: [0, 0.92, 0] },
  { label: '2. Sculpted Head & Collar Close-Up', mode: 'rest', camOffset: [0.36, 1.66, 0.62], lookOffset: [0, 1.61, 0.02] },
  { label: '3. Seamless Skinned Athlete — Back', mode: 'rest', camOffset: [0, 0.96, -2.95], lookOffset: [0, 0.92, 0] },
  { label: '4. Back Control + Dual Capsule AO (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, camOffset: [1.35, 1.05, -1.55] },
  { label: '5. Pre-Web + Mat Contact AO (L4607 f3)', mode: 'pose', clipId: 'back_to_pre_web', frame: 3, camOffset: [1.35, 1.05, -1.55] },
  { label: '6. Spiderweb Seamless Knees (L4626 f3)', mode: 'pose', clipId: 'to_spider_web', frame: 3, camOffset: [-1.45, 1.15, 1.55] },
  { label: '7. Trap Far Arm Seamless Waist (L4679 f2)', mode: 'pose', clipId: 'trap_far_arm', frame: 2, camOffset: [1.55, 1.05, -1.45] },
  { label: '8. Curved 5-Finger Grip & Heads (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, camOffset: [0.65, 0.52, -0.78], closeupJoint: 'Head' },
  { label: '9. Parity: NORMAL (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, mirror: false, camOffset: [0.2, 1.45, -1.95] },
  { label: '10. Parity: MIRROR (L4607 f0)', mode: 'pose', clipId: 'back_to_pre_web', frame: 0, mirror: true, camOffset: [0.2, 1.45, -1.95] },
  { label: '11. Spiderweb Seq f1.5', mode: 'pose', clipId: 'to_spider_web', frame: 1.5, camOffset: [-1.45, 1.15, 1.55] },
  { label: '12. Spiderweb Seq f5.5', mode: 'pose', clipId: 'to_spider_web', frame: 5.5, camOffset: [-1.45, 1.15, 1.55] },
];

interface QaSceneHandle {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  studio: StudioRig;
  rigs: [FighterRigInstance, FighterRigInstance];
}

export const QaContactSheet: React.FC<Props> = ({ asset, clips, config }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const handleRef = useRef<QaSceneHandle | null>(null);
  const [debugAxes, setDebugAxes] = useState(false);
  const [rendering, setRendering] = useState(true);

  // Create WebGL scene & rigs ONCE per mounted asset
  useEffect(() => {
    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const gpuStr = String(gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    const isSoftGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpuStr);
    renderer.setPixelRatio(isSoftGl ? 1 : 2);
    renderer.setSize(PANEL_W, PANEL_H);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, PANEL_W / PANEL_H, CAMERA_GUARD_CONFIG.near, CAMERA_GUARD_CONFIG.far);
    const studio = setupStudioLighting(renderer, scene, { ...config, quality: 'high' }, asset.textures);

    const rig0 = createFighterRig(asset, 0, config);
    const rig1 = createFighterRig(asset, 1, config);
    scene.add(rig0.group, rig1.group);

    handleRef.current = { renderer, scene, camera, studio, rigs: [rig0, rig1] };

    return () => {
      scene.remove(rig0.group, rig1.group);
      rig0.dispose();
      rig1.dispose();
      studio.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      handleRef.current = null;
    };
  }, [asset]);

  const drawSheet = useCallback(() => {
    const outCanvas = canvasRef.current;
    const h = handleRef.current;
    if (!outCanvas || !h) return;

    setRendering(true);
    const isLight = config.theme === 'light';
    const totalW = COLS * PANEL_W;
    const totalH = ROWS * (PANEL_H + HEADER_H);
    outCanvas.width = totalW;
    outCanvas.height = totalH;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) return;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.fillStyle = isLight ? '#dfe5ee' : '#0c1017';
    ctx.fillRect(0, 0, totalW, totalH);

    const { renderer, scene, camera, studio, rigs } = h;
    const [rig0, rig1] = rigs;

    studio.updateConfig({ ...config, quality: 'high' });
    rig0.updateConfig(config);
    rig1.updateConfig(config);
    rig0.setDebugAxes(debugAxes);
    rig1.setDebugAxes(debugAxes);

    const byId = new Map<string, DecodedFrame[]>();
    for (const c of clips) byId.set(c.id, c.frames.map(decodeFrameString));
    const getFrames = (id: string) => byId.get(id) ?? byId.get(clips[0]?.id ?? '') ?? [];

    QA_PANELS.forEach((p, idx) => {
      const col = idx % COLS;
      const row = Math.floor(idx / COLS);
      const x = col * PANEL_W;
      const y = row * (PANEL_H + HEADER_H);

      if (p.mode === 'rest') {
        rig0.group.visible = true;
        rig1.group.visible = false;
        rig0.applyRestPose();
        rig0.updateAoCapsules(null, null);
        studio.updateFrameContact(null, new THREE.Vector3(0, 0.9, 0));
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
          rig0.applyPose(solvePlayerPose(live[0], asset.meta.segments, config.limbThicknessScale, live[1]));
          rig1.applyPose(solvePlayerPose(live[1], asset.meta.segments, config.limbThicknessScale, live[0]));
          rig0.updateAoCapsules(live[0], live[1], config.limbThicknessScale);
          rig1.updateAoCapsules(live[1], live[0], config.limbThicknessScale);
          const cent = computeFrameCentroid(live);
          studio.updateFrameContact(live, cent);
          const target = p.closeupJoint === 'Head'
            ? live[0].Head.clone().add(live[1].Head).multiplyScalar(0.5)
            : cent;
          camera.position.set(
            target.x + p.camOffset[0],
            Math.max(0.25, target.y + p.camOffset[1]),
            target.z + p.camOffset[2]
          );
          camera.lookAt(target);
        }
      }

      renderer.render(scene, camera);

      ctx.fillStyle = isLight ? '#f4f7fb' : '#121824';
      ctx.fillRect(x, y, PANEL_W, HEADER_H);
      ctx.fillStyle = isLight ? '#0f172a' : '#f1f5f9';
      ctx.font = '600 14px "Plus Jakarta Sans", system-ui, sans-serif';
      ctx.fillText(p.label, x + 14, y + 23);

      ctx.drawImage(renderer.domElement, x, y + HEADER_H, PANEL_W, PANEL_H);
      ctx.strokeStyle = isLight ? 'rgba(15,23,42,0.14)' : 'rgba(148,163,184,0.18)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, PANEL_W - 2, PANEL_H + HEADER_H - 2);
    });

    setRendering(false);
  }, [asset, clips, config, debugAxes]);

  useEffect(() => {
    drawSheet();
  }, [drawSheet]);

  const exportPng = () => {
    const c = canvasRef.current;
    if (!c) return;
    const a = document.createElement('a');
    a.download = `grappling-lab-3d-v9.1-qa${debugAxes ? '-axes' : ''}.png`;
    a.href = c.toDataURL('image/png');
    a.click();
  };

  return (
    <div className="gl-qa-wrap">
      <div className="gl-qa-bar">
        <div className="gl-qa-bar-left">
          <button type="button" onClick={exportPng} disabled={rendering} className="gl-primary-btn">
            <span className="gl-desktop-only">Export 2× SSAA HD QA PNG (2400×1368)</span>
            <span className="gl-mobile-only">Export HD PNG</span>
          </button>
          <button
            type="button"
            onClick={() => setDebugAxes((v) => !v)}
            className={`gl-ctrl-btn ${debugAxes ? 'is-active' : ''}`}
            style={{ height: 34, padding: '0 12px' }}
          >
            Debug Axes: {debugAxes ? 'On' : 'Off'}
          </button>
        </div>
        <span className="gl-qa-meta">
          {rendering ? 'Rendering 2× supersampled QA sheet...' : `12 SSAA panels · Contact AO ${config.contactAo ? 'On' : 'Off'}`}
        </span>
      </div>
      <div className="gl-qa-scroll">
        <canvas ref={canvasRef} className="gl-qa-canvas" />
      </div>
    </div>
  );
};
