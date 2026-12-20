import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { DEFAULT_GRAPPLE3D_CONFIG, Grapple3DConfig } from './config';
import { DecodedFrame, decodeFrameString, mirrorFrame } from './decoder';
import { computeFrameCentroid, interpolateFramesCatmullRom, solvePlayerPose } from './poseSolver';
import {
  createFighterRig,
  FighterRigInstance,
  LoadedGrapplerAsset,
  loadGrapplerAsset,
  setupStudioLighting,
  StudioRig,
} from './sceneCore';

export type CameraMode = 'external' | 'blue' | 'red';

export interface RenderMetrics {
  fps: number;
  calls: number;
  triangles: number;
}

export interface GrappleStageProps {
  frames: string[];
  frameIndex: number;
  playing?: boolean;
  speed?: number;
  onFrameTick?: (frameIndex: number) => void;
  cameraMode?: CameraMode;
  mirror?: boolean;
  debugAxes?: boolean;
  config?: Grapple3DConfig;
  assetBaseUrl?: string;
  preloadedAsset?: LoadedGrapplerAsset | null;
  onMetrics?: (metrics: RenderMetrics) => void;
  className?: string;
  style?: React.CSSProperties;
}

function frameCamera(
  cam: THREE.PerspectiveCamera,
  ctrl: OrbitControls,
  decodedFrames: DecodedFrame[],
  cameraMode: CameraMode,
  mirror: boolean
): void {
  if (decodedFrames.length === 0) return;
  const base = mirror ? mirrorFrame(decodedFrames[0]) : decodedFrames[0];
  const ctr = computeFrameCentroid(base);
  if (cameraMode === 'external') {
    ctrl.target.copy(ctr);
    cam.position.set(ctr.x + 1.85, Math.max(1.15, ctr.y + 0.85), ctr.z + 1.95);
  } else {
    const pIdx = cameraMode === 'blue' ? 0 : 1;
    const head = base[pIdx].Head;
    const neck = base[pIdx].Neck;
    const oppCore = base[1 - pIdx].Core;
    const dir = oppCore.clone().sub(head).normalize();
    ctrl.target.copy(oppCore);
    cam.position.copy(head).addScaledVector(dir, -0.55).add(new THREE.Vector3(0, 0.35, 0));
    if (cam.position.y < 0.25) cam.position.y = Math.max(0.35, neck.y + 0.3);
  }
  ctrl.update();
}

export const GrappleStage: React.FC<GrappleStageProps> = ({
  frames,
  frameIndex,
  playing = false,
  speed = 0.5,
  onFrameTick,
  cameraMode = 'external',
  mirror = false,
  debugAxes = false,
  config = DEFAULT_GRAPPLE3D_CONFIG,
  assetBaseUrl = './assets',
  preloadedAsset = null,
  onMetrics,
  className,
  style,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const decodedFrames = useMemo<DecodedFrame[]>(() => frames.map(decodeFrameString), [frames]);

  const liveRef = useRef({
    decodedFrames,
    frameIndex,
    playing,
    speed,
    onFrameTick,
    cameraMode,
    mirror,
    debugAxes,
    config,
    onMetrics,
  });
  liveRef.current = {
    decodedFrames,
    frameIndex,
    playing,
    speed,
    onFrameTick,
    cameraMode,
    mirror,
    debugAxes,
    config,
    onMetrics,
  };

  const internalFrameRef = useRef<number>(frameIndex);
  const rigsRef = useRef<[FighterRigInstance, FighterRigInstance] | null>(null);
  const studioRef = useRef<StudioRig | null>(null);
  const camRef = useRef<THREE.PerspectiveCamera | null>(null);
  const ctrlRef = useRef<OrbitControls | null>(null);

  useEffect(() => {
    if (!playing) {
      internalFrameRef.current = frameIndex;
    }
  }, [frameIndex, playing]);

  const clipKey = `${frames.length}:${frames[0] ?? ''}`;
  useEffect(() => {
    internalFrameRef.current = 0;
  }, [clipKey]);

  useEffect(() => {
    studioRef.current?.updateConfig(config);
    if (rigsRef.current) {
      rigsRef.current[0].updateConfig(config);
      rigsRef.current[1].updateConfig(config);
      rigsRef.current[0].setDebugAxes(debugAxes);
      rigsRef.current[1].setDebugAxes(debugAxes);
    }
  }, [config, debugAxes]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    let disposed = false;

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(Math.max(1, container.clientWidth), Math.max(1, container.clientHeight));
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      40,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.05,
      50
    );
    camRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    ctrlRef.current = controls;

    frameCamera(camera, controls, liveRef.current.decodedFrames, liveRef.current.cameraMode, liveRef.current.mirror);

    const studio = setupStudioLighting(renderer, scene, liveRef.current.config);
    studioRef.current = studio;

    let assetRef: LoadedGrapplerAsset | null = null;
    let rafId = 0;
    let lastTime = performance.now();
    let fpsAccum = 0;
    let fpsCount = 0;
    let tickAccum = 0;

    const initAsset = async () => {
      const loaded = preloadedAsset ?? (await loadGrapplerAsset(assetBaseUrl));
      if (disposed) return;
      assetRef = loaded;
      const r0 = createFighterRig(loaded, 0, liveRef.current.config);
      const r1 = createFighterRig(loaded, 1, liveRef.current.config);
      r0.setDebugAxes(liveRef.current.debugAxes);
      r1.setDebugAxes(liveRef.current.debugAxes);
      scene.add(r0.group, r1.group);
      rigsRef.current = [r0, r1];
    };
    initAsset().catch((e) => console.error('[GrappleStage] Asset load failed:', e));

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const st = liveRef.current;
      const df = st.decodedFrames;
      if (df.length > 0) {
        const maxIdx = Math.max(0, df.length - 1);
        if (st.playing && maxIdx > 0) {
          internalFrameRef.current = (internalFrameRef.current + dt * 5.0 * st.speed) % maxIdx;
          tickAccum += dt;
          if (tickAccum >= 0.066) {
            st.onFrameTick?.(internalFrameRef.current);
            tickAccum = 0;
          }
        } else {
          internalFrameRef.current = Math.min(maxIdx, Math.max(0, st.frameIndex));
        }

        if (rigsRef.current && assetRef) {
          const interp = interpolateFramesCatmullRom(df, internalFrameRef.current);
          const liveFrame = st.mirror ? mirrorFrame(interp) : interp;
          rigsRef.current[0].applyPose(solvePlayerPose(liveFrame[0], assetRef.meta.segments, st.config.limbThicknessScale));
          rigsRef.current[1].applyPose(solvePlayerPose(liveFrame[1], assetRef.meta.segments, st.config.limbThicknessScale));
        }
      }

      controls.update();
      renderer.render(scene, camera);

      fpsAccum += dt;
      fpsCount++;
      if (fpsAccum >= 0.5) {
        st.onMetrics?.({
          fps: Math.round(fpsCount / fpsAccum),
          calls: renderer.info.render.calls,
          triangles: renderer.info.render.triangles,
        });
        fpsAccum = 0;
        fpsCount = 0;
      }
    };
    rafId = requestAnimationFrame(animate);

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, Math.floor(entry.contentRect.width));
        const h = Math.max(1, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    ro.observe(container);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      rigsRef.current?.[0].dispose();
      rigsRef.current?.[1].dispose();
      rigsRef.current = null;
      studio.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [assetBaseUrl, preloadedAsset]);

  useEffect(() => {
    const cam = camRef.current;
    const ctrl = ctrlRef.current;
    if (!cam || !ctrl) return;
    frameCamera(cam, ctrl, decodedFrames, cameraMode, mirror);
  }, [cameraMode, mirror, clipKey, decodedFrames]);

  return (
    <div
      ref={mountRef}
      className={className}
      style={{ width: '100%', height: '100%', position: 'relative', overflow: 'hidden', ...style }}
    />
  );
};
