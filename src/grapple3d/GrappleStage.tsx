import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';
import {
  BodyCapsule,
  CAMERA_GUARD_CONFIG,
  computeSafeMaxPolarAngle,
  createCameraCapsulePool,
  enforceCameraClearance,
  updateCameraCapsulePool,
} from './cameraGuard';
import { resolveFrameCollisions } from './collisionSolver';
import { DEFAULT_GRAPPLE3D_CONFIG, Grapple3DConfig, resolveQualityTier } from './config';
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
export type CameraPreset = 'default' | 'front' | 'side' | 'top' | 'head' | 'feet';

export interface RenderMetrics {
  fps: number;
  calls: number;
  triangles: number;
  qualityTier: string;
}

export interface GrappleStageProps {
  frames: string[];
  frameIndex: number;
  playing?: boolean;
  speed?: number;
  onFrameTick?: (frameIndex: number) => void;
  cameraMode?: CameraMode;
  cameraPreset?: CameraPreset;
  presetNonce?: number;
  mirror?: boolean;
  debugAxes?: boolean;
  config?: Grapple3DConfig;
  assetBaseUrl?: string;
  preloadedAsset?: LoadedGrapplerAsset | null;
  onMetrics?: (metrics: RenderMetrics) => void;
  className?: string;
  style?: React.CSSProperties;
}

function responsiveFov(aspect: number): number {
  const baseFov = 38;
  if (aspect >= 1.0) return baseFov;
  const tanHalf = Math.tan(THREE.MathUtils.degToRad(baseFov * 0.5));
  return Math.min(62, THREE.MathUtils.radToDeg(2 * Math.atan(tanHalf / Math.max(0.50, aspect))));
}

function frameCamera(
  cam: THREE.PerspectiveCamera,
  ctrl: OrbitControls,
  decodedFrames: DecodedFrame[],
  cameraMode: CameraMode,
  cameraPreset: CameraPreset,
  mirror: boolean
): void {
  if (decodedFrames.length === 0) return;
  const base = mirror ? mirrorFrame(decodedFrames[0]) : decodedFrames[0];
  const ctr = computeFrameCentroid(base);

  if (cameraMode === 'external') {
    if (cameraPreset === 'head') {
      const hCtr = base[0].Head.clone().add(base[1].Head).multiplyScalar(0.5);
      ctrl.target.copy(hCtr);
      cam.position.set(hCtr.x + 0.55, Math.max(0.35, hCtr.y + 0.35), hCtr.z - 0.65);
    } else if (cameraPreset === 'feet') {
      const fCtr = base[0].LeftAnkle.clone().add(base[0].RightAnkle).multiplyScalar(0.5);
      ctrl.target.copy(fCtr);
      cam.position.set(fCtr.x + 0.48, Math.max(0.24, fCtr.y + 0.28), fCtr.z - 0.55);
    } else if (cameraPreset === 'top') {
      ctrl.target.copy(ctr);
      cam.position.set(ctr.x, ctr.y + 2.65, ctr.z - 0.35);
    } else if (cameraPreset === 'side') {
      ctrl.target.copy(ctr);
      cam.position.set(ctr.x + 2.35, Math.max(0.95, ctr.y + 0.55), ctr.z);
    } else if (cameraPreset === 'front') {
      ctrl.target.copy(ctr);
      cam.position.set(ctr.x, Math.max(1.05, ctr.y + 0.65), ctr.z - 2.30);
    } else {
      ctrl.target.copy(ctr);
      cam.position.set(ctr.x + 1.65, Math.max(1.10, ctr.y + 0.85), ctr.z - 1.85);
    }
  } else {
    const pIdx = cameraMode === 'blue' ? 0 : 1;
    const head = base[pIdx].Head;
    const neck = base[pIdx].Neck;
    const oppCore = base[1 - pIdx].Core;
    const dir = oppCore.clone().sub(head);
    if (dir.lengthSq() > 1e-4) dir.normalize();
    else dir.set(0, 0, 1);
    ctrl.target.copy(oppCore);
    cam.position.copy(head).addScaledVector(dir, -0.55).add(new THREE.Vector3(0, 0.35, 0));
    if (cam.position.y < 0.25) cam.position.y = Math.max(0.35, neck.y + 0.3);
  }
  ctrl.update();
  const frameCaps = createCameraCapsulePool();
  const capCount = updateCameraCapsulePool(frameCaps, base);
  if (capCount > 0) {
    enforceCameraClearance(cam.position, ctrl.target, frameCaps, capCount);
    cam.lookAt(ctrl.target);
  }
}

export const GrappleStage: React.FC<GrappleStageProps> = ({
  frames,
  frameIndex,
  playing = false,
  speed = 0.5,
  onFrameTick,
  cameraMode = 'external',
  cameraPreset = 'default',
  presetNonce = 0,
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
  const clipKey = `${frames.length}:${frames[0] ?? ''}:${frames[frames.length >> 1] ?? ''}:${frames[frames.length - 1] ?? ''}`;
  const resolvedQuality = resolveQualityTier(config.quality);

  const decodedFrames = useMemo<DecodedFrame[]>(() => {
    const raw = frames.map(decodeFrameString);
    if (!config.antiClip) return raw;
    return raw.map((fr) => resolveFrameCollisions(fr, config.limbThicknessScale, 9));
  }, [clipKey, config.antiClip, config.limbThicknessScale]);

  const liveRef = useRef({
    decodedFrames,
    frameIndex,
    playing,
    speed,
    onFrameTick,
    cameraMode,
    cameraPreset,
    mirror,
    debugAxes,
    config,
    resolvedQuality,
    onMetrics,
  });
  liveRef.current = {
    decodedFrames,
    frameIndex,
    playing,
    speed,
    onFrameTick,
    cameraMode,
    cameraPreset,
    mirror,
    debugAxes,
    config,
    resolvedQuality,
    onMetrics,
  };

  const internalFrameRef = useRef<number>(frameIndex);
  const needsRenderRef = useRef<boolean>(true);
  const rigsRef = useRef<[FighterRigInstance, FighterRigInstance] | null>(null);
  const studioRef = useRef<StudioRig | null>(null);
  const camRef = useRef<THREE.PerspectiveCamera | null>(null);
  const ctrlRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const composerRef = useRef<EffectComposer | null>(null);

  useEffect(() => {
    if (!playing) internalFrameRef.current = frameIndex;
    needsRenderRef.current = true;
  }, [frameIndex, playing]);

  useEffect(() => {
    internalFrameRef.current = 0;
    needsRenderRef.current = true;
  }, [clipKey]);

  useEffect(() => {
    studioRef.current?.updateConfig(config);
    if (rigsRef.current) {
      rigsRef.current[0].updateConfig(config);
      rigsRef.current[1].updateConfig(config);
      rigsRef.current[0].setDebugAxes(debugAxes);
      rigsRef.current[1].setDebugAxes(debugAxes);
    }
    needsRenderRef.current = true;
  }, [config, debugAxes]);

  // Swap quality settings (pixelRatio, shadow resolution, GTAO composer) WITHOUT recreating WebGLRenderer or rigs!
  useEffect(() => {
    const renderer = rendererRef.current;
    const scene = sceneRef.current;
    const camera = camRef.current;
    const container = mountRef.current;
    const studio = studioRef.current;
    if (!renderer || !scene || !camera || !container || !studio) return;

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    const maxDpr = resolvedQuality === 'mobile' ? 1.75 : 2;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, maxDpr));
    renderer.setSize(w, h);
    studio.updateQuality(resolvedQuality);

    if (composerRef.current) {
      composerRef.current.dispose();
      composerRef.current = null;
    }

    if (resolvedQuality === 'ultra') {
      try {
        const comp = new EffectComposer(renderer);
        comp.setPixelRatio(Math.min(window.devicePixelRatio, maxDpr));
        comp.setSize(w, h);
        comp.addPass(new RenderPass(scene, camera));
        const gtao = new GTAOPass(scene, camera, w, h);
        gtao.output = GTAOPass.OUTPUT.Default;
        gtao.blendIntensity = 0.28;
        gtao.updateGtaoMaterial({
          radius: 0.14,
          distanceExponent: 2.0,
          thickness: 0.42,
          scale: 1.0,
          samples: 16,
        });
        gtao.updatePdMaterial({
          lumaPhi: 10.0,
          depthPhi: 2.0,
          normalPhi: 3.0,
          radius: 4.0,
          radiusExponent: 1.0,
          rings: 2,
          samples: 16,
        });
        comp.addPass(gtao);
        comp.addPass(new OutputPass());
        comp.addPass(new SMAAPass());
        composerRef.current = comp;
      } catch (err) {
        console.warn('[GrappleStage] ULTRA GTAO fallback to native MSAA:', err);
        composerRef.current = null;
      }
    }
    needsRenderRef.current = true;
  }, [resolvedQuality]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    let disposed = false;

    const initW = Math.max(1, container.clientWidth);
    const initH = Math.max(1, container.clientHeight);
    const maxDpr = liveRef.current.resolvedQuality === 'mobile' ? 1.75 : 2;

    // Always keep antialias: true so GTAO fallback and Mobile/High stay crisp
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, maxDpr));
    renderer.setSize(initW, initH);
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    sceneRef.current = scene;
    const initAspect = initW / initH;
    const camera = new THREE.PerspectiveCamera(
      responsiveFov(initAspect),
      initAspect,
      CAMERA_GUARD_CONFIG.near,
      CAMERA_GUARD_CONFIG.far
    );
    camRef.current = camera;

    const glCtx = renderer.getContext();
    const dbgExt = glCtx.getExtension('WEBGL_debug_renderer_info');
    const gpuStr = String(glCtx.getParameter(dbgExt ? dbgExt.UNMASKED_RENDERER_WEBGL : glCtx.RENDERER));
    const isSoftGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpuStr);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftGl;
    controls.dampingFactor = 0.08;
    controls.minDistance = CAMERA_GUARD_CONFIG.minDistance;
    controls.maxDistance = CAMERA_GUARD_CONFIG.maxDistance;
    controls.minPolarAngle = CAMERA_GUARD_CONFIG.minPolarAngle;
    controls.maxPolarAngle = CAMERA_GUARD_CONFIG.maxPolarAngle;
    const onControlChange = () => {
      needsRenderRef.current = true;
    };
    controls.addEventListener('change', onControlChange);
    ctrlRef.current = controls;

    frameCamera(
      camera,
      controls,
      liveRef.current.decodedFrames,
      liveRef.current.cameraMode,
      liveRef.current.cameraPreset,
      liveRef.current.mirror
    );

    const camCapsules: BodyCapsule[] = createCameraCapsulePool();
    let camCapsuleCount = 0;

    const studio = setupStudioLighting(renderer, scene, liveRef.current.config, preloadedAsset?.textures ?? null);
    studioRef.current = studio;

    if (liveRef.current.resolvedQuality === 'ultra') {
      try {
        const comp = new EffectComposer(renderer);
        comp.setPixelRatio(Math.min(window.devicePixelRatio, maxDpr));
        comp.setSize(initW, initH);
        comp.addPass(new RenderPass(scene, camera));
        const gtao = new GTAOPass(scene, camera, initW, initH);
        gtao.output = GTAOPass.OUTPUT.Default;
        gtao.blendIntensity = 0.28;
        gtao.updateGtaoMaterial({
          radius: 0.14,
          distanceExponent: 2.0,
          thickness: 0.42,
          scale: 1.0,
          samples: 16,
        });
        gtao.updatePdMaterial({
          lumaPhi: 10.0,
          depthPhi: 2.0,
          normalPhi: 3.0,
          radius: 4.0,
          radiusExponent: 1.0,
          rings: 2,
          samples: 16,
        });
        comp.addPass(gtao);
        comp.addPass(new OutputPass());
        comp.addPass(new SMAAPass());
        composerRef.current = comp;
      } catch (err) {
        console.warn('[GrappleStage] ULTRA GTAO fallback to native MSAA:', err);
        composerRef.current = null;
      }
    }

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
      studio.setTextures(loaded.textures);
      const r0 = createFighterRig(loaded, 0, liveRef.current.config);
      const r1 = createFighterRig(loaded, 1, liveRef.current.config);
      r0.setDebugAxes(liveRef.current.debugAxes);
      r1.setDebugAxes(liveRef.current.debugAxes);
      scene.add(r0.group, r1.group);
      rigsRef.current = [r0, r1];
      needsRenderRef.current = true;
    };
    initAsset().catch((e) => console.error('[GrappleStage] Asset load failed:', e));

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const st = liveRef.current;
      const df = st.decodedFrames;
      const maxIdx = Math.max(0, df.length - 1);
      const isAnimating = st.playing && maxIdx > 0;
      const curDist = camera.position.distanceTo(controls.target);
      controls.maxPolarAngle = computeSafeMaxPolarAngle(controls.target.y, curDist);
      const camMoved = controls.update();

      if (!isAnimating && !camMoved && !needsRenderRef.current) {
        return;
      }
      needsRenderRef.current = false;

      if (df.length > 0) {
        if (isAnimating) {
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
          let liveFrame = interpolateFramesCatmullRom(df, internalFrameRef.current);
          if (st.config.antiClip && df.length > 1) {
            liveFrame = resolveFrameCollisions(liveFrame, st.config.limbThicknessScale, 4);
          }
          if (st.mirror) liveFrame = mirrorFrame(liveFrame);
          rigsRef.current[0].applyPose(solvePlayerPose(liveFrame[0], assetRef.meta.segments, st.config.limbThicknessScale, liveFrame[1]));
          rigsRef.current[1].applyPose(solvePlayerPose(liveFrame[1], assetRef.meta.segments, st.config.limbThicknessScale, liveFrame[0]));
          rigsRef.current[0].updateAoCapsules(liveFrame[0], liveFrame[1], st.config.limbThicknessScale);
          rigsRef.current[1].updateAoCapsules(liveFrame[1], liveFrame[0], st.config.limbThicknessScale);
          studio.updateFrameContact(liveFrame, computeFrameCentroid(liveFrame));
          camCapsuleCount = updateCameraCapsulePool(camCapsules, liveFrame, st.config.limbThicknessScale);
        }
      }

      if (camCapsuleCount > 0) {
        const clearance = enforceCameraClearance(camera.position, controls.target, camCapsules, camCapsuleCount);
        if (clearance.adjusted) {
          camera.lookAt(controls.target);
        }
      }

      const comp = composerRef.current;
      if (comp) {
        try {
          comp.render();
        } catch {
          comp.dispose();
          composerRef.current = null;
          renderer.render(scene, camera);
        }
      } else {
        renderer.render(scene, camera);
      }

      fpsAccum += dt;
      fpsCount++;
      if (fpsAccum >= 0.5 || !isAnimating) {
        st.onMetrics?.({
          fps: isAnimating ? Math.round(fpsCount / Math.max(0.016, fpsAccum)) : 60,
          calls: renderer.info.render.calls,
          triangles: renderer.info.render.triangles,
          qualityTier: composerRef.current ? 'ULTRA (GTAO+SMAA)' : st.resolvedQuality.toUpperCase(),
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
        const aspect = w / h;
        camera.aspect = aspect;
        camera.fov = responsiveFov(aspect);
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
        composerRef.current?.setSize(w, h);
        needsRenderRef.current = true;
      }
    });
    ro.observe(container);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('change', onControlChange);
      controls.dispose();
      composerRef.current?.dispose();
      composerRef.current = null;
      if (rigsRef.current) {
        scene.remove(rigsRef.current[0].group, rigsRef.current[1].group);
        rigsRef.current[0].dispose();
        rigsRef.current[1].dispose();
        rigsRef.current = null;
      }
      studio.dispose();
      studioRef.current = null;
      renderer.dispose();
      renderer.forceContextLoss();
      rendererRef.current = null;
      sceneRef.current = null;
      camRef.current = null;
      ctrlRef.current = null;
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [assetBaseUrl, preloadedAsset]);

  useEffect(() => {
    const cam = camRef.current;
    const ctrl = ctrlRef.current;
    if (!cam || !ctrl) return;
    frameCamera(cam, ctrl, liveRef.current.decodedFrames, cameraMode, cameraPreset, mirror);
    needsRenderRef.current = true;
  }, [cameraMode, cameraPreset, presetNonce, mirror, clipKey]);

  return (
    <div
      ref={mountRef}
      className={className}
      style={{ width: '100%', height: '100%', position: 'relative', overflow: 'hidden', ...style }}
    />
  );
};
