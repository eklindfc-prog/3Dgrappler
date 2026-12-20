import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  CameraMode,
  CameraPreset,
  DEFAULT_GRAPPLE3D_CONFIG,
  Grapple3DConfig,
  GrappleClip,
  GrappleDataset,
  GrappleStage,
  KitStyle,
  LoadedGrapplerAsset,
  loadGrapplerAsset,
  parseGrappleMapFile,
  QualityMode,
  RenderMetrics,
  resolveQualityTier,
} from './grapple3d';
import { QaContactSheet } from './components/QaContactSheet';

type TabMode = 'viewer' | 'qa';
const MAX_VISIBLE_OPTIONS = 250;
const KIT_CYCLE: KitStyle[] = ['short', 'long', 'clean'];
const QUALITY_CYCLE: QualityMode[] = ['auto', 'mobile', 'high', 'ultra'];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabMode>('viewer');
  const [asset, setAsset] = useState<LoadedGrapplerAsset | null>(null);
  const [clips, setClips] = useState<GrappleClip[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [searchText, setSearchText] = useState('');
  const [frameFloat, setFrameFloat] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(0.5);
  const [cameraMode, setCameraMode] = useState<CameraMode>('external');
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('default');
  const [presetNonce, setPresetNonce] = useState(0);
  const [mirror, setMirror] = useState(false);
  const [debugAxes, setDebugAxes] = useState(false);
  const [config, setConfig] = useState<Grapple3DConfig>(DEFAULT_GRAPPLE3D_CONFIG);
  const [autoTier, setAutoTier] = useState<string>(() => resolveQualityTier('auto').toUpperCase());
  const [metrics, setMetrics] = useState<RenderMetrics>({ fps: 60, calls: 0, triangles: 0, qualityTier: 'AUTO' });
  const [uploadStatus, setUploadStatus] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onResize = () => setAutoTier(resolveQualityTier('auto').toUpperCase());
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([
      loadGrapplerAsset('./assets'),
      fetch('./data/testCases.json').then((r) => {
        if (!r.ok) throw new Error(`Failed to load testCases.json (${r.status})`);
        return r.json() as Promise<GrappleDataset>;
      }),
    ])
      .then(([loadedAsset, ds]) => {
        if (!active) return;
        setAsset(loadedAsset);
        setClips(ds.cases);
        setSelectedId(ds.cases[1]?.id ?? ds.cases[0]?.id ?? '');
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => { active = false; };
  }, []);

  const filteredClips = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return clips;
    return clips.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q) ||
        (c.tags && c.tags.some((t) => t.toLowerCase().includes(q)))
    );
  }, [clips, searchText]);

  const visibleClips = useMemo(() => filteredClips.slice(0, MAX_VISIBLE_OPTIONS), [filteredClips]);

  const activeClip = useMemo(
    () => clips.find((c) => c.id === selectedId) ?? filteredClips[0] ?? clips[0],
    [clips, filteredClips, selectedId]
  );

  const maxFrame = Math.max(0, (activeClip?.frames.length ?? 1) - 1);

  useEffect(() => {
    setFrameFloat(0);
    setPlaying(maxFrame > 0);
  }, [activeClip?.id, maxFrame]);

  const handleFrameTick = useCallback((idx: number) => {
    setFrameFloat(idx);
  }, []);

  const handlePreset = useCallback((preset: CameraPreset) => {
    setCameraMode('external');
    setCameraPreset(preset);
    setPresetNonce((n) => n + 1);
  }, []);

  // Keyboard shortcuts (Space: play/pause, Arrows: +-0.25f, M: mirror, R: reset camera)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        if (maxFrame > 0) setPlaying((p) => !p);
      } else if (e.key === 'ArrowRight' && maxFrame > 0) {
        e.preventDefault();
        setPlaying(false);
        setFrameFloat((f) => Math.min(maxFrame, Number((f + 0.25).toFixed(2))));
      } else if (e.key === 'ArrowLeft' && maxFrame > 0) {
        e.preventDefault();
        setPlaying(false);
        setFrameFloat((f) => Math.max(0, Number((f - 0.25).toFixed(2))));
      } else if (e.key === 'm' || e.key === 'M') {
        setMirror((m) => !m);
      } else if (e.key === 'r' || e.key === 'R') {
        handlePreset('default');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [maxFrame, handlePreset]);

  const cycleKit = () => {
    const nextIdx = (KIT_CYCLE.indexOf(config.kitStyle) + 1) % KIT_CYCLE.length;
    setConfig((c) => ({ ...c, kitStyle: KIT_CYCLE[nextIdx] }));
  };

  const cycleQuality = () => {
    const nextIdx = (QUALITY_CYCLE.indexOf(config.quality) + 1) % QUALITY_CYCLE.length;
    setConfig((c) => ({ ...c, quality: QUALITY_CYCLE[nextIdx] }));
  };

  const resetSliders = () => {
    setConfig((c) => ({
      ...c,
      roughness: DEFAULT_GRAPPLE3D_CONFIG.roughness,
      rimIntensity: DEFAULT_GRAPPLE3D_CONFIG.rimIntensity,
      limbThicknessScale: DEFAULT_GRAPPLE3D_CONFIG.limbThicknessScale,
    }));
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = parseGrappleMapFile(await file.text());
      if (parsed.length === 0) {
        setUploadStatus('No valid 276-char GrappleMap frames found in file.');
        return;
      }
      const nPos = parsed.filter((c) => c.type === 'position').length;
      const nTr = parsed.length - nPos;
      setClips(parsed);
      setSelectedId(parsed[0].id);
      setSearchText('');
      setUploadStatus(`Loaded ${nPos} positions & ${nTr} transitions from ${file.name}`);
    } catch (err: unknown) {
      setUploadStatus(err instanceof Error ? err.message : 'Failed to parse file');
    }
  };

  const qualityLabel = config.quality === 'auto' ? `AUTO → ${autoTier}` : config.quality.toUpperCase();

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100%', height: '100%' }}>
      <header style={{ height: 48, display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '0 16px', background: '#11161d', borderBottom: '1px solid #242d3a', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <strong style={{ fontSize: 14, letterSpacing: 0.3 }}>Grappling Lab · Skinned 3D Engine v9.1</strong>
          <span style={{ fontSize: 11, color: '#8695a8' }}>Baked PBR Textures · Zero-Alloc PBD · Dual Capsule AO · 0 Orphans</span>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button style={pillBtn(config.quality === 'ultra')} onClick={cycleQuality}>
            Quality: {qualityLabel}
          </button>
          <button style={pillBtn(config.kitStyle === 'short')} onClick={cycleKit}>
            Kit: {config.kitStyle.toUpperCase()}
          </button>
          <button style={pillBtn(config.theme === 'dark')} onClick={() => setConfig((c) => ({ ...c, theme: c.theme === 'dark' ? 'light' : 'dark' }))}>
            Theme: {config.theme.toUpperCase()}
          </button>
          <button style={pillBtn(tab === 'viewer')} onClick={() => setTab('viewer')}>Interactive Viewer</button>
          <button style={pillBtn(tab === 'qa')} onClick={() => setTab('qa')}>QA Contact Sheet</button>
        </div>
      </header>

      <main style={{ flex: 1, minHeight: 0, display: 'flex' }}>
        {error && <div style={{ padding: 24, color: '#ff8a80' }}>Error: {error}</div>}
        {!error && (!asset || !activeClip) && <div style={{ padding: 24, color: '#9fb0c3' }}>Loading Grappling Lab v9.1 Skinned 3D engine...</div>}

        {!error && asset && activeClip && tab === 'viewer' && (
          <>
            <aside style={{ width: 300, background: '#131820', borderRight: '1px solid #242d3a', padding: 14, display: 'flex', flexDirection: 'column', gap: 11, overflowY: 'auto', flexShrink: 0 }}>
              <div style={sectionLabel}>TECHNIQUE / CLIP ({filteredClips.length})</div>
              <input type="text" placeholder="Search position, transition or tag..." value={searchText} onChange={(e) => setSearchText(e.target.value)} style={inputStyle} />
              <select value={activeClip.id} onChange={(e) => setSelectedId(e.target.value)} style={inputStyle}>
                {visibleClips.map((c) => (
                  <option key={c.id} value={c.id}>{c.name} ({c.frames.length}f)</option>
                ))}
              </select>
              {filteredClips.length > MAX_VISIBLE_OPTIONS && (
                <div style={{ fontSize: 11, color: '#8b9bb0' }}>
                  Showing first {MAX_VISIBLE_OPTIONS} of {filteredClips.length} — type above to filter.
                </div>
              )}

              {maxFrame > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                    <span>Frame {frameFloat.toFixed(2)} / {maxFrame}</span>
                    <span>{speed}x</span>
                  </div>
                  <input
                    type="range" min={0} max={maxFrame} step={0.02}
                    value={Math.min(maxFrame, frameFloat)}
                    onChange={(e) => { setPlaying(false); setFrameFloat(parseFloat(e.target.value)); }}
                  />
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button style={pillBtn(playing, true)} onClick={() => setPlaying((p) => !p)}>{playing ? 'Pause' : 'Play'}</button>
                    {[0.25, 0.5, 1.0].map((s) => (
                      <button key={s} style={pillBtn(speed === s, true)} onClick={() => setSpeed(s)}>{s}x</button>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ borderTop: '1px solid #242d3a', paddingTop: 10 }}>
                <div style={sectionLabel}>CAMERA &amp; CLOSE-UP PRESETS</div>
                <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                  {(['external', 'blue', 'red'] as CameraMode[]).map((m) => (
                    <button key={m} style={pillBtn(cameraMode === m, true)} onClick={() => setCameraMode(m)}>{m.toUpperCase()}</button>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: 5, marginTop: 6 }}>
                  {(['default', 'front', 'side', 'top'] as CameraPreset[]).map((p) => (
                    <button key={p} style={pillBtn(cameraMode === 'external' && cameraPreset === p, true)} onClick={() => handlePreset(p)}>
                      {p === 'default' ? 'Reset' : p.toUpperCase()}
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: 5, marginTop: 5 }}>
                  {(['head', 'feet'] as CameraPreset[]).map((p) => (
                    <button key={p} style={pillBtn(cameraMode === 'external' && cameraPreset === p, true)} onClick={() => handlePreset(p)}>
                      Zoom: {p.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ borderTop: '1px solid #242d3a', paddingTop: 10 }}>
                <div style={sectionLabel}>PHYSICS, AO &amp; PARITY</div>
                <div style={{ display: 'flex', gap: 5, marginTop: 6 }}>
                  <button style={pillBtn(config.antiClip, true)} onClick={() => setConfig((c) => ({ ...c, antiClip: !c.antiClip }))}>
                    Anti-Clip: {config.antiClip ? 'ON' : 'OFF'}
                  </button>
                  <button style={pillBtn(config.contactAo, true)} onClick={() => setConfig((c) => ({ ...c, contactAo: !c.contactAo }))}>
                    Contact AO: {config.contactAo ? 'ON' : 'OFF'}
                  </button>
                </div>
                <div style={{ display: 'flex', gap: 5, marginTop: 5 }}>
                  <button style={pillBtn(mirror, true)} onClick={() => setMirror((m) => !m)}>
                    Mirror: {mirror ? 'ON' : 'OFF'}
                  </button>
                  <button style={pillBtn(debugAxes, true)} onClick={() => setDebugAxes((a) => !a)}>
                    Debug Axes: {debugAxes ? 'ON' : 'OFF'}
                  </button>
                </div>
              </div>

              <div style={{ borderTop: '1px solid #242d3a', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 7, fontSize: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={sectionLabel}>LIVE TUNING</span>
                  <button style={{ ...pillBtn(false), padding: '3px 7px', fontSize: 10 }} onClick={resetSliders}>Reset sliders</button>
                </div>
                <label>
                  Roughness ({config.roughness.toFixed(2)})
                  <input type="range" min={0.60} max={0.92} step={0.02} value={config.roughness} onChange={(e) => setConfig((c) => ({ ...c, roughness: parseFloat(e.target.value) }))} style={{ width: '100%' }} />
                </label>
                <label>
                  Rim Light ({config.rimIntensity.toFixed(2)})
                  <input type="range" min={0.0} max={1.6} step={0.05} value={config.rimIntensity} onChange={(e) => setConfig((c) => ({ ...c, rimIntensity: parseFloat(e.target.value) }))} style={{ width: '100%' }} />
                </label>
                <label>
                  Limb Volume ({config.limbThicknessScale.toFixed(2)}x)
                  <input type="range" min={0.84} max={1.08} step={0.02} value={config.limbThicknessScale} onChange={(e) => setConfig((c) => ({ ...c, limbThicknessScale: parseFloat(e.target.value) }))} style={{ width: '100%' }} />
                </label>
              </div>

              <div style={{ borderTop: '1px solid #242d3a', paddingTop: 10 }}>
                <div style={sectionLabel}>LOAD GRAPPLEMAP.TXT / JSON</div>
                <input type="file" accept=".txt,.json" onChange={handleUploadFile} style={{ fontSize: 11, color: '#c4d0dd', width: '100%', marginTop: 6 }} />
                {uploadStatus && <div style={{ fontSize: 11, color: '#9ec5fe', marginTop: 6 }}>{uploadStatus}</div>}
              </div>

              <div style={{ marginTop: 'auto', fontSize: 10.5, color: '#7d8c9d', borderTop: '1px solid #242d3a', paddingTop: 8, display: 'flex', flexDirection: 'column', gap: 3 }}>
                <div>{metrics.fps} FPS · {metrics.calls} calls · {metrics.triangles.toLocaleString()} tris · {metrics.qualityTier}</div>
                <div style={{ color: '#617184' }}>Shortcuts: Space play · ←/→ step · M mirror · R reset</div>
              </div>
            </aside>

            <div style={{ flex: 1, minWidth: 0, height: '100%' }}>
              <GrappleStage
                frames={activeClip.frames}
                frameIndex={frameFloat}
                playing={playing}
                speed={speed}
                onFrameTick={handleFrameTick}
                cameraMode={cameraMode}
                cameraPreset={cameraPreset}
                presetNonce={presetNonce}
                mirror={mirror}
                debugAxes={debugAxes}
                config={config}
                preloadedAsset={asset}
                onMetrics={setMetrics}
              />
            </div>
          </>
        )}

        {!error && asset && clips.length > 0 && tab === 'qa' && (
          <QaContactSheet asset={asset} clips={clips} config={config} />
        )}
      </main>
    </div>
  );
};

const sectionLabel: React.CSSProperties = { fontSize: 11, color: '#8b9bb0', letterSpacing: 0.7, fontWeight: 600 };
const inputStyle: React.CSSProperties = { width: '100%', padding: '7px 9px', borderRadius: 6, border: '1px solid #2c3645', background: '#0e1116', color: '#f3f5f8', fontSize: 12 };
const pillBtn = (active: boolean, flex = false): React.CSSProperties => ({
  flex: flex ? 1 : undefined,
  padding: '6px 9px',
  borderRadius: 6,
  border: active ? '1px solid #3b82f6' : '1px solid #2c3645',
  background: active ? '#1e3a5f' : '#1a212b',
  color: active ? '#ffffff' : '#c4d0de',
  fontSize: 11,
  fontWeight: 600,
  cursor: 'pointer',
});
