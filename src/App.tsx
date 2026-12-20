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
import { GL_COLORS, GL_LINK_PATH } from './grapple3d/brandMark';
import { QaContactSheet } from './components/QaContactSheet';

type TabMode = 'viewer' | 'qa';
const MAX_VISIBLE_OPTIONS = 250;
const KIT_CYCLE: KitStyle[] = ['short', 'long', 'clean'];
const QUALITY_CYCLE: QualityMode[] = ['auto', 'mobile', 'high', 'ultra'];

const KIT_LABELS: Record<KitStyle, string> = {
  short: 'Short Sleeve',
  long: 'Long Sleeve',
  clean: 'Clean',
};

const KIT_SHORT_LABELS: Record<KitStyle, string> = {
  short: 'Short',
  long: 'Long',
  clean: 'Clean',
};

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
  const [mobileExpanded, setMobileExpanded] = useState(false);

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

  const qualityLabel = config.quality === 'auto' ? `Auto (${autoTier})` : config.quality.toUpperCase();

  return (
    <div className="gl-shell" data-theme={config.theme}>
      <header className="gl-header">
        <div className="gl-brand">
          <svg
            className="gl-brand-emblem"
            viewBox="22 23 56 54"
            width="28"
            height="27"
            aria-hidden="true"
          >
            <path d={GL_LINK_PATH} fill={GL_COLORS[config.theme].primary} />
            <path
              d={GL_LINK_PATH}
              fill={GL_COLORS[config.theme].accent}
              transform="rotate(180 50 50)"
            />
          </svg>
          <span className="gl-brand-wordmark">
            <span className="gl-brand-primary">Grappling</span>{' '}
            <span className="gl-brand-accent">Lab</span>
          </span>
        </div>

        <nav className="gl-segment" aria-label="Workspace view">
          <button
            type="button"
            className={`gl-segment-btn ${tab === 'viewer' ? 'is-active' : ''}`}
            onClick={() => setTab('viewer')}
          >
            Interactive Viewer
          </button>
          <button
            type="button"
            className={`gl-segment-btn ${tab === 'qa' ? 'is-active' : ''}`}
            onClick={() => setTab('qa')}
          >
            QA Contact Sheet
          </button>
        </nav>

        <div className="gl-header-actions">
          <button
            type="button"
            className="gl-tool-btn"
            onClick={cycleKit}
            aria-label={`Kit: ${KIT_LABELS[config.kitStyle]}`}
          >
            <span className="gl-tool-btn-lbl">Kit</span>
            <span className="gl-tool-btn-val gl-desktop-only">{KIT_LABELS[config.kitStyle]}</span>
            <span className="gl-tool-btn-val gl-mobile-only">{KIT_SHORT_LABELS[config.kitStyle]}</span>
          </button>
          <button
            type="button"
            className="gl-tool-btn"
            onClick={cycleQuality}
            aria-label={`Quality: ${qualityLabel}`}
          >
            <span className="gl-tool-btn-lbl">Quality</span>
            <span className="gl-tool-btn-val gl-desktop-only">{qualityLabel}</span>
            <span className="gl-tool-btn-val gl-mobile-only">
              {config.quality === 'auto' ? autoTier : config.quality.toUpperCase()}
            </span>
          </button>
          <button
            type="button"
            className="gl-tool-btn"
            onClick={() => setConfig((c) => ({ ...c, theme: c.theme === 'dark' ? 'light' : 'dark' }))}
            aria-label={`Theme: ${config.theme === 'dark' ? 'Dark' : 'Light'}`}
          >
            <span className="gl-tool-btn-lbl">Theme</span>
            <span className="gl-tool-btn-val">{config.theme === 'dark' ? 'Dark' : 'Light'}</span>
          </button>
        </div>
      </header>

      <main className="gl-main">
        {error && <div className="gl-state-center" style={{ color: '#f87171' }}>Error: {error}</div>}
        {!error && (!asset || !activeClip) && (
          <div className="gl-state-center">Loading Grappling Lab 3D Studio...</div>
        )}

        {!error && asset && activeClip && tab === 'viewer' && (
          <>
            <aside className={`gl-rail ${mobileExpanded ? 'is-mobile-hidden' : ''}`}>
              <section className="gl-section">
                <div className="gl-section-head">
                  <span className="gl-section-title">Technique</span>
                  <span className="gl-section-meta">{filteredClips.length} clips</span>
                </div>
                <input
                  type="text"
                  className="gl-input"
                  placeholder="Search position, transition or tag..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                />
                <select
                  className="gl-select"
                  value={activeClip.id}
                  onChange={(e) => setSelectedId(e.target.value)}
                  aria-label="Select technique clip"
                >
                  {visibleClips.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name} ({c.frames.length}f)
                    </option>
                  ))}
                </select>
                {filteredClips.length > MAX_VISIBLE_OPTIONS && (
                  <div className="gl-section-meta">
                    Showing first {MAX_VISIBLE_OPTIONS} of {filteredClips.length}
                  </div>
                )}
              </section>

              {maxFrame > 0 && (
                <section className="gl-section">
                  <div className="gl-section-head">
                    <span className="gl-section-title">Playback</span>
                    <span className="gl-section-meta">
                      {frameFloat.toFixed(2)} / {maxFrame} · {speed}x
                    </span>
                  </div>
                  <input
                    type="range"
                    className="gl-range"
                    min={0}
                    max={maxFrame}
                    step={0.02}
                    value={Math.min(maxFrame, frameFloat)}
                    onChange={(e) => {
                      setPlaying(false);
                      setFrameFloat(parseFloat(e.target.value));
                    }}
                    aria-label="Timeline scrub"
                  />
                  <div className="gl-btn-grid-4">
                    <button
                      type="button"
                      className={`gl-ctrl-btn ${playing ? 'is-active' : ''}`}
                      onClick={() => setPlaying((p) => !p)}
                    >
                      {playing ? 'Pause' : 'Play'}
                    </button>
                    {[0.25, 0.5, 1.0].map((s) => (
                      <button
                        key={s}
                        type="button"
                        className={`gl-ctrl-btn ${speed === s ? 'is-active' : ''}`}
                        onClick={() => setSpeed(s)}
                      >
                        {s}x
                      </button>
                    ))}
                  </div>
                </section>
              )}

              <section className="gl-section">
                <div className="gl-section-head">
                  <span className="gl-section-title">Camera</span>
                  <span className="gl-section-meta">
                    {cameraMode === 'external' ? 'Orbit' : cameraMode === 'blue' ? 'Blue' : 'Red'}
                  </span>
                </div>
                <div className="gl-btn-grid-3">
                  {(['external', 'blue', 'red'] as CameraMode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={`gl-ctrl-btn ${cameraMode === m ? 'is-active' : ''}`}
                      onClick={() => setCameraMode(m)}
                    >
                      {m === 'external' ? 'Orbit' : m === 'blue' ? 'Blue' : 'Red'}
                    </button>
                  ))}
                </div>
                <div className="gl-btn-grid-4">
                  {(['default', 'front', 'side', 'top'] as CameraPreset[]).map((p) => (
                    <button
                      key={p}
                      type="button"
                      className={`gl-ctrl-btn ${cameraMode === 'external' && cameraPreset === p ? 'is-active' : ''}`}
                      onClick={() => handlePreset(p)}
                    >
                      {p === 'default' ? 'Reset' : p.charAt(0).toUpperCase() + p.slice(1)}
                    </button>
                  ))}
                </div>
                <div className="gl-btn-grid-2">
                  {(['head', 'feet'] as CameraPreset[]).map((p) => (
                    <button
                      key={p}
                      type="button"
                      className={`gl-ctrl-btn ${cameraMode === 'external' && cameraPreset === p ? 'is-active' : ''}`}
                      onClick={() => handlePreset(p)}
                    >
                      Zoom: {p === 'head' ? 'Head' : 'Feet'}
                    </button>
                  ))}
                </div>
              </section>

              <section className="gl-section">
                <div className="gl-section-head">
                  <span className="gl-section-title">Simulation & View</span>
                </div>
                <div className="gl-btn-grid-2">
                  <button
                    type="button"
                    className={`gl-ctrl-btn ${config.antiClip ? 'is-active' : ''}`}
                    onClick={() => setConfig((c) => ({ ...c, antiClip: !c.antiClip }))}
                  >
                    Anti-Clip: {config.antiClip ? 'On' : 'Off'}
                  </button>
                  <button
                    type="button"
                    className={`gl-ctrl-btn ${config.contactAo ? 'is-active' : ''}`}
                    onClick={() => setConfig((c) => ({ ...c, contactAo: !c.contactAo }))}
                  >
                    Contact AO: {config.contactAo ? 'On' : 'Off'}
                  </button>
                  <button
                    type="button"
                    className={`gl-ctrl-btn ${mirror ? 'is-active' : ''}`}
                    onClick={() => setMirror((m) => !m)}
                  >
                    Mirror: {mirror ? 'On' : 'Off'}
                  </button>
                  <button
                    type="button"
                    className={`gl-ctrl-btn ${debugAxes ? 'is-active' : ''}`}
                    onClick={() => setDebugAxes((a) => !a)}
                  >
                    Debug Axes: {debugAxes ? 'On' : 'Off'}
                  </button>
                </div>
              </section>

              <section className="gl-section">
                <div className="gl-section-head">
                  <span className="gl-section-title">Studio Tuning</span>
                  <button type="button" className="gl-link-btn" onClick={resetSliders}>
                    Reset
                  </button>
                </div>

                <label className="gl-slider-group">
                  <span className="gl-slider-row">
                    <span>Fabric roughness</span>
                    <span className="gl-slider-val">{config.roughness.toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="gl-range"
                    min={0.60}
                    max={0.92}
                    step={0.02}
                    value={config.roughness}
                    onChange={(e) => setConfig((c) => ({ ...c, roughness: parseFloat(e.target.value) }))}
                  />
                </label>

                <label className="gl-slider-group">
                  <span className="gl-slider-row">
                    <span>Rim light</span>
                    <span className="gl-slider-val">{config.rimIntensity.toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="gl-range"
                    min={0.0}
                    max={2.0}
                    step={0.05}
                    value={config.rimIntensity}
                    onChange={(e) => setConfig((c) => ({ ...c, rimIntensity: parseFloat(e.target.value) }))}
                  />
                </label>

                <label className="gl-slider-group">
                  <span className="gl-slider-row">
                    <span>Limb volume</span>
                    <span className="gl-slider-val">{config.limbThicknessScale.toFixed(2)}x</span>
                  </span>
                  <input
                    type="range"
                    className="gl-range"
                    min={0.84}
                    max={1.08}
                    step={0.02}
                    value={config.limbThicknessScale}
                    onChange={(e) => setConfig((c) => ({ ...c, limbThicknessScale: parseFloat(e.target.value) }))}
                  />
                </label>
              </section>

              <section className="gl-section">
                <div className="gl-section-head">
                  <span className="gl-section-title">Import Dataset</span>
                  <span className="gl-section-meta">.txt / .json</span>
                </div>
                <label className="gl-upload-label">
                  <span>Load GrappleMap file</span>
                  <input type="file" accept=".txt,.json" onChange={handleUploadFile} className="gl-upload-input" />
                </label>
                {uploadStatus && <div className="gl-section-meta">{uploadStatus}</div>}
              </section>
            </aside>

            <div className={`gl-stage-wrap ${mobileExpanded ? 'is-mobile-expanded' : ''}`}>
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

              <div className="gl-hud-top-left">
                <div className="gl-hud-title">{activeClip.name}</div>
                <div className="gl-hud-sub">
                  {activeClip.frames.length} {activeClip.frames.length === 1 ? 'frame' : 'frames'}
                  {' · '}
                  {KIT_LABELS[config.kitStyle]}
                  {mirror ? ' · Mirrored' : ''}
                </div>
              </div>

              <button
                type="button"
                className="gl-mobile-hud-btn gl-mobile-expand-btn"
                onClick={() => setMobileExpanded((v) => !v)}
                aria-label={mobileExpanded ? 'Show controls' : 'Expand 3D view'}
              >
                {mobileExpanded ? 'Controls' : 'Expand'}
              </button>

              {maxFrame > 0 && (
                <button
                  type="button"
                  className={`gl-mobile-hud-btn gl-mobile-play-btn ${playing ? 'is-active' : ''}`}
                  onClick={() => setPlaying((p) => !p)}
                  aria-label={playing ? 'Pause playback' : 'Play playback'}
                >
                  {playing ? 'Pause' : 'Play'}
                </button>
              )}

              <div className="gl-hud-bottom-left">
                Space play · ←/→ step · M mirror · R reset
              </div>

              <div className="gl-hud-bottom-right">
                {metrics.fps} FPS
                <span className="gl-stats-extra">
                  {' · '}
                  {metrics.calls} calls · {metrics.triangles.toLocaleString()} tris
                </span>
                {' · '}
                {metrics.qualityTier}
              </div>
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
