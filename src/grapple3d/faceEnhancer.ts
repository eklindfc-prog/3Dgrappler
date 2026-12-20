import * as THREE from 'three';

export interface EnhancedFacePack {
  albedo: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
}

// Deterministic fast PRNG for crisp repeatable hair/beard/pore detail
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function radialGlow(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  rgbaInner: string,
  rgbaOuter: string
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(rx, ry);
  const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
  g.addColorStop(0, rgbaInner);
  g.addColorStop(1, rgbaOuter);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(0, 0, 1, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawEnhancedEye(
  ctx: CanvasRenderingContext2D,
  u: number,
  v: number,
  w: number,
  h: number,
  isLeftInTex: boolean,
  irisDark: string,
  irisMid: string,
  irisWarm: string
): void {
  const cx = u * w;
  const cy = v * h;
  const ex = w * 0.0205;
  const ey = h * 0.0068;
  // Inner corner sits closer to u=0.50
  const innerSign = isLeftInTex ? 1 : -1;

  // Soft anatomical orbital cavity & under-brow shadow for natural depth (restrained, non-makeup)
  radialGlow(ctx, cx, cy - ey * 0.95, ex * 1.75, ey * 2.85, 'rgba(66, 38, 28, 0.28)', 'rgba(66, 38, 28, 0.0)');
  // Inner orbital hollow tucked between brow head and nose bridge
  radialGlow(ctx, cx + innerSign * ex * 0.92, cy - ey * 0.75, ex * 1.05, ey * 1.95, 'rgba(62, 35, 26, 0.22)', 'rgba(62, 35, 26, 0.0)');
  radialGlow(ctx, cx, cy + ey * 1.40, ex * 1.38, ey * 1.35, 'rgba(84, 48, 36, 0.17)', 'rgba(84, 48, 36, 0.0)');

  // Almond eye opening path
  const makeAlmond = (padX = 0, padY = 0) => {
    ctx.beginPath();
    ctx.moveTo(cx - innerSign * (ex + padX), cy + ey * 0.14);
    ctx.bezierCurveTo(
      cx - innerSign * ex * 0.48,
      cy - (ey * 1.25 + padY),
      cx + innerSign * ex * 0.48,
      cy - (ey * 1.15 + padY),
      cx + innerSign * (ex + padX),
      cy + ey * 0.22
    );
    ctx.bezierCurveTo(
      cx + innerSign * ex * 0.48,
      cy + (ey * 1.05 + padY * 0.65),
      cx - innerSign * ex * 0.48,
      cy + (ey * 0.96 + padY * 0.65),
      cx - innerSign * (ex + padX),
      cy + ey * 0.14
    );
    ctx.closePath();
  };

  // Clip to clean almond sclera
  ctx.save();
  makeAlmond();
  ctx.clip();

  // Realistic soft ivory sclera with slight warm inner/outer corner shading
  const scleraGrad = ctx.createRadialGradient(cx, cy, ex * 0.15, cx, cy, ex * 1.15);
  scleraGrad.addColorStop(0, '#EBE3DA');
  scleraGrad.addColorStop(0.68, '#DDD1C5');
  scleraGrad.addColorStop(1, '#B89E90');
  ctx.fillStyle = scleraGrad;
  ctx.fillRect(cx - ex * 1.3, cy - ey * 1.6, ex * 2.6, ey * 3.2);

  // Inner tear duct warmth
  radialGlow(
    ctx,
    cx + innerSign * ex * 0.92,
    cy + ey * 0.18,
    ex * 0.28,
    ey * 0.48,
    'rgba(182, 112, 102, 0.72)',
    'rgba(182, 112, 102, 0.0)'
  );

  // Subtle upper-lid cast shadow across top of eyeball
  const lidShadow = ctx.createLinearGradient(cx, cy - ey * 1.1, cx, cy + ey * 0.35);
  lidShadow.addColorStop(0, 'rgba(32, 20, 16, 0.56)');
  lidShadow.addColorStop(0.55, 'rgba(32, 20, 16, 0.14)');
  lidShadow.addColorStop(1, 'rgba(32, 20, 16, 0.0)');
  ctx.fillStyle = lidShadow;
  ctx.fillRect(cx - ex * 1.3, cy - ey * 1.5, ex * 2.6, ey * 2.2);

  // Iris (limbal ring + warm radial iris fibers + dark pupil)
  const ir = ey * 0.96;
  const irisX = cx + innerSign * ex * 0.02;
  const irisY = cy - ey * 0.04;

  const irisGrad = ctx.createRadialGradient(irisX, irisY, ir * 0.18, irisX, irisY, ir);
  irisGrad.addColorStop(0, '#140E0C');
  irisGrad.addColorStop(0.42, irisWarm);
  irisGrad.addColorStop(0.76, irisMid);
  irisGrad.addColorStop(0.92, irisDark);
  irisGrad.addColorStop(1, '#150F0D');
  ctx.fillStyle = irisGrad;
  ctx.beginPath();
  ctx.arc(irisX, irisY, ir, 0, Math.PI * 2);
  ctx.fill();

  // Crisp subtle iris radial striation
  ctx.save();
  ctx.translate(irisX, irisY);
  for (let i = 0; i < 18; i++) {
    const a = (i / 18) * Math.PI * 2;
    ctx.strokeStyle = i % 2 === 0 ? 'rgba(220, 175, 130, 0.18)' : 'rgba(20, 12, 8, 0.22)';
    ctx.lineWidth = Math.max(0.7, ir * 0.08);
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * ir * 0.34, Math.sin(a) * ir * 0.34);
    ctx.lineTo(Math.cos(a) * ir * 0.86, Math.sin(a) * ir * 0.86);
    ctx.stroke();
  }
  ctx.restore();

  // Pupil
  ctx.fillStyle = '#0C0908';
  ctx.beginPath();
  ctx.arc(irisX, irisY, ir * 0.42, 0, Math.PI * 2);
  ctx.fill();

  // Crisp studio catchlight dot (upper-right)
  ctx.fillStyle = 'rgba(255, 252, 246, 0.88)';
  ctx.beginPath();
  ctx.arc(irisX + ir * 0.30, irisY - ir * 0.28, ir * 0.16, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = 'rgba(255, 252, 246, 0.35)';
  ctx.beginPath();
  ctx.arc(irisX - ir * 0.26, irisY + ir * 0.30, ir * 0.08, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();

  // Crisp upper eyelash / lid liner (slightly thicker toward outer corner)
  ctx.save();
  ctx.strokeStyle = 'rgba(24, 17, 14, 0.86)';
  ctx.lineWidth = Math.max(1.8, ey * 0.28);
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(cx - innerSign * ex * 1.03, cy + ey * 0.04);
  ctx.bezierCurveTo(
    cx - innerSign * ex * 0.48,
    cy - ey * 1.32,
    cx + innerSign * ex * 0.48,
    cy - ey * 1.18,
    cx + innerSign * ex * 0.96,
    cy + ey * 0.18
  );
  ctx.stroke();

  // Subtle lower lash waterline tint
  ctx.strokeStyle = 'rgba(72, 46, 38, 0.34)';
  ctx.lineWidth = Math.max(1.0, ey * 0.14);
  ctx.beginPath();
  ctx.moveTo(cx - innerSign * ex * 0.82, cy + ey * 0.46);
  ctx.bezierCurveTo(
    cx - innerSign * ex * 0.35,
    cy + ey * 1.06,
    cx + innerSign * ex * 0.35,
    cy + ey * 0.98,
    cx + innerSign * ex * 0.84,
    cy + ey * 0.36
  );
  ctx.stroke();

  // Crisp subtle upper eyelid fold crease (soft sculpted depth, never drawn eyeliner)
  ctx.strokeStyle = 'rgba(68, 40, 30, 0.24)';
  ctx.lineWidth = Math.max(1.2, ey * 0.20);
  ctx.beginPath();
  ctx.moveTo(cx - innerSign * ex * 0.96, cy - ey * 0.68);
  ctx.bezierCurveTo(
    cx - innerSign * ex * 0.42,
    cy - ey * 1.98,
    cx + innerSign * ex * 0.42,
    cy - ey * 1.78,
    cx + innerSign * ex * 0.90,
    cy - ey * 0.74
  );
  ctx.stroke();
  ctx.restore();
}

function drawEnhancedBrow(
  ctx: CanvasRenderingContext2D,
  u: number,
  v: number,
  w: number,
  h: number,
  isLeftInTex: boolean,
  baseDark: string,
  baseMid: string,
  rng: () => number
): void {
  const cx = u * w;
  const cy = v * h;
  const bw = w * 0.032;
  const bh = h * 0.0085;
  const innerSign = isLeftInTex ? 1 : -1;

  // Subtle soft density bed beneath individual hairs
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(cx + innerSign * bw * 0.92, cy + bh * 0.45);
  ctx.quadraticCurveTo(cx, cy - bh * 1.25, cx - innerSign * bw * 1.05, cy + bh * 0.52);
  ctx.quadraticCurveTo(cx - innerSign * bw * 0.10, cy - bh * 0.08, cx + innerSign * bw * 0.92, cy + bh * 0.45);
  ctx.closePath();
  ctx.fillStyle = 'rgba(34, 24, 19, 0.22)';
  ctx.fill();

  // Layered directional tapered eyebrow hairs
  const count = 95;
  ctx.lineCap = 'round';
  for (let i = 0; i < count; i++) {
    const t = i / (count - 1); // 0 = inner, 1 = outer tail
    const px = cx + innerSign * (bw * (0.94 - t * 2.02));
    const archY = -Math.sin(t * Math.PI * 0.88) * bh * 0.92 + Math.pow(t, 2.2) * bh * 0.55;
    const thick = (1 - t * 0.62) * bh * 0.92;
    const y0 = cy + archY + (rng() - 0.5) * thick * 0.85;
    const angle = innerSign * (-1.18 + t * 0.72 + (rng() - 0.5) * 0.22);
    const len = (bh * 1.45) * (0.55 + (1 - t * 0.45) * 0.55) * (0.8 + rng() * 0.4);
    ctx.strokeStyle = i % 3 === 0 ? baseMid : baseDark;
    ctx.globalAlpha = 0.26 + rng() * 0.34;
    ctx.lineWidth = Math.max(1.0, (0.9 + rng() * 1.1) * (1 - t * 0.35));
    ctx.beginPath();
    ctx.moveTo(px, y0);
    ctx.lineTo(px - Math.cos(angle) * len, y0 + Math.sin(angle) * len);
    ctx.stroke();
  }
  ctx.restore();
}

function drawEnhancedNoseAndMouth(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  isP1: boolean
): void {
  const cx = w * 0.50;

  // Nose bridge center highlight & sculpted side shadows
  ctx.save();
  const bridgeGrad = ctx.createLinearGradient(cx, h * 0.46, cx, h * 0.578);
  bridgeGrad.addColorStop(0, 'rgba(255, 232, 210, 0.0)');
  bridgeGrad.addColorStop(0.28, 'rgba(255, 236, 218, 0.16)');
  bridgeGrad.addColorStop(0.84, 'rgba(255, 238, 222, 0.26)');
  bridgeGrad.addColorStop(1, 'rgba(255, 238, 222, 0.0)');
  ctx.fillStyle = bridgeGrad;
  ctx.beginPath();
  ctx.ellipse(cx, h * 0.525, w * 0.011, h * 0.056, 0, 0, Math.PI * 2);
  ctx.fill();

  // Soft side planes flanking bridge & gentle nasal root hollow between brows
  radialGlow(ctx, cx, h * 0.466, w * 0.015, h * 0.016, 'rgba(74, 42, 30, 0.16)', 'rgba(74, 42, 30, 0.0)');
  radialGlow(ctx, cx - w * 0.024, h * 0.525, w * 0.017, h * 0.058, 'rgba(78, 44, 31, 0.24)', 'rgba(78, 44, 31, 0.0)');
  radialGlow(ctx, cx + w * 0.024, h * 0.525, w * 0.017, h * 0.058, 'rgba(78, 44, 31, 0.24)', 'rgba(78, 44, 31, 0.0)');

  // Nose tip subtle warmth + underside shadow
  radialGlow(ctx, cx, h * 0.574, w * 0.018, h * 0.011, 'rgba(216, 122, 98, 0.16)', 'rgba(216, 122, 98, 0.0)');
  radialGlow(ctx, cx, h * 0.594, w * 0.028, h * 0.010, 'rgba(54, 30, 22, 0.28)', 'rgba(54, 30, 22, 0.0)');

  // Crisp nostrils & curved outer alae creases
  for (const s of [-1, 1]) {
    const nx = cx + s * w * 0.0122;
    const ny = h * 0.5885;
    ctx.save();
    ctx.translate(nx, ny);
    ctx.rotate(s * 0.30);
    radialGlow(ctx, 0, 0, w * 0.0072, h * 0.0038, 'rgba(34, 18, 14, 0.72)', 'rgba(34, 18, 14, 0.0)');
    ctx.restore();

    ctx.strokeStyle = 'rgba(78, 46, 34, 0.30)';
    ctx.lineWidth = Math.max(1.2, w * 0.0015);
    ctx.beginPath();
    ctx.arc(cx + s * w * 0.018, h * 0.583, w * 0.010, s < 0 ? Math.PI * 0.75 : -Math.PI * 0.25, s < 0 ? Math.PI * 1.45 : Math.PI * 0.25);
    ctx.stroke();
  }

  // Subtle philtrum valley above cupid's bow
  radialGlow(ctx, cx, h * 0.635, w * 0.0065, h * 0.028, 'rgba(72, 42, 32, 0.14)', 'rgba(72, 42, 32, 0.0)');
  for (const s of [-1, 1]) {
    radialGlow(ctx, cx + s * w * 0.0075, h * 0.640, w * 0.0032, h * 0.022, 'rgba(255, 232, 212, 0.14)', 'rgba(255, 232, 212, 0.0)');
  }

  // Sculpted natural lips centered at (0.50, 0.679)
  const my = h * 0.679;
  const mw = w * 0.044;
  const mh = h * 0.0085;

  // Upper lip with cupid's bow
  ctx.beginPath();
  ctx.moveTo(cx - mw, my);
  ctx.bezierCurveTo(cx - mw * 0.55, my - mh * 0.65, cx - mw * 0.24, my - mh * 1.25, cx, my - mh * 0.68);
  ctx.bezierCurveTo(cx + mw * 0.24, my - mh * 1.25, cx + mw * 0.55, my - mh * 0.65, cx + mw, my);
  ctx.quadraticCurveTo(cx, my + mh * 0.20, cx - mw, my);
  ctx.closePath();
  ctx.fillStyle = isP1 ? 'rgba(138, 76, 68, 0.42)' : 'rgba(148, 82, 74, 0.42)';
  ctx.fill();

  // Lower lip fullness with healthy soft central sheen
  ctx.beginPath();
  ctx.moveTo(cx - mw * 0.92, my + mh * 0.05);
  ctx.quadraticCurveTo(cx, my + mh * 0.22, cx + mw * 0.92, my + mh * 0.05);
  ctx.bezierCurveTo(cx + mw * 0.58, my + mh * 1.48, cx - mw * 0.58, my + mh * 1.48, cx - mw * 0.92, my + mh * 0.05);
  ctx.closePath();
  ctx.fillStyle = isP1 ? 'rgba(164, 96, 86, 0.46)' : 'rgba(176, 102, 92, 0.46)';
  ctx.fill();

  radialGlow(ctx, cx, my + mh * 0.65, mw * 0.42, mh * 0.45, 'rgba(255, 212, 198, 0.28)', 'rgba(255, 212, 198, 0.0)');

  // Crisp mouth parting line & subtle corner dimples
  ctx.strokeStyle = 'rgba(54, 28, 24, 0.62)';
  ctx.lineWidth = Math.max(1.4, h * 0.0014);
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(cx - mw * 0.98, my + mh * 0.08);
  ctx.bezierCurveTo(cx - mw * 0.45, my - mh * 0.14, cx - mw * 0.14, my + mh * 0.16, cx, my + mh * 0.10);
  ctx.bezierCurveTo(cx + mw * 0.14, my + mh * 0.16, cx + mw * 0.45, my - mh * 0.14, cx + mw * 0.98, my + mh * 0.08);
  ctx.stroke();

  for (const s of [-1, 1]) {
    radialGlow(ctx, cx + s * mw * 1.00, my + mh * 0.12, w * 0.0065, h * 0.0045, 'rgba(48, 26, 22, 0.34)', 'rgba(48, 26, 22, 0.0)');
  }

  // Soft chin shadow directly below lower lip
  radialGlow(ctx, cx, my + mh * 2.15, mw * 0.56, mh * 0.85, 'rgba(62, 36, 28, 0.20)', 'rgba(62, 36, 28, 0.0)');
  ctx.restore();
}

function drawNaturalHairAndHairline(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  isP1: boolean,
  rng: () => number
): void {
  // Richer organic cropped-hair strand micro-texture across the full hair cap (v = 0..0.352)
  ctx.save();
  const strandCount = 1900;
  ctx.lineCap = 'round';
  for (let i = 0; i < strandCount; i++) {
    const x = rng() * w;
    const y0 = rng() * h * 0.325;
    const len = h * (0.018 + rng() * 0.055);
    const tone = rng();
    ctx.strokeStyle =
      tone > 0.54
        ? isP1 ? 'rgba(76, 62, 54, 0.16)' : 'rgba(104, 76, 56, 0.18)'
        : tone > 0.25
        ? 'rgba(12, 9, 8, 0.18)'
        : isP1 ? 'rgba(48, 38, 33, 0.15)' : 'rgba(66, 48, 36, 0.15)';
    ctx.lineWidth = 0.7 + rng() * 1.4;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x + (rng() - 0.5) * 12, Math.min(h * 0.356, y0 + len));
    ctx.stroke();
  }

  // Soft natural hairline feather across forehead AND temples (breaks up flat painted-cap edge)
  const hairV = isP1 ? 0.352 : 0.348;
  const bandGrad = ctx.createLinearGradient(0, h * (hairV - 0.024), 0, h * (hairV + 0.024));
  bandGrad.addColorStop(0, isP1 ? 'rgba(22, 18, 16, 0.34)' : 'rgba(36, 26, 20, 0.28)');
  bandGrad.addColorStop(0.45, isP1 ? 'rgba(26, 20, 18, 0.16)' : 'rgba(42, 30, 22, 0.14)');
  bandGrad.addColorStop(0.78, isP1 ? 'rgba(26, 20, 18, 0.05)' : 'rgba(42, 30, 22, 0.04)');
  bandGrad.addColorStop(1, 'rgba(36, 26, 20, 0.0)');
  ctx.fillStyle = bandGrad;
  ctx.fillRect(w * 0.22, h * (hairV - 0.024), w * 0.56, h * 0.048);

  // Subtle scalp/skin peek-through micro-stipple right along the lower hairline edge to soften the baked cap border
  const skinEdgeCol = isP1 ? 'rgba(182, 130, 102, 0.20)' : 'rgba(202, 148, 118, 0.22)';
  for (let i = 0; i < 480; i++) {
    const t = rng();
    const x = w * (0.24 + t * 0.52);
    const centerDist = Math.abs(t - 0.5) * 2;
    const edgeLift = Math.pow(centerDist, 2.0) * h * 0.012;
    const y0 = h * (hairV - 0.014) + edgeLift + rng() * h * 0.015;
    const len = h * (0.005 + rng() * 0.009);
    ctx.strokeStyle = skinEdgeCol;
    ctx.lineWidth = 0.8 + rng() * 1.1;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x + (rng() - 0.5) * 4, y0 - len);
    ctx.stroke();
  }

  // Irregular fine baby-hair & temple taper wisps softening the hairline border naturally
  for (let i = 0; i < 720; i++) {
    const t = rng();
    const x = w * (0.24 + t * 0.52);
    const centerDist = Math.abs(t - 0.5) * 2;
    const edgeLift = Math.pow(centerDist, 2.0) * h * 0.012;
    const y0 = h * (hairV - 0.018) + edgeLift + (rng() - 0.35) * h * 0.012;
    const len = h * (0.006 + rng() * 0.014);
    const tilt = (t - 0.5) * 12 + (rng() - 0.5) * 6;
    ctx.strokeStyle =
      i % 4 === 0
        ? isP1 ? 'rgba(60, 48, 42, 0.18)' : 'rgba(78, 58, 44, 0.16)'
        : isP1 ? 'rgba(24, 18, 16, 0.24)' : 'rgba(40, 28, 21, 0.20)';
    ctx.lineWidth = 0.65 + rng() * 0.95;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x + tilt, y0 + len);
    ctx.stroke();
  }
  ctx.restore();
}

function drawGroomedBeardP1(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  rng: () => number
): void {
  const cx = w * 0.50;
  const my = h * 0.679;

  ctx.save();
  // Subtle cohesive mustache bed hugging the upper lip border
  radialGlow(ctx, cx - w * 0.024, my - h * 0.016, w * 0.034, h * 0.012, 'rgba(36, 25, 20, 0.24)', 'rgba(36, 25, 20, 0.0)');
  radialGlow(ctx, cx + w * 0.024, my - h * 0.016, w * 0.034, h * 0.012, 'rgba(36, 25, 20, 0.24)', 'rgba(36, 25, 20, 0.0)');

  // Fine outward-swept mustache hairs (follows natural lip contour)
  for (let i = 0; i < 420; i++) {
    const side = rng() < 0.5 ? -1 : 1;
    const t = rng(); // 0 center, 1 corner
    const x = cx + side * (w * 0.002 + t * w * 0.056);
    const yTop = my - h * (0.025 - t * 0.007) + (rng() - 0.5) * h * 0.008;
    const len = h * (0.008 + rng() * 0.007);
    ctx.strokeStyle = i % 3 === 0 ? 'rgba(56, 42, 34, 0.18)' : 'rgba(28, 21, 18, 0.22)';
    ctx.lineWidth = 0.75 + rng() * 0.85;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x, yTop);
    ctx.lineTo(x + side * (5.5 + t * 8.0), yTop + len * 0.75);
    ctx.stroke();
  }

  // Soft fine short-stubble beard texture across jaw, chin & cheeks
  for (let i = 0; i < 2400; i++) {
    const u = 0.25 + rng() * 0.50;
    const v = 0.59 + rng() * 0.27;
    const du = u - 0.50;
    const adu = Math.abs(du);

    const cheekLineV = 0.618 + Math.max(0, adu - 0.06) * 0.44;
    if (v < cheekLineV) continue;
    if (adu < 0.052 && v > 0.664 && v < 0.692) continue;
    const normDist = Math.hypot(du / 0.23, (v - 0.755) / 0.145);
    if (normDist > 1.0) continue;

    const fade = Math.max(0, 1 - normDist * normDist);
    const x = u * w;
    const y = v * h;
    const len = h * (0.007 + rng() * 0.008);
    const drift = du * -8 + (rng() - 0.5) * 4.5;
    ctx.strokeStyle = i % 4 === 0 ? 'rgba(58, 42, 34, 0.17)' : 'rgba(26, 19, 16, 0.22)';
    ctx.globalAlpha = fade * (0.28 + rng() * 0.36);
    ctx.lineWidth = 0.75 + rng() * 0.95;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + drift, y + len);
    ctx.stroke();
  }
  ctx.restore();
}

function createFaceDetailNormalMap(isP1: boolean, maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const hMap = new Float32Array(size * size);
  const rng = mulberry32(isP1 ? 29017 : 14039);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const du = u - 0.5;
      const adu = Math.abs(du);
      let h = 0.0;

      // Organic cropped-hair strand micro-relief on scalp (multi-frequency directional strands, zero corduroy)
      if (v < 0.365) {
        const edgeFade = v < 0.33 ? 1.0 : Math.max(0, (0.365 - v) / 0.035);
        h +=
          (Math.sin(u * 211.0 + v * 28.0) * 0.08 +
            Math.sin(u * 509.0 - v * 17.0) * 0.055 +
            (rng() - 0.5) * 0.16) *
          edgeFade;
      } else {
        // Subtle organic skin pore micro-relief
        h += (rng() - 0.5) * 0.058;
        if (v > 0.48 && v < 0.64 && adu > 0.05 && adu < 0.20) {
          h += (rng() - 0.5) * 0.048;
        }
      }

      // Eyebrow subtle raised hair ridge
      const browDistL = Math.hypot((u - 0.444) / 0.032, (v - 0.442) / 0.0085);
      const browDistR = Math.hypot((u - 0.556) / 0.032, (v - 0.442) / 0.0085);
      const browM = Math.max(0, 1 - Math.min(browDistL, browDistR));
      if (browM > 0) h += browM * (0.20 + (rng() - 0.5) * 0.08);

      // Soft upper eyelid creases (subtle recessed groove)
      const lidL = Math.hypot((u - 0.445) / 0.023, (v - 0.467) / 0.0028);
      const lidR = Math.hypot((u - 0.557) / 0.023, (v - 0.467) / 0.0028);
      const lidM = Math.max(0, 1 - Math.min(lidL, lidR));
      h -= lidM * 0.22;

      // Subtle sculpted nose bridge & nostrils
      const noseRidge = Math.exp(-0.5 * Math.pow(du / 0.015, 2)) * Math.exp(-0.5 * Math.pow((v - 0.535) / 0.052, 2));
      h += noseRidge * 0.22;
      const nL = Math.hypot((u - 0.488) / 0.008, (v - 0.5885) / 0.005);
      const nR = Math.hypot((u - 0.511) / 0.008, (v - 0.5885) / 0.005);
      h -= Math.max(0, 1 - Math.min(nL, nR)) * 0.42;

      // Subtle lip pillow fullness & parting crease
      const lipEnv = Math.exp(-0.5 * Math.pow(du / 0.036, 2));
      h += lipEnv * Math.exp(-0.5 * Math.pow((v - 0.684) / 0.006, 2)) * 0.22;
      h -= lipEnv * Math.exp(-0.5 * Math.pow((v - 0.679) / 0.002, 2)) * 0.30;

      // P1 fine organic beard micro-stubble texture
      if (isP1 && v > 0.61 && v < 0.87 && adu < 0.22) {
        const bDist = Math.hypot(du / 0.22, (v - 0.75) / 0.14);
        if (bDist < 1) {
          h += (1 - bDist) * ((rng() - 0.5) * 0.16);
        }
      }

      hMap[y * size + x] = h;
    }
  }

  const strength = 2.15;
  for (let y = 0; y < size; y++) {
    const y0 = Math.max(0, y - 1);
    const y1 = Math.min(size - 1, y + 1);
    for (let x = 0; x < size; x++) {
      const x0 = Math.max(0, x - 1);
      const x1 = Math.min(size - 1, x + 1);
      const dx = (hMap[y * size + x1] - hMap[y * size + x0]) * strength;
      const dy = (hMap[y1 * size + x] - hMap[y0 * size + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1);
      const idx = (y * size + x) * 4;
      d[idx] = clampByte((-dx * invLen * 0.5 + 0.5) * 255);
      d[idx + 1] = clampByte((-dy * invLen * 0.5 + 0.5) * 255);
      d[idx + 2] = clampByte((invLen * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

export function buildEnhancedFacePack(
  srcAlbedo: THREE.Texture,
  srcRough: THREE.Texture,
  playerIndex: 0 | 1,
  maxAniso = 8
): EnhancedFacePack | null {
  if (typeof document === 'undefined') return null;
  const imgA = srcAlbedo.image as { width?: number; height?: number } | undefined;
  const w = imgA?.width || 1536;
  const h = imgA?.height || 1536;
  if (!imgA || !imgA.width || imgA.width <= 4) return null;

  const isP1 = playerIndex === 1;
  const rng = mulberry32(isP1 ? 99123 : 44517);

  // 1. Enhanced Albedo Canvas (exact 1:1 UV lock over original 1536x1536 face texture)
  const aCanvas = document.createElement('canvas');
  aCanvas.width = w;
  aCanvas.height = h;
  const ctx = aCanvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(srcAlbedo.image as CanvasImageSource, 0, 0, w, h);

  // Natural facial skin-zone tonal variation (subtle rosy warmth on cheeks, cool contour on temples/jaw)
  radialGlow(ctx, w * 0.355, h * 0.545, w * 0.088, h * 0.068, 'rgba(196, 98, 86, 0.14)', 'rgba(196, 98, 86, 0.0)');
  radialGlow(ctx, w * 0.645, h * 0.545, w * 0.088, h * 0.068, 'rgba(196, 98, 86, 0.14)', 'rgba(196, 98, 86, 0.0)');
  radialGlow(ctx, w * 0.50, h * 0.395, w * 0.145, h * 0.036, 'rgba(255, 232, 212, 0.12)', 'rgba(255, 232, 212, 0.0)');
  // Slight golden-cool contour at temples & under cheekbones
  radialGlow(ctx, w * 0.255, h * 0.455, w * 0.072, h * 0.095, 'rgba(82, 54, 42, 0.12)', 'rgba(82, 54, 42, 0.0)');
  radialGlow(ctx, w * 0.745, h * 0.455, w * 0.072, h * 0.095, 'rgba(82, 54, 42, 0.12)', 'rgba(82, 54, 42, 0.0)');
  radialGlow(ctx, w * 0.33, h * 0.61, w * 0.090, h * 0.042, 'rgba(72, 46, 36, 0.11)', 'rgba(72, 46, 36, 0.0)');
  radialGlow(ctx, w * 0.67, h * 0.61, w * 0.090, h * 0.042, 'rgba(72, 46, 36, 0.11)', 'rgba(72, 46, 36, 0.0)');

  // Delicate hairline taper & hair strand definition
  drawNaturalHairAndHairline(ctx, w, h, isP1, rng);

  // Groomed beard & mustache strokes for P1 (clean, crisp athletic short beard)
  if (isP1) {
    drawGroomedBeardP1(ctx, w, h, rng);
  }

  // Sculpted nose bridge, nostrils, philtrum & detailed lips
  drawEnhancedNoseAndMouth(ctx, w, h, isP1);

  // High-definition eyebrows
  const browDark = isP1 ? '#1A1310' : '#261A14';
  const browMid = isP1 ? '#2F221C' : '#3E2B21';
  drawEnhancedBrow(ctx, 0.444, 0.442, w, h, true, browDark, browMid, rng);
  drawEnhancedBrow(ctx, 0.556, 0.442, w, h, false, browDark, browMid, rng);

  // Crisp realistic eyes with limbal ring, radial iris fibers, lash line, lid crease & catchlight
  const irisDark = isP1 ? '#231611' : '#2A1B14';
  const irisMid = isP1 ? '#4B2E1E' : '#5E3E26';
  const irisWarm = isP1 ? '#70492E' : '#8A633C';
  drawEnhancedEye(ctx, 0.445, 0.481, w, h, true, irisDark, irisMid, irisWarm);
  drawEnhancedEye(ctx, 0.557, 0.480, w, h, false, irisDark, irisMid, irisWarm);

  const albedo = new THREE.CanvasTexture(aCanvas);
  albedo.colorSpace = THREE.SRGBColorSpace;
  albedo.flipY = false;
  albedo.wrapS = THREE.ClampToEdgeWrapping;
  albedo.wrapT = THREE.ClampToEdgeWrapping;
  albedo.minFilter = THREE.LinearMipmapLinearFilter;
  albedo.magFilter = THREE.LinearFilter;
  albedo.generateMipmaps = true;
  albedo.anisotropy = Math.min(8, maxAniso);
  albedo.needsUpdate = true;

  // 2. Enhanced PBR Roughness Canvas (glossy eyes, satin lips/T-zone, velvety cheeks, dry matte hair/beard)
  const rCanvas = document.createElement('canvas');
  rCanvas.width = 512;
  rCanvas.height = 512;
  const rCtx = rCanvas.getContext('2d')!;
  const imgR = srcRough.image as { width?: number } | undefined;
  if (imgR && imgR.width && imgR.width > 4) {
    rCtx.drawImage(srcRough.image as CanvasImageSource, 0, 0, 512, 512);
  } else {
    rCtx.fillStyle = '#ADADAD';
    rCtx.fillRect(0, 0, 512, 512);
  }
  // Subtle natural T-zone sheen (forehead center + nose bridge)
  radialGlow(rCtx, 256, 206, 56, 24, 'rgba(116, 116, 116, 0.55)', 'rgba(116, 116, 116, 0.0)');
  radialGlow(rCtx, 256, 276, 14, 34, 'rgba(110, 110, 110, 0.60)', 'rgba(110, 110, 110, 0.0)');
  // Subtle satin moisture on lips
  radialGlow(rCtx, 256, 348, 25, 8, 'rgba(104, 104, 104, 0.72)', 'rgba(104, 104, 104, 0.0)');
  // Crisp matte brows
  radialGlow(rCtx, 227, 226, 18, 5, 'rgba(218, 218, 218, 0.70)', 'rgba(218, 218, 218, 0.0)');
  radialGlow(rCtx, 285, 226, 18, 5, 'rgba(218, 218, 218, 0.70)', 'rgba(218, 218, 218, 0.0)');
  // Subtle strand-scale roughness breakup across hair cap so hair catches soft natural sheen
  const hairRoughRng = mulberry32(isP1 ? 77101 : 33209);
  rCtx.save();
  for (let i = 0; i < 420; i++) {
    const hx = hairRoughRng() * 512;
    const hy = hairRoughRng() * 178;
    const hLen = 10 + hairRoughRng() * 24;
    const vCol = hairRoughRng() > 0.5 ? 204 : 236;
    rCtx.strokeStyle = `rgba(${vCol}, ${vCol}, ${vCol}, 0.28)`;
    rCtx.lineWidth = 0.8 + hairRoughRng() * 1.1;
    rCtx.beginPath();
    rCtx.moveTo(hx, hy);
    rCtx.lineTo(hx + (hairRoughRng() - 0.5) * 5, Math.min(184, hy + hLen));
    rCtx.stroke();
  }
  rCtx.restore();
  // Ensure glossy wet eye openings stay shiny for softbox catchlights
  for (const [eu, ev] of [
    [0.445, 0.481],
    [0.557, 0.480],
  ]) {
    radialGlow(rCtx, eu * 512, ev * 512, 11, 4.2, 'rgba(20, 20, 20, 0.96)', 'rgba(20, 20, 20, 0.0)');
  }

  const roughness = new THREE.CanvasTexture(rCanvas);
  roughness.flipY = false;
  roughness.wrapS = THREE.ClampToEdgeWrapping;
  roughness.wrapT = THREE.ClampToEdgeWrapping;
  roughness.minFilter = THREE.LinearMipmapLinearFilter;
  roughness.magFilter = THREE.LinearFilter;
  roughness.generateMipmaps = true;
  roughness.anisotropy = Math.min(8, maxAniso);
  roughness.needsUpdate = true;

  // 3. Dedicated Face Micro-Relief Normal Map
  const normal = createFaceDetailNormalMap(isP1, maxAniso);

  return { albedo, roughness, normal };
}
