import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAT_PANEL_CONFIG,
  evaluateMatPanelAtXZ,
  evaluateStudioVignette,
} from '../src/grapple3d/matShaderMath';

test('2m x 1m competition mat panels follow staggered brick-bond tiling across positive and negative XZ', () => {
  // Center panel around (0, 0) spans x in [-0.5, 1.5), z in [-0.5, 0.5)
  const center = evaluateMatPanelAtXZ(0.0, 0.0);
  assert.equal(center.tileCol, 0);
  assert.equal(center.tileRow, 0);
  assert.equal(center.seamCrease, 0);

  // Moving +2.0m along X crosses exactly one full panel width
  const nextX = evaluateMatPanelAtXZ(2.0, 0.0);
  assert.equal(nextX.tileCol, center.tileCol + 1);
  assert.equal(nextX.tileRow, center.tileRow);

  // Moving +1.0m along Z moves to row 1, which is brick-bond staggered by 1.0m along X
  const row1Left = evaluateMatPanelAtXZ(0.4, 1.0);
  const row1Right = evaluateMatPanelAtXZ(0.6, 1.0);
  assert.equal(row1Left.tileRow, 1);
  assert.equal(row1Right.tileRow, 1);
  assert.notEqual(row1Left.tileCol, row1Right.tileCol, 'Row 1 must have a staggered X seam at x = 0.5m');

  // Negative row (-1) also has odd parity stagger at x = 0.5m
  const rowNeg1Left = evaluateMatPanelAtXZ(0.4, -1.0);
  const rowNeg1Right = evaluateMatPanelAtXZ(0.6, -1.0);
  assert.equal(rowNeg1Left.tileRow, -1);
  assert.notEqual(rowNeg1Left.tileCol, rowNeg1Right.tileCol, 'Row -1 must preserve brick-bond stagger');
});

test('recessed seams (~8mm wide) and analytical normal bevels behave physically on both sides of borders', () => {
  // Z seam sits at z = 0.5m (where localZ = 0 / 1)
  const insideGroove = evaluateMatPanelAtXZ(0.2, 0.501);
  assert.ok(insideGroove.seamCrease > 0.75, `Expected strong groove crease at 1mm from seam, got ${insideGroove.seamCrease}`);

  // 8mm from seam center lies on the rounded bevel lip (distZ = 0.008m, between 0.002 and 0.016)
  const lipPlus = evaluateMatPanelAtXZ(0.2, 0.508);
  const lipMinus = evaluateMatPanelAtXZ(0.2, 0.492);
  assert.ok(lipPlus.bevelXZ[1] < -0.15, `Positive side of Z seam should tilt toward -Z, got ${lipPlus.bevelXZ[1]}`);
  assert.ok(lipMinus.bevelXZ[1] > 0.15, `Negative side of Z seam should tilt toward +Z, got ${lipMinus.bevelXZ[1]}`);
  assert.ok(Math.abs(lipPlus.bevelXZ[1] + lipMinus.bevelXZ[1]) < 1e-6, 'Bevel normals must be symmetric across seam');

  // X seam on row 0 sits at x = 1.5m
  const xLipPlus = evaluateMatPanelAtXZ(1.508, 0.0);
  const xLipMinus = evaluateMatPanelAtXZ(1.492, 0.0);
  assert.ok(xLipPlus.bevelXZ[0] < -0.15, 'Positive side of X seam should tilt toward -X');
  assert.ok(xLipMinus.bevelXZ[0] > 0.15, 'Negative side of X seam should tilt toward +X');

  // Well inside tile interior: zero crease and zero bevel tilt
  const interior = evaluateMatPanelAtXZ(0.4, 0.0);
  assert.equal(interior.seamCrease, 0);
  assert.equal(interior.bevelXZ[0], 0);
  assert.equal(interior.bevelXZ[1], 0);
});

test('per-tile hash variation stays within ±2.2% and varies across neighboring panels', () => {
  const seenAlbedo = new Set<number>();
  const seenRough = new Set<number>();

  for (let row = -5; row <= 5; row++) {
    for (let col = -5; col <= 5; col++) {
      const wx = col * 2.0 + 0.1;
      const wz = row * 1.0 + 0.1;
      const sample = evaluateMatPanelAtXZ(wx, wz);

      assert.ok(
        Math.abs(sample.albedoScale - 1.0) <= MAT_PANEL_CONFIG.albedoVariance + 1e-9,
        `Albedo variance out of bounds: ${sample.albedoScale}`
      );
      assert.ok(
        Math.abs(sample.roughnessDelta) <= MAT_PANEL_CONFIG.roughnessVariance + 1e-9,
        `Roughness variance out of bounds: ${sample.roughnessDelta}`
      );

      seenAlbedo.add(Number(sample.albedoScale.toFixed(6)));
      seenRough.add(Number(sample.roughnessDelta.toFixed(6)));
    }
  }

  assert.ok(seenAlbedo.size > 80, 'Adjacent tiles should produce varied albedo values');
  assert.ok(seenRough.size > 80, 'Adjacent tiles should produce varied roughness deltas');

  // Same tile sampled at two interior points yields identical tile hash values
  const a = evaluateMatPanelAtXZ(0.1, 0.1);
  const b = evaluateMatPanelAtXZ(0.9, -0.2);
  assert.equal(a.albedoScale, b.albedoScale);
  assert.equal(a.roughnessDelta, b.roughnessDelta);
});

test('radial studio vignette preserves center brightness, darkens outer perimeter, and protects logo legibility', () => {
  // Active grappling center stays at 1.0 brightness
  assert.equal(evaluateStudioVignette(0.2, -0.1, 0.2, -0.1, true, 0), 1.0);
  assert.equal(evaluateStudioVignette(1.2, 0.0, 0.0, 0.0, true, 0), 1.0);

  // Mid outer safety zone (~3.35m) gently darkens while protecting Grappling Lab wordmark ink
  const midMat = evaluateStudioVignette(3.35, 0.0, 0.0, 0.0, true, 0.0);
  const midInk = evaluateStudioVignette(3.35, 0.0, 0.0, 0.0, true, 1.0);
  assert.ok(midMat < 0.90 && midMat > 0.65, `Expected gentle mid-ring vignette, got ${midMat}`);
  assert.ok(midInk > midMat, 'Printed logo ink should retain extra clarity inside vignette');

  // Far outer perimeter smoothly approaches deep studio charcoal floor
  const farDark = evaluateStudioVignette(6.2, 0.0, 0.0, 0.0, true, 0.0);
  const farLight = evaluateStudioVignette(6.2, 0.0, 0.0, 0.0, false, 0.0);
  assert.equal(farDark, MAT_PANEL_CONFIG.vignetteFloorDark);
  assert.equal(farLight, MAT_PANEL_CONFIG.vignetteFloorLight);
  assert.ok(farDark < farLight, 'Dark theme vignette should frame deeper than light theme');
});
