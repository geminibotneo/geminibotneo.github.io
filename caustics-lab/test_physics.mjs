// Unit tests for Caustics Optical Bench physics engine
import assert from 'node:assert/strict';
import { cauchyIndex, fresnelSnell, reflect, traceScene, createPresets } from './physics.js';

// 1. Snell's law & Fresnel energy conservation
{
  // Normal pointing UP (0, -1), incoming ray at 35 deg from normal
  const theta1 = (35 * Math.PI) / 180;
  const dx = Math.sin(theta1);
  const dy = Math.cos(theta1);
  const res = fresnelSnell(dx, dy, 0, -1, 1.0, 1.5);
  assert.equal(res.tir, false);
  assert.ok(Math.abs(res.R + res.T - 1.0) < 1e-12, 'Fresnel R + T must equal 1');
  const sinT = Math.abs(res.tx); // normal is (0, -1)
  const expectedSinT = Math.sin(theta1) / 1.5;
  assert.ok(Math.abs(sinT - expectedSinT) < 1e-12, `Snell mismatch: ${sinT} vs ${expectedSinT}`);

  // Total internal reflection check: glass -> air above critical angle (~41.81 deg)
  const thetaCrit = (50 * Math.PI) / 180;
  const tir = fresnelSnell(Math.sin(thetaCrit), Math.cos(thetaCrit), 0, -1, 1.5, 1.0);
  assert.equal(tir.tir, true);
  assert.equal(tir.R, 1.0);
  assert.equal(tir.T, 0.0);
  console.log('[PASS] Snell law, Fresnel R+T=1, and TIR verified to 1e-12');
}

// 2. Exact Descartes Rainbow Angle (42.03 deg for n = 1.333 water)
{
  const presets = createPresets();
  const raindrop = presets.raindrop;
  // Trace exact monochrome water n=1.333 at top half of droplet
  raindrop.light = { type: 'beam', x: 100, y: 310 - 85, angle: 0, beamWidth: 168 };
  const out = traceScene(raindrop, { rayCount: 400, dispersion: 0.0, monochrome: true, maxBounces: 4 });
  const maxDeg = Math.max(...out.stats.rainbowAngles.map((a) => a.deg));
  // Theoretical Descartes primary rainbow angle for n = 1.333:
  // b* = sqrt((4 - n^2)/3), theta_i = asin(b*), theta_r = asin(b*/n), D = 4*theta_r - 2*theta_i
  const n = 1.333;
  const bStar = Math.sqrt((4 - n * n) / 3);
  const ti = Math.asin(bStar);
  const tr = Math.asin(bStar / n);
  const expectedDeg = ((4 * tr - 2 * ti) * 180) / Math.PI;
  assert.ok(Math.abs(maxDeg - expectedDeg) < 0.08, `Rainbow angle ${maxDeg.toFixed(3)} vs theoretical ${expectedDeg.toFixed(3)}`);
  console.log(`[PASS] Descartes primary rainbow angle: simulated ${maxDeg.toFixed(3)}° vs exact ${expectedDeg.toFixed(3)}°`);
}

// 3. Elliptical Whispering Gallery exact Focus-to-Focus convergence
{
  const presets = createPresets();
  const wh = presets.whispering;
  const el = wh.elements[0];
  const c = Math.sqrt(el.rx * el.rx - el.ry * el.ry);
  const f1 = { x: el.x - c, y: el.y };
  const f2 = { x: el.x + c, y: el.y };
  wh.light = { type: 'point', x: f1.x, y: f1.y, angle: 0, spread: Math.PI * 2 };
  const out = traceScene(wh, { rayCount: 60, dispersion: 0, monochrome: true, maxBounces: 1 });
  const segs = out.segmentsBySpec[0];
  let maxDistToF2 = 0;
  let bounce1Count = 0;
  for (let i = 0; i < segs.length; i += 6) {
    const [x1, y1, x2, y2, , bounce] = segs.slice(i, i + 6);
    if (bounce === 1) {
      // Distance from f2 to line segment (x1,y1)->(x2,y2)
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      const dist = Math.abs((f2.x - x1) * dy - (f2.y - y1) * dx) / len;
      if (dist > maxDistToF2) maxDistToF2 = dist;
      bounce1Count++;
    }
  }
  assert.equal(bounce1Count, 60);
  assert.ok(maxDistToF2 < 1e-8, `Focus-to-focus error too large: ${maxDistToF2}`);
  console.log(`[PASS] Elliptical Whispering Gallery focus-to-focus error: ${maxDistToF2.toExponential(2)} px`);
}

// 4. Coffee Cup Nephroid & Sunlit Pool Floor smoke + envelope check
{
  const presets = createPresets();
  const coffeeOut = traceScene(presets.coffee, { rayCount: 160, dispersion: 0.3, maxBounces: 3 });
  assert.ok(coffeeOut.envelopePoints.length > 0, 'Coffee cup should produce caustic envelope polylines');

  const poolOut = traceScene(presets.pool, { rayCount: 220, dispersion: 0.8, maxBounces: 2, time: 0.5 });
  assert.ok(poolOut.stats.floorPeakGain > 2.2, `Pool caustic should concentrate sunlight (>2.2x), got ${poolOut.stats.floorPeakGain.toFixed(2)}x`);
  console.log(`[PASS] Coffee envelope polylines: ${coffeeOut.envelopePoints.length}, Pool caustic peak focus gain: ${poolOut.stats.floorPeakGain.toFixed(2)}x`);
}

// 5. Cauchy dispersion monotonicity (violet > red)
{
  const nRed = cauchyIndex(1.52, 650, 1.0, 0.03);
  const nViolet = cauchyIndex(1.52, 435, 1.0, 0.03);
  assert.ok(nViolet > nRed, 'Violet must have higher refractive index than red');
  console.log(`[PASS] Cauchy dispersion: n(650nm)=${nRed.toFixed(4)} < n(435nm)=${nViolet.toFixed(4)}`);
}
