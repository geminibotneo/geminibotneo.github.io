/**
 * Solari 1966 — High-Craft Canvas 2D Split-Flap Renderer
 *
 * Pre-renders crisp HiDPI flap sprites for every character/color on the 51-flap drum,
 * then composites 132 mechanical cells per frame (< 0.6 ms) with realistic overhead lighting,
 * hinge pins, cast shadows during gravity drops, and grazing PVC specular highlights.
 */

import { FLAP_RING, RING_LEN, COLOR_FLAPS, evaluateFlapKinematics } from './drum.js';

export const THEMES = Object.freeze({
  charcoal: {
    name: 'Classic Charcoal',
    housingTop: '#1b1d22',
    housingBottom: '#101114',
    housingBorder: '#2e3138',
    wellBg: '#060709',
    wellBevelTop: '#030304',
    wellBevelBottom: '#262930',
    flapTopA: '#23262c',
    flapTopB: '#1c1e23',
    flapBotA: '#17191e',
    flapBotB: '#1d2026',
    flapBorder: 'rgba(255,255,255,0.055)',
    glyph: '#f4efe2',
    hingeMetal: '#5a606c',
    seamBg: '#040507',
    accentLed: '#f59e0b',
  },
  aluminum: {
    name: 'Brushed Aluminum',
    housingTop: '#d2d5da',
    housingBottom: '#aeb3bc',
    housingBorder: '#e6e8ec',
    wellBg: '#121418',
    wellBevelTop: '#7f858f',
    wellBevelBottom: '#ebedf0',
    flapTopA: '#272b33',
    flapTopB: '#1f2229',
    flapBotA: '#1a1d23',
    flapBotB: '#22262e',
    flapBorder: 'rgba(255,255,255,0.07)',
    glyph: '#ffffff',
    hingeMetal: '#8d94a0',
    seamBg: '#090a0d',
    accentLed: '#ea580c',
  },
  espresso: {
    name: 'Milano Espresso',
    housingTop: '#2c1f18',
    housingBottom: '#19110d',
    housingBorder: '#6e5234',
    wellBg: '#0a0705',
    wellBevelTop: '#060403',
    wellBevelBottom: '#433022',
    flapTopA: '#261d19',
    flapTopB: '#1e1613',
    flapBotA: '#18120f',
    flapBotB: '#211915',
    flapBorder: 'rgba(245,214,162,0.08)',
    glyph: '#f7ebd1',
    hingeMetal: '#a6824c',
    seamBg: '#070504',
    accentLed: '#fbbf24',
  },
});

export class SolariRenderer {
  constructor(canvas, board) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.board = board;
    this.themeKey = 'charcoal';

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.layout = null;
    this.sprites = null; // Offscreen cached sprites [RING_LEN]
  }

  setTheme(themeKey) {
    if (!THEMES[themeKey]) return;
    this.themeKey = themeKey;
    this._rebuildSprites();
  }

  /**
   * Recompute pixel geometry to fit container width crisply at integer coordinates.
   */
  resize(containerWidth) {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(320, Math.floor(containerWidth));

    const padX = Math.max(12, Math.round(cssW * 0.022));
    const padY = Math.max(14, Math.round(cssW * 0.024));
    const gapX = Math.max(3, Math.round(cssW * 0.0055));
    const gapY = Math.max(6, Math.round(cssW * 0.011));

    const usableW = cssW - padX * 2 - gapX * (this.board.cols - 1);
    const cellW = Math.max(12, Math.floor(usableW / this.board.cols));
    const cellH = Math.round(cellW * 1.48);

    // Re-center horizontally for crisp integer alignment
    const gridW = cellW * this.board.cols + gapX * (this.board.cols - 1);
    const offsetX = Math.floor((cssW - gridW) / 2);
    const gridH = cellH * this.board.rows + gapY * (this.board.rows - 1);
    const cssH = gridH + padY * 2;

    this.layout = {
      cssW,
      cssH,
      padX: offsetX,
      padY,
      gapX,
      gapY,
      cellW,
      cellH,
      halfH: Math.floor(cellH / 2),
      radius: Math.max(2, Math.round(cellW * 0.11)),
    };

    this.canvas.width = Math.round(cssW * this.dpr);
    this.canvas.height = Math.round(cssH * this.dpr);
    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;

    this._rebuildSprites();
  }

  /**
   * Hit-test CSS pointer coordinates -> { r, c } or null.
   */
  hitTest(cssX, cssY) {
    const L = this.layout;
    if (!L) return null;
    const relX = cssX - L.padX;
    const relY = cssY - L.padY;
    if (relX < 0 || relY < 0) return null;

    const strideX = L.cellW + L.gapX;
    const strideY = L.cellH + L.gapY;
    const c = Math.floor(relX / strideX);
    const r = Math.floor(relY / strideY);
    if (c < 0 || c >= this.board.cols || r < 0 || r >= this.board.rows) return null;

    const inCellX = relX - c * strideX;
    const inCellY = relY - r * strideY;
    if (inCellX > L.cellW || inCellY > L.cellH) return null;
    return { r, c };
  }

  /**
   * Build offscreen HiDPI sprite cache for all 51 flaps on the physical drum.
   */
  _rebuildSprites() {
    const L = this.layout;
    if (!L) return;
    const theme = THEMES[this.themeKey];
    const sw = Math.max(1, Math.round(L.cellW * this.dpr));
    const sh = Math.max(1, Math.round(L.cellH * this.dpr));
    const halfSh = Math.floor(sh / 2);
    const r = L.radius * this.dpr;

    this.sprites = new Array(RING_LEN);

    for (let idx = 0; idx < RING_LEN; idx++) {
      const ch = FLAP_RING[idx];
      const colorFlap = COLOR_FLAPS[ch];

      const off = document.createElement('canvas');
      off.width = sw;
      off.height = sh;
      const g = off.getContext('2d');

      // Clip to rounded PVC card silhouette
      this._roundedRect(g, 0, 0, sw, sh, r);
      g.clip();

      if (colorFlap) {
        // Solid pigmented Solari plastic flap with realistic upper/lower lighting
        g.fillStyle = colorFlap.hex;
        g.fillRect(0, 0, sw, sh);

        // Overhead diffuse top sheen + lower subtle shade
        const topTint = g.createLinearGradient(0, 0, 0, halfSh);
        topTint.addColorStop(0, 'rgba(255,255,255,0.20)');
        topTint.addColorStop(1, 'rgba(0,0,0,0.06)');
        g.fillStyle = topTint;
        g.fillRect(0, 0, sw, halfSh);

        const botTint = g.createLinearGradient(0, halfSh, 0, sh);
        botTint.addColorStop(0, 'rgba(0,0,0,0.14)');
        botTint.addColorStop(1, 'rgba(0,0,0,0.02)');
        g.fillStyle = botTint;
        g.fillRect(0, halfSh, sw, sh - halfSh);
      } else {
        // Matte dark PVC card — upper & lower halves have subtly different reflection angles
        const topGrad = g.createLinearGradient(0, 0, 0, halfSh);
        topGrad.addColorStop(0, theme.flapTopA);
        topGrad.addColorStop(1, theme.flapTopB);
        g.fillStyle = topGrad;
        g.fillRect(0, 0, sw, halfSh);

        const botGrad = g.createLinearGradient(0, halfSh, 0, sh);
        botGrad.addColorStop(0, theme.flapBotA);
        botGrad.addColorStop(1, theme.flapBotB);
        g.fillStyle = botGrad;
        g.fillRect(0, halfSh, sw, sh - halfSh);

        // Crisp condensed airport typography (DIN / Helvetica Condensed / Eurostile feel)
        if (ch !== ' ') {
          const fontSize = Math.round(sh * 0.72);
          g.save();
          g.fillStyle = theme.glyph;
          g.font = `700 ${fontSize}px "DIN Alternate", "Helvetica Neue", "Arial Narrow", "Liberation Sans Narrow", "Inter", system-ui, sans-serif`;
          g.textAlign = 'center';
          g.textBaseline = 'middle';
          // Classic Solari slightly condensed vertical proportion (0.86x width)
          g.translate(sw * 0.5, sh * 0.525);
          g.scale(0.84, 1.0);
          g.fillText(ch, 0, 0);
          g.restore();
        }
      }

      // Subtle inner rim highlight along card edge
      g.strokeStyle = theme.flapBorder;
      g.lineWidth = Math.max(1, this.dpr);
      this._roundedRect(g, 0.5 * this.dpr, 0.5 * this.dpr, sw - this.dpr, sh - this.dpr, r);
      g.stroke();

      // Mechanical side hinge notches at center split
      const notchW = Math.max(2, Math.round(sw * 0.085));
      const notchH = Math.max(4, Math.round(sh * 0.11));
      g.fillStyle = theme.seamBg;
      g.fillRect(0, halfSh - notchH / 2, notchW, notchH);
      g.fillRect(sw - notchW, halfSh - notchH / 2, notchW, notchH);

      // Brushed metal hinge pins inset inside notches
      const pinW = Math.max(1.5, notchW * 0.55);
      const pinH = Math.max(2, notchH * 0.48);
      g.fillStyle = theme.hingeMetal;
      g.fillRect(notchW * 0.18, halfSh - pinH / 2, pinW, pinH);
      g.fillRect(sw - notchW * 0.18 - pinW, halfSh - pinH / 2, pinW, pinH);

      this.sprites[idx] = off;
    }
  }

  _roundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  render() {
    const L = this.layout;
    if (!L || !this.sprites) return;

    const ctx = this.ctx;
    const theme = THEMES[this.themeKey];
    const dpr = this.dpr;
    const W = this.canvas.width;
    const H = this.canvas.height;

    ctx.save();

    // 1. Anodized housing front plate with gentle overhead illumination gradient
    const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
    bgGrad.addColorStop(0, theme.housingTop);
    bgGrad.addColorStop(1, theme.housingBottom);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, W, H);

    // Subtle horizontal brushed-metal micro-grain for aluminum theme
    if (this.themeKey === 'aluminum') {
      ctx.fillStyle = 'rgba(255,255,255,0.045)';
      for (let y = 0; y < H; y += Math.round(3 * dpr)) {
        ctx.fillRect(0, y, W, Math.max(1, dpr * 0.6));
      }
    }

    // 2. Render all 6 x 22 mechanical flap cells
    const cellW = Math.round(L.cellW * dpr);
    const cellH = Math.round(L.cellH * dpr);
    const halfH = Math.floor(cellH / 2);
    const seamH = Math.max(1.5, Math.round(1.6 * dpr));
    const padX = Math.round(L.padX * dpr);
    const padY = Math.round(L.padY * dpr);
    const strideX = Math.round((L.cellW + L.gapX) * dpr);
    const strideY = Math.round((L.cellH + L.gapY) * dpr);
    const wellPad = Math.max(1, Math.round(1.5 * dpr));
    const wellR = Math.round((L.radius + 1) * dpr);

    for (let i = 0; i < this.board.count; i++) {
      const cell = this.board.cells[i];
      const x = padX + cell.c * strideX;
      const y = padY + cell.r * strideY;

      // Recessed module well housing
      ctx.fillStyle = theme.wellBg;
      this._roundedRect(ctx, x - wellPad, y - wellPad, cellW + wellPad * 2, cellH + wellPad * 2, wellR);
      ctx.fill();

      // Tiny recessed bezel catchlight along bottom edge of well
      ctx.fillStyle = theme.wellBevelBottom;
      ctx.fillRect(x, y + cellH + wellPad - Math.max(1, dpr * 0.6), cellW, Math.max(1, dpr * 0.6));

      const isActivelyMoving = cell.flipping && cell.delay <= 0 && cell.phase > 0.001;

      if (!isActivelyMoving) {
        // Static settled cell: single ultra-fast drawImage blit
        ctx.drawImage(this.sprites[cell.current], x, y);
      } else {
        const nextIdx = (cell.current + 1) % RING_LEN;
        const currSprite = this.sprites[cell.current];
        const nextSprite = this.sprites[nextIdx];
        const kin = evaluateFlapKinematics(cell.phase);

        // Background static upper half = NEXT flap waiting behind
        ctx.drawImage(nextSprite, 0, 0, cellW, halfH, x, y, cellW, halfH);

        // Background static lower half = CURRENT flap resting below
        ctx.drawImage(currSprite, 0, halfH, cellW, cellH - halfH, x, y + halfH, cellW, cellH - halfH);

        // Ambient shadow cast by the moving flap onto the stationary lower stack
        if (kin.shadowCast > 0.01) {
          const shHeight = Math.round((cellH - halfH) * (0.28 + 0.55 * kin.shadowCast));
          const castGrad = ctx.createLinearGradient(0, y + halfH, 0, y + halfH + shHeight);
          castGrad.addColorStop(0, `rgba(0,0,0,${(0.68 * kin.shadowCast).toFixed(3)})`);
          castGrad.addColorStop(1, 'rgba(0,0,0,0)');
          ctx.fillStyle = castGrad;
          ctx.fillRect(x, y + halfH, cellW, shHeight);
        }

        if (kin.half === 'top') {
          // Falling upper flap (current character top half pivoting down from center hinge)
          const drawH = Math.max(1, halfH * kin.scaleY);
          const drawY = y + halfH - drawH;
          ctx.drawImage(currSprite, 0, 0, cellW, halfH, x, drawY, cellW, drawH);

          // Lambertian darkening as card turns away from overhead light
          if (kin.shade > 0.01) {
            ctx.fillStyle = `rgba(0,0,0,${kin.shade.toFixed(3)})`;
            ctx.fillRect(x, drawY, cellW, drawH);
          }
        } else {
          // Unfolding lower flap (next character bottom half sweeping down to flat)
          const botFullH = cellH - halfH;
          const drawH = Math.max(1, botFullH * kin.scaleY);
          const drawY = y + halfH;
          ctx.drawImage(nextSprite, 0, halfH, cellW, botFullH, x, drawY, cellW, drawH);

          // Grazing specular flash as matte PVC catches gallery light at ~130 deg
          if (kin.gloss > 0.01) {
            ctx.fillStyle = `rgba(255,255,255,${kin.gloss.toFixed(3)})`;
            ctx.fillRect(x, drawY, cellW, drawH);
          }
        }
      }

      // Crisp horizontal split seam across the middle of every flap cell
      ctx.fillStyle = theme.seamBg;
      ctx.fillRect(x, y + halfH - Math.floor(seamH / 2), cellW, seamH);
    }

    ctx.restore();
  }
}
