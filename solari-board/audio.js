/**
 * Solari 1966 — Procedural Mechanical Split-Flap Foley Synthesizer (Web Audio API)
 *
 * Synthesizes authentic matte-PVC-on-metal split-flap snaps in real time:
 *  1. Bandpass-filtered micro-impulse noise burst (1.8-3.4 kHz, 3-6 ms) -> plastic slap
 *  2. Damped chassis resonance thud (155-245 Hz sine drop, 14 ms) -> aluminum housing body
 *  3. Left-to-right stereo panning mapped directly to board column
 *  4. Procedural hall impulse response reverb (Quiet Studio / Milano Centrale / Night Platform)
 *  5. Soft bus compressor + polyphony governor so 132 simultaneous drums sound lush, never harsh
 */

export class SolariFoley {
  constructor() {
    this.ctx = null;
    this.enabled = false;
    this.venue = 'milan'; // 'studio' | 'milan' | 'platform'
    this.volume = 0.72;

    this.masterGain = null;
    this.dryGain = null;
    this.wetGain = null;
    this.convolver = null;
    this.noiseBuffer = null;

    this._lastTriggerMs = 0;
    this._burstCounter = 0;
  }

  _ensureContext() {
    if (this.ctx) return true;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    // Gentle master bus limiter/compressor so dense cascades glue together naturally
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16;
    comp.knee.value = 18;
    comp.ratio.value = 4.5;
    comp.attack.value = 0.002;
    comp.release.value = 0.09;

    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.volume;

    this.dryGain = ctx.createGain();
    this.wetGain = ctx.createGain();
    this.convolver = ctx.createConvolver();

    this.dryGain.connect(comp);
    this.wetGain.connect(this.convolver);
    this.convolver.connect(comp);
    comp.connect(this.masterGain);
    this.masterGain.connect(ctx.destination);

    // Pre-generate 80 ms reusable white-noise buffer for zero-GC click synthesis
    const len = Math.floor(ctx.sampleRate * 0.08);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      // Slight exponential micro-shaping inside raw buffer
      data[i] = (Math.random() * 2 - 1);
    }
    this.noiseBuffer = buf;

    this.setVenue(this.venue);
    return true;
  }

  _buildHallImpulse(durationSec, decay, highCutHz) {
    const ctx = this.ctx;
    const sampleRate = ctx.sampleRate;
    const length = Math.max(1, Math.floor(sampleRate * durationSec));
    const impulse = ctx.createBuffer(2, length, sampleRate);

    for (let ch = 0; ch < 2; ch++) {
      const out = impulse.getChannelData(ch);
      let lp = 0;
      const alpha = Math.min(1, (2 * Math.PI * highCutHz) / sampleRate);
      for (let i = 0; i < length; i++) {
        const t = i / length;
        const env = Math.pow(1 - t, decay);
        // Subtle early reflections in first 45 ms for station concourse realism
        let early = 0;
        if (i === Math.floor(sampleRate * 0.011)) early = 0.45;
        else if (i === Math.floor(sampleRate * 0.023)) early = -0.32;
        else if (i === Math.floor(sampleRate * 0.037)) early = 0.24;
        const raw = (Math.random() * 2 - 1) * env + early;
        lp += alpha * (raw - lp);
        out[i] = lp * 0.65;
      }
    }
    return impulse;
  }

  setVenue(venue) {
    this.venue = venue;
    if (!this.ctx) return;

    if (venue === 'studio') {
      this.convolver.buffer = this._buildHallImpulse(0.18, 4.0, 3200);
      this.dryGain.gain.setTargetAtTime(1.0, this.ctx.currentTime, 0.02);
      this.wetGain.gain.setTargetAtTime(0.06, this.ctx.currentTime, 0.02);
    } else if (venue === 'platform') {
      this.convolver.buffer = this._buildHallImpulse(0.68, 2.7, 2100);
      this.dryGain.gain.setTargetAtTime(0.88, this.ctx.currentTime, 0.02);
      this.wetGain.gain.setTargetAtTime(0.28, this.ctx.currentTime, 0.02);
    } else {
      // Milano Centrale grand marble concourse
      this.convolver.buffer = this._buildHallImpulse(1.25, 2.4, 1850);
      this.dryGain.gain.setTargetAtTime(0.80, this.ctx.currentTime, 0.02);
      this.wetGain.gain.setTargetAtTime(0.42, this.ctx.currentTime, 0.02);
    }
  }

  async setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (this.enabled) {
      if (!this._ensureContext()) {
        this.enabled = false;
        return false;
      }
      if (this.ctx.state === 'suspended') {
        await this.ctx.resume();
      }
    }
    return this.enabled;
  }

  setVolume(v) {
    this.volume = Math.max(0, Math.min(1, v));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  /**
   * Trigger a single mechanical PVC flap snap.
   * `cell`: { pitchFactor, pan, r, c }
   * `activeCount`: number of drums currently spinning (auto-scales gain for lushness)
   */
  triggerFlap(cell, activeCount = 1) {
    if (!this.enabled || !this.ctx || this.ctx.state !== 'running') return;

    const nowMs = performance.now();
    // Soft polyphony governor: allow up to ~110 distinct clicks/sec (~9 ms floor)
    // When 60+ cells flip in unison, micro-staggering by 2-6 ms creates realistic physical flutter
    if (nowMs - this._lastTriggerMs < 8.5) {
      this._burstCounter++;
      if (this._burstCounter % 3 !== 0) return;
    } else {
      this._burstCounter = 0;
    }
    this._lastTriggerMs = nowMs;

    const ctx = this.ctx;
    const jitterSec = Math.random() * 0.004;
    const t0 = ctx.currentTime + jitterSec;

    // Auto-gain scaling so 1 single cell click feels crisp and 80 simultaneous cells never overwhelm
    const densityGain = 1 / Math.pow(Math.max(1, activeCount * 0.25), 0.38);
    const vel = (0.78 + Math.random() * 0.28) * densityGain;
    const pitch = (cell?.pitchFactor ?? 1) * (0.96 + Math.random() * 0.08);

    // Spatial pan across the board width
    const panNode = ctx.createStereoPanner();
    panNode.pan.value = Math.max(-0.85, Math.min(0.85, cell?.pan ?? 0));
    panNode.connect(this.dryGain);
    panNode.connect(this.wetGain);

    // Layer 1: Crisp matte-PVC flap edge slap (bandpass noise burst)
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(2450 * pitch, t0);
    bp.Q.setValueAtTime(1.85, t0);

    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.setValueAtTime(650, t0);

    const slapEnv = ctx.createGain();
    slapEnv.gain.setValueAtTime(0.0001, t0);
    slapEnv.gain.linearRampToValueAtTime(0.46 * vel, t0 + 0.0012);
    slapEnv.gain.exponentialRampToValueAtTime(0.0008, t0 + 0.011);

    src.connect(bp);
    bp.connect(hp);
    hp.connect(slapEnv);
    slapEnv.connect(panNode);

    const offset = Math.random() * 0.04;
    src.start(t0, offset, 0.016);

    // Layer 2: Subtle anodized aluminum chassis body thump
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    const baseFreq = (195 - (cell?.r ?? 2) * 7) * pitch;
    osc.frequency.setValueAtTime(baseFreq * 1.35, t0);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.62, t0 + 0.016);

    const bodyEnv = ctx.createGain();
    bodyEnv.gain.setValueAtTime(0.0001, t0);
    bodyEnv.gain.linearRampToValueAtTime(0.19 * vel, t0 + 0.001);
    bodyEnv.gain.exponentialRampToValueAtTime(0.0008, t0 + 0.019);

    osc.connect(bodyEnv);
    bodyEnv.connect(panNode);
    osc.start(t0);
    osc.stop(t0 + 0.022);
  }
}
