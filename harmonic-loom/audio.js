// Opt-in Web Audio acoustic synthesizer for Harmonic Loom.
// Zero external files: includes procedural stereo hall reverb, master dynamics compressor,
// four warm physical/additive timbres, and unison micro-strum voice protection.

export class HarmonicSynth {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.dryGain = null;
    this.wetGain = null;
    this.compressor = null;
    this.enabled = false;
    this.volume = 0.55;
    this.timbre = 'kalimba';
    this.lastBurstTime = 0;
    this.burstCount = 0;
  }

  init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -14;
    compressor.knee.value = 18;
    compressor.ratio.value = 4.5;
    compressor.attack.value = 0.004;
    compressor.release.value = 0.16;

    const masterGain = ctx.createGain();
    masterGain.gain.value = this.volume;

    const dryGain = ctx.createGain();
    dryGain.gain.value = 0.78;

    const wetGain = ctx.createGain();
    wetGain.gain.value = 0.28;

    const convolver = ctx.createConvolver();
    convolver.buffer = this._buildStereoImpulse(ctx, 2.1, 2.8);

    dryGain.connect(compressor);
    wetGain.connect(convolver);
    convolver.connect(compressor);
    compressor.connect(masterGain);
    masterGain.connect(ctx.destination);

    this.compressor = compressor;
    this.masterGain = masterGain;
    this.dryGain = dryGain;
    this.wetGain = wetGain;
  }

  _buildStereoImpulse(ctx, seconds, decay) {
    const rate = ctx.sampleRate;
    const length = Math.floor(rate * seconds);
    const buffer = ctx.createBuffer(2, length, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < length; i++) {
        const t = i / length;
        const env = Math.pow(1 - t, decay);
        // Gentle low-passed noise for warm studio hall tail
        const white = Math.random() * 2 - 1;
        lp = lp * 0.72 + white * 0.28;
        data[i] = lp * env * 0.45;
      }
    }
    return buffer;
  }

  async setEnabled(on) {
    this.enabled = Boolean(on);
    if (this.enabled) {
      this.init();
      if (this.ctx && this.ctx.state === 'suspended') {
        try {
          await this.ctx.resume();
        } catch (_) {
          // Ignore autoplay restriction until user gesture
        }
      }
    } else if (this.ctx && this.ctx.state === 'running') {
      try {
        await this.ctx.suspend();
      } catch (_) {}
    }
  }

  setVolume(v) {
    this.volume = Math.max(0, Math.min(1, v));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  setTimbre(t) {
    this.timbre = t;
  }

  suspend() {
    if (this.ctx && this.ctx.state === 'running') {
      this.ctx.suspend().catch(() => {});
    }
  }

  resumeIfEnabled() {
    if (this.enabled && this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  /**
   * Pluck a note with gentle stereo panning (-0.75..+0.75) and unison micro-strum protection.
   */
  trigger(freqHz, velocity = 0.7, pan = 0, forcePreview = false) {
    if (!this.enabled && !forcePreview) return;
    if (forcePreview && !this.ctx) {
      this.init();
    }
    if (!this.ctx) return;
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }

    const ctx = this.ctx;
    const now = ctx.currentTime;

    // Group simultaneous unison triggers with a tiny 2.2 ms harp-like micro-strum
    // and gently scale velocity so 15-note unisons bloom warmly without clipping.
    if (now - this.lastBurstTime < 0.018) {
      this.burstCount++;
    } else {
      this.burstCount = 0;
      this.lastBurstTime = now;
    }
    if (this.burstCount > 18) return; // safety cap

    const startTime = now + this.burstCount * 0.0022;
    const burstScale = 1 / Math.sqrt(1 + this.burstCount * 0.35);
    const amp = Math.max(0.03, Math.min(0.32, velocity * 0.24 * burstScale));

    const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    const outNode = panner || this.dryGain;
    if (panner) {
      panner.pan.value = Math.max(-0.85, Math.min(0.85, pan));
      panner.connect(this.dryGain);
      panner.connect(this.wetGain);
    }

    if (this.timbre === 'kalimba') {
      this._playKalimba(ctx, freqHz, amp, startTime, outNode);
    } else if (this.timbre === 'harp') {
      this._playHarp(ctx, freqHz, amp, startTime, outNode);
    } else if (this.timbre === 'glass') {
      this._playGlass(ctx, freqHz, amp, startTime, outNode);
    } else {
      this._playPad(ctx, freqHz, amp, startTime, outNode);
    }
  }

  _playKalimba(ctx, freq, amp, t0, dest) {
    // Fundamental sine + wooden marimba 4th overtone + crisp tiny click
    const dur = Math.max(0.45, Math.min(1.5, 220 / Math.max(90, freq)));

    const osc1 = ctx.createOscillator();
    osc1.type = 'sine';
    osc1.frequency.setValueAtTime(freq, t0);

    const g1 = ctx.createGain();
    g1.gain.setValueAtTime(0.0001, t0);
    g1.gain.linearRampToValueAtTime(amp, t0 + 0.005);
    g1.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

    osc1.connect(g1).connect(dest);
    osc1.start(t0);
    osc1.stop(t0 + dur + 0.03);

    // 4th harmonic bar overtone (decays quickly like a rosewood bar / kalimba tine)
    if (freq * 3.98 < 7500) {
      const osc2 = ctx.createOscillator();
      osc2.type = 'sine';
      osc2.frequency.setValueAtTime(freq * 3.98, t0);
      const g2 = ctx.createGain();
      g2.gain.setValueAtTime(0.0001, t0);
      g2.gain.linearRampToValueAtTime(amp * 0.22, t0 + 0.003);
      g2.gain.exponentialRampToValueAtTime(0.0001, t0 + dur * 0.22);
      osc2.connect(g2).connect(dest);
      osc2.start(t0);
      osc2.stop(t0 + dur * 0.25 + 0.02);
    }
  }

  _playHarp(ctx, freq, amp, t0, dest) {
    // Damped plucked string: triangle + low-pass filter sweep from bright to warm
    const dur = Math.max(0.9, Math.min(2.4, 340 / Math.max(90, freq)));

    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, t0);

    const osc2 = ctx.createOscillator();
    osc2.type = 'sine';
    osc2.frequency.setValueAtTime(freq * 2, t0);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.Q.value = 0.8;
    filter.frequency.setValueAtTime(Math.min(6200, freq * 7.5), t0);
    filter.frequency.exponentialRampToValueAtTime(Math.max(220, freq * 1.4), t0 + dur * 0.65);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.linearRampToValueAtTime(amp * 0.95, t0 + 0.007);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

    const g2 = ctx.createGain();
    g2.gain.value = 0.22;

    osc.connect(filter);
    osc2.connect(g2).connect(filter);
    filter.connect(env).connect(dest);

    osc.start(t0);
    osc2.start(t0);
    osc.stop(t0 + dur + 0.04);
    osc2.stop(t0 + dur + 0.04);
  }

  _playGlass(ctx, freq, amp, t0, dest) {
    // Crystalline glass harp / celesta partials
    const dur = Math.max(1.1, Math.min(2.6, 380 / Math.max(90, freq)));
    const partials = [
      { ratio: 1.0, weight: 0.78, decay: 1.0 },
      { ratio: 2.002, weight: 0.16, decay: 0.55 },
      { ratio: 2.756, weight: 0.09, decay: 0.32 },
    ];
    for (const p of partials) {
      if (freq * p.ratio > 8500) continue;
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq * p.ratio, t0);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(amp * p.weight, t0 + 0.012);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur * p.decay);

      osc.connect(g).connect(dest);
      osc.start(t0);
      osc.stop(t0 + dur * p.decay + 0.03);
    }
  }

  _playPad(ctx, freq, amp, t0, dest) {
    // Soft Rhodes / warm organ bloom
    const dur = 1.4;
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, t0);

    const oscSub = ctx.createOscillator();
    oscSub.type = 'triangle';
    oscSub.frequency.setValueAtTime(freq * 2, t0);

    const gSub = ctx.createGain();
    gSub.gain.value = 0.12;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.linearRampToValueAtTime(amp * 0.72, t0 + 0.045);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

    osc.connect(env);
    oscSub.connect(gSub).connect(env);
    env.connect(dest);

    osc.start(t0);
    oscSub.start(t0);
    osc.stop(t0 + dur + 0.04);
    oscSub.stop(t0 + dur + 0.04);
  }
}
