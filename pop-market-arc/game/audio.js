// Subtle, Toggleable Victorian Web Audio Foley Synthesizer
// Zero external files. Strictly silent/muted until explicitly toggled on by the player.

export class VictorianFoley {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.master = null;
    this.loomOsc = null;
    this.loomGain = null;
    this.noiseBuffer = null;
    this.tickParity = 0;
  }

  _ensureCtx() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
      return;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    this.ctx = new AudioCtx();

    this.master = this.ctx.createGain();
    this.master.gain.value = 0.22;
    this.master.connect(this.ctx.destination);

    // Pre-build 0.35s soft filtered noise buffer for parchment rustle & steam hiss
    const sr = this.ctx.sampleRate;
    this.noiseBuffer = this.ctx.createBuffer(1, Math.floor(sr * 0.35), sr);
    const data = this.noiseBuffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (sr * 0.14));
    }

    // Subtle warm low-frequency steam loom drone (inaudible until active)
    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.value = 54;
    filter.type = 'lowpass';
    filter.frequency.value = 140;
    gain.gain.value = 0.0001;
    osc.connect(filter);
    filter.connect(gain);
    gain.connect(this.master);
    osc.start();
    this.loomOsc = osc;
    this.loomGain = gain;
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    if (this.enabled) {
      this._ensureCtx();
      this.playParchment();
    } else if (this.loomGain && this.ctx) {
      this.loomGain.gain.setTargetAtTime(0.0001, this.ctx.currentTime, 0.08);
    }
  }

  // Update subtle steam-loom hum based on employment & pause state
  updateAmbient(employment, running) {
    if (!this.enabled || !this.ctx || !this.loomGain) return;
    const now = this.ctx.currentTime;
    const target = running ? Math.max(0.004, employment * 0.055) : 0.0001;
    this.loomGain.gain.setTargetAtTime(target, now, 0.18);
    if (this.loomOsc) {
      this.loomOsc.frequency.setTargetAtTime(48 + employment * 18, now, 0.25);
    }
  }

  // Soft wooden/brass pocket-watch tick on economy step
  playClockTick() {
    if (!this.enabled || !this.ctx) return;
    const now = this.ctx.currentTime;
    this.tickParity = 1 - this.tickParity;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    const f = this.tickParity ? 1180 : 940;
    osc.frequency.setValueAtTime(f, now);
    osc.frequency.exponentialRampToValueAtTime(f * 0.55, now + 0.022);
    gain.gain.setValueAtTime(0.055, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.028);
    osc.connect(gain);
    gain.connect(this.master);
    osc.start(now);
    osc.stop(now + 0.032);
  }

  // Warm brass Council bell chime (dispatches, events, newspaper extra)
  playCouncilBell(urgent = false) {
    if (!this.enabled || !this.ctx) return;
    const now = this.ctx.currentTime;
    const freqs = urgent ? [587.3, 880, 1396.9] : [523.25, 1046.5, 1567.98];
    freqs.forEach((f, idx) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f, now);
      const amp = idx === 0 ? 0.16 : (idx === 1 ? 0.07 : 0.035);
      gain.gain.setValueAtTime(amp, now);
      gain.gain.exponentialRampToValueAtTime(0.0006, now + (urgent ? 0.85 : 1.1));
      osc.connect(gain);
      gain.connect(this.master);
      osc.start(now);
      osc.stop(now + 1.15);
    });
  }

  // Crisp gold sovereign clink (valve opening / gold minting)
  playCoinClink() {
    if (!this.enabled || !this.ctx) return;
    const now = this.ctx.currentTime;
    [2240, 3360].forEach((f, i) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(f + i * 110, now + i * 0.03);
      gain.gain.setValueAtTime(0.06, now + i * 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0005, now + 0.22 + i * 0.03);
      osc.connect(gain);
      gain.connect(this.master);
      osc.start(now + i * 0.03);
      osc.stop(now + 0.26 + i * 0.03);
    });
  }

  // Soft parchment rustle + wax seal thump (switching acts, issuing decrees)
  playParchment() {
    if (!this.enabled || !this.ctx || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1600;
    bp.Q.value = 1.2;
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0.11, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
    src.connect(bp);
    bp.connect(gain);
    gain.connect(this.master);
    src.start(now);
  }

  // Soft wax-seal stamp thump for victory / decree dispatch
  playWaxSeal() {
    if (!this.enabled || !this.ctx) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(145, now);
    osc.frequency.exponentialRampToValueAtTime(46, now + 0.12);
    gain.gain.setValueAtTime(0.22, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    osc.connect(gain);
    gain.connect(this.master);
    osc.start(now);
    osc.stop(now + 0.16);
  }
}
