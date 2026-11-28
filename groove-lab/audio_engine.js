/* Groove & Microtiming Atelier — Sample-Accurate Web Audio Synthesis & Scheduler
 * Zero external audio dependencies; uses Chris Wilson lookahead scheduling for ±1 ms accuracy.
 */

(function (root) {
  'use strict';

  function midiToFreq(m) {
    return 440 * Math.pow(2, (m - 69) / 12);
  }

  class GrooveAudio {
    constructor() {
      this.ctx = null;
      this.masterGain = null;
      this.compressor = null;
      this.noiseBuffer = null;
      this.volume = 0.78;
      this.muted = false;
    }

    ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AudioCtx();
        this.compressor = this.ctx.createDynamicsCompressor();
        this.compressor.threshold.value = -10;
        this.compressor.knee.value = 12;
        this.compressor.ratio.value = 4;
        this.compressor.attack.value = 0.003;
        this.compressor.release.value = 0.14;

        this.masterGain = this.ctx.createGain();
        this.masterGain.gain.value = this.muted ? 0 : this.volume;

        this.compressor.connect(this.masterGain);
        this.masterGain.connect(this.ctx.destination);
        this._buildNoiseBuffer();
      }
      if (this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    suspend() {
      if (this.ctx && this.ctx.state === 'running') {
        this.ctx.suspend().catch(() => {});
      }
    }

    setVolume(v) {
      this.volume = Math.max(0, Math.min(1, v));
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(this.muted ? 0 : this.volume, this.ctx.currentTime, 0.015);
      }
    }

    setMuted(m) {
      this.muted = !!m;
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(this.muted ? 0 : this.volume, this.ctx.currentTime, 0.015);
      }
    }

    now() {
      return this.ctx ? this.ctx.currentTime : 0;
    }

    _buildNoiseBuffer() {
      const sr = this.ctx.sampleRate;
      const len = Math.floor(sr * 1.5);
      const buf = this.ctx.createBuffer(1, len, sr);
      const data = buf.getChannelData(0);
      for (let i = 0; i < len; i++) {
        data[i] = Math.random() * 2 - 1;
      }
      this.noiseBuffer = buf;
    }

    _noise(time, dur, filterType, freq, q, gainAmt, attack) {
      const ctx = this.ctx;
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const filt = ctx.createBiquadFilter();
      filt.type = filterType;
      filt.frequency.setValueAtTime(freq, time);
      if (q) filt.Q.setValueAtTime(q, time);

      const g = ctx.createGain();
      const atk = attack || 0.002;
      g.gain.setValueAtTime(0.0001, time);
      g.gain.linearRampToValueAtTime(gainAmt, time + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, time + dur);

      src.connect(filt);
      filt.connect(g);
      g.connect(this.compressor);
      src.start(time);
      src.stop(time + dur + 0.015);
    }

    _tone(time, dur, fStart, fEnd, type, gainAmt, attack) {
      const ctx = this.ctx;
      const osc = ctx.createOscillator();
      osc.type = type || 'sine';
      osc.frequency.setValueAtTime(fStart, time);
      if (fEnd && fEnd !== fStart) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd), time + Math.min(dur * 0.65, 0.09));
      }
      const g = ctx.createGain();
      const atk = attack || 0.002;
      g.gain.setValueAtTime(0.0001, time);
      g.gain.linearRampToValueAtTime(gainAmt, time + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, time + dur);

      osc.connect(g);
      g.connect(this.compressor);
      osc.start(time);
      osc.stop(time + dur + 0.02);
    }

    playClick(time, isDownbeat) {
      if (!this.ctx) return;
      this._tone(time, 0.028, isDownbeat ? 1580 : 1080, isDownbeat ? 1240 : 880, 'triangle', isDownbeat ? 0.24 : 0.14, 0.001);
    }

    playSimplexBeat(beatIdx, time, vel) {
      if (!this.ctx) return;
      const v = vel !== undefined ? vel : 0.9;
      if (beatIdx === 0) {
        // Warm deep djembe bass + woody attack
        this._tone(time, 0.22, 165, 76, 'sine', 0.62 * v, 0.002);
        this._tone(time, 0.07, 320, 190, 'triangle', 0.20 * v, 0.001);
        this._noise(time, 0.028, 'bandpass', 1100, 1.8, 0.14 * v, 0.001);
      } else if (beatIdx === 1) {
        // Resonant warm woodblock / tone
        this._tone(time, 0.13, 390, 275, 'triangle', 0.44 * v, 0.0015);
        this._tone(time, 0.06, 780, 620, 'sine', 0.16 * v, 0.001);
        this._noise(time, 0.025, 'bandpass', 1900, 2.5, 0.12 * v, 0.001);
      } else {
        // Crisp bright rim/clave
        this._tone(time, 0.095, 620, 490, 'triangle', 0.38 * v, 0.001);
        this._tone(time, 0.055, 1340, 1120, 'sine', 0.16 * v, 0.001);
        this._noise(time, 0.03, 'highpass', 2600, 1.2, 0.14 * v, 0.001);
      }
    }

    playVoice(voice, time, vel, midiNote, extra) {
      if (!this.ctx) return;
      const v = vel !== undefined ? vel : 0.85;
      switch (voice) {
        case 'kick':
          this._tone(time, 0.26, 142, 46, 'sine', 0.78 * v, 0.002);
          this._tone(time, 0.055, 220, 75, 'triangle', 0.22 * v, 0.001);
          this._noise(time, 0.022, 'lowpass', 900, 1.0, 0.12 * v, 0.001);
          break;

        case 'snare':
          this._tone(time, 0.12, 215, 132, 'triangle', 0.36 * v, 0.001);
          this._noise(time, 0.16, 'highpass', 1500, 0.9, 0.42 * v, 0.0015);
          this._noise(time, 0.07, 'bandpass', 3200, 1.4, 0.24 * v, 0.001);
          break;

        case 'hat':
          this._noise(time, 0.052, 'highpass', 7400, 1.1, 0.25 * v, 0.001);
          this._noise(time, 0.032, 'bandpass', 10200, 2.2, 0.14 * v, 0.001);
          break;

        case 'surdoLow':
          this._tone(time, 0.36, 92, 64, 'sine', 0.72 * v, 0.004);
          this._tone(time, 0.22, 138, 96, 'triangle', 0.18 * v, 0.003);
          this._noise(time, 0.03, 'lowpass', 480, 1.0, 0.14 * v, 0.002);
          break;

        case 'surdoHigh':
          this._tone(time, 0.13, 124, 86, 'sine', 0.50 * v, 0.002);
          this._noise(time, 0.025, 'bandpass', 650, 1.4, 0.16 * v, 0.001);
          break;

        case 'tamborim':
          this._tone(time, 0.085, 720, 480, 'triangle', 0.36 * v, 0.001);
          this._tone(time, 0.045, 1480, 1180, 'sine', 0.18 * v, 0.001);
          this._noise(time, 0.035, 'bandpass', 3400, 2.8, 0.26 * v, 0.001);
          break;

        case 'ganza':
          this._noise(time, 0.062, 'bandpass', 6200, 1.8, 0.24 * v, 0.011);
          this._noise(time, 0.048, 'highpass', 8800, 1.0, 0.12 * v, 0.008);
          break;

        case 'dundun':
          this._tone(time, 0.28, 112, 68, 'sine', 0.68 * v, 0.003);
          this._tone(time, 0.14, 168, 108, 'triangle', 0.22 * v, 0.002);
          this._noise(time, 0.03, 'lowpass', 720, 1.0, 0.14 * v, 0.001);
          break;

        case 'jembeTone':
          this._tone(time, 0.17, 268, 206, 'sine', 0.48 * v, 0.002);
          this._tone(time, 0.08, 410, 320, 'triangle', 0.18 * v, 0.001);
          this._noise(time, 0.03, 'bandpass', 1450, 2.0, 0.15 * v, 0.001);
          break;

        case 'jembeSlap':
          this._tone(time, 0.09, 540, 330, 'triangle', 0.34 * v, 0.001);
          this._noise(time, 0.06, 'bandpass', 2700, 2.1, 0.36 * v, 0.001);
          break;

        case 'bell':
          this._tone(time, 0.15, 985, 980, 'sine', 0.22 * v, 0.001);
          this._tone(time, 0.12, 1490, 1482, 'triangle', 0.13 * v, 0.001);
          this._tone(time, 0.07, 2240, 2225, 'sine', 0.09 * v, 0.001);
          break;

        // ---- Bachata Ensemble ----
        case 'bongoMacho':
          this._tone(time, 0.11, 455, 340, 'triangle', 0.40 * v, 0.0015);
          this._tone(time, 0.07, 690, 540, 'sine', 0.16 * v, 0.001);
          this._noise(time, 0.025, 'bandpass', 2200, 2.4, 0.14 * v, 0.001);
          break;

        case 'bongoSlap':
          this._tone(time, 0.075, 620, 415, 'triangle', 0.32 * v, 0.001);
          this._noise(time, 0.055, 'bandpass', 3200, 2.2, 0.32 * v, 0.001);
          break;

        case 'bongoHembra':
          // Iconic warm open low bongó pop on beat 4 & 8!
          this._tone(time, 0.24, 265, 178, 'sine', 0.62 * v, 0.002);
          this._tone(time, 0.14, 385, 275, 'triangle', 0.22 * v, 0.0015);
          this._noise(time, 0.032, 'bandpass', 1200, 1.8, 0.15 * v, 0.001);
          break;

        case 'guiraClosed':
          this._noise(time, 0.044, 'bandpass', 5200, 2.8, 0.22 * v, 0.002);
          this._noise(time, 0.036, 'highpass', 8400, 1.2, 0.14 * v, 0.002);
          break;

        case 'guiraOpen':
          this._noise(time, 0.115, 'bandpass', 4700, 2.2, 0.24 * v, 0.006);
          this._noise(time, 0.095, 'bandpass', 7900, 2.6, 0.18 * v, 0.005);
          break;

        case 'guiraAccent':
          this._noise(time, 0.095, 'bandpass', 5600, 2.5, 0.34 * v, 0.003);
          this._noise(time, 0.085, 'highpass', 8900, 1.4, 0.22 * v, 0.002);
          break;

        case 'bass':
          this._playBass(time, midiNote || 45, v);
          break;

        case 'segunda':
          this._playSegunda(time, extra || 1, midiNote || 0, v);
          break;

        case 'requinto':
          this._playRequinto(time, midiNote || 69, v);
          break;
      }
    }

    _playBass(time, midi, vel) {
      const ctx = this.ctx;
      const freq = midiToFreq(midi);
      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      osc1.type = 'sine';
      osc2.type = 'triangle';
      osc1.frequency.setValueAtTime(freq, time);
      osc2.frequency.setValueAtTime(freq * 2, time);

      const filt = ctx.createBiquadFilter();
      filt.type = 'lowpass';
      filt.frequency.setValueAtTime(920, time);
      filt.frequency.exponentialRampToValueAtTime(340, time + 0.24);

      const g1 = ctx.createGain();
      const g2 = ctx.createGain();
      g1.gain.setValueAtTime(0.46 * vel, time);
      g2.gain.setValueAtTime(0.14 * vel, time);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, time);
      env.gain.linearRampToValueAtTime(1.0, time + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0001, time + 0.34);

      osc1.connect(g1);
      osc2.connect(g2);
      g1.connect(filt);
      g2.connect(filt);
      filt.connect(env);
      env.connect(this.compressor);

      osc1.start(time);
      osc2.start(time);
      osc1.stop(time + 0.36);
      osc2.stop(time + 0.36);
    }

    _playSegunda(time, patternType, isBar2, vel) {
      // Bar 1 = Am (A3=57, C4=60, E4=64); Bar 2 = E7 (E3=52, G#3=56, B3=59, D4=62)
      const chord = isBar2 ? [52, 56, 59, 62] : [57, 60, 64, 69];
      let notes;
      let dur = 0.22;
      if (patternType === 1) notes = [chord[0]];
      else if (patternType === 2) notes = [chord[1]];
      else if (patternType === 3) notes = [chord[2]];
      else {
        notes = [chord[0], chord[1], chord[2]];
        dur = 0.14; // tight majao chop
      }
      notes.forEach((m, idx) => {
        const t = time + idx * 0.007;
        const ctx = this.ctx;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(midiToFreq(m), t);
        const filt = ctx.createBiquadFilter();
        filt.type = 'lowpass';
        filt.frequency.setValueAtTime(1950, t);
        filt.frequency.exponentialRampToValueAtTime(620, t + dur);
        const g = ctx.createGain();
        const amp = (patternType === 4 ? 0.12 : 0.17) * vel;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(amp, t + 0.004);
        g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        osc.connect(filt);
        filt.connect(g);
        g.connect(this.compressor);
        osc.start(t);
        osc.stop(t + dur + 0.02);
      });
    }

    _playRequinto(time, midi, vel) {
      const ctx = this.ctx;
      const freq = midiToFreq(midi);
      // Subtle twin-detuned chorus for sparkling Dominican bachata electric guitar
      [-4.5, 4.5].forEach((cents) => {
        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(freq, time);
        osc.detune.setValueAtTime(cents, time);

        const filt = ctx.createBiquadFilter();
        filt.type = 'lowpass';
        filt.frequency.setValueAtTime(3400, time);
        filt.frequency.exponentialRampToValueAtTime(980, time + 0.22);
        filt.Q.value = 1.4;

        const g = ctx.createGain();
        g.gain.setValueAtTime(0.0001, time);
        g.gain.linearRampToValueAtTime(0.105 * vel, time + 0.003);
        g.gain.exponentialRampToValueAtTime(0.0001, time + 0.28);

        osc.connect(filt);
        filt.connect(g);
        g.connect(this.compressor);
        osc.start(time);
        osc.stop(time + 0.30);
      });
    }
  }

  root.GrooveAudio = GrooveAudio;
})(typeof self !== 'undefined' ? self : this);
