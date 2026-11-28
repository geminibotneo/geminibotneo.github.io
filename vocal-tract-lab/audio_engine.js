/**
 * Real-Time Web Audio Controller for the Kelly-Lochbaum Vocal Tract & Kempelen 1791 Reed
 * Loads `./tract_worklet.js` safely with single-flight initialization promise (no race conditions).
 */

import {
  DEFAULT_ARTICULATION,
  DEFAULT_N,
  DEFAULT_NOSE_N,
  computeTractDiameters,
} from './tract_physics.js';

export class VocalTractAudioEngine {
  constructor() {
    this.ctx = null;
    this.node = null;
    this.ready = false;
    this._initPromise = null;
    this.onTelemetry = null;
    this.lastState = { ...DEFAULT_ARTICULATION };
    this.params = {
      pitchHz: 140,
      bellows: 0.0,
      voicing: 1.0,
      tenseness: 0.68,
      aspiration: 0.0,
      fricative: 0.0,
      fricFreq: 4200,
      trill: 0.0,
      sourceMode: 'human',
      vibratoDepth: 0.008,
      masterGain: 0.62,
    };
  }

  async init() {
    if (this.ready && this.ctx) {
      if (this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }
    if (this._initPromise) {
      await this._initPromise;
      if (this.ctx && this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }

    this._initPromise = (async () => {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      if (this.ctx.state === 'suspended') {
        try { await this.ctx.resume(); } catch (_) { /* headless autoplay guard */ }
      }
      if (this.ctx.audioWorklet) {
        const moduleUrl = new URL('./tract_worklet.js', import.meta.url).href;
        await this.ctx.audioWorklet.addModule(moduleUrl);
        this.node = new AudioWorkletNode(this.ctx, 'vocal-tract-processor', {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        this.node.port.onmessage = (e) => {
          if (e.data?.type === 'telemetry' && this.onTelemetry) {
            this.onTelemetry(e.data);
          }
        };
        this.node.connect(this.ctx.destination);
        this.ready = true;
      }
      this.setArticulation(this.lastState);
      this.setParams(this.params);
    })();

    try {
      await this._initPromise;
    } catch (err) {
      this._initPromise = null;
      throw err;
    }
  }

  setArticulation(state) {
    this.lastState = { ...DEFAULT_ARTICULATION, ...state };
    if (!this.ready || !this.node) return;
    const { diameters, noseDiameters } = computeTractDiameters(this.lastState, DEFAULT_N, DEFAULT_NOSE_N);
    const effectiveLengthCm = this.lastState.tractLengthCm + 1.45 * (this.lastState.lipProtrusion || 0);
    this.node.port.postMessage({
      type: 'tract',
      diameters: Float32Array.from(diameters),
      noseDiameters: Float32Array.from(noseDiameters),
      effectiveLengthCm,
    });
  }

  setParams(patch) {
    Object.assign(this.params, patch);
    if (!this.ready || !this.node) return;
    this.node.port.postMessage({ type: 'params', ...patch });
  }

  suspend() {
    this.setParams({ bellows: 0.0, fricative: 0.0, aspiration: 0.0, trill: 0.0 });
    if (this.ctx && this.ctx.state === 'running') {
      this.ctx.suspend().catch(() => {});
    }
  }
}
