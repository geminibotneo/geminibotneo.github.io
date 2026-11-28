/**
 * Real-Time AudioWorkletProcessor for the 44-section Oral + 28-section Nasal
 * Kelly-Lochbaum Digital Waveguide & Kempelen 1791 Ivory Reed Synthesizer.
 */

const DEFAULT_N = 44;
const DEFAULT_NOSE_N = 28;
const NOSE_START = 17;
const SPEED_OF_SOUND_CM_S = 35000;

class VocalTractProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.N = DEFAULT_N;
    this.noseN = DEFAULT_NOSE_N;
    this.noseStart = NOSE_START;

    this.R = new Float32Array(this.N);
    this.L = new Float32Array(this.N);
    this.newR = new Float32Array(this.N);
    this.newL = new Float32Array(this.N);

    this.noseR = new Float32Array(this.noseN);
    this.noseL = new Float32Array(this.noseN);
    this.newNoseR = new Float32Array(this.noseN);
    this.newNoseL = new Float32Array(this.noseN);

    this.diameters = new Float32Array(this.N).fill(2.05);
    this.targetDiameters = new Float32Array(this.N).fill(2.05);
    this.noseDiameters = new Float32Array(this.noseN).fill(1.6);
    this.targetNoseDiameters = new Float32Array(this.noseN).fill(1.6);
    this.noseDiameters[0] = 0.0;
    this.targetNoseDiameters[0] = 0.0;

    this.A = new Float32Array(this.N);
    this.r = new Float32Array(this.N - 1);
    this.noseA = new Float32Array(this.noseN);
    this.noseR_coef = new Float32Array(this.noseN - 1);

    // Excitation parameters (smoothed per-sample)
    this.pitchHz = 140;
    this.targetPitchHz = 140;
    this.bellows = 0.0;
    this.targetBellows = 0.0;
    this.voicing = 1.0;
    this.targetVoicing = 1.0;
    this.tenseness = 0.68;
    this.targetTenseness = 0.68;
    this.aspiration = 0.0;
    this.targetAspiration = 0.0;
    this.fricative = 0.0;
    this.targetFricative = 0.0;
    this.fricFreq = 4200;
    this.targetFricFreq = 4200;
    this.trill = 0.0;
    this.targetTrill = 0.0;
    this.effectiveLengthCm = 17.5;
    this.targetEffectiveLengthCm = 17.5;
    this.sourceMode = 'human'; // 'human' | 'kempelen'
    this.vibratoDepth = 0.008;
    this.masterGain = 0.58;

    // Oscillator & filter states
    this.glottisPhase = 0;
    this.vibPhase = 0;
    this.trillPhase = 0;
    this.subAccum = 0;
    this.prevWgOut = 0;
    this.currWgOut = 0;
    this.prevLipOut = 0;
    this.prevNoseOut = 0;
    this.dcPrevX = 0;
    this.dcPrevY = 0;

    // Biquad bandpass states for fricative/whistle noise
    this.bpX1 = 0; this.bpX2 = 0; this.bpY1 = 0; this.bpY2 = 0;
    this.aspLp = 0;
    this.reedLp = 0;

    // Telemetry counter (~30 Hz)
    this.frameCounter = 0;
    this.rmsAccum = 0;
    this.rmsSamples = 0;

    this.recomputeCoeffs();

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;
      if (msg.type === 'tract') {
        if (msg.diameters && msg.diameters.length === this.N) {
          this.targetDiameters.set(msg.diameters);
        }
        if (msg.noseDiameters && msg.noseDiameters.length === this.noseN) {
          this.targetNoseDiameters.set(msg.noseDiameters);
        }
        if (msg.effectiveLengthCm !== undefined) {
          this.targetEffectiveLengthCm = msg.effectiveLengthCm;
        }
      } else if (msg.type === 'params') {
        if (msg.pitchHz !== undefined) this.targetPitchHz = msg.pitchHz;
        if (msg.bellows !== undefined) this.targetBellows = msg.bellows;
        if (msg.voicing !== undefined) this.targetVoicing = msg.voicing;
        if (msg.tenseness !== undefined) this.targetTenseness = msg.tenseness;
        if (msg.aspiration !== undefined) this.targetAspiration = msg.aspiration;
        if (msg.fricative !== undefined) this.targetFricative = msg.fricative;
        if (msg.fricFreq !== undefined) this.targetFricFreq = msg.fricFreq;
        if (msg.trill !== undefined) this.targetTrill = msg.trill;
        if (msg.sourceMode !== undefined) this.sourceMode = msg.sourceMode;
        if (msg.vibratoDepth !== undefined) this.vibratoDepth = msg.vibratoDepth;
        if (msg.masterGain !== undefined) this.masterGain = msg.masterGain;
      } else if (msg.type === 'reset') {
        this.R.fill(0); this.L.fill(0);
        this.noseR.fill(0); this.noseL.fill(0);
      }
    };
  }

  recomputeCoeffs() {
    let minD = 99;
    let minIdx = -1;
    for (let i = 0; i < this.N; i++) {
      const d = Math.max(0, this.diameters[i]);
      this.A[i] = d * d;
      if (i >= 18 && i <= this.N - 3 && d < minD) {
        minD = d;
        minIdx = i;
      }
    }
    this.minConstrictionD = minD;
    this.minConstrictionIdx = minIdx;

    for (let i = 0; i < this.N - 1; i++) {
      const sum = this.A[i] + this.A[i + 1];
      this.r[i] = sum > 1e-8 ? (this.A[i] - this.A[i + 1]) / sum : 0.0;
    }
    for (let j = 0; j < this.noseN; j++) {
      const d = Math.max(0, this.noseDiameters[j]);
      this.noseA[j] = d * d;
    }
    for (let j = 0; j < this.noseN - 1; j++) {
      const sum = this.noseA[j] + this.noseA[j + 1];
      this.noseR_coef[j] = sum > 1e-8 ? (this.noseA[j] - this.noseA[j + 1]) / sum : 0.0;
    }
  }

  sampleHumanGlottis(phase, tenseness) {
    const oq = 0.72 - 0.34 * tenseness;
    if (phase < oq) {
      const x = phase / oq;
      const alpha = 0.76;
      if (x < alpha) {
        return Math.sin((Math.PI * x) / alpha) * 0.85;
      } else {
        const u = (x - alpha) / (1.0 - alpha);
        return -Math.sin(Math.PI * u) * (1.25 + 0.55 * tenseness);
      }
    }
    return 0.0;
  }

  sampleKempelenReed(phase, tenseness) {
    const duty = 0.48 - 0.14 * tenseness;
    let raw;
    if (phase < duty) {
      raw = Math.sin((phase / duty) * Math.PI);
      raw = raw * 0.7 + Math.tanh(raw * 2.4) * 0.45;
    } else {
      raw = -0.32 * Math.exp(-((phase - duty) / 0.12));
    }
    this.reedLp += 0.42 * (raw - this.reedLp);
    return this.reedLp * 1.15;
  }

  stepWaveguide(glottalIn, turbIdx, turbAmp) {
    const N = this.N;
    const noseN = this.noseN;
    const ns = this.noseStart;
    const R = this.R, L = this.L, newR = this.newR, newL = this.newL;
    const r = this.r, A = this.A;
    const nR = this.noseR, nL = this.noseL, newNR = this.newNoseR, newNL = this.newNoseL;
    const nr = this.noseR_coef, nA = this.noseA;
    const damp = 0.996;

    newR[0] = glottalIn + 0.78 * L[0];

    for (let i = 0; i < N - 1; i++) {
      if (i === ns) continue;
      const w = r[i] * (R[i] - L[i + 1]);
      newR[i + 1] = (R[i] + w) * damp;
      newL[i] = (L[i + 1] + w) * damp;
    }

    const Aa = A[ns], Ab = A[ns + 1], Ac = nA[0];
    const denom = Aa + Ab + Ac;
    if (denom > 1e-8) {
      const pJ = (2.0 * (Aa * R[ns] + Ab * L[ns + 1] + Ac * nL[0])) / denom;
      newL[ns] = (pJ - R[ns]) * damp;
      newR[ns + 1] = (pJ - L[ns + 1]) * damp;
      newNR[0] = (pJ - nL[0]) * damp;
    } else {
      newL[ns] = 0; newR[ns + 1] = 0; newNR[0] = 0;
    }

    for (let j = 0; j < noseN - 1; j++) {
      const w = nr[j] * (nR[j] - nL[j + 1]);
      newNR[j + 1] = (nR[j] + w) * damp;
      newNL[j] = (nL[j + 1] + w) * damp;
    }

    const lipOpen = A[N - 1] > 1e-4;
    newL[N - 1] = (lipOpen ? -0.88 : 0.96) * R[N - 1] * damp;
    const lipP = lipOpen ? R[N - 1] * 0.12 : 0.0;

    const noseOpen = Ac > 1e-4;
    newNL[noseN - 1] = -0.86 * nR[noseN - 1] * damp;
    const noseP = noseOpen ? nR[noseN - 1] * 0.14 : 0.0;

    if (turbIdx >= 1 && turbIdx < N - 1 && turbAmp !== 0) {
      newR[turbIdx] += turbAmp;
      newL[turbIdx] -= turbAmp * 0.5;
    }

    R.set(newR); L.set(newL);
    nR.set(newNR); nL.set(newNL);

    const lipRad = lipP - 0.55 * this.prevLipOut;
    this.prevLipOut = lipP;
    const noseRad = noseP - 0.45 * this.prevNoseOut;
    this.prevNoseOut = noseP;
    return lipRad + noseRad;
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    if (!out) return true;
    const blockLen = out.length;

    const geomSmooth = 0.24;
    for (let i = 0; i < this.N; i++) {
      this.diameters[i] += (this.targetDiameters[i] - this.diameters[i]) * geomSmooth;
    }
    for (let j = 0; j < this.noseN; j++) {
      this.noseDiameters[j] += (this.targetNoseDiameters[j] - this.noseDiameters[j]) * geomSmooth;
    }
    this.recomputeCoeffs();

    const fc = Math.max(900, Math.min(sampleRate * 0.42, this.fricFreq));
    const w0 = (2 * Math.PI * fc) / sampleRate;
    const Q = this.sourceMode === 'kempelen' ? 4.2 : 2.6;
    const alpha = Math.sin(w0) / (2 * Q);
    const b0 = alpha / (1 + alpha);
    const b2 = -alpha / (1 + alpha);
    const a1 = (-2 * Math.cos(w0)) / (1 + alpha);
    const a2 = (1 - alpha) / (1 + alpha);

    for (let n = 0; n < blockLen; n++) {
      this.pitchHz += (this.targetPitchHz - this.pitchHz) * 0.004;
      this.bellows += (this.targetBellows - this.bellows) * 0.006;
      this.voicing += (this.targetVoicing - this.voicing) * 0.008;
      this.tenseness += (this.targetTenseness - this.tenseness) * 0.006;
      this.aspiration += (this.targetAspiration - this.aspiration) * 0.01;
      this.fricative += (this.targetFricative - this.fricative) * 0.01;
      this.fricFreq += (this.targetFricFreq - this.fricFreq) * 0.005;
      this.trill += (this.targetTrill - this.trill) * 0.01;
      this.effectiveLengthCm += (this.targetEffectiveLengthCm - this.effectiveLengthCm) * 0.003;

      this.vibPhase += 5.4 / sampleRate;
      if (this.vibPhase >= 1) this.vibPhase -= 1;
      const vib = this.sourceMode === 'kempelen' ? 0.0025 : this.vibratoDepth;
      const instPitch = this.pitchHz * (1.0 + vib * Math.sin(2 * Math.PI * this.vibPhase));

      this.trillPhase += 26.5 / sampleRate;
      if (this.trillPhase >= 1) this.trillPhase -= 1;
      const trillWave = 0.5 + 0.5 * Math.sin(2 * Math.PI * this.trillPhase);
      const trillMod = 1.0 - this.trill * (0.68 * (1.0 - trillWave));

      this.glottisPhase += instPitch / sampleRate;
      if (this.glottisPhase >= 1.0) this.glottisPhase -= 1.0;

      const rawGlot = this.sourceMode === 'kempelen'
        ? this.sampleKempelenReed(this.glottisPhase, this.tenseness)
        : this.sampleHumanGlottis(this.glottisPhase, this.tenseness);

      const white = Math.random() * 2 - 1;
      this.aspLp += 0.25 * (white - this.aspLp);
      const breathAmt = (1.0 - this.tenseness) * 0.16 * this.voicing + this.aspiration * 0.45;
      const glottalSignal = this.bellows * trillMod * (rawGlot * this.voicing + this.aspLp * breathAmt);

      const bp = b0 * white + b2 * this.bpX2 - a1 * this.bpY1 - a2 * this.bpY2;
      this.bpX2 = this.bpX1; this.bpX1 = white;
      this.bpY2 = this.bpY1; this.bpY1 = bp;

      let autoFric = 0;
      if (this.minConstrictionD > 0.04 && this.minConstrictionD < 0.46) {
        autoFric = (0.46 - this.minConstrictionD) / 0.42;
      }
      const totalFric = Math.max(this.fricative, autoFric * 0.65) * this.bellows;
      const turbIdx = this.minConstrictionIdx > 0 ? this.minConstrictionIdx : 36;

      const fSub = (this.N * SPEED_OF_SOUND_CM_S) / Math.max(11.0, this.effectiveLengthCm);
      const stepsPerSample = fSub / sampleRate;
      this.subAccum += stepsPerSample;

      while (this.subAccum >= 1.0) {
        this.prevWgOut = this.currWgOut;
        this.currWgOut = this.stepWaveguide(glottalSignal * 0.42, turbIdx, totalFric * bp * 0.24);
        this.subAccum -= 1.0;
      }
      const wgInterp = this.prevWgOut + (this.currWgOut - this.prevWgOut) * this.subAccum;

      const whistleOut = bp * this.fricative * this.bellows * 0.14;
      const rawOut = (wgInterp * 3.8 + whistleOut) * this.masterGain;

      const dcOut = rawOut - this.dcPrevX + 0.995 * this.dcPrevY;
      this.dcPrevX = rawOut;
      this.dcPrevY = dcOut;
      const clipped = Math.tanh(dcOut * 0.95);

      out[n] = clipped;
      this.rmsAccum += clipped * clipped;
      this.rmsSamples++;
    }

    this.frameCounter++;
    if (this.frameCounter >= 12) {
      this.frameCounter = 0;
      const oralP = new Float32Array(this.N);
      for (let i = 0; i < this.N; i++) oralP[i] = this.R[i] + this.L[i];
      const nasalP = new Float32Array(this.noseN);
      for (let j = 0; j < this.noseN; j++) nasalP[j] = this.noseR[j] + this.noseL[j];
      const rms = Math.sqrt(this.rmsAccum / Math.max(1, this.rmsSamples));
      this.rmsAccum = 0;
      this.rmsSamples = 0;
      this.port.postMessage({ type: 'telemetry', oralP, nasalP, rms });
    }
    return true;
  }
}

registerProcessor('vocal-tract-processor', VocalTractProcessor);
