(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.CipherEngine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

  const ENIGMA_ROTORS = {
    I:   { wiring: 'EKMFLGDQVZNTOWYHXUSPAIBRCJ', notch: 'Q', label: 'Rotor I (1930)' },
    II:  { wiring: 'AJDKSIRUXBLHWTMCQGZNPYFVOE', notch: 'E', label: 'Rotor II (1930)' },
    III: { wiring: 'BDFHJLCPRTXVZNYEIWGAKMUSQO', notch: 'V', label: 'Rotor III (1930)' },
    IV:  { wiring: 'ESOVPZJAYQUIRHXLNFTGKDCMWB', notch: 'J', label: 'Rotor IV (1938)' },
    V:   { wiring: 'VZBRGITYUPSDNHLXAWMJQOFECK', notch: 'Z', label: 'Rotor V (1938)' },
  };

  const ENIGMA_REFLECTORS = {
    A: { wiring: 'EJMZALYXVBWFCRQUONTSPIKHGD', label: 'UKW-A (1930)' },
    B: { wiring: 'YRUHQSLDPXNGOKMIEBFZCWVJAT', label: 'UKW-B (1937)' },
    C: { wiring: 'FVPJIAOYEDRZXWGCTKUQSBNMHL', label: 'UKW-C (1940)' },
  };

  // Precomputed fast lookup tables
  const FWD = {};
  const INV = {};
  const NOTCH_IDX = {};
  for (const name of Object.keys(ENIGMA_ROTORS)) {
    const w = ENIGMA_ROTORS[name].wiring;
    const f = new Uint8Array(26);
    const inv = new Uint8Array(26);
    for (let i = 0; i < 26; i++) {
      const v = w.charCodeAt(i) - 65;
      f[i] = v;
      inv[v] = i;
    }
    FWD[name] = f;
    INV[name] = inv;
    NOTCH_IDX[name] = ENIGMA_ROTORS[name].notch.charCodeAt(0) - 65;
  }

  const REF_TBL = {};
  for (const name of Object.keys(ENIGMA_REFLECTORS)) {
    const w = ENIGMA_REFLECTORS[name].wiring;
    const t = new Uint8Array(26);
    for (let i = 0; i < 26; i++) t[i] = w.charCodeAt(i) - 65;
    REF_TBL[name] = t;
  }

  function mod26(n) {
    return ((n % 26) + 26) % 26;
  }

  function idx(ch) {
    return ch.toUpperCase().charCodeAt(0) - 65;
  }

  function chr(i) {
    return ALPHA[mod26(i)];
  }

  function parsePlugboard(str) {
    const map = new Uint8Array(26);
    for (let i = 0; i < 26; i++) map[i] = i;
    const pairs = [];
    const used = new Set();
    if (!str) return { map, pairs };
    const tokens = str.toUpperCase().replace(/[^A-Z]/g, ' ').trim().split(/\s+/);
    for (const tok of tokens) {
      if (tok.length === 2) {
        const a = tok.charCodeAt(0) - 65;
        const b = tok.charCodeAt(1) - 65;
        if (a !== b && !used.has(a) && !used.has(b) && pairs.length < 13) {
          used.add(a);
          used.add(b);
          map[a] = b;
          map[b] = a;
          pairs.push(tok);
        }
      }
    }
    return { map, pairs };
  }

  function randomPlugboard(numPairs, rng) {
    const rand = rng || Math.random;
    const letters = ALPHA.split('');
    for (let i = letters.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = letters[i];
      letters[i] = letters[j];
      letters[j] = tmp;
    }
    const pairs = [];
    const n = Math.min(13, Math.max(0, numPairs));
    for (let i = 0; i < n; i++) {
      const a = letters[2 * i];
      const b = letters[2 * i + 1];
      pairs.push(a < b ? a + b : b + a);
    }
    pairs.sort();
    return pairs.join(' ');
  }

  // ==================== ENIGMA I / M3 ====================
  class EnigmaMachine {
    constructor(opts) {
      const o = opts || {};
      this.rotorNames = (o.rotors || ['I', 'II', 'III']).slice(0, 3);
      this.reflectorName = o.reflector || 'B';
      this.rings = [0, 0, 0];
      this.pos = [0, 0, 0];
      this.setRings(o.rings || 'AAA');
      this.setPos(o.pos || 'AAA');
      this.setPlugboard(o.plugboard || '');
    }

    setRotors(names) {
      this.rotorNames = names.slice(0, 3);
    }

    setReflector(name) {
      this.reflectorName = name;
    }

    setRings(str) {
      const clean = (str || 'AAA').toUpperCase().replace(/[^A-Z]/g, 'A');
      for (let i = 0; i < 3; i++) this.rings[i] = (clean.charCodeAt(i) || 65) - 65;
    }

    setPos(str) {
      const clean = (str || 'AAA').toUpperCase().replace(/[^A-Z]/g, 'A');
      for (let i = 0; i < 3; i++) this.pos[i] = (clean.charCodeAt(i) || 65) - 65;
    }

    getPosString() {
      return chr(this.pos[0]) + chr(this.pos[1]) + chr(this.pos[2]);
    }

    getRingsString() {
      return chr(this.rings[0]) + chr(this.rings[1]) + chr(this.rings[2]);
    }

    setPlugboard(str) {
      const parsed = parsePlugboard(str);
      this.plug = parsed.map;
      this.plugPairs = parsed.pairs;
    }

    clone() {
      return new EnigmaMachine({
        rotors: this.rotorNames,
        reflector: this.reflectorName,
        rings: this.getRingsString(),
        pos: this.getPosString(),
        plugboard: this.plugPairs.join(' '),
      });
    }

    step() {
      const nMid = NOTCH_IDX[this.rotorNames[1]];
      const nRight = NOTCH_IDX[this.rotorNames[2]];
      const midAtNotch = this.pos[1] === nMid;
      const rightAtNotch = this.pos[2] === nRight;
      const before = this.getPosString();
      let doubleStepped = false;
      const moved = [false, false, true];

      if (midAtNotch) {
        this.pos[0] = (this.pos[0] + 1) % 26;
        this.pos[1] = (this.pos[1] + 1) % 26;
        moved[0] = true;
        moved[1] = true;
        doubleStepped = true;
      } else if (rightAtNotch) {
        this.pos[1] = (this.pos[1] + 1) % 26;
        moved[1] = true;
      }
      this.pos[2] = (this.pos[2] + 1) % 26;

      return {
        before,
        after: this.getPosString(),
        moved,
        doubleStepped,
        midAtNotch,
        rightAtNotch,
      };
    }

    traceAtCurrent(inputIdx) {
      const fwd0 = FWD[this.rotorNames[0]];
      const fwd1 = FWD[this.rotorNames[1]];
      const fwd2 = FWD[this.rotorNames[2]];
      const inv0 = INV[this.rotorNames[0]];
      const inv1 = INV[this.rotorNames[1]];
      const inv2 = INV[this.rotorNames[2]];
      const ref = REF_TBL[this.reflectorName];

      const s0 = mod26(this.pos[0] - this.rings[0]);
      const s1 = mod26(this.pos[1] - this.rings[1]);
      const s2 = mod26(this.pos[2] - this.rings[2]);

      const afterPlugIn = this.plug[inputIdx];
      const afterR2Fwd = mod26(fwd2[mod26(afterPlugIn + s2)] - s2);
      const afterR1Fwd = mod26(fwd1[mod26(afterR2Fwd + s1)] - s1);
      const afterR0Fwd = mod26(fwd0[mod26(afterR1Fwd + s0)] - s0);
      const afterRef = ref[afterR0Fwd];
      const afterR0Rev = mod26(inv0[mod26(afterRef + s0)] - s0);
      const afterR1Rev = mod26(inv1[mod26(afterR0Rev + s1)] - s1);
      const afterR2Rev = mod26(inv2[mod26(afterR1Rev + s2)] - s2);
      const outIdx = this.plug[afterR2Rev];

      return {
        input: inputIdx,
        output: outIdx,
        inputChar: chr(inputIdx),
        outputChar: chr(outIdx),
        pos: this.getPosString(),
        // 10-stage node indices (0..25 in stator/frame coordinates)
        forward: [inputIdx, afterPlugIn, afterR2Fwd, afterR1Fwd, afterR0Fwd],
        backward: [afterRef, afterR0Rev, afterR1Rev, afterR2Rev, outIdx],
      };
    }

    pressKey(ch) {
      const clean = ch.toUpperCase();
      if (clean < 'A' || clean > 'Z') return null;
      const stepInfo = this.step();
      const trace = this.traceAtCurrent(clean.charCodeAt(0) - 65);
      trace.stepInfo = stepInfo;
      return trace;
    }

    process(text) {
      let out = '';
      for (let i = 0; i < text.length; i++) {
        const c = text.charCodeAt(i);
        const upper = c >= 97 && c <= 122 ? c - 32 : c;
        if (upper >= 65 && upper <= 90) {
          this.step();
          out += chr(this.traceAtCurrent(upper - 65).output);
        }
      }
      return out;
    }

    permutationAtCurrent() {
      const p = new Uint8Array(26);
      for (let i = 0; i < 26; i++) {
        p[i] = this.traceAtCurrent(i).output;
      }
      return p;
    }
  }

  // ==================== REJEWSKI 1932 CHARACTERISTIC ENGINE ====================
  function decomposeCycles(perm) {
    const seen = new Uint8Array(26);
    const cycles = [];
    for (let i = 0; i < 26; i++) {
      if (!seen[i]) {
        const cyc = [];
        let cur = i;
        while (!seen[cur]) {
          seen[cur] = 1;
          cyc.push(cur);
          cur = perm[cur];
        }
        cycles.push(cyc);
      }
    }
    cycles.sort((a, b) => b.length - a.length || a[0] - b[0]);
    return cycles;
  }

  function signatureStringFromLens(lens) {
    return lens.join(',');
  }

  function computeRejewskiCharacteristics(opts) {
    const m = new EnigmaMachine(opts);
    const stepPerms = [];
    const positions = [];
    for (let s = 0; s < 6; s++) {
      m.step();
      positions.push(m.getPosString());
      stepPerms.push(m.permutationAtCurrent());
    }
    const pairs = [
      { name: 'AD', i: 0, j: 3 },
      { name: 'BE', i: 1, j: 4 },
      { name: 'CF', i: 2, j: 5 },
    ];
    const results = pairs.map(({ name, i, j }) => {
      const perm = new Uint8Array(26);
      const pi = stepPerms[i];
      const pj = stepPerms[j];
      // Left-to-right: first A (maps c1 -> x since A=A^-1), then D (maps x -> c4)
      for (let x = 0; x < 26; x++) {
        perm[x] = pj[pi[x]];
      }
      const cycles = decomposeCycles(perm);
      const lengths = cycles.map((c) => c.length);
      let pairedValid = lengths.length % 2 === 0;
      for (let k = 0; k < lengths.length; k += 2) {
        if (lengths[k] !== lengths[k + 1]) pairedValid = false;
      }
      return { name, perm, cycles, lengths, pairedValid };
    });

    const fullSignature = results.map((r) => signatureStringFromLens(r.lengths)).join('|');
    return {
      positions,
      stepPerms,
      characteristics: results,
      fullSignature,
    };
  }

  // Simulate N intercepted double-enciphered message keys (XYZXYZ -> c1..c6)
  function simulateIntercepts(opts, count, seed) {
    let s = (seed >>> 0) || 19321209;
    function rand() {
      s = (1664525 * s + 1013904223) >>> 0;
      return s / 4294967296;
    }
    const base = new EnigmaMachine(opts);
    const stepPerms = [];
    for (let k = 0; k < 6; k++) {
      base.step();
      stepPerms.push(base.permutationAtCurrent());
    }
    const observed = [new Int8Array(26).fill(-1), new Int8Array(26).fill(-1), new Int8Array(26).fill(-1)];
    const sampleIndicators = [];
    for (let n = 0; n < count; n++) {
      const k0 = Math.floor(rand() * 26);
      const k1 = Math.floor(rand() * 26);
      const k2 = Math.floor(rand() * 26);
      const c0 = stepPerms[0][k0];
      const c1 = stepPerms[1][k1];
      const c2 = stepPerms[2][k2];
      const c3 = stepPerms[3][k0];
      const c4 = stepPerms[4][k1];
      const c5 = stepPerms[5][k2];
      observed[0][c0] = c3;
      observed[1][c1] = c4;
      observed[2][c2] = c5;
      if (n < 12) {
        sampleIndicators.push({
          plainKey: chr(k0) + chr(k1) + chr(k2),
          cipher6: chr(c0) + chr(c1) + chr(c2) + chr(c3) + chr(c4) + chr(c5),
        });
      }
    }
    const edgeCounts = observed.map((arr) => {
      let c = 0;
      for (let i = 0; i < 26; i++) if (arr[i] !== -1) c++;
      return c;
    });
    return { observed, edgeCounts, sampleIndicators };
  }

  // Fast in-memory Rejewski Cyclometer scan over all 17,576 positions for a rotor order & reflector (0 plugboard!)
  function scanCyclometerCatalog(rotorNames, reflectorName, targetSignature) {
    const r0 = FWD[rotorNames[0]];
    const r1 = FWD[rotorNames[1]];
    const r2 = FWD[rotorNames[2]];
    const i0 = INV[rotorNames[0]];
    const i1 = INV[rotorNames[1]];
    const i2 = INV[rotorNames[2]];
    const n1 = NOTCH_IDX[rotorNames[1]];
    const n2 = NOTCH_IDX[rotorNames[2]];
    const ref = REF_TBL[reflectorName];

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const matches = [];
    const maps = [
      new Uint8Array(26),
      new Uint8Array(26),
      new Uint8Array(26),
      new Uint8Array(26),
      new Uint8Array(26),
      new Uint8Array(26),
    ];
    const lensBuf = new Uint8Array(26);

    for (let a = 0; a < 26; a++) {
      for (let b = 0; b < 26; b++) {
        for (let c = 0; c < 26; c++) {
          let p0 = a;
          let p1 = b;
          let p2 = c;

          for (let step = 0; step < 6; step++) {
            if (p1 === n1) {
              p0 = p0 === 25 ? 0 : p0 + 1;
              p1 = p1 === 25 ? 0 : p1 + 1;
            } else if (p2 === n2) {
              p1 = p1 === 25 ? 0 : p1 + 1;
            }
            p2 = p2 === 25 ? 0 : p2 + 1;

            const m = maps[step];
            for (let x = 0; x < 26; x++) {
              let t = x + p2;
              if (t >= 26) t -= 26;
              let y = r2[t] - p2;
              if (y < 0) y += 26;

              t = y + p1;
              if (t >= 26) t -= 26;
              y = r1[t] - p1;
              if (y < 0) y += 26;

              t = y + p0;
              if (t >= 26) t -= 26;
              y = r0[t] - p0;
              if (y < 0) y += 26;

              y = ref[y];

              t = y + p0;
              if (t >= 26) t -= 26;
              y = i0[t] - p0;
              if (y < 0) y += 26;

              t = y + p1;
              if (t >= 26) t -= 26;
              y = i1[t] - p1;
              if (y < 0) y += 26;

              t = y + p2;
              if (t >= 26) t -= 26;
              y = i2[t] - p2;
              if (y < 0) y += 26;

              m[x] = y;
            }
          }

          // Compute 3 cycle-length signatures quickly
          let sig = '';
          for (let k = 0; k < 3; k++) {
            const mu = maps[k];
            const mv = maps[k + 3];
            let seenMask = 0;
            let nLens = 0;
            for (let s = 0; s < 26; s++) {
              const bit = 1 << s;
              if (!(seenMask & bit)) {
                let cur = s;
                let L = 0;
                while (!(seenMask & (1 << cur))) {
                  seenMask |= 1 << cur;
                  cur = mv[mu[cur]];
                  L++;
                }
                lensBuf[nLens++] = L;
              }
            }
            // Insertion sort descending on small nLens (<= 26)
            for (let p = 1; p < nLens; p++) {
              const val = lensBuf[p];
              let q = p - 1;
              while (q >= 0 && lensBuf[q] < val) {
                lensBuf[q + 1] = lensBuf[q];
                q--;
              }
              lensBuf[q + 1] = val;
            }
            if (k > 0) sig += '|';
            for (let p = 0; p < nLens; p++) {
              if (p > 0) sig += ',';
              sig += lensBuf[p];
            }
          }

          if (sig === targetSignature) {
            matches.push(ALPHA[a] + ALPHA[b] + ALPHA[c]);
          }
        }
      }
    }

    const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return {
      scanned: 17576,
      matches,
      elapsedMs,
    };
  }

  // ==================== CHAOCIPHER (BYRNE 1918 / RUBIN 2010) ====================
  const CHAOCIPHER_DEFAULT_LEFT = 'HXUCZVAMDSLKPEFJRIGTWOBNYQ';
  const CHAOCIPHER_DEFAULT_RIGHT = 'PTLNBQDEOYSFAVZKGJRIHWXUMC';

  function chaocipherStep(leftStr, rightStr, ch, decrypt) {
    const c = ch.toUpperCase();
    const L = leftStr.split('');
    const R = rightStr.split('');
    const hitIdx = decrypt ? L.indexOf(c) : R.indexOf(c);
    if (hitIdx < 0) return null;
    const outChar = decrypt ? R[hitIdx] : L[hitIdx];

    // Step 1: Rotate both wheels so hitIdx reaches zenith (0)
    const L_rot = L.slice(hitIdx).concat(L.slice(0, hitIdx));
    const R_rot0 = R.slice(hitIdx).concat(R.slice(0, hitIdx));

    // Left permute: extract index 1 (pos 2), shift 2..13 left, insert at nadir index 13 (pos 14)
    const L_extracted = L_rot[1];
    const L_next = [L_rot[0]].concat(L_rot.slice(2, 14), [L_extracted], L_rot.slice(14));

    // Right permute: extra +1 left rotation, extract index 2 (pos 3), shift 3..13 left, insert at nadir index 13 (pos 14)
    const R_rot1 = R_rot0.slice(1).concat(R_rot0.slice(0, 1));
    const R_extracted = R_rot1[2];
    const R_next = R_rot1.slice(0, 2).concat(R_rot1.slice(3, 14), [R_extracted], R_rot1.slice(14));

    return {
      inputChar: c,
      outputChar: outChar,
      hitIdx,
      leftBefore: leftStr,
      rightBefore: rightStr,
      leftRotated: L_rot.join(''),
      rightRotated: R_rot1.join(''),
      leftExtracted: L_extracted,
      rightExtracted: R_extracted,
      leftAfter: L_next.join(''),
      rightAfter: R_next.join(''),
    };
  }

  function chaocipherProcess(text, leftInit, rightInit, decrypt) {
    let L = (leftInit || CHAOCIPHER_DEFAULT_LEFT).toUpperCase();
    let R = (rightInit || CHAOCIPHER_DEFAULT_RIGHT).toUpperCase();
    let output = '';
    const steps = [];
    for (let i = 0; i < text.length; i++) {
      const ch = text[i].toUpperCase();
      if (ch >= 'A' && ch <= 'Z') {
        const st = chaocipherStep(L, R, ch, !!decrypt);
        steps.push(st);
        output += st.outputChar;
        L = st.leftAfter;
        R = st.rightAfter;
      }
    }
    return { output, leftEnd: L, rightEnd: R, steps };
  }

  // ==================== RADIO STATIC GLITCH DUEL ====================
  function runRadioGlitchDuel(plaintext, glitchIndex) {
    const clean = plaintext.toUpperCase().replace(/[^A-Z]/g, '');
    const gi = Math.max(0, Math.min(clean.length - 1, glitchIndex));

    // Enigma encryption & decryption with 1 corrupted ciphertext char
    const eOpts = {
      rotors: ['I', 'II', 'III'],
      reflector: 'B',
      rings: 'AAA',
      pos: 'MCK',
      plugboard: 'AV BS CG DL FU HZ IN KM OW RX',
    };
    const eCt = new EnigmaMachine(eOpts).process(clean);
    const eCtGlitch =
      eCt.slice(0, gi) + chr(idx(eCt[gi]) + 1) + eCt.slice(gi + 1);
    const eDec = new EnigmaMachine(eOpts).process(eCtGlitch);

    // Chaocipher encryption & decryption with 1 corrupted ciphertext char
    const cRes = chaocipherProcess(clean, CHAOCIPHER_DEFAULT_LEFT, CHAOCIPHER_DEFAULT_RIGHT, false);
    const cCt = cRes.output;
    const cCtGlitch =
      cCt.slice(0, gi) + chr(idx(cCt[gi]) + 1) + cCt.slice(gi + 1);
    const cDec = chaocipherProcess(cCtGlitch, CHAOCIPHER_DEFAULT_LEFT, CHAOCIPHER_DEFAULT_RIGHT, true).output;

    let eErrors = 0;
    let cErrors = 0;
    let eSelf = 0;
    let cSelf = 0;
    for (let i = 0; i < clean.length; i++) {
      if (eDec[i] !== clean[i]) eErrors++;
      if (cDec[i] !== clean[i]) cErrors++;
      if (eCt[i] === clean[i]) eSelf++;
      if (cCt[i] === clean[i]) cSelf++;
    }

    return {
      plaintext: clean,
      glitchIndex: gi,
      enigma: {
        ciphertext: eCt,
        glitchedCiphertext: eCtGlitch,
        decrypted: eDec,
        errorCount: eErrors,
        errorPct: (eErrors / clean.length) * 100,
        selfEncCount: eSelf,
      },
      chaocipher: {
        ciphertext: cCt,
        glitchedCiphertext: cCtGlitch,
        decrypted: cDec,
        errorCount: cErrors,
        errorPct: (cErrors / clean.length) * 100,
        selfEncCount: cSelf,
      },
    };
  }

  return {
    ALPHA,
    ENIGMA_ROTORS,
    ENIGMA_REFLECTORS,
    CHAOCIPHER_DEFAULT_LEFT,
    CHAOCIPHER_DEFAULT_RIGHT,
    EnigmaMachine,
    parsePlugboard,
    randomPlugboard,
    decomposeCycles,
    computeRejewskiCharacteristics,
    simulateIntercepts,
    scanCyclometerCatalog,
    chaocipherStep,
    chaocipherProcess,
    runRadioGlitchDuel,
  };
});
