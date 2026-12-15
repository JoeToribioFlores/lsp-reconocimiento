// Modelo en JavaScript puro: Conv1D x2 + BatchNorm + ReLU + MaxPool + BiGRU + Dense (softmax).
// Reproduce la inferencia de Keras con los pesos de web/modelo/pesos.json (exportados por src/exportar_web.py).
(function (global) {
  const sig = x => 1 / (1 + Math.exp(-x));
  function conv1d(x, T, Cin, K, b) {                       // x: Float32Array T*Cin; K: [k][Cin][Cout]; padding "same"
    const k = K.length, Cout = b.length, p = (k - 1) >> 1, y = new Float32Array(T * Cout);
    for (let t = 0; t < T; t++) for (let o = 0; o < Cout; o++) {
      let s = b[o];
      for (let j = 0; j < k; j++) {
        const tt = t + j - p; if (tt < 0 || tt >= T) continue;
        const Kj = K[j], base = tt * Cin;
        for (let c = 0; c < Cin; c++) s += x[base + c] * Kj[c][o];
      }
      y[t * Cout + o] = s;
    }
    return y;
  }
  function bnRelu(x, C, [g, be, mu, va], eps) {
    for (let i = 0; i < x.length; i++) { const c = i % C; const v = (x[i] - mu[c]) / Math.sqrt(va[c] + eps) * g[c] + be[c]; x[i] = v > 0 ? v : 0; }
    return x;
  }
  function maxpool2(x, T, C) {
    const T2 = Math.floor(T / 2), y = new Float32Array(T2 * C);
    for (let t = 0; t < T2; t++) for (let c = 0; c < C; c++) y[t * C + c] = Math.max(x[2 * t * C + c], x[(2 * t + 1) * C + c]);
    return y;
  }
  function gru(x, T, C, [W, U, B], atras) {               // Keras GRU, reset_after=True, compuertas [z, r, h]
    const H = U.length, h = new Float64Array(H);
    for (let s = 0; s < T; s++) {
      const t = atras ? T - 1 - s : s;
      const xi = new Float64Array(3 * H), hr = new Float64Array(3 * H);
      for (let j = 0; j < 3 * H; j++) {
        let a = B[0][j]; for (let c = 0; c < C; c++) a += x[t * C + c] * W[c][j]; xi[j] = a;
        let r = B[1][j]; for (let i = 0; i < H; i++) r += h[i] * U[i][j]; hr[j] = r;
      }
      for (let i = 0; i < H; i++) {
        const z = sig(xi[i] + hr[i]), r = sig(xi[H + i] + hr[H + i]);
        const hh = Math.tanh(xi[2 * H + i] + r * hr[2 * H + i]);
        h[i] = z * h[i] + (1 - z) * hh;
      }
    }
    return h;
  }
  function predecir(P, f) {                                  // f: Float32Array 48*198 -> probabilidades
    const L = P.capas, eps = P.bn_epsilon;
    let x = conv1d(f, 48, 198, L.conv1[0], L.conv1[1]); x = bnRelu(x, 64, L.bn1, eps);
    x = conv1d(x, 48, 64, L.conv2[0], L.conv2[1]); x = bnRelu(x, 64, L.bn2, eps);
    x = maxpool2(x, 48, 64);
    const hf = gru(x, 24, 64, L.gru_adelante, false), hb = gru(x, 24, 64, L.gru_atras, true);
    const v = [...hf, ...hb], [Wd, bd] = L.cabeza, n = bd.length, z = new Float64Array(n);
    for (let o = 0; o < n; o++) { let s = bd[o]; for (let i = 0; i < v.length; i++) s += v[i] * Wd[i][o]; z[o] = s; }
    const m = Math.max(...z), e = Array.from(z, a => Math.exp(a - m)), S = e.reduce((a, b) => a + b, 0);
    return e.map(a => a / S);
  }
  global.LSP = Object.assign(global.LSP || {}, { predecir });
  if (typeof module !== "undefined") module.exports = global.LSP;
})(typeof window !== "undefined" ? window : globalThis);
