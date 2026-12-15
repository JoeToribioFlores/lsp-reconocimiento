// Preprocesamiento: traducción a JavaScript de src/lsp_comun.py (preprocesar_crudo).
// Entrada: lm = arreglo de frames; cada frame es un arreglo de 65 puntos [x, y, z] (NaN si no se detectó).
// Salida: { f: Float32Array(48*198) } o { error: motivo }.
(function (global) {
  const N_PUNTOS = 65, T_OBJ = 48, MARGEN = 8, MAX_HUECO = 6;
  const BLOQUES = [[0, 23], [23, 44], [44, 65]];          // pose, mano izquierda, mano derecha
  const PARES_POSE = [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22]];
  const PERM = Array.from({ length: N_PUNTOS }, (_, i) => i);
  for (const [a, b] of PARES_POSE) { PERM[a] = b; PERM[b] = a; }
  for (let i = 0; i < 21; i++) { PERM[23 + i] = 44 + i; PERM[44 + i] = 23 + i; }

  const copiar = lm => lm.map(fr => fr.map(p => p.slice()));
  const presenteBloque = (fr, [a, b]) => { for (let i = a; i < b; i++) if (!Number.isNaN(fr[i][0])) return true; return false; };
  const hayMano = fr => { for (let i = 23; i < 65; i++) if (!Number.isNaN(fr[i][0])) return true; return false; };

  function mediana(v) {                                     // como np.nanmedian
    const s = v.filter(x => !Number.isNaN(x)).sort((a, b) => a - b);
    if (!s.length) return NaN;
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  function redondearPar(x) {                                // como np.rint (mitades al par)
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1; if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  function desplazamiento(lm, idx, aspecto) {
    let s = 0;
    for (let t = 1; t < lm.length; t++) {
      const dx = (lm[t][idx][0] - lm[t - 1][idx][0]) * aspecto, dy = lm[t][idx][1] - lm[t - 1][idx][1];
      const d = Math.hypot(dx, dy);
      if (!Number.isNaN(d)) s += d;
    }
    return s;
  }
  function manoDominante(lm, aspecto) {
    const di = desplazamiento(lm, 23, aspecto), dd = desplazamiento(lm, 44, aspecto);
    if (Math.abs(di - dd) > 1e-9) return di > dd ? "izquierda" : "derecha";
    const pi = lm.filter(fr => !Number.isNaN(fr[23][0])).length, pd = lm.filter(fr => !Number.isNaN(fr[44][0])).length;
    return pi > pd ? "izquierda" : "derecha";
  }
  const espejar = lm => lm.map(fr => PERM.map(j => [1 - fr[j][0], fr[j][1], fr[j][2]]));

  function interpolar(lm) {
    const out = copiar(lm);
    for (const sl of BLOQUES) {
      const idx = [];
      for (let t = 0; t < out.length; t++) if (presenteBloque(out[t], sl)) idx.push(t);
      for (let k = 0; k + 1 < idx.length; k++) {
        const a = idx[k], b = idx[k + 1], n = b - a - 1;
        if (n > 0 && n <= MAX_HUECO) {
          for (let j = 1; j <= n; j++) {
            const w = j / (n + 1);
            for (let i = sl[0]; i < sl[1]; i++) for (let c = 0; c < 3; c++)
              out[a + j][i][c] = (1 - w) * out[a][i][c] + w * out[b][i][c];
          }
        }
      }
    }
    return out;
  }
  function recortar(lm) {
    const idx = []; for (let t = 0; t < lm.length; t++) if (hayMano(lm[t])) idx.push(t);
    const ini = Math.max(idx[0] - MARGEN, 0), fin = Math.min(idx[idx.length - 1] + MARGEN, lm.length - 1);
    return lm.slice(ini, fin + 1);
  }
  function remuestrear(lm) {
    const L = lm.length, out = [];
    for (let k = 0; k < T_OBJ; k++) {
      const pos = T_OBJ === 1 ? 0 : k * (L - 1) / (T_OBJ - 1);
      const i0 = Math.floor(pos), i1 = Math.min(i0 + 1, L - 1), w = pos - i0, cerca = redondearPar(pos);
      const fr = new Array(N_PUNTOS);
      for (const sl of BLOQUES) {
        const ambos = presenteBloque(lm[i0], sl) && presenteBloque(lm[i1], sl);
        for (let i = sl[0]; i < sl[1]; i++)
          fr[i] = ambos ? [0, 1, 2].map(c => (1 - w) * lm[i0][i][c] + w * lm[i1][i][c]) : lm[cerca][i].slice();
      }
      out.push(fr);
    }
    return out;
  }
  function normalizarHombros(lm) {
    const cx = mediana(lm.map(fr => (fr[11][0] + fr[12][0]) / 2)), cy = mediana(lm.map(fr => (fr[11][1] + fr[12][1]) / 2));
    const esc = mediana(lm.map(fr => Math.hypot(fr[11][0] - fr[12][0], fr[11][1] - fr[12][1])));
    if (!(esc > 1e-3)) return null;
    const out = lm.map(fr => fr.map(p => [(p[0] - cx) / esc, (p[1] - cy) / esc, p[2] / esc]));
    for (const fr of out) for (const s of [23, 44]) {
      const mx = fr[s][0], my = fr[s][1];
      for (let i = s + 1; i < s + 21; i++) { fr[i][0] -= mx; fr[i][1] -= my; }
    }
    return out;
  }
  function aFeatures(lm) {
    const f = new Float32Array(T_OBJ * 198);
    lm.forEach((fr, t) => {
      let o = t * 198;
      for (let i = 0; i < N_PUNTOS; i++) for (let c = 0; c < 3; c++) { const v = fr[i][c]; f[o++] = Number.isNaN(v) ? 0 : v; }
      for (const sl of BLOQUES) f[o++] = presenteBloque(fr, sl) ? 1 : 0;
    });
    return f;
  }

  function preprocesarCrudo(lm, aspecto) {
    if (!lm.length) return { error: "sin frames" };
    if (!lm.some(hayMano)) return { error: "sin manos" };
    if (lm.every(fr => Number.isNaN(fr[11][0]) || Number.isNaN(fr[12][0]))) return { error: "sin hombros" };
    const dom = manoDominante(lm, aspecto);
    let x = dom === "izquierda" ? espejar(lm) : copiar(lm);
    x = x.map(fr => fr.map(p => [p[0] * aspecto, p[1], p[2] * aspecto]));   // corregir aspecto
    x = normalizarHombros(remuestrear(recortar(interpolar(x))));
    if (!x) return { error: "sin hombros válidos" };
    const f = aFeatures(x);
    if (f.some(v => !Number.isFinite(v))) return { error: "valores no finitos" };
    return { f, dominante: dom };
  }
  global.LSP = Object.assign(global.LSP || {}, { preprocesarCrudo, T_OBJ });
  if (typeof module !== "undefined") module.exports = global.LSP;
})(typeof window !== "undefined" ? window : globalThis);
