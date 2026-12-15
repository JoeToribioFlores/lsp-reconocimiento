// Verifica que la web (JavaScript) da lo mismo que Python con los mismos landmarks.
// Uso: node tests/paridad.js
const fs = require("fs");
const path = require("path");
const LSP = Object.assign({}, require("../web/js/preprocesamiento.js"), require("../web/js/modelo.js"));
const P = JSON.parse(fs.readFileSync(path.join(__dirname, "../web/modelo/pesos.json")));
const F = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures_paridad.json")));
let iguales = 0, maxF = 0, maxP = 0;
for (const c of F.casos) {
  const lm = c.lm.map(fr => fr.map(p => p.map(v => (v === null ? NaN : v))));
  const r = LSP.preprocesarCrudo(lm, c.aspecto);
  if (r.error) { console.log("error", c.clase, r.error); continue; }
  for (let i = 0; i < r.f.length; i++) maxF = Math.max(maxF, Math.abs(r.f[i] - c.features[Math.floor(i / 198)][i % 198]));
  const p = LSP.predecir(P, r.f);
  p.forEach((v, i) => (maxP = Math.max(maxP, Math.abs(v - c.prob[i]))));
  const pj = p.indexOf(Math.max(...p)), pp = c.prob.indexOf(Math.max(...c.prob));
  if (pj === pp) iguales++;
  console.log(`${c.clase.padEnd(10)} ${c.fuente.padEnd(8)} python=${F.clases[pp].padEnd(10)} web=${F.clases[pj].padEnd(10)} conf py ${Math.max(...c.prob).toFixed(4)} web ${Math.max(...p).toFixed(4)}`);
}
console.log(`\nMisma predicción: ${iguales}/${F.casos.length} (${(100 * iguales / F.casos.length).toFixed(1)} %)`);
console.log(`Diferencia máxima en features: ${maxF.toExponential(2)} | en probabilidades: ${maxP.toExponential(2)}`);
