// Lógica de la página: cámara -> MediaPipe Holistic -> detectar inicio/fin de la seña -> preprocesar -> modelo.
{
const $ = id => document.getElementById(id);
const DESC = {
  ABRIR: "Dos manos juntas frente a la cara que se separan", ABURRIDO: "Índice junto a la nariz", AGUA: "Pulgar arriba que sube a la boca",
  AMIGO: "Dos manos curvadas frente al pecho", AYUDAR: "Pulgar arriba sobre la palma, hacia adelante", BIEN: "Pulgar arriba hacia adelante",
  CASA: "Manos en forma de techo frente a la cara", CHAU: "Mano junto a la cabeza que se abre y cierra", DONDE: "Dos manos abiertas con dedos en movimiento",
  ENTENDER: "Manos abiertas y luego índice junto a la cabeza", ESPERAR: "Dos manos abiertas hacia adelante, repetido", GRACIAS: "Manos desde la boca hacia adelante",
  HOLA: "Mano en la frente, como saludo", HOMBRE: "Índice junto a la mejilla", LO_SIENTO: "Puño que gira sobre el pecho"
};
let pesos = null, holistic = null, automatico = true, grabando = false, filas = [], previos = [], conMano = 0, sinMano = 0;
let ancho = 4, alto = 3, modoArchivo = false, finVideo = null;
// cambio1: mostrar en pantalla cualquier error (en el celular no se ve la consola)
const mostrarError = m => { $("aviso").style.display = "grid"; $("aviso").textContent = "Error: " + m; };
window.addEventListener("error", e => mostrarError(e.message));
window.addEventListener("unhandledrejection", e => mostrarError(e.reason && e.reason.message ? e.reason.message : String(e.reason)));
const MAXF = 150, MARGEN = 8;
// cambio4: en celulares se usa MediaPipe Tasks (HolisticLandmarker); en la laptop, MediaPipe Holistic clásico.
// Se puede forzar con ?motor=tasks o ?motor=clasico en la URL.
const MOVIL = /Android|iPhone|iPad/i.test(navigator.userAgent);
// cambio7: el motor por defecto vuelve a ser el Holistic clásico en todos los equipos (el validado contra Python)
const MOTOR = new URLSearchParams(location.search).get("motor") || "clasico";
const TASKS_VER = "1.3.0";
let tareas = null, ultimoTs = 0;
const tsMonotono = () => (ultimoTs = Math.max(ultimoTs + 1, Math.round(performance.now())));

const umbral = () => parseFloat($("umbral").value);
$("umbral").addEventListener("input", () => ($("vu").textContent = Math.round(umbral() * 100) + " %"));

function aFila(r) {                                           // 23 puntos de pose + mano izq. + mano der. = 65
  const arr = (lms, n) => Array.from({ length: n }, (_, i) => lms && lms[i] ? [lms[i].x, lms[i].y, lms[i].z] : [NaN, NaN, NaN]);
  return [...arr(r.poseLandmarks, 23), ...arr(r.leftHandLandmarks, 21), ...arr(r.rightHandLandmarks, 21)];
}

function dibujar(r) {
  const c = $("lienzo"), x = c.getContext("2d");
  c.width = ancho; c.height = alto; x.clearRect(0, 0, ancho, alto);
  const pts = (l, col, rad) => { if (!l) return; x.fillStyle = col; for (const p of l) { x.beginPath(); x.arc(p.x * ancho, p.y * alto, rad, 0, 7); x.fill(); } };
  pts(r.poseLandmarks && r.poseLandmarks.slice(0, 23), "#ffb400", 4); pts(r.leftHandLandmarks, "#00a05a", 3); pts(r.rightHandLandmarks, "#0a5cff", 3);
}

function clasificar(frames) {
  const t0 = performance.now();
  const r = LSP.preprocesarCrudo(frames, ancho / alto);
  if (r.error) { mostrar(null, r.error); return null; }
  const p = LSP.predecir(pesos, r.f), ms = performance.now() - t0;
  const orden = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(([v, i]) => [pesos.clases[i], v]);
  mostrar(orden, null, ms);
  return orden;
}

function mostrar(top, error, ms) {
  if (!top) { $("palabra").textContent = "—"; $("conf").textContent = "Seña no válida: " + error; $("top3").innerHTML = ""; return; }
  const [pal, pr] = top[0], ok = pr >= umbral();
  $("palabra").textContent = ok ? pal.replace("_", " ") : "¿" + pal.replace("_", " ") + "?";
  $("palabra").style.color = ok ? "var(--verde)" : "var(--ambar)";
  $("conf").textContent = (ok ? "Confianza " : "No seguro: ") + Math.round(pr * 100) + " %";
  $("top3").innerHTML = top.map(([c, v]) => `<div class="barra"><span>${c.replace("_", " ")}</span><span class="f"><i style="width:${(v * 100).toFixed(1)}%"></i></span><span>${Math.round(v * 100)} %</span></div>`).join("");
  $("tiempo").textContent = `Tiempo de predicción: ${ms.toFixed(0)} ms`;
  const li = document.createElement("li"); li.textContent = `${pal.replace("_", " ")} (${Math.round(pr * 100)} %)`; $("hist").prepend(li);
}

function alResultado(r) {
  dibujar(r);
  if (modoArchivo) { filas.push(aFila(r)); return; }
  const fila = aFila(r), hay = !!(r.leftHandLandmarks || r.rightHandLandmarks);
  let terminar = false;
  if (automatico) {
    conMano = hay ? conMano + 1 : 0; sinMano = hay ? 0 : sinMano + 1;
    if (!grabando && conMano >= 3) { grabando = true; filas = previos.slice(); }
    if (grabando) { filas.push(fila); if (sinMano >= 12 || filas.length >= MAXF) terminar = true; }
    else { previos.push(fila); if (previos.length > MARGEN) previos.shift(); }
  } else if (grabando) { filas.push(fila); if (filas.length >= MAXF) terminar = true; }
  $("grabando").style.display = grabando ? "block" : "none";
  if (terminar) { grabando = false; $("grabando").style.display = "none"; clasificar(filas); filas = []; previos = []; }
}

// cambio5: convierte el resultado de Tasks al mismo formato del Holistic clásico
function desdeTasks(r) {
  const o = { poseLandmarks: r.poseLandmarks && r.poseLandmarks[0], leftHandLandmarks: r.leftHandLandmarks && r.leftHandLandmarks[0],
              rightHandLandmarks: r.rightHandLandmarks && r.rightHandLandmarks[0] };
  for (const k of Object.keys(o)) if (o[k] && !o[k].length) o[k] = undefined;
  // si la mano "izquierda" está más cerca de la muñeca derecha del cuerpo (y al revés), se intercambian
  const P = o.poseLandmarks, d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  if (P && P[15] && P[16]) {
    const L = o.leftHandLandmarks, R = o.rightHandLandmarks;
    const malL = L && d(L[0], P[16]) < d(L[0], P[15]), malR = R && d(R[0], P[15]) < d(R[0], P[16]);
    if ((L && R && malL && malR) || (L && !R && malL) || (R && !L && malR)) { o.leftHandLandmarks = R; o.rightHandLandmarks = L; }
  }
  return o;
}

async function iniciarTasks() {
  const v = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VER}/vision_bundle.mjs`);
  const archivos = await v.FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VER}/wasm`);
  tareas = await v.HolisticLandmarker.createFromOptions(archivos, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task", delegate: "CPU" },
    runningMode: "VIDEO", minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minHandLandmarksConfidence: 0.5
  });
}

// cambio6: una sola función para procesar un frame con el motor elegido
async function procesar(img) {
  if (MOTOR === "tasks") alResultado(desdeTasks(tareas.detectForVideo(img, tsMonotono())));
  else await holistic.send({ image: img });
}
const motorListo = () => (MOTOR === "tasks" ? !!tareas : !!holistic);
async function iniciarMotor() {
  const limite = new Promise((_, no) => setTimeout(() => no(new Error("MediaPipe no terminó de cargar en 90 s. Revisa la conexión.")), 90000));
  await Promise.race([MOTOR === "tasks" ? iniciarTasks() : iniciarHolistic(), limite]);
}

async function iniciarHolistic() {
  holistic = new Holistic({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/${f}` });
  holistic.setOptions({ modelComplexity: 1, smoothLandmarks: true, refineFaceLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  holistic.onResults(alResultado);
  await holistic.initialize();
}

async function bucleCamara() {
  const v = $("video");
  const paso = async () => {
    if (!modoArchivo && v.readyState >= 2) { ancho = v.videoWidth; alto = v.videoHeight; await procesar(v); }
    requestAnimationFrame(paso);
  };
  paso();
}

$("bCam").addEventListener("click", async () => {
  $("bCam").disabled = true; $("aviso").textContent = "Pidiendo permiso para la cámara…";
  try {
    // cambio3: en el celular se pide la cámara frontal y una resolución más baja
    const movil = /Android|iPhone|iPad/i.test(navigator.userAgent);
    const s = await navigator.mediaDevices.getUserMedia({ video: movil ? { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } : { width: 1280, height: 720 }, audio: false });
    const v = $("video"); v.srcObject = s; await v.play();
    $("aviso").textContent = "Cargando MediaPipe (puede tardar hasta un minuto en el celular)…"; if (!motorListo()) await iniciarMotor();
    $("aviso").style.display = "none"; $("bModo").disabled = false; $("estado").textContent = "Listo. Haz una seña.";
    modoArchivo = false; $("vista").classList.remove("archivo"); bucleCamara();
  } catch (e) { $("aviso").textContent = "No se pudo usar la cámara: " + e.message; $("bCam").disabled = false; }
});

$("bModo").addEventListener("click", () => {
  automatico = !automatico; grabando = false; filas = [];
  $("bModo").textContent = "Modo: " + (automatico ? "automático" : "manual"); $("bManual").disabled = automatico;
});
$("bManual").addEventListener("click", () => {
  if (!grabando) { grabando = true; filas = []; $("bManual").textContent = "Terminar seña"; }
  else { grabando = false; $("bManual").textContent = "Empezar seña"; clasificar(filas); filas = []; }
});

// Probar con un archivo de video: se procesan sus frames uno por uno y se clasifica el video completo.
$("archivo").addEventListener("change", async e => {
  const f = e.target.files[0]; if (!f) return;
  const v = $("video"); if (v.srcObject) { v.srcObject.getTracks().forEach(t => t.stop()); v.srcObject = null; }
  modoArchivo = true; $("vista").classList.add("archivo"); $("bCam").disabled = false; filas = [];
  $("aviso").style.display = "grid"; $("aviso").textContent = "Procesando el video…";
  if (!motorListo()) await iniciarMotor();
  if (MOTOR !== "tasks" && holistic.reset) holistic.reset();
  v.src = URL.createObjectURL(f); v.muted = true;
  await new Promise(r => (v.onloadeddata = r));
  ancho = v.videoWidth; alto = v.videoHeight;
  const fps = 30, n = Math.max(1, Math.floor(v.duration * fps));
  for (let i = 0; i < n; i++) {
    v.currentTime = Math.min(i / fps, v.duration - 0.001);
    await new Promise(r => (v.onseeked = r));
    await procesar(v);
    $("aviso").textContent = `Procesando el video… ${Math.round((i + 1) / n * 100)} %`;
  }
  $("aviso").style.display = "none";
  const top = clasificar(filas);
  $("estado").textContent = `Video "${f.name}": ${n} frames` + (top ? ` → ${top[0][0]} ${Math.round(top[0][1] * 100)} %` : "");
  modoArchivo = false; e.target.value = "";
});

$("grid").innerHTML = Object.entries(DESC).map(([c, d]) => `<div><b>${c.replace("_", " ")}</b>${d}</div>`).join("");

$("tiempo").textContent = "Motor: " + (MOTOR === "tasks" ? "MediaPipe Tasks" : "MediaPipe Holistic");
fetch("modelo/pesos.json").then(r => r.json()).then(p => { pesos = p; $("estado").textContent = "Modelo listo. Activa la cámara o prueba con un video."; })
  .catch(() => ($("estado").textContent = "No se pudo cargar el modelo."));
}
