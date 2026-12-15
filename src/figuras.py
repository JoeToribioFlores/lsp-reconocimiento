"""Genera las figuras del README (docs/img/). Uso: python src/figuras.py"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(RAIZ, "docs", "img")
os.makedirs(IMG, exist_ok=True)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def guardar(fig, nombre):
    fig.savefig(os.path.join(IMG, nombre), facecolor="white")
    plt.close(fig)
    print("docs/img/" + nombre)


def videos_por_clase():
    filas = [r for r in csv.DictReader(open(os.path.join(RAIZ, "data/catalogo/videos.csv"), encoding="utf-8")) if r["conjunto"] == "dataset"]
    def grupo(r):
        if r["fuente"] == "propio":
            return "Joe" if r["firmante"].startswith("joe") else "Fabricio"
        return {"lsa64": "LSA64", "iteso": "ITESO-MX-100", "lsc50": "LSC50", "dgi156": "PUCP-DGI156", "aec": "Aprendo en Casa", "v2": "Proyecto LSP v2"}[r["fuente"]]
    grupos = ["Joe", "Fabricio", "ITESO-MX-100", "LSA64", "LSC50", "PUCP-DGI156", "Aprendo en Casa", "Proyecto LSP v2"]
    clases = sorted({r["clase"] for r in filas}, key=lambda c: -sum(r["clase"] == c for r in filas))
    M = np.array([[sum(r["clase"] == c and grupo(r) == g for r in filas) for c in clases] for g in grupos])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    base = np.zeros(len(clases))
    for g, fila, col in zip(grupos, M, SERIES):
        ax.bar(range(len(clases)), fila, bottom=base, color=col, width=0.72, label=g, edgecolor="white", linewidth=1.2)
        base += fila
    for i, t in enumerate(base):
        ax.text(i, t + 0.8, int(t), ha="center", fontsize=9, color=TXT2)
    ax.set_xticks(range(len(clases)), [c.replace("_", " ") for c in clases], rotation=45, ha="right")
    ax.set_ylabel("Videos")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=10)
    ax.set_title(f"Videos por palabra y por fuente ({len(filas)} videos)", loc="left", pad=48, fontweight="bold")
    guardar(fig, "videos_por_clase.png")


def curvas():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, col in zip((1, 2, 3), SERIES):
        h = json.load(open(os.path.join(RAIZ, f"results/historial_etapa{k}.json")))["historial"]
        e = [x["epoca"] for x in h]
        axs[0].plot(e, [x["val_accuracy"] * 100 for x in h], color=col, lw=2, label=f"Etapa {k}")
        axs[1].plot(e, [x["val_loss"] for x in h], color=col, lw=2, label=f"Etapa {k}")
    axs[0].set_title("Precisión en validación (%)", loc="left", fontweight="bold")
    axs[1].set_title("Pérdida en validación", loc="left", fontweight="bold")
    for a in axs:
        a.set_xlabel("Época"); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    axs[0].set_ylim(0, 102)
    axs[1].legend(frameon=False)
    fig.text(0, -0.04, "La pérdida no se compara entre etapas: al descongelar capas se suma su penalización L2.", color=TXT2, fontsize=9)
    guardar(fig, "curvas_entrenamiento.png")


def evaluacion():
    import keras
    d = np.load(os.path.join(RAIZ, "data/landmarks_preprocesados.npz"))
    meta = list(csv.DictReader(open(os.path.join(RAIZ, "data/landmarks_meta.csv"), encoding="utf-8")))
    clases = [str(c).replace("_", " ") for c in d["clases"]]
    m = keras.models.load_model(os.path.join(RAIZ, "models/modelo_final.keras"))
    res = {}
    for conj in ("prueba_interna", "prueba_pucp"):
        idx = np.array([i for i, r in enumerate(meta) if r["conjunto"] == conj])
        res[conj] = (d["y"][idx], m.predict(d["X"][idx].astype(np.float32), verbose=0).argmax(1))
    y, p = res["prueba_interna"]
    n = len(clases); C = np.zeros((n, n), int)
    for a, b in zip(y, p):
        C[a, b] += 1
    fig, ax = plt.subplots(figsize=(8, 7))
    N = C / C.sum(1, keepdims=True)
    ax.imshow(N, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if C[i, j]:
                ax.text(j, i, C[i, j], ha="center", va="center", fontsize=9, color="white" if N[i, j] > 0.5 else TXT)
    ax.set_xticks(range(n), clases, rotation=60, ha="right"); ax.set_yticks(range(n), clases)
    ax.set_xlabel("Palabra predicha"); ax.set_ylabel("Palabra real")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"Matriz de confusión, prueba interna ({(y == p).sum()}/{len(y)} aciertos)", loc="left", fontweight="bold")
    guardar(fig, "matriz_confusion.png")

    acc = [(np.mean(p[y == k] == k) * 100, (y == k).sum()) for k in range(n)]
    orden = np.argsort([a for a, _ in acc])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(range(n), [acc[k][0] for k in orden], color=SERIES[0], height=0.62)
    for i, k in enumerate(orden):
        ax.text(acc[k][0] + 1, i, f"{acc[k][0]:.0f} %  (n={acc[k][1]})", va="center", fontsize=9, color=TXT2)
    ax.set_yticks(range(n), [clases[k] for k in orden]); ax.set_xlim(0, 118); ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel("Aciertos (%)")
    ax.set_title("Aciertos por palabra en la prueba interna", loc="left", fontweight="bold")
    guardar(fig, "aciertos_por_clase.png")
    yp, pp = res["prueba_pucp"]
    json.dump({"interna": [int((y == p).sum()), len(y)], "pucp": [int((yp == pp).sum()), len(yp)]},
              open(os.path.join(RAIZ, "results/resumen_evaluacion.json"), "w"))


CONEX_MANO = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
              (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
CONEX_POSE = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 2), (0, 5), (2, 7), (5, 8), (9, 10)]


def dibujar_puntos(ax, fr, w=1.0, h=1.0, rad=10):
    for a, b in CONEX_POSE:
        if not np.isnan(fr[a, 0]) and not np.isnan(fr[b, 0]):
            ax.plot([fr[a, 0] * w, fr[b, 0] * w], [fr[a, 1] * h, fr[b, 1] * h], color=SERIES[3], lw=2)
    ax.scatter(fr[:23, 0] * w, fr[:23, 1] * h, s=rad, color=SERIES[3], zorder=3, linewidths=0)
    for s, col in ((23, SERIES[2]), (44, SERIES[0])):
        mano = fr[s:s + 21]
        if np.isnan(mano[0, 0]):
            continue
        for a, b in CONEX_MANO:
            ax.plot([mano[a, 0] * w, mano[b, 0] * w], [mano[a, 1] * h, mano[b, 1] * h], color=col, lw=1.4)
        ax.scatter(mano[:, 0] * w, mano[:, 1] * h, s=rad * 0.6, color=col, zorder=3, linewidths=0)


def fotogramas():
    import cv2
    import mediapipe as mp
    D = os.path.join(os.path.dirname(RAIZ), "02_datasets", "05_dataset_final")
    casos = [("HOLA", "HOLA_029_propio_joe.mp4", "Joe"), ("CASA", "CASA_042_propio_fabricio-polo01.mp4", "Fabricio"),
             ("LO SIENTO", "LO_SIENTO_001_propio_joe.mp4", "Joe"), ("CHAU", None, "Fabricio"),
             ("AMIGO", "AMIGO_001_aec_aec_p1.mp4", "Aprendo en Casa (CC0)"), ("ABRIR", "ABRIR_001_iteso_iteso.mp4", "ITESO-MX-100 (CC BY 4.0)")]
    if casos[3][1] is None:
        f = sorted(x for x in os.listdir(os.path.join(D, "CHAU")) if "fabricio" in x)[0]
        casos[3] = ("CHAU", f, "Fabricio")
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.8))
    with mp.solutions.holistic.Holistic(model_complexity=1) as hol:
        for ax, (pal, arch, quien) in zip(axs.flat, casos):
            cap = cv2.VideoCapture(os.path.join(D, pal.replace(" ", "_"), arch))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok: break
                frames.append(fr)
            mejor, puntos = None, None
            for i in range(len(frames) // 3, 2 * len(frames) // 3 + 1, 2):   # buscar en el tercio central un frame con manos
                r = hol.process(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))
                n = (r.left_hand_landmarks is not None) + (r.right_hand_landmarks is not None)
                if mejor is None or n > mejor[0]:
                    mejor = (n, i, r)
                if n == 2: break
            _, i, r = mejor
            img = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
            def arr(l, k):
                return np.array([[p.x, p.y] for p in l.landmark[:k]]) if l else np.full((k, 2), np.nan)
            fr = np.concatenate([arr(r.pose_landmarks, 23), arr(r.left_hand_landmarks, 21), arr(r.right_hand_landmarks, 21)])
            lado = min(H, W)                                                  # recorte cuadrado centrado en los hombros
            cx = np.nanmean(fr[[11, 12], 0]) * W if not np.isnan(fr[11, 0]) else W / 2
            x0 = int(np.clip(cx - lado / 2, 0, W - lado)); y0 = (H - lado) // 2
            px = fr.copy(); px[:, 0] = (fr[:, 0] * W - x0) / lado; px[:, 1] = (fr[:, 1] * H - y0) / lado
            ax.imshow(img[y0:y0 + lado, x0:x0 + lado], extent=(0, 1, 1, 0)); dibujar_puntos(ax, px, rad=6)
            ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.axis("off")
            ax.set_title(f"{pal}  ·  {quien}", loc="left", fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    fig.text(0, 0.01, "Amarillo: cuerpo (23 puntos). Verde y azul: manos (21 puntos cada una).", color=TXT2, fontsize=9)
    guardar(fig, "fotogramas_demo.png")


def esqueleto():
    z = np.load(os.path.join(RAIZ, "data/muestras/HOLA_joe.npz")); lm = z["lm"]
    idx = [t for t in range(len(lm)) if not (np.isnan(lm[t, 23, 0]) and np.isnan(lm[t, 44, 0]))]
    sel = np.linspace(idx[0], idx[-1], 5).astype(int)
    fig, axs = plt.subplots(1, 5, figsize=(12, 3.4))
    asp = float(z["ancho"]) / float(z["alto"])
    P = lm[sel, :, :2] * np.array([asp, 1])
    x0, x1 = np.nanmin(P[..., 0]) - 0.05, np.nanmax(P[..., 0]) + 0.05
    y0, y1 = np.nanmin(P[..., 1]) - 0.05, min(np.nanmax(P[..., 1]), 1.0) + 0.02
    for ax, t in zip(axs, sel):
        dibujar_puntos(ax, lm[t, :, :2], asp, 1, rad=8)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"frame {t}", fontsize=10, color=TXT2)
    fig.suptitle("Lo que ve el modelo: la seña HOLA convertida en puntos", x=0.02, ha="left", fontweight="bold")
    guardar(fig, "esqueleto_hola.png")


if __name__ == "__main__":
    pasos = sys.argv[1:] or ["videos", "curvas", "evaluacion", "esqueleto", "fotogramas"]
    for p in pasos:
        {"videos": videos_por_clase, "curvas": curvas, "evaluacion": evaluacion, "esqueleto": esqueleto, "fotogramas": fotogramas}[p]()
