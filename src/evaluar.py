"""Paso 4: evalúa un modelo con los videos que no se usaron para entrenar.

Uso:
    python src/evaluar.py                      # usa models/modelo_final.keras
    python src/evaluar.py models/modelo_etapa3.keras
"""
import csv
import os
import sys

import keras
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, "models", "modelo_final.keras")
    modelo = keras.models.load_model(ruta)
    d = np.load(os.path.join(RAIZ, "data", "landmarks_preprocesados.npz"))
    meta = list(csv.DictReader(open(os.path.join(RAIZ, "data", "landmarks_meta.csv"), encoding="utf-8")))
    clases = [str(c) for c in d["clases"]]
    for conjunto in ("prueba_interna", "prueba_pucp"):
        idx = np.array([i for i, m in enumerate(meta) if m["conjunto"] == conjunto])
        p = modelo.predict(d["X"][idx].astype(np.float32), verbose=0)
        pred, real = p.argmax(1), d["y"][idx]
        print(f"\n{conjunto}: {np.mean(pred == real) * 100:.1f} % ({(pred == real).sum()}/{len(idx)})")
        for i, j in enumerate(idx):
            if pred[i] != real[i]:
                print(f"  error: {meta[j]['archivo']}  real={clases[real[i]]}  predicho={clases[pred[i]]} ({p[i].max():.2f})")
