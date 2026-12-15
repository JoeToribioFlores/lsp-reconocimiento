"""Exporta los pesos del modelo a JSON para que la página web haga la predicción en el navegador.

Uso:
    python src/exportar_web.py   ->   web/modelo/pesos.json
"""
import json
import os

import keras
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    m = keras.models.load_model(os.path.join(RAIZ, "models", "modelo_final.keras"))
    enc = m.get_layer("encoder")
    capas = {}
    for nombre in ("conv1", "bn1", "conv2", "bn2"):
        capas[nombre] = [w.tolist() for w in enc.get_layer(nombre).get_weights()]
    bigru = enc.get_layer("bigru")
    capas["gru_adelante"] = [w.tolist() for w in bigru.forward_layer.get_weights()]
    capas["gru_atras"] = [w.tolist() for w in bigru.backward_layer.get_weights()]
    capas["cabeza"] = [w.tolist() for w in m.get_layer("cabeza").get_weights()]
    clases = json.load(open(os.path.join(RAIZ, "models", "clases.json"), encoding="utf-8"))["clases"]
    os.makedirs(os.path.join(RAIZ, "web", "modelo"), exist_ok=True)
    json.dump({"clases": clases, "capas": capas, "bn_epsilon": float(enc.get_layer("bn1").epsilon)},
              open(os.path.join(RAIZ, "web", "modelo", "pesos.json"), "w"))
    print("web/modelo/pesos.json listo")
