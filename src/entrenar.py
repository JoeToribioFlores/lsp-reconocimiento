"""Paso 3: entrena el modelo con fine-tuning en 3 etapas.

Uso:
    python src/entrenar.py              # usa data/landmarks_preprocesados.npz y models/encoder_islr.keras

Idea en simple:
  - Partimos de un "encoder" que ya aprendió a mirar señas (preentrenado con 94 477 ejemplos de Google ISLR).
  - Etapa 1: el encoder se congela (no cambia) y solo se entrena la última capa, que elige entre nuestras 15 palabras.
  - Etapa 2: se "descongela" la capa recurrente (BiGRU) para que se adapte un poco a la LSP, con pasos pequeños.
  - Etapa 3: se descongela todo el encoder con pasos aún más pequeños.
  En cada etapa se guarda el mejor modelo según la validación. En la tesis se eligió el de la etapa 2.
"""
import json
import os
import sys

import keras
import numpy as np
from keras import layers, regularizers

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import lsp_comun as LC  # noqa: E402


def cargar_datos():
    d = np.load(os.path.join(RAIZ, "data", "landmarks_preprocesados.npz"))
    import csv
    meta = list(csv.DictReader(open(os.path.join(RAIZ, "data", "landmarks_meta.csv"), encoding="utf-8")))
    ent = np.array([m["conjunto"] == "entrenamiento" for m in meta])
    return d["X"][ent].astype(np.float32), d["y"][ent], [str(c) for c in d["clases"]]


def separar_validacion(y, frac=0.15, semilla=130):
    rng = np.random.default_rng(semilla)
    va = np.concatenate([rng.choice(np.flatnonzero(y == c), max(1, round((y == c).sum() * frac)), replace=False)
                         for c in np.unique(y)])
    return np.setdiff1d(np.arange(len(y)), va), va


def entrenar_etapa(modelo, X, y, tr, va, lr, semilla):
    modelo.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    datos = LC.crear_datos_aumentados(X, y, LC.HP["batch"], seed=semilla, indices=tr)   # data augmentation
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=LC.HP["paciencia"], restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=LC.HP["plateau_paciencia"], min_lr=LC.HP["lr_min"])]
    h = modelo.fit(datos, validation_data=(X[va], y[va]), epochs=LC.HP["epocas_max"], callbacks=cb, verbose=2)
    return h.history


if __name__ == "__main__":
    X, y, clases = cargar_datos()
    tr, va = separar_validacion(y)
    keras.utils.set_random_seed(42)
    encoder = keras.models.load_model(os.path.join(RAIZ, "models", "encoder_islr.keras"))
    entrada = keras.Input((LC.T_OBJ, LC.N_FEATURES))
    x = layers.Dropout(LC.HP["dropout"])(encoder(entrada))
    salida = layers.Dense(len(clases), activation="softmax", kernel_regularizer=regularizers.l2(LC.HP["l2"]), name="cabeza")(x)
    modelo = keras.Model(entrada, salida)
    historial = {}

    encoder.trainable = False                                            # etapa 1
    historial["etapa1"] = entrenar_etapa(modelo, X, y, tr, va, 1e-3, 1)
    modelo.save(os.path.join(RAIZ, "models", "modelo_etapa1.keras"))

    encoder.trainable = True                                             # etapa 2
    for capa in encoder.layers:
        capa.trainable = capa.name == "bigru"
    historial["etapa2"] = entrenar_etapa(modelo, X, y, tr, va, 1e-4, 2)
    modelo.save(os.path.join(RAIZ, "models", "modelo_etapa2.keras"))

    for capa in encoder.layers:                                          # etapa 3
        capa.trainable = True
    historial["etapa3"] = entrenar_etapa(modelo, X, y, tr, va, 3e-5, 3)
    modelo.save(os.path.join(RAIZ, "models", "modelo_etapa3.keras"))

    json.dump({k: {m: [float(v) for v in vs] for m, vs in h.items()} for k, h in historial.items()},
              open(os.path.join(RAIZ, "results", "historial_reentrenamiento.json"), "w"))
    print("Listo. Modelos guardados en models/")
