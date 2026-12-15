"""Pipeline compartido del proyecto LSP.

Reúne el preprocesamiento (secciones 2.2-2.7 del notebook), la augmentación y el encoder (sección 3) para que
el notebook, el script de preentrenamiento con ISLR y, más adelante, la web usen exactamente las mismas
operaciones. El notebook verifica en la sección 4.2 que este módulo reproduce `lsp_dataset.npz`.

Formato de una muestra cruda: arreglo (T, 65, 3) float32 con NaN donde no hubo detección.
Puntos: pose 0-22 (BlazePose), mano izquierda 23-43, mano derecha 44-64.
"""
import io
import zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------------------
N_POSE, N_HAND = 23, 21
N_PUNTOS = N_POSE + 2 * N_HAND                       # 65
SL_POSE, SL_MANO_IZQ, SL_MANO_DER = slice(0, 23), slice(23, 44), slice(44, 65)
BLOQUES = {"pose": SL_POSE, "mano_izq": SL_MANO_IZQ, "mano_der": SL_MANO_DER}
IDX_MUNECA_IZQ, IDX_MUNECA_DER = 23, 44
PARES_POSE = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12),
              (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
MAX_HUECO, MARGEN, T_OBJ = 6, 8, 48
N_FEATURES = N_PUNTOS * 3 + 3                        # 198

PERM_ESPEJO = np.arange(N_PUNTOS)
for _a, _b in PARES_POSE:
    PERM_ESPEJO[_a], PERM_ESPEJO[_b] = _b, _a
PERM_ESPEJO[SL_MANO_IZQ] = np.arange(44, 65)
PERM_ESPEJO[SL_MANO_DER] = np.arange(23, 44)

# Hiperparámetros del encoder (idénticos a la línea base del notebook)
HP = dict(filtros=64, kernel=5, gru=48, l2=1e-3, dropout=0.4, spatial_dropout=0.2, gru_dropout=0.2,
          lr=1e-3, batch=16, epocas_max=500, paciencia=40, val_frac=0.15,
          plateau_factor=0.5, plateau_paciencia=15, lr_min=1e-5)
AUG_LSP = dict(escala=(0.9, 1.1), rotacion_grados=10, sigma_ruido=0.01, time_warp=0.15, p_drop_frame=0.05)

# Preentrenamiento ISLR: mismo encoder (mismos filtros, GRU, L2 y dropout). Cambian el lote y las paciencias,
# porque cada época recorre ~85 mil secuencias en lugar de ~50. La escala sigue CLAUDE.md (0.7-1.4).
HP_ISLR = dict(HP, batch=64, epocas_max=100, paciencia=8, plateau_paciencia=3, val_frac=None)
AUG_ISLR = dict(AUG_LSP, escala=(0.7, 1.4))


# ---------------------------------------------------------------------------------------------------------------
# Canonización a mano dominante derecha
# ---------------------------------------------------------------------------------------------------------------
def espejar(lm):
    """Refleja x (1 - x) e intercambia puntos izquierdo/derecho. Los NaN se conservan."""
    out = lm[:, PERM_ESPEJO].copy()
    out[..., 0] = 1.0 - out[..., 0]
    return out


def desplazamiento_muneca(lm, idx, aspecto=1.0):
    p = lm[:, idx, :2].astype(np.float64)
    p = p * np.array([aspecto, 1.0])
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(np.nansum(d))


def mano_dominante(lm, aspecto=1.0):
    d_izq = desplazamiento_muneca(lm, IDX_MUNECA_IZQ, aspecto)
    d_der = desplazamiento_muneca(lm, IDX_MUNECA_DER, aspecto)
    if not np.isclose(d_izq, d_der, rtol=0.0, atol=1e-9):
        dom = "izquierda" if d_izq > d_der else "derecha"
    else:
        p_izq = np.mean(~np.isnan(lm[:, IDX_MUNECA_IZQ, 0]))
        p_der = np.mean(~np.isnan(lm[:, IDX_MUNECA_DER, 0]))
        dom = "izquierda" if p_izq > p_der else "derecha"
    return dom, d_izq, d_der


def canonizar_mano_dominante(lm, aspecto=1.0):
    dom, _, _ = mano_dominante(lm, aspecto)
    return (espejar(lm) if dom == "izquierda" else lm), dom


# ---------------------------------------------------------------------------------------------------------------
# Preprocesamiento
# ---------------------------------------------------------------------------------------------------------------
def corregir_aspecto(lm, aspecto):
    out = lm.copy()
    out[..., 0] *= aspecto
    out[..., 2] *= aspecto
    return out


def presencia(lm):
    return np.stack([~np.isnan(lm[:, sl, 0]).all(axis=1) for sl in BLOQUES.values()], axis=1)


def normalizar_hombros(lm):
    centro = np.nanmedian((lm[:, 11, :2] + lm[:, 12, :2]) / 2, axis=0)
    escala = np.nanmedian(np.linalg.norm(lm[:, 11, :2] - lm[:, 12, :2], axis=1))
    assert np.isfinite(escala) and escala > 1e-3, "sin hombros válidos"
    out = lm.copy()
    out[..., :2] -= centro
    out /= escala
    for sl in (SL_MANO_IZQ, SL_MANO_DER):
        muneca = out[:, sl.start, :2].copy()
        out[:, sl.start + 1:sl.stop, :2] -= muneca[:, None, :]
    return out


def interpolar_huecos(lm, max_hueco=MAX_HUECO):
    out = lm.copy()
    for sl in BLOQUES.values():
        idx = np.flatnonzero(~np.isnan(out[:, sl, 0]).all(axis=1))
        for a, b in zip(idx[:-1], idx[1:]):
            n = b - a - 1
            if 0 < n <= max_hueco:
                w = (np.arange(1, n + 1) / (n + 1))[:, None, None]
                out[a + 1:b, sl] = (1 - w) * out[a, sl] + w * out[b, sl]
    return out


def recortar(lm, margen=MARGEN):
    manos = ~np.isnan(lm[:, 23:, 0]).all(axis=1)
    idx = np.flatnonzero(manos)
    ini, fin = max(idx[0] - margen, 0), min(idx[-1] + margen, len(lm) - 1)
    return lm[ini:fin + 1], ini, fin


def remuestrear(lm, T=T_OBJ):
    return remuestrear_en(lm, np.linspace(0, len(lm) - 1, T))


def remuestrear_en(lm, pos):
    L, T = len(lm), len(pos)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, L - 1)
    w = (pos - i0)[:, None, None]
    cerca = np.rint(pos).astype(int)
    out = np.empty((T, N_PUNTOS, 3), np.float32)
    for sl in BLOQUES.values():
        a, b = lm[i0, sl], lm[i1, sl]
        ambos = ~np.isnan(a[..., 0]).all(axis=1) & ~np.isnan(b[..., 0]).all(axis=1)
        out[:, sl] = np.where(ambos[:, None, None], (1 - w) * a + w * b, lm[cerca, sl])
    return out


def a_features(lm):
    m = presencia(lm).astype(np.float32)
    coords = np.nan_to_num(lm, nan=0.0).reshape(len(lm), -1)
    return np.concatenate([coords, m], axis=1).astype(np.float32)


def preprocesar(lm_canon, aspecto):
    """Pasos 3 y 4 sobre una muestra ya canonizada (igual que la sección 2.7 del notebook)."""
    lm = corregir_aspecto(lm_canon, aspecto)
    lm_i = interpolar_huecos(lm)
    n_interp = int((presencia(lm_i)[:, 1:] & ~presencia(lm)[:, 1:]).sum())
    lm_r, ini, fin = recortar(lm_i)
    lm_t = normalizar_hombros(remuestrear(lm_r))
    return a_features(lm_t), dict(ini=ini, fin=fin, n_frames_recortado=fin - ini + 1,
                                  frames_mano_interpolados=n_interp)


def preprocesar_crudo(lm, aspecto=1.0):
    """Muestra cruda -> (features (48, 198), info) o (None, motivo) si no se puede usar.

    Canoniza a mano dominante derecha y aplica preprocesar(). Es el punto de entrada para ISLR (aspecto=1)
    y para la web.
    """
    if len(lm) == 0:
        return None, "sin frames"
    if np.isnan(lm[:, 23:, 0]).all():
        return None, "sin manos"
    if np.isnan(lm[:, [11, 12], 0]).any(axis=1).all():
        return None, "sin hombros"
    lm_c, dom = canonizar_mano_dominante(lm, aspecto)
    f, info = preprocesar(lm_c, aspecto)
    if not np.isfinite(f).all():
        return None, "valores no finitos"
    info.update(dominante_original=dom, n_frames=len(lm))
    return f, info


# ---------------------------------------------------------------------------------------------------------------
# ISLR (Google asl-signs): lectura desde el zip
# ---------------------------------------------------------------------------------------------------------------
_OFFSET_TIPO = {"pose": 0, "left_hand": 23, "right_hand": 44}


def islr_a_landmarks(contenido):
    """Bytes de un parquet de asl-signs -> (T, 65, 3) float32 con NaN. Se descarta el rostro y la pose 23-32."""
    df = pd.read_parquet(io.BytesIO(contenido), columns=["frame", "type", "landmark_index", "x", "y", "z"])
    tipo = df["type"].to_numpy()
    li = df["landmark_index"].to_numpy().astype(np.int64)
    usar = (tipo != "face") & ((tipo != "pose") | (li < N_POSE))
    if not usar.any():
        return np.zeros((0, N_PUNTOS, 3), np.float32)
    off = pd.Series(tipo[usar]).map(_OFFSET_TIPO).to_numpy().astype(np.int64)
    frames, fi = np.unique(df["frame"].to_numpy()[usar], return_inverse=True)
    lm = np.full((len(frames), N_PUNTOS, 3), np.nan, np.float32)
    lm[fi, off + li[usar]] = df[["x", "y", "z"]].to_numpy()[usar]
    return lm


def procesar_islr(ruta_zip, rutas):
    """Procesa una lista de parquet del zip. Abre el zip una vez (pensado para un worker de joblib).

    Devuelve una lista de tuplas (ruta, features o None, info o motivo).
    """
    salida = []
    with zipfile.ZipFile(ruta_zip) as z:
        for r in rutas:
            try:
                f, info = preprocesar_crudo(islr_a_landmarks(z.read(r)), aspecto=1.0)
            except Exception as e:                  # un archivo dañado no debe detener todo el lote
                f, info = None, f"error: {type(e).__name__}: {e}"
            salida.append((r, f, info))
    return salida


# ---------------------------------------------------------------------------------------------------------------
# Augmentación (solo entrenamiento, sin espejo)
# ---------------------------------------------------------------------------------------------------------------
def desde_features(f):
    lm = f[:, :N_PUNTOS * 3].reshape(len(f), N_PUNTOS, 3).astype(np.float64)
    m = f[:, N_PUNTOS * 3:] > 0.5
    for k, sl in enumerate(BLOQUES.values()):
        lm[~m[:, k], sl] = np.nan
    return lm


def aumentar(f, rng, aug=AUG_LSP):
    lm = desde_features(f)
    T = len(lm)
    c = 0.5 + rng.uniform(-aug["time_warp"], aug["time_warp"])
    s = np.linspace(0, 1, T)
    src = np.where(s <= 0.5, s * c / 0.5, c + (s - 0.5) * (1 - c) / 0.5)
    lm = remuestrear_en(lm, src * (T - 1)).astype(np.float64)
    th = np.deg2rad(rng.uniform(-aug["rotacion_grados"], aug["rotacion_grados"]))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lm[..., :2] = lm[..., :2] @ R.T
    lm *= rng.uniform(*aug["escala"])
    lm += rng.normal(0.0, aug["sigma_ruido"], lm.shape)
    lm[rng.random(T) < aug["p_drop_frame"]] = np.nan
    return a_features(lm)


# ---------------------------------------------------------------------------------------------------------------
# Modelo (requiere keras; se importa dentro de las funciones para que el preprocesamiento no cargue TensorFlow)
# ---------------------------------------------------------------------------------------------------------------
def construir_encoder(T=T_OBJ, F=N_FEATURES, hp=HP):
    import keras
    from keras import layers, regularizers
    reg = regularizers.l2(hp["l2"])
    ent = keras.Input((T, F), name="secuencia")
    x = ent
    for b in (1, 2):
        x = layers.Conv1D(hp["filtros"], hp["kernel"], padding="same", kernel_regularizer=reg, name=f"conv{b}")(x)
        x = layers.BatchNormalization(name=f"bn{b}")(x)
        x = layers.Activation("relu", name=f"relu{b}")(x)
        x = layers.SpatialDropout1D(hp["spatial_dropout"], name=f"sdrop{b}")(x)
    x = layers.MaxPooling1D(2, name="pool")(x)
    x = layers.Bidirectional(layers.GRU(hp["gru"], dropout=hp["gru_dropout"], kernel_regularizer=reg,
                                        recurrent_regularizer=reg), name="bigru")(x)
    return keras.Model(ent, x, name="encoder")


def construir_clasificador(n_clases, hp=HP, T=T_OBJ, F=N_FEATURES):
    import keras
    from keras import layers, regularizers
    encoder = construir_encoder(T, F, hp)
    ent = keras.Input((T, F), name="entrada")
    x = layers.Dropout(hp["dropout"], name="drop_cabeza")(encoder(ent))
    sal = layers.Dense(n_clases, activation="softmax", kernel_regularizer=regularizers.l2(hp["l2"]),
                       name="cabeza")(x)
    modelo = keras.Model(ent, sal, name="clasificador")
    modelo.compile(optimizer=keras.optimizers.Adam(hp["lr"]), loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    return modelo


def crear_datos_aumentados(X, y, batch_size, seed, aug=AUG_LSP, indices=None, **kw):
    """PyDataset con augmentación nueva en cada época. X puede ser float16: se convierte por lote.

    indices: filas de X que forman el conjunto (evita copiar X para separar train/val).
    """
    import keras
    base = np.arange(len(X)) if indices is None else np.asarray(indices)

    class DatosAumentados(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(**kw)
            self.rng = np.random.default_rng(seed)
            self.orden = base[self.rng.permutation(len(base))]

        def __len__(self):
            return int(np.ceil(len(base) / batch_size))

        def __getitem__(self, i):
            idx = np.sort(self.orden[i * batch_size:(i + 1) * batch_size])
            # rng propio por lote: los workers en hilos no comparten el generador
            rng = np.random.default_rng([seed, i, int(self.orden[0])])
            lote = np.stack([aumentar(X[j].astype(np.float32), rng, aug) for j in idx])
            return lote, y[idx]

        def on_epoch_end(self):
            self.orden = base[self.rng.permutation(len(base))]

    return DatosAumentados()
