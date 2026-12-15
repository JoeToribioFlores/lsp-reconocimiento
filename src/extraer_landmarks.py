"""Paso 1: convierte videos en puntos (landmarks) con MediaPipe Holistic.

Uso:
    python src/extraer_landmarks.py --videos carpeta_videos --salida data/landmarks_crudos

La carpeta de videos debe tener una subcarpeta por palabra: carpeta_videos/HOLA/*.mp4, carpeta_videos/CASA/*.mp4 ...
Por cada video se guarda un archivo .npz con:
    lm     arreglo (frames, 65, 3): 23 puntos del cuerpo + 21 de la mano izquierda + 21 de la mano derecha (x, y, z)
           Si MediaPipe no ve una parte en un frame, esos valores quedan como NaN.
    alto, ancho   tamaño del video (sirve para corregir la proporción de la imagen)
"""
import argparse
import os

import cv2
import mediapipe as mp
import numpy as np

N_POSE, N_MANO = 23, 21


def a_arreglo(puntos, n):
    if puntos is None:
        return np.full((n, 3), np.nan, np.float32)
    return np.array([[p.x, p.y, p.z] for p in puntos.landmark[:n]], np.float32)


def extraer(ruta_video):
    cap = cv2.VideoCapture(ruta_video)
    frames, alto, ancho = [], 0, 0
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                        refine_face_landmarks=False, min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            alto, ancho = frame.shape[:2]
            r = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(np.concatenate([a_arreglo(r.pose_landmarks, N_POSE),
                                          a_arreglo(r.left_hand_landmarks, N_MANO),
                                          a_arreglo(r.right_hand_landmarks, N_MANO)]))
    cap.release()
    lm = np.stack(frames) if frames else np.zeros((0, 65, 3), np.float32)
    return lm, alto, ancho


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    for clase in sorted(os.listdir(a.videos)):
        carpeta = os.path.join(a.videos, clase)
        if not os.path.isdir(carpeta):
            continue
        os.makedirs(os.path.join(a.salida, clase), exist_ok=True)
        for nombre in sorted(os.listdir(carpeta)):
            destino = os.path.join(a.salida, clase, os.path.splitext(nombre)[0] + ".npz")
            if os.path.exists(destino):
                continue
            lm, alto, ancho = extraer(os.path.join(carpeta, nombre))
            np.savez_compressed(destino, lm=lm, alto=alto, ancho=ancho)
            print(f"{clase}/{nombre}: {len(lm)} frames")
