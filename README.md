# Reconocimiento de palabras en Lengua de Señas Peruana (LSP)

Sistema web que reconoce **15 palabras de la Lengua de Señas Peruana** usando la cámara del navegador.
Detecta el cuerpo y las manos con **MediaPipe** y clasifica el movimiento con una **red neuronal recurrente** (Conv1D + BiGRU).

Tesis de la carrera de **Ingeniería de Sistemas e Inteligencia Artificial**, Universidad Privada Antenor Orrego (UPAO), Trujillo, 2026.

- **Autores:** Joe Alexis Toribio Flores y Fabricio Danniel Aguilar Chavez
- **Asesor:** Jorge Gutiérrez Gutiérrez
- **Dataset de preentrenamiento:** [Google ISLR en Kaggle](https://www.kaggle.com/competitions/asl-signs/data)
- **Página web:** https://lsp-reconocimiento-web.vercel.app/

![Fotogramas de ejemplo con los puntos detectados por MediaPipe](docs/img/fotogramas_demo.png)

## ¿Qué hace?

Haces una seña frente a la cámara y la página te dice qué palabra es y con qué seguridad (por ejemplo, *HOLA 98 %*).
Todo se procesa **en tu propio navegador**: el video no se envía a ningún servidor.

Palabras que reconoce:

| | | | | |
|---|---|---|---|---|
| ABRIR | ABURRIDO | AGUA | AMIGO | AYUDAR |
| BIEN | CASA | CHAU | DONDE | ENTENDER |
| ESPERAR | GRACIAS | HOLA | HOMBRE | LO SIENTO |

## ¿Cómo funciona?

![Flujo del sistema](docs/img/pipeline.svg)

1. **Del video a los puntos.** MediaPipe Holistic encuentra 65 puntos en cada frame: 23 del cuerpo y 21 de cada mano.
2. **Preparar los puntos.** Se pone la mano dominante siempre a la derecha, se rellenan huecos cortos, se recortan los
   momentos sin manos, se lleva la seña a 48 frames y se centra en los hombros. Cada seña queda como una tabla de 48 × 198 números.
3. **El modelo.** Un *encoder* (dos capas Conv1D y una BiGRU) que primero aprendió con 94 477 señas del dataset Google ISLR,
   y una *cabeza* que elige entre las 15 palabras.
4. **Entrenamiento en 3 etapas.** Primero solo la cabeza, luego también la BiGRU y al final todo, cada vez más despacio.
   Se usó *data augmentation* (pequeños cambios de tamaño, giro, ruido y velocidad).

![La seña HOLA convertida en puntos](docs/img/esqueleto_hola.png)

La explicación completa, paso a paso y con código, está en el cuaderno
[`notebooks/entrenamiento_lsp.ipynb`](notebooks/entrenamiento_lsp.ipynb).

## Datos

646 videos de 15 palabras: 308 grabados por los autores y el resto de datasets públicos de Perú y Latinoamérica.
Las señas de otras lenguas de señas solo se usaron cuando el gesto es igual al de la LSP.

![Videos por palabra y por fuente](docs/img/videos_por_clase.png)

Este repositorio **no incluye los videos**, solo los puntos ya preparados (`data/landmarks_preprocesados.npz`) y las tablas
que describen cada video (`data/catalogo/`). Las fuentes y sus licencias están en
[`data/catalogo/fuentes_datasets.md`](data/catalogo/fuentes_datasets.md).

| Conjunto | Señas | Para qué |
|---|---|---|
| Entrenamiento | 446 (hasta 30 por palabra) | Entrenar; el 15 % se usa para validar |
| Prueba interna | 162 | Videos que sobraron; el modelo no los vio |
| Prueba PUCP | 13 | Videos de referencia de PUCP 305: persona y cámara nuevas |

## Resultados

Modelo elegido: **etapa 2** (118 767 parámetros).

| Etapa | Prueba interna | Prueba PUCP | PUCP top-3 |
|---|---|---|---|
| 1 | 154/162 (95,1 %) | 12/13 (92,3 %) | 92,3 % |
| **2** | **157/162 (96,9 %)** | **12/13 (92,3 %)** | **100 %** |
| 3 | 162/162 (100 %) | 11/13 (84,6 %) | 92,3 % |

La etapa 3 acertó todo en la prueba interna pero bajó con la persona nueva de PUCP: se ajustó demasiado a los firmantes
del entrenamiento. Por eso se eligió la etapa 2.

![Curvas de entrenamiento](docs/img/curvas_entrenamiento.png)

<p float="left">
  <img src="docs/img/matriz_confusion.png" width="49%">
  <img src="docs/img/aciertos_por_clase.png" width="49%">
</p>

Errores de la etapa 2: 4 videos de CASA (3 de *Aprendo en Casa* confundidos con AMIGO y 1 de *PUCP-DGI156* con HOLA,
todos clips cortos de 220 × 220), 1 de ABRIR confundido con HOLA y, en PUCP, un BIEN confundido con AYUDAR
(ambas señas usan el pulgar arriba).

La versión web da **exactamente las mismas predicciones** que Python: en 28 videos de prueba coincidió en el 100 % de los casos,
con una diferencia máxima de 0,0000007 en las probabilidades (`node tests/paridad.js`).

## Estructura del repositorio

```
notebooks/   entrenamiento_lsp.ipynb   explicación paso a paso del entrenamiento
src/         lsp_comun.py              preprocesamiento y modelo (compartido por todo)
             extraer_landmarks.py      video -> puntos con MediaPipe
             entrenar.py               fine-tuning en 3 etapas
             evaluar.py                pruebas interna y PUCP
             exportar_web.py           pesos del modelo -> web/modelo/pesos.json
             figuras.py                gráficos de docs/img
data/        landmarks_preprocesados.npz, landmarks_meta.csv, muestras/, catalogo/
models/      modelo_final.keras (etapa 2), encoder_islr.keras, clases.json
results/     historial de las 3 etapas y resumen de la evaluación
web/         página estática para Vercel (HTML + JavaScript)
tests/       prueba de paridad Python vs. JavaScript
```

## Cómo usarlo

**Página web en tu computadora**

```bash
npx serve web
```

Abre `http://localhost:3000`, activa la cámara y haz una seña: sube las manos, haz la seña y bájalas.
También puedes subir un video con el botón *Probar con un video*.

**Cuaderno y scripts (Python 3.10)**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/entrenamiento_lsp.ipynb
python src/evaluar.py
```

## Licencia

- El **código** está bajo licencia [MIT](LICENSE).
- El **modelo entrenado** y los **puntos preparados** se publican solo para uso académico y no comercial, porque
  provienen en parte de datasets con licencia no comercial. Detalles en [`LICENSE-DATOS.md`](LICENSE-DATOS.md).
