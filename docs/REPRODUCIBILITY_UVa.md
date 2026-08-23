# Prueba de reproducibilidad — UVa

Fecha de verificación: 22 de agosto de 2026.

## Entorno validado

- rama: rescue/antigravity-cleanup
- commit: 31fafd33792e2d017833b748a460640d520daf4d
- Python: 3.9.6
- arquitectura: arm64
- dependencias: requirements-lock.txt

## Video

Archivo: Videos_quasi2d/UVa.avi

SHA-256:

    695d6c729d96d88dcc14055b4a0107a6ced9a5b8e7158a86aeca3cf15c8281ee

Propiedades:

- resolución: 1920 x 1080 px
- FPS: 25
- frames reportados por OpenCV: 15299
- duración nominal: 611.96 s

## Preset histórico recuperado

    python3 preprocess.py Videos_quasi2d/UVa.avi \
      --noise-size 1 \
      --feature-size 11 \
      --separation 35 \
      --minmass-percentile 60 \
      --memory 3 \
      --search-range 7 \
      --min-displacement 3.0

## Tracking

Resultados reproducidos:

- 50711 posiciones
- 1702 trayectorias
- 13937 frames con datos
- frame mínimo: 0
- frame máximo: 14124

SHA-256 histórico y reproducido:

    28436bd4447e0a36f51491b0f2572343ba11247923de3a28c19945081863cd99

El CSV reproducido fue idéntico byte por byte al histórico.

## g(r)

Resultados reproducidos:

- 270 puntos
- g(r) máximo: 3.091954

SHA-256 histórico y reproducido:

    97480fa5b5e2a1aab0521a48b62432dfd15688de391017da748cb18897ff42a3

El CSV reproducido fue idéntico byte por byte al histórico.

## MSD

Resultados reproducidos:

- 220 puntos
- lag-time: 0.04 a 8.8 s
- MSD mínimo: 0.031066791 um²
- MSD máximo: 4.9912564 um²

SHA-256 histórico y reproducido:

    375d8abe2e85122ce2d7d563c568afc299e7588feb31e0ce102ad005db86570c

El CSV reproducido fue idéntico byte por byte al histórico.

## Conclusión

Para UVa se verificó:

    mismo video
    + mismo código
    + mismo entorno
    + mismos parámetros
    = mismos datos científicos

La cadena reproducida fue:

    UVa.avi
       |
       v
    tracking
       |
       +--> g(r)
       |
       +--> MSD

## Hallazgo importante

Los valores por defecto actuales de preprocess.py no corresponden al preset
histórico validado de UVa.

Comparación:

                     default actual     preset UVa
    feature-size             9              11
    separation              13              35

Por esta razón el preset UVa se conserva explícitamente y no se modifican los
defaults globales sin una validación independiente.

## Alcance

Esta prueba demuestra reproducibilidad computacional para:

- detección y tracking;
- función de distribución radial g(r);
- MSD.

El análisis de potencial no forma parte de esta prueba estricta porque el
archivo histórico disponible fue generado con una versión anterior al primer
commit conservado en Git.
