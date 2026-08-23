# Preset validado — UVa / Taller

Este preset corresponde al video experimental UVa.avi utilizado para
validación del pipeline y para el taller.

## Tracking

Comando validado:

    python3 preprocess.py Videos_quasi2d/UVa.avi \
      --noise-size 1 \
      --feature-size 11 \
      --separation 35 \
      --minmass-percentile 60 \
      --memory 3 \
      --search-range 7 \
      --min-displacement 3.0

Parámetros:

- noise-size: 1 px
- feature-size: 11 px
- separation: 35 px
- minmass-percentile: 60
- memory: 3 frames
- search-range: 7 px
- min-displacement: 3.0 px
- filter_stubs: mínimo 15 frames, definido actualmente por preprocess.py

## g(r)

Comando validado:

    python3 analisis_estructura.py \
      resultados_tracking/UVa_trayectorias_completo.csv \
      --img-width 1920 \
      --img-height 1080

## MSD

Comando validado:

    python3 analisis_msd.py \
      resultados_tracking/UVa_trayectorias_completo.csv \
      --um-per-px 0.06667 \
      --fps 25.0

## Importante

Este es un preset validado para el sistema experimental UVa.

No debe interpretarse como un conjunto universal de parámetros para cualquier
video. Los parámetros de detección deben validarse nuevamente si cambia la
óptica, iluminación, resolución, tamaño aparente de las partículas o sistema
experimental.

Los valores por defecto generales de preprocess.py no sustituyen este preset.
