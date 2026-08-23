# Quasi2D Validated Pipeline

Pipeline validado para análisis de partículas cuasi-2D a partir de videos de microscopía.

## Estado

Esta versión conserva únicamente la parte del pipeline que fue recuperada y
verificada mediante una prueba completa de reproducibilidad con el video
experimental `UVa.avi`.

La cadena validada es:

    Video
      |
      v
    Detección y tracking
      |
      +--> visualización de trayectorias
      |
      +--> g(r)
      |
      +--> MSD

## Programas validados

- `preprocess.py`
  - detección de partículas
  - tracking
  - filtrado de trayectorias

- `analisis_gr.py`
  - visualización de trayectorias

- `analisis_estructura.py`
  - función de distribución radial g(r)

- `analisis_msd.py`
  - desplazamiento cuadrático medio MSD

## Reproducibilidad UVa

Con el mismo video, código, entorno y parámetros se reprodujeron exactamente
los resultados históricos de:

- tracking;
- g(r);
- MSD.

Los CSV reproducidos fueron idénticos byte por byte a los históricos.

Los detalles completos se encuentran en:

    docs/REPRODUCIBILITY_UVa.md

El preset utilizado para UVa y para el taller se encuentra en:

    presets/UVa_taller.md

## Instalación reproducible

Se recomienda Python 3.9.6 para reproducir el entorno validado.

Crear un entorno virtual:

    python3 -m venv venv_quasi2d
    source venv_quasi2d/bin/activate

Instalar exactamente las dependencias validadas:

    pip install -r requirements-lock.txt

## Preset UVa

El video UVa fue validado con:

    python3 preprocess.py Videos_quasi2d/UVa.avi \
      --noise-size 1 \
      --feature-size 11 \
      --separation 35 \
      --minmass-percentile 60 \
      --memory 3 \
      --search-range 7 \
      --min-displacement 3.0

Los valores por defecto generales de `preprocess.py` no sustituyen este preset.

## Desarrollo futuro

Este repositorio se utilizará como nueva base de desarrollo.

Las nuevas etapas, por ejemplo:

- densidad de partículas;
- propiedades de interacción;
- estimación de carga efectiva;

deben desarrollarse como módulos nuevos y validarse independientemente.

Los cuatro programas científicos actualmente validados no deben modificarse
sin repetir las pruebas de reproducibilidad correspondientes.

## Procedencia

El núcleo inicial de este repositorio fue extraído directamente del commit:

    7f9ff31

del repositorio histórico `quasi2d-particle-tracking`.

Los archivos validados fueron comprobados byte por byte antes de iniciar este
nuevo repositorio.
