"""
analisis_densidad.py
====================
Fase 4: Densidad superficial de la población rastreada

Calcula la densidad superficial de partículas ρ = N / A a partir del CSV
de trayectorias generado por preprocess.py.

ADVERTENCIA CIENTÍFICA
----------------------
La densidad calculada aquí corresponde EXCLUSIVAMENTE a la población
retenida por el pipeline de tracking y sus filtros (longitud mínima de
trayectoria, desplazamiento mínimo, umbral de masa fotométrica, etc.).
Esta magnitud NO es equivalente a la densidad total de partículas presentes
en el video; la diferencia puede ser considerable dependiendo de los
parámetros de tracking elegidos.

Uso:
    python3 analisis_densidad.py
    python3 analisis_densidad.py resultados_tracking/muestra_01_trayectorias_completo.csv \
        --img-width 1920 --img-height 1080
    python3 analisis_densidad.py resultados_tracking/muestra_01_trayectorias_completo.csv \
        --img-width 1920 --img-height 1080 --um-per-px 0.161 --fps 10
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Maximizar paralelismo en NumPy (Apple Accelerate + OpenBLAS en macOS M2) ──
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',        _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS',   _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)
os.environ.setdefault('NUMEXPR_NUM_THREADS',    _n_cpu)

# ==============================================================================
# DIRECTORIOS
# ==============================================================================
BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "resultados_tracking"


# ==============================================================================
# CARGA Y VALIDACIÓN DEL CSV
# ==============================================================================

def load_trajectories(csv_path: str) -> pd.DataFrame:
    """
    Carga y valida el CSV de trayectorias generado por preprocess.py.

    Columnas requeridas: 'x', 'y', 'frame'.
    La columna 'particle' es opcional pero se acepta sin restricción.

    Parámetros
    ----------
    csv_path : str
        Ruta al archivo CSV de trayectorias.

    Retorna
    -------
    DataFrame con las trayectorias. Nunca vacío (aborta en caso contrario).
    """
    path = Path(csv_path)
    if not path.exists():
        sys.exit(f"[ERROR] Archivo no encontrado: {csv_path}")

    df = pd.read_csv(path)

    if df.empty:
        sys.exit(f"[ERROR] El archivo CSV está vacío: {csv_path}")

    required = {'x', 'y', 'frame'}
    missing  = required - set(df.columns)
    if missing:
        sys.exit(
            f"[ERROR] El CSV debe contener las columnas {required}. "
            f"Columnas faltantes: {missing}. "
            f"Columnas encontradas: {set(df.columns)}"
        )

    # Asegurar que 'frame' es entero
    df['frame'] = df['frame'].astype(int)

    return df


# ==============================================================================
# GEOMETRÍA: resolución explícita y segura, sin fallback numérico
# ==============================================================================

def resolve_image_geometry(
    arg_width,
    arg_height,
    meta_path,
):
    """
    Determina las dimensiones del campo visual (FOV) de la imagen.

    Jerarquía de precedencia:
        1. Argumento CLI  --img-width / --img-height
        2. Campos 'width_px' / 'height_px' del archivo _meta.json

    Si alguna de las dos dimensiones no puede determinarse por ninguna de
    las vías anteriores, el programa aborta con un mensaje de error claro.
    No existe ningún valor por defecto numérico para las dimensiones del FOV.

    Parámetros
    ----------
    arg_width  : Valor de --img-width (None si no se proporcionó).
    arg_height : Valor de --img-height (None si no se proporcionó).
    meta_path  : Ruta al archivo _meta.json generado por preprocess.py.

    Retorna
    -------
    (img_width, img_height, area_px2)
    """
    img_width  = arg_width
    img_height = arg_height

    # Intentar leer del meta.json sólo las dimensiones aún desconocidas
    if (img_width is None or img_height is None) and meta_path.exists():
        try:
            with open(meta_path, encoding='utf-8') as fmeta:
                vid_meta = json.load(fmeta)

            if img_width is None:
                w = vid_meta.get('width_px')
                if w and int(w) > 0:
                    img_width = int(w)
                    print(f"[INFO] img_width={img_width} px  <-  {meta_path.name}")

            if img_height is None:
                h = vid_meta.get('height_px')
                if h and int(h) > 0:
                    img_height = int(h)
                    print(f"[INFO] img_height={img_height} px  <-  {meta_path.name}")

        except Exception as exc:
            print(f"[AVISO] No se pudo leer {meta_path.name}: {exc}")

    # Abortar si alguna dimensión sigue sin resolverse
    errors = []
    if img_width is None:
        errors.append(
            "  --img-width no proporcionado y 'width_px' no disponible en _meta.json."
        )
    if img_height is None:
        errors.append(
            "  --img-height no proporcionado y 'height_px' no disponible en _meta.json."
        )
    if errors:
        sys.exit(
            "[ERROR] No se pueden determinar las dimensiones del campo visual.\n"
            + "\n".join(errors)
            + "\n\n"
            "Soluciones:\n"
            "  a) Proporcionar --img-width y --img-height explícitamente.\n"
            "  b) Asegurarse de que el archivo _meta.json generado por preprocess.py\n"
            "     este en el mismo directorio que el CSV y contenga 'width_px' y 'height_px'."
        )

    if img_width <= 0 or img_height <= 0:
        sys.exit(
            f"[ERROR] Las dimensiones del FOV deben ser positivas. "
            f"Obtenido: width={img_width}, height={img_height}."
        )

    area_px2 = float(img_width * img_height)
    return img_width, img_height, area_px2


# ==============================================================================
# RESOLUCIÓN DE FPS
# ==============================================================================

def resolve_fps(arg_fps, meta_path):
    """
    Determina la tasa de cuadros por segundo (fps) para el eje temporal.

    Jerarquía de precedencia:
        1. Argumento CLI  --fps
        2. Campo 'fps' del archivo _meta.json (si existe y es > 0)
        3. None  ->  el eje temporal de la grafica usara numero de frame.

    Parámetros
    ----------
    arg_fps   : Valor de --fps (None si no se proporcionó).
    meta_path : Ruta al archivo _meta.json generado por preprocess.py.

    Retorna
    -------
    fps como float, o None si no está disponible.
    """
    if arg_fps is not None:
        if arg_fps <= 0:
            sys.exit(f"[ERROR] --fps debe ser un valor positivo. Obtenido: {arg_fps}")
        print(f"[INFO] fps={arg_fps}  <-  argumento CLI")
        return float(arg_fps)

    if meta_path.exists():
        try:
            with open(meta_path, encoding='utf-8') as fmeta:
                vid_meta = json.load(fmeta)
            fps_meta = vid_meta.get('fps')
            if fps_meta and float(fps_meta) > 0:
                fps = float(fps_meta)
                print(f"[INFO] fps={fps}  <-  {meta_path.name}")
                return fps
        except Exception as exc:
            print(f"[AVISO] No se pudo leer fps de {meta_path.name}: {exc}")

    print("[INFO] fps no disponible -- el eje temporal usara numero de frame.")
    return None


# ==============================================================================
# CÁLCULO DE DENSIDAD POR FRAME
# ==============================================================================

def compute_density_per_frame(df, area_px2, um_per_px, fps):
    """
    Calcula la densidad superficial de la población rastreada fotograma a fotograma.

    El intervalo analizado se define como todos los enteros comprendidos entre
    frame_min y frame_max del CSV (inclusive). Los frames dentro de ese intervalo
    que no tengan filas en el CSV se registran con n_tracked = 0 y rho = 0.

    NOTA: Este intervalo [frame_min, frame_max] está determinado por el contenido
    del CSV de trayectorias. No permite inferir frames anteriores a frame_min ni
    posteriores a frame_max que pudieran existir en el video original.

    Estadística de dispersión
    -------------------------
    La desviación estándar (rho_tracked_std_*) se calcula con ddof=1 (corrección
    de Bessel). Se trata exclusivamente de una estadística descriptiva de la
    variabilidad temporal de la densidad rastreada. Los frames consecutivos están
    temporalmente correlacionados; esta desviación estándar NO debe interpretarse
    como incertidumbre estadística en sentido frecuentista.

    Parámetros
    ----------
    df         : DataFrame con columnas ['x', 'y', 'frame'] (al menos).
    area_px2   : Área del campo visual en píxeles cuadrados (= img_width x img_height).
    um_per_px  : Calibración espacial en µm/px. None si no se proporcionó.
    fps        : Tasa de cuadros por segundo. None si no se proporcionó.

    Retorna
    -------
    DataFrame con una fila por frame (todos los enteros en [frame_min, frame_max]).
    """
    frame_min = int(df['frame'].min())
    frame_max = int(df['frame'].max())

    # Contar posiciones detectadas (filas) por frame
    counts = df.groupby('frame').size().rename('n_tracked')

    # Reconstruir el rango completo; frames sin detecciones -> n_tracked = 0
    full_index = pd.RangeIndex(start=frame_min, stop=frame_max + 1, name='frame')
    counts = counts.reindex(full_index, fill_value=0)

    records = pd.DataFrame({'frame': counts.index, 'n_tracked': counts.values})

    # Densidad en px^-2
    records['rho_tracked_px2'] = records['n_tracked'] / area_px2

    # Densidad en µm^-2 (sólo si se proporcionó calibración)
    if um_per_px is not None:
        area_um2 = area_px2 * (um_per_px ** 2)
        records['rho_tracked_um2'] = records['n_tracked'] / area_um2

    # Tiempo en segundos (sólo si fps está disponible)
    if fps is not None:
        records['time_s'] = records['frame'] / fps

    return records.reset_index(drop=True)


# ==============================================================================
# RESUMEN GLOBAL
# ==============================================================================

def compute_summary(frame_df, img_width, img_height, area_px2, um_per_px, fps):
    """
    Calcula estadísticas descriptivas globales sobre la densidad por frame.

    La desviación estándar usa ddof=1 (corrección de Bessel) y representa
    únicamente la variabilidad temporal descriptiva de la densidad rastreada.
    Los frames consecutivos están temporalmente correlacionados; este estadístico
    NO debe interpretarse como incertidumbre estadística en sentido frecuentista.

    Parámetros
    ----------
    frame_df   : DataFrame producido por compute_density_per_frame().
    img_width  : Ancho del FOV en píxeles.
    img_height : Alto del FOV en píxeles.
    area_px2   : Área del FOV en píxeles cuadrados.
    um_per_px  : Calibración µm/px. None si no se proporcionó.
    fps        : Tasa de cuadros por segundo. None si no disponible.

    Retorna
    -------
    Diccionario con los campos del resumen.
    """
    rho_px2 = frame_df['rho_tracked_px2'].values

    summary = {
        'frame_min'              : int(frame_df['frame'].min()),
        'frame_max'              : int(frame_df['frame'].max()),
        'n_frames_analyzed'      : len(frame_df),
        'img_width_px'           : img_width,
        'img_height_px'          : img_height,
        'area_px2'               : area_px2,
        'rho_tracked_mean_px2'   : float(np.mean(rho_px2)),
        # ddof=1 (Bessel); indefinida (NaN) cuando n_frames_analyzed < 2
        'rho_tracked_std_px2'    : float(np.std(rho_px2, ddof=1)) if len(rho_px2) >= 2 else float('nan'),
        'rho_tracked_min_px2'    : float(np.min(rho_px2)),
        'rho_tracked_max_px2'    : float(np.max(rho_px2)),
    }

    if um_per_px is not None:
        rho_um2  = frame_df['rho_tracked_um2'].values
        area_um2 = area_px2 * (um_per_px ** 2)
        summary['um_per_px']              = float(um_per_px)
        summary['area_um2']               = float(area_um2)
        summary['rho_tracked_mean_um2']   = float(np.mean(rho_um2))
        # ddof=1 (Bessel); indefinida (NaN) cuando n_frames_analyzed < 2
        summary['rho_tracked_std_um2']    = float(np.std(rho_um2, ddof=1)) if len(rho_um2) >= 2 else float('nan')
        summary['rho_tracked_min_um2']    = float(np.min(rho_um2))
        summary['rho_tracked_max_um2']    = float(np.max(rho_um2))

    if fps is not None:
        summary['fps'] = float(fps)

    return summary


# ==============================================================================
# SALIDA: CSV
# ==============================================================================

def save_csv_per_frame(frame_df, out_path):
    """
    Guarda el CSV de densidad por frame.

    Columnas siempre presentes : frame, n_tracked, rho_tracked_px2
    Columnas opcionales        : rho_tracked_um2  (si --um-per-px)
                                 time_s           (si fps disponible)

    Sin líneas de comentario previas al header: compatible directamente con
    pandas.read_csv() sin preprocesamiento.
    """
    frame_df.to_csv(out_path, index=False, float_format='%.6e')
    print(f"  CSV por frame guardado en: {out_path}")


def save_csv_summary(summary, out_path):
    """
    Guarda el CSV de resumen global (una sola fila).

    Sin líneas de comentario previas al header: compatible directamente con
    pandas.read_csv() sin preprocesamiento.
    """
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(out_path, index=False, float_format='%.6e')
    print(f"  CSV resumen guardado en:   {out_path}")


# ==============================================================================
# VISUALIZACIÓN
# ==============================================================================

def plot_density(frame_df, summary, out_path, csv_stem, um_per_px):
    """
    Genera la gráfica de densidad superficial vs frame (o tiempo).

    La banda ±1 SD representa la variabilidad temporal descriptiva de la
    densidad rastreada. No debe interpretarse como intervalo de confianza
    ni incertidumbre estadística: los frames consecutivos están temporalmente
    correlacionados y la desviación estándar es puramente descriptiva.

    Parámetros
    ----------
    frame_df  : DataFrame por frame producido por compute_density_per_frame().
    summary   : Diccionario producido por compute_summary().
    out_path  : Ruta de destino de la figura (PNG).
    csv_stem  : Nombre base del dataset (para el título).
    um_per_px : Calibración µm/px; determina la unidad del eje Y.
    """
    # Seleccionar unidad del eje Y
    if um_per_px is not None:
        rho_col    = 'rho_tracked_um2'
        rho_mean   = summary['rho_tracked_mean_um2']
        rho_std    = summary['rho_tracked_std_um2']
        ylabel_str = 'rho_tracked  (particulas / µm²)'
        unit_str   = 'µm⁻²'
    else:
        rho_col    = 'rho_tracked_px2'
        rho_mean   = summary['rho_tracked_mean_px2']
        rho_std    = summary['rho_tracked_std_px2']
        ylabel_str = 'rho_tracked  (particulas / px²)'
        unit_str   = 'px⁻²'

    # Eje X: tiempo en segundos si disponible, frame en caso contrario
    if 'time_s' in frame_df.columns:
        x_vals     = frame_df['time_s'].values
        xlabel_str = 'Tiempo (s)'
    else:
        x_vals     = frame_df['frame'].values
        xlabel_str = 'Frame'

    y_vals = frame_df[rho_col].values

    fig, ax = plt.subplots(figsize=(11, 5))

    # Banda +/- 1 SD (variabilidad temporal descriptiva; NO intervalo de confianza)
    # Solo se dibuja si std es finita (requiere n_frames_analyzed >= 2)
    import math as _math
    if not _math.isnan(rho_std):
        ax.axhspan(
            rho_mean - rho_std,
            rho_mean + rho_std,
            alpha=0.12, color='#2563EB',
            label=f'Media +/- 1 SD descriptiva  ({rho_mean:.3e} +/- {rho_std:.3e} {unit_str})',
        )
    ax.axhline(rho_mean, color='#2563EB', linewidth=1.2, linestyle='--', alpha=0.8,
               label=f'Media  ({rho_mean:.3e} {unit_str})' if _math.isnan(rho_std) else None)

    # Serie temporal de densidad
    ax.plot(x_vals, y_vals, color='#1E3A5F', linewidth=0.9, alpha=0.85,
            label='rho_tracked por frame')

    # Marcar frames con n_tracked = 0
    zero_mask = frame_df['n_tracked'] == 0
    if zero_mask.any():
        ax.scatter(
            x_vals[zero_mask.values], y_vals[zero_mask.values],
            color='#DC2626', s=18, zorder=5, alpha=0.7,
            label=f'Frames sin detecciones: {zero_mask.sum()}',
        )

    ax.set_xlabel(xlabel_str, fontsize=12)
    ax.set_ylabel(ylabel_str, fontsize=12)

    n_frames  = summary['n_frames_analyzed']
    frame_min = summary['frame_min']
    frame_max = summary['frame_max']
    area_px2  = summary['area_px2']

    title_lines = [
        f'Densidad superficial -- poblacion rastreada  ·  {csv_stem}',
        (f'Intervalo: frames [{frame_min}, {frame_max}]  |  '
         f'N frames analizados: {n_frames}  |  '
         f'A = {area_px2:.0f} px²'),
        'NOTA: rho_tracked excluye particulas no retenidas por los filtros de tracking.',
    ]
    ax.set_title('\n'.join(title_lines), fontsize=9, loc='left')

    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(True, which='major', linestyle='--', alpha=0.40)
    ax.grid(True, which='minor', linestyle=':',  alpha=0.20)
    ax.set_ylim(bottom=0)

    ax.legend(fontsize=9, framealpha=0.9, loc='upper right')

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Grafica guardada en:       {out_path}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fase 4: Densidad superficial de la poblacion rastreada.\n\n"
            "Calcula rho = N / A por fotograma a partir del CSV de trayectorias\n"
            "generado por preprocess.py.\n\n"
            "ADVERTENCIA: la densidad calculada corresponde EXCLUSIVAMENTE a la\n"
            "poblacion retenida por el tracking y sus filtros, y NO a la densidad\n"
            "total de particulas presentes en el video."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        'csv_path',
        nargs='?',
        default=None,
        help=(
            "Ruta al CSV de trayectorias (*_trayectorias*.csv, salida de preprocess.py). "
            "Si se omite, busca automaticamente en resultados_tracking/. "
            "Si hay mas de un candidato, se muestran las opciones."
        ),
    )
    parser.add_argument(
        '--img-width',
        type=int,
        default=None,
        help=(
            "Ancho del campo visual (FOV) en pixeles. "
            "Si se omite, se intenta leer de _meta.json generado por preprocess.py. "
            "El programa abortara si no puede determinarse por ninguna via."
        ),
    )
    parser.add_argument(
        '--img-height',
        type=int,
        default=None,
        help=(
            "Alto del campo visual (FOV) en pixeles. "
            "Si se omite, se intenta leer de _meta.json generado por preprocess.py. "
            "El programa abortara si no puede determinarse por ninguna via."
        ),
    )
    parser.add_argument(
        '--um-per-px',
        type=float,
        default=None,
        help=(
            "Calibracion espacial del microscopio en µm/px. "
            "Parametro de calibracion experimental: debe proporcionarse explicitamente. "
            "No se infiere del _meta.json. "
            "Si se omite, la densidad se reporta unicamente en particulas/px²."
        ),
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=None,
        help=(
            "Fotogramas por segundo del video. "
            "Prioridad: (1) este argumento, (2) campo 'fps' del _meta.json, "
            "(3) si no esta disponible, el eje temporal usa numero de frame."
        ),
    )
    parser.add_argument(
        '--output-suffix',
        type=str,
        default=None,
        help=(
            "Sufijo para los archivos de salida. "
            "Si se omite, se hereda del nombre del CSV de entrada "
            "('_completo' si el nombre lo contiene, '' en caso contrario)."
        ),
    )

    args = parser.parse_args()

    # ── Localizar el CSV ──────────────────────────────────────────────────────
    csv_path = args.csv_path
    if not csv_path:
        candidatos = sorted(
            p for p in RESULTS_DIR.glob('*_trayectorias*.csv')
            if not p.name.startswith('._')   # excluir archivos fantasma de macOS
        )
        if len(candidatos) == 1:
            csv_path = str(candidatos[0])
            print(f"[INFO] Usando automaticamente: {candidatos[0].name}")
        elif len(candidatos) == 0:
            sys.exit(
                "[ERROR] No se encontro ningun CSV de trayectorias en resultados_tracking/.\n"
                "Ejecuta primero: python3 preprocess.py ruta/al/video\n"
                "Luego: python3 analisis_densidad.py resultados_tracking/<nombre>_trayectorias_completo.csv"
            )
        else:
            print("[ERROR] Se encontraron varios archivos de trayectorias; especifica uno explicitamente.")
            for c in candidatos:
                print(f"  - {c}")
            print("Uso: python3 analisis_densidad.py resultados_tracking/<nombre>_trayectorias_completo.csv")
            sys.exit(1)

    # ── Derivar stem y sufijo de salida ───────────────────────────────────────
    raw_stem = Path(csv_path).stem                      # e.g. "muestra_01_trayectorias_completo"
    no_tray  = raw_stem.replace('_trayectorias', '')    # "muestra_01_completo" o "muestra_01"
    if no_tray.endswith('_completo'):
        csv_stem   = no_tray[:-len('_completo')]        # "muestra_01"
        out_suffix = '_completo'
    else:
        csv_stem   = no_tray
        out_suffix = ''

    if args.output_suffix is not None:
        out_suffix = args.output_suffix

    # ── Localizar meta.json ───────────────────────────────────────────────────
    meta_path = Path(csv_path).parent / f"{csv_stem}_meta.json"

    # ── Resolver geometría (sin fallback numérico) ────────────────────────────
    img_width, img_height, area_px2 = resolve_image_geometry(
        arg_width  = args.img_width,
        arg_height = args.img_height,
        meta_path  = meta_path,
    )
    print(f"[INFO] FOV: {img_width} x {img_height} px  ->  area = {area_px2:.0f} px²")

    # ── Resolver fps ──────────────────────────────────────────────────────────
    fps = resolve_fps(arg_fps=args.fps, meta_path=meta_path)

    # ── Calibración espacial (sólo CLI; nunca inferida de meta.json) ──────────
    um_per_px = args.um_per_px
    if um_per_px is not None:
        if um_per_px <= 0:
            sys.exit(f"[ERROR] --um-per-px debe ser un valor positivo. Obtenido: {um_per_px}")
        area_um2 = area_px2 * (um_per_px ** 2)
        print(f"[INFO] um_per_px={um_per_px}  <-  argumento CLI  "
              f"(area = {area_um2:.4f} µm²)")

    # ── Cargar CSV ────────────────────────────────────────────────────────────
    print(f"\nCargando trayectorias desde: {csv_path}")
    df = load_trajectories(csv_path)

    n_traj        = df['particle'].nunique() if 'particle' in df.columns else '?'
    n_frames_csv  = df['frame'].nunique()
    frame_min_csv = int(df['frame'].min())
    frame_max_csv = int(df['frame'].max())
    print(
        f"  Filas totales        : {len(df)}\n"
        f"  Trayectorias unicas  : {n_traj}\n"
        f"  Frames en el CSV     : {n_frames_csv}  "
        f"(rango [{frame_min_csv}, {frame_max_csv}])"
    )

    # ── Calcular densidad por frame ───────────────────────────────────────────
    print("\nCalculando densidad superficial por fotograma...")
    frame_df = compute_density_per_frame(df, area_px2, um_per_px, fps)

    n_full_range = len(frame_df)
    n_zero       = (frame_df['n_tracked'] == 0).sum()
    print(
        f"  Frames en intervalo [{frame_min_csv}, {frame_max_csv}]: {n_full_range}\n"
        f"  Frames con n_tracked > 0: {n_full_range - n_zero}\n"
        f"  Frames con n_tracked = 0: {n_zero}"
    )

    # ── Calcular resumen global ───────────────────────────────────────────────
    summary = compute_summary(frame_df, img_width, img_height, area_px2, um_per_px, fps)

    # ── Imprimir estadísticas en pantalla ─────────────────────────────────────
    print(f"\n-- Estadisticas (rho_tracked, ddof=1) ----------------------------")
    print(f"  Intervalo de frames   : [{summary['frame_min']}, {summary['frame_max']}]")
    print(f"  Frames analizados     : {summary['n_frames_analyzed']}")
    print(f"  rho_tracked medio     : {summary['rho_tracked_mean_px2']:.4e} px⁻²")
    _std_px2 = summary['rho_tracked_std_px2']
    _std_px2_str = f'{_std_px2:.4e} px\u207b\u00b2' if not (_std_px2 != _std_px2) else 'N/A (requiere >= 2 frames)'
    print(f"  rho_tracked std(ddof=1): {_std_px2_str}")
    print(f"  rho_tracked min       : {summary['rho_tracked_min_px2']:.4e} px\u207b\u00b2")
    print(f"  rho_tracked max       : {summary['rho_tracked_max_px2']:.4e} px\u207b\u00b2")
    if um_per_px is not None:
        print(f"  rho_tracked medio     : {summary['rho_tracked_mean_um2']:.4e} \u00b5m\u207b\u00b2")
        _std_um2 = summary['rho_tracked_std_um2']
        _std_um2_str = f'{_std_um2:.4e} \u00b5m\u207b\u00b2' if not (_std_um2 != _std_um2) else 'N/A (requiere >= 2 frames)'
        print(f"  rho_tracked std(ddof=1): {_std_um2_str}")
    print(f"------------------------------------------------------------------")

    # ── Guardar salidas ───────────────────────────────────────────────────────
    print("\nGuardando archivos de salida...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_frame_path   = RESULTS_DIR / f"{csv_stem}_densidad_por_frame{out_suffix}.csv"
    csv_summary_path = RESULTS_DIR / f"{csv_stem}_densidad_resumen{out_suffix}.csv"
    plot_path        = RESULTS_DIR / f"{csv_stem}_densidad_vs_frame{out_suffix}.png"

    save_csv_per_frame(frame_df,  csv_frame_path)
    save_csv_summary(summary,     csv_summary_path)
    plot_density(frame_df, summary, plot_path, csv_stem, um_per_px)

    print(f"\n[EXITO] Fase 4 completada.")
    print(f"  Nota: rho_tracked corresponde a la poblacion retenida por el tracking y sus filtros.")
    print(f"        No representa la densidad total de particulas en el sistema fisico.")


if __name__ == "__main__":
    main()
