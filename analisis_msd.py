"""
analisis_msd.py
===============
Fase 5 — Análisis Dinámico: Desplazamiento Cuadrático Medio (MSD)

Calcula el Ensemble Mean Squared Displacement (eMSD) a partir de uno o
varios archivos CSV de trayectorias (salida de preprocess.py), convirtiendo
coordenadas a micrómetros y fotogramas a segundos, y genera:

  · Master_msd_datos.csv     → datos numéricos (lag_time_s, msd_um2)
  · Master_msd_loglog.png    → gráfica log-log con líneas de referencia
                               de pendiente 1 (normal) y pendiente 2 (balístico)

Principio físico
----------------
  MSD(Δt) = ⟨|r(t + Δt) − r(t)|²⟩

  El régimen de difusión se clasifica según el exponente α de la ley de
  potencias  MSD ~ Δtᵅ:
    · α < 1  →  subdifusión  (confinamiento, crowding)
    · α = 1  →  difusión normal (Browniana)
    · α > 1  →  superdifusión / difusión anómala

  La función tp.emsd() implementa el estimador ensemble:
    · Promedia sobre todas las partículas y todos los tiempos de inicio,
    · Devuelve el MSD en unidades físicas (μm² vs s) directamente.

Uso
---
    # Un solo video
    python3 analisis_msd.py resultados_tracking/muestra1_trayectorias_completo.csv

    # Ensemble de dos videos
    python3 analisis_msd.py \\
        resultados_tracking/muestra1_trayectorias_completo.csv \\
        resultados_tracking/muestra2_trayectorias_completo.csv \\
        --um-per-px 0.06667 --fps 25.0 --max-lagtime 200

    # Especificando salidas personalizadas
    python3 analisis_msd.py video1.csv video2.csv \\
        --output-csv mi_msd.csv --output-png mi_msd.png
"""

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import trackpy as tp

# ── Silenciar advertencias menores de trackpy ─────────────────────────────────
warnings.filterwarnings('ignore', category=UserWarning, module='trackpy')
tp.quiet()   # suprime el output de progreso interno de trackpy

# ── Optimizaciones Apple M2 / OpenBLAS ───────────────────────────────────────
import os
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',        _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS',   _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)
os.environ.setdefault('NUMEXPR_NUM_THREADS',    _n_cpu)

# ── Estilo matplotlib para publicación ───────────────────────────────────────
matplotlib.rcParams.update({
    'font.family'         : 'serif',
    'font.serif'          : ['DejaVu Serif', 'Times New Roman', 'Times'],
    'font.size'           : 13,
    'axes.labelsize'      : 15,
    'axes.titlesize'      : 12,
    'xtick.labelsize'     : 12,
    'ytick.labelsize'     : 12,
    'legend.fontsize'     : 11,
    'figure.dpi'          : 150,
    'lines.linewidth'     : 1.8,
    'axes.linewidth'      : 1.1,
    'xtick.direction'     : 'in',
    'ytick.direction'     : 'in',
    'xtick.top'           : True,
    'ytick.right'         : True,
    'xtick.minor.visible' : True,
    'ytick.minor.visible' : True,
})

# ── Directorios ───────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "resultados_tracking"

# ── Parámetros por defecto ────────────────────────────────────────────────────
UM_PER_PX_DEFAULT   = 1.0 / 15.0   # μm / píxel  (15 px = 1 μm)
FPS_DEFAULT         = 25.0          # fotogramas por segundo
MAX_LAGTIME_DEFAULT = 500           # lag máximo en fotogramas


# ─────────────────────────────────────────────────────────────────────────────
# Ajuste de ley de potencias: MSD ~ A · Δtᵅ
# ─────────────────────────────────────────────────────────────────────────────

def ajustar_ley_potencias(t: np.ndarray,
                           msd: np.ndarray,
                           t_min: float = None,
                           t_max: float = None) -> Tuple[float, float]:
    """
    Ajuste lineal en escala log-log para obtener (A, α) de  MSD = A · tᵅ.

    Parámetros
    ----------
    t, msd  : arrays de tiempo y MSD (unidades físicas)
    t_min   : límite inferior del rango de ajuste (default: 10 % del rango)
    t_max   : límite superior del rango de ajuste (default: 50 % del rango)

    Retorna
    -------
    (A, alpha) con  MSD(t) ≈ A · tᵅ
    """
    mask = np.isfinite(t) & np.isfinite(msd) & (t > 0) & (msd > 0)
    t_ok   = t[mask]
    msd_ok = msd[mask]

    if len(t_ok) < 4:
        return np.nan, np.nan

    if t_min is None:
        t_min = t_ok[max(1, len(t_ok) // 10)]
    if t_max is None:
        t_max = t_ok[len(t_ok) // 2]

    fit_mask = (t_ok >= t_min) & (t_ok <= t_max)
    if fit_mask.sum() < 3:
        fit_mask = np.ones(len(t_ok), dtype=bool)

    coeffs = np.polyfit(np.log10(t_ok[fit_mask]),
                        np.log10(msd_ok[fit_mask]), 1)
    alpha = coeffs[0]
    A     = 10.0 ** coeffs[1]
    return A, alpha


# ─────────────────────────────────────────────────────────────────────────────
# Núcleo: cargar y concatenar múltiples CSVs con re-etiquetado de partículas
# ─────────────────────────────────────────────────────────────────────────────

def cargar_trayectorias(csv_paths: List[Path],
                        um_per_px: float) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Carga uno o varios CSVs de trayectorias, convierte coordenadas a μm,
    y renombra las IDs de partícula para evitar colisiones entre videos.

    Retorna
    -------
    df_total : DataFrame concatenado con columnas ['x', 'y', 'frame', 'particle']
               donde x, y están en PÍXELES (tp.emsd aplica mpp internamente)
    meta     : lista de dicts con información de cada video
    """
    frames_all      = []
    meta            = []
    particle_offset = 0   # evitar colisión de IDs entre videos

    for i_vid, csv_path in enumerate(csv_paths):
        if not csv_path.exists():
            print(f"  [AVISO] Archivo no encontrado, saltando: {csv_path}")
            continue

        print(f"\n▶ [{i_vid+1}/{len(csv_paths)}] {csv_path.name}")
        df = pd.read_csv(csv_path)

        required = {'x', 'y', 'frame', 'particle'}
        if not required.issubset(df.columns):
            print(f"  [AVISO] Columnas requeridas {required} no presentes "
                  f"(encontradas: {set(df.columns)}). Saltando.")
            continue

        # Estadísticas por video
        n_frames = df['frame'].nunique()
        n_traj   = df['particle'].nunique()
        n_rows   = len(df)
        print(f"  Fotogramas: {n_frames}  |  "
              f"Trayectorias: {n_traj}  |  Filas: {n_rows}")

        # Re-etiquetar partículas para evitar colisiones entre CSVs
        max_pid = int(df['particle'].max())
        df = df.copy()
        df['particle'] = df['particle'] + particle_offset
        particle_offset += max_pid + 1

        # tp.emsd trabaja en píxeles; la conversión mpp se aplica internamente
        frames_all.append(df[['x', 'y', 'frame', 'particle']])

        meta.append({
            'video'    : csv_path.name,
            'n_frames' : n_frames,
            'n_traj'   : n_traj,
            'n_rows'   : n_rows,
        })

    if not frames_all:
        return pd.DataFrame(), []

    df_total = pd.concat(frames_all, ignore_index=True)
    return df_total, meta


# ─────────────────────────────────────────────────────────────────────────────
# Función principal
# ─────────────────────────────────────────────────────────────────────────────

def calcular_msd(csv_paths: List[str],
                 um_per_px: float   = UM_PER_PX_DEFAULT,
                 fps: float         = FPS_DEFAULT,
                 max_lagtime: int   = MAX_LAGTIME_DEFAULT,
                 output_csv: Optional[str] = None,
                 output_png: Optional[str] = None) -> None:
    """
    Calcula el Ensemble MSD a partir de múltiples archivos de trayectorias.

    Parámetros
    ----------
    csv_paths   : lista de rutas a CSVs de trayectorias
    um_per_px   : micrómetros por píxel (calibración espacial)
    fps         : fotogramas por segundo (calibración temporal)
    max_lagtime : lag time máximo en fotogramas
    output_csv  : ruta de salida del CSV de datos
    output_png  : ruta de salida de la gráfica log-log
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 62)
    print("  FASE 5 — ANÁLISIS DINÁMICO: Desplazamiento Cuadrático Medio")
    print("═" * 62)
    print(f"  Archivos de entrada  : {len(csv_paths)}")
    print(f"  Calibración espacial : {um_per_px:.5f} μm/px  "
          f"({1.0/um_per_px:.2f} px/μm)")
    print(f"  Calibración temporal : {fps:.2f} fps  →  Δt_min = {1.0/fps:.4f} s")
    print(f"  Lag-time máximo      : {max_lagtime} fotogramas  "
          f"= {max_lagtime / fps:.2f} s")
    print("═" * 62)

    # ── 1. Cargar y concatenar trayectorias ───────────────────────────────────
    paths_obj = [Path(p) for p in csv_paths]
    t0 = time.time()
    df_total, meta = cargar_trayectorias(paths_obj, um_per_px)

    if df_total.empty:
        print("\n[ERROR] No se encontraron trayectorias válidas en ningún CSV.")
        sys.exit(1)

    n_total_traj   = df_total['particle'].nunique()
    n_total_frames = df_total['frame'].nunique()
    n_total_rows   = len(df_total)

    print(f"\n  Ensemble total:")
    print(f"    Partículas únicas   : {n_total_traj}")
    print(f"    Fotogramas únicos   : {n_total_frames}")
    print(f"    Coordenadas totales : {n_total_rows}")

    # ── 2. Calcular eMSD con trackpy ──────────────────────────────────────────
    print(f"\n  Calculando eMSD (tp.emsd)...")
    t1 = time.time()

    # tp.emsd devuelve un Series indexado por lag-time en segundos;
    # los valores son MSD en μm² (porque mpp en μm/px, fps en s⁻¹)
    imsd = tp.emsd(
        traj        = df_total,
        mpp         = um_per_px,     # μm por píxel → MSD en μm²
        fps         = fps,           # fotogramas/s → lag_time en s
        max_lagtime = max_lagtime,
        detail      = False,
    )

    t_calc = time.time() - t1
    print(f"  eMSD calculado en {t_calc:.2f} s")
    print(f"  Puntos de lag-time obtenidos: {len(imsd)}")

    # Extraer arrays limpios
    lag_time_s = np.array(imsd.index,  dtype=float)
    msd_um2    = np.array(imsd.values, dtype=float)

    # Filtrar NaN / Inf
    valid = np.isfinite(lag_time_s) & np.isfinite(msd_um2) & (msd_um2 > 0)
    lag_time_s = lag_time_s[valid]
    msd_um2    = msd_um2[valid]

    if len(lag_time_s) == 0:
        print("[ERROR] El cálculo de eMSD no produjo puntos válidos.")
        sys.exit(1)

    # ── 3. Ajuste de ley de potencias ─────────────────────────────────────────
    A_fit, alpha_fit = ajustar_ley_potencias(lag_time_s, msd_um2)

    # Coeficiente de difusión (para α ≈ 1): MSD = 4 D Δt  (2D)
    D_coef = A_fit / 4.0 if np.isfinite(A_fit) else np.nan

    # ── 4. Reporte en consola ─────────────────────────────────────────────────
    print("\n" + "─" * 62)
    print("  RESULTADOS DEL ANÁLISIS")
    print("─" * 62)
    print(f"  Rango de Δt           : [{lag_time_s[0]:.4f} s, {lag_time_s[-1]:.3f} s]")
    print(f"  MSD mínimo            : {msd_um2[0]:.4e} μm²")
    print(f"  MSD máximo            : {np.max(msd_um2):.4e} μm²")
    if np.isfinite(alpha_fit):
        print(f"  Exponente α (ajuste)  : {alpha_fit:.4f}")
        regimen = ("subdifusión" if alpha_fit < 0.85
                   else "difusión normal" if alpha_fit < 1.15
                   else "superdifusión")
        print(f"  Régimen de difusión   : {regimen}  (α = {alpha_fit:.3f})")
        print(f"  Coef. difusión D*     : {D_coef:.4e} μm²/s  "
              f"(válido sólo si α ≈ 1)")
    else:
        print("  [AVISO] No se pudo ajustar la ley de potencias.")
    print("─" * 62)

    # ── 5. Exportar CSV maestro ───────────────────────────────────────────────
    if output_csv is None:
        output_csv = str(RESULTS_DIR / "Master_msd_datos.csv")

    df_out = pd.DataFrame({
        'lag_time_s': lag_time_s,
        'msd_um2'   : msd_um2,
    })
    df_out.to_csv(output_csv, index=False, float_format='%.8g')
    print(f"\n  Datos MSD exportados a: {output_csv}")

    # ── 6. Gráfica log-log maestra ────────────────────────────────────────────
    if output_png is None:
        output_png = str(RESULTS_DIR / "Master_msd_loglog.png")

    _graficar_msd_loglog(
        lag_time_s  = lag_time_s,
        msd_um2     = msd_um2,
        A_fit       = A_fit,
        alpha_fit   = alpha_fit,
        D_coef      = D_coef,
        meta        = meta,
        um_per_px   = um_per_px,
        fps         = fps,
        output_png  = output_png,
    )

    elapsed_total = time.time() - t0
    print(f"\n[ÉXITO] Análisis MSD completado en {elapsed_total:.1f} s.")


# ─────────────────────────────────────────────────────────────────────────────
# Visualización: gráfica log-log con líneas de referencia
# ─────────────────────────────────────────────────────────────────────────────

def _graficar_msd_loglog(lag_time_s  : np.ndarray,
                          msd_um2     : np.ndarray,
                          A_fit       : float,
                          alpha_fit   : float,
                          D_coef      : float,
                          meta        : List[dict],
                          um_per_px   : float,
                          fps         : float,
                          output_png  : str) -> None:
    """
    Genera la gráfica log-log del MSD con líneas de referencia de pendiente
    1 (difusión normal Browniana) y pendiente 2 (movimiento balístico).

    Las líneas de referencia están ancladas al primer punto del MSD para
    que la comparación visual sea directa e intuitiva.
    """
    fig, ax = plt.subplots(figsize=(8.5, 6))

    # ── Curva eMSD principal ──────────────────────────────────────────────────
    ax.loglog(lag_time_s, msd_um2,
              color='#1a3a6b', linewidth=2.2, zorder=5,
              label=r'eMSD — ensemble average')

    # Puntos individuales (submuestreados para no saturar)
    step = max(1, len(lag_time_s) // 80)
    ax.scatter(lag_time_s[::step], msd_um2[::step],
               color='#1a3a6b', s=18, zorder=6, alpha=0.75)

    # ── Líneas de referencia teóricas ────────────────────────────────────────
    # Ancla en el primer punto del MSD
    t_ref = lag_time_s
    msd_0 = msd_um2[0]
    t_0   = lag_time_s[0]

    # Pendiente α = 1 → difusión normal Browniana: MSD ~ Δt
    ref_normal    = msd_0 * (t_ref / t_0) ** 1.0
    ax.loglog(t_ref, ref_normal,
              color='#e74c3c', linewidth=1.4, linestyle='--',
              alpha=0.85, zorder=3,
              label=r'$\alpha = 1$ — difusión normal  ($\mathrm{MSD} \propto \Delta t$)')

    # Pendiente α = 2 → movimiento balístico / superdifusión
    ref_balistico = msd_0 * (t_ref / t_0) ** 2.0
    ax.loglog(t_ref, ref_balistico,
              color='#f39c12', linewidth=1.4, linestyle=':',
              alpha=0.85, zorder=3,
              label=r'$\alpha = 2$ — balístico  ($\mathrm{MSD} \propto \Delta t^2$)')

    # Pendiente α = 0.5 → subdifusión fuerte (Rouse / confinado)
    ref_sub = msd_0 * (t_ref / t_0) ** 0.5
    ax.loglog(t_ref, ref_sub,
              color='#8e44ad', linewidth=1.2, linestyle='-.',
              alpha=0.70, zorder=3,
              label=r'$\alpha = 0.5$ — subdifusión fuerte')

    # ── Curva del ajuste de ley de potencias ─────────────────────────────────
    if np.isfinite(A_fit) and np.isfinite(alpha_fit):
        msd_ajuste = A_fit * t_ref ** alpha_fit
        label_ajuste = (fr'Ajuste: $\alpha = {alpha_fit:.3f}$'
                        + (fr', $D^* = {D_coef:.3e}\ \mu\mathrm{{m}}^2/\mathrm{{s}}$'
                           if 0.7 < alpha_fit < 1.3 else ''))
        ax.loglog(t_ref, msd_ajuste,
                  color='#27ae60', linewidth=1.6, linestyle='-',
                  alpha=0.85, zorder=4, label=label_ajuste)

    # ── Anotación del régimen ─────────────────────────────────────────────────
    if np.isfinite(alpha_fit):
        regimen = ("Subdifusión" if alpha_fit < 0.85
                   else "Difusión Normal" if alpha_fit < 1.15
                   else "Superdifusión")
        color_reg = ('#8e44ad' if alpha_fit < 0.85
                     else '#27ae60' if alpha_fit < 1.15
                     else '#e74c3c')
        ax.text(0.04, 0.96,
                f'Régimen: {regimen}\n'
                fr'$\alpha = {alpha_fit:.3f}$',
                transform=ax.transAxes,
                fontsize=12, color=color_reg,
                va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor='white', alpha=0.85,
                          edgecolor=color_reg, linewidth=1.2))

    # ── Formato de ejes ───────────────────────────────────────────────────────
    ax.set_xlabel(r'$\Delta t \; \mathrm{(s)}$')
    ax.set_ylabel(r'$\mathrm{MSD} \; (\mu\mathrm{m}^2)$')

    ax.grid(True, which='major', linestyle='--', linewidth=0.55, alpha=0.45)
    ax.grid(True, which='minor', linestyle=':',  linewidth=0.40, alpha=0.25)

    # ── Subtítulo informativo ─────────────────────────────────────────────────
    n_videos       = len(meta)
    n_traj_total   = sum(m['n_traj']   for m in meta)
    n_frames_total = sum(m['n_frames'] for m in meta)
    subtitulo = (f"{n_videos} video{'s' if n_videos > 1 else ''}  |  "
                 f"{n_traj_total} trayectorias  |  "
                 f"{n_frames_total} fotogramas  |  "
                 f"1 px = {um_per_px:.4f} μm  |  {fps:.1f} fps")

    ax.set_title(
        'Desplazamiento Cuadrático Medio — Ensemble Average\n' + subtitulo,
        pad=9
    )

    # ── Leyenda ───────────────────────────────────────────────────────────────
    custom_handles = []
    for m in meta[:4]:
        custom_handles.append(
            Line2D([0], [0], alpha=0,
                   label=f"  · {Path(m['video']).stem[:38]}")
        )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + custom_handles,
              labels=labels + [h.get_label() for h in custom_handles],
              loc='upper left', framealpha=0.92,
              edgecolor='#cccccc', handlelength=1.5,
              fontsize=10)

    # ── Firma ─────────────────────────────────────────────────────────────────
    max_lag_frames = int(round(lag_time_s[-1] * fps))
    ax.text(0.99, 0.02,
            f'tp.emsd  |  max_lag = {max_lag_frames} frames',
            transform=ax.transAxes, fontsize=8.5, color='gray',
            ha='right', va='bottom', style='italic')

    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Gráfica log-log guardada en: {output_png}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fase 5 — Análisis Dinámico: Ensemble MSD a partir de "
            "múltiples archivos de trayectorias CSV."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Un solo video, parámetros por defecto
  python3 analisis_msd.py resultados_tracking/muestra1_trayectorias_completo.csv

  # Ensemble de dos videos
  python3 analisis_msd.py \\
      resultados_tracking/muestra1_trayectorias_completo.csv \\
      resultados_tracking/muestra2_trayectorias_completo.csv \\
      --um-per-px 0.06667 --fps 25.0

  # Ajustar lag-time máximo y rutas de salida
  python3 analisis_msd.py video1.csv video2.csv \\
      --max-lagtime 300 \\
      --output-csv resultados/mi_msd.csv \\
      --output-png resultados/mi_msd_loglog.png
        """
    )

    parser.add_argument(
        'csv_paths',
        nargs='+',
        help=(
            "Uno o más archivos CSV de trayectorias "
            "(*_trayectorias.csv o *_trayectorias_completo.csv, salida de preprocess.py)."
        )
    )
    parser.add_argument(
        '--um-per-px', type=float, default=UM_PER_PX_DEFAULT,
        metavar='FLOAT',
        help=(
            f"Micrómetros por píxel — calibración espacial "
            f"(default: {UM_PER_PX_DEFAULT:.5f}  ≡  {1.0/UM_PER_PX_DEFAULT:.1f} px = 1 μm)."
        )
    )
    parser.add_argument(
        '--fps', type=float, default=FPS_DEFAULT,
        metavar='FLOAT',
        help=f"Fotogramas por segundo — calibración temporal (default: {FPS_DEFAULT})."
    )
    parser.add_argument(
        '--max-lagtime', type=int, default=MAX_LAGTIME_DEFAULT,
        metavar='INT',
        help=(
            f"Lag-time máximo en fotogramas para el cálculo del MSD "
            f"(default: {MAX_LAGTIME_DEFAULT}). "
            "Reducir si el cálculo es lento."
        )
    )
    parser.add_argument(
        '--output-csv', type=str, default=None,
        metavar='RUTA',
        help="Ruta de salida del CSV de datos MSD "
             "(default: resultados_tracking/Master_msd_datos.csv)."
    )
    parser.add_argument(
        '--output-png', type=str, default=None,
        metavar='RUTA',
        help="Ruta de salida de la gráfica log-log PNG "
             "(default: resultados_tracking/Master_msd_loglog.png)."
    )

    args = parser.parse_args()

    calcular_msd(
        csv_paths   = args.csv_paths,
        um_per_px   = args.um_per_px,
        fps         = args.fps,
        max_lagtime = args.max_lagtime,
        output_csv  = args.output_csv,
        output_png  = args.output_png,
    )


if __name__ == "__main__":
    main()
