"""
analisis_estructura.py
======================
Fase 3: Cálculo de la Función de Distribución Radial g(r)

Calcula g(r) a partir del archivo CSV de trayectorias generado en la Fase 1.
El cálculo es fotograma a fotograma, normaliza por el área del anillo diferencial
y por la densidad superficial promedio, y promedia sobre todos los fotogramas.

Uso:
    python3 analisis_estructura.py
    python3 analisis_estructura.py resultados_tracking/muestra_01_trayectorias_completo.csv
    python3 analisis_estructura.py ruta/a/trayectorias.csv --bin-width 2 --img-width 1920 --img-height 1080
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.spatial.distance import cdist
# Nota: cdist calcula la matriz N×N completa y luego se extrae el triángulo
# superior. Para N pequeño (típico en estos sistemas), el coste es marginal.
# pdist calcula directamente los N(N-1)/2 pares únicos y es más eficiente en
# memoria para N grande — cambio documentado como mejora Tipo B pendiente.

# ── Maximizar paralelismo en NumPy/SciPy (Apple Accelerate + OpenBLAS en macOS M2) ──
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',        _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS',   _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)
os.environ.setdefault('NUMEXPR_NUM_THREADS',    _n_cpu)

# ==============================================================================
# PARÁMETROS POR DEFECTO
# ==============================================================================
BIN_WIDTH   = 2.0    # Ancho de cada compartimento del histograma [píxeles]
# IMG_WIDTH e IMG_HEIGHT se leen del meta.json generado por preprocess.py cuando
# está disponible, o del argumento CLI. No tienen default numérico para evitar
# usar una resolución equivocada con videos de diferente tamaño.
# ==============================================================================

BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "resultados_tracking"


# ──────────────────────────────────────────────────────────────────────────────
# Cálculo vectorizado de g(r)
# ──────────────────────────────────────────────────────────────────────────────

def compute_gr(df: pd.DataFrame,
               bin_width: float,
               img_width: int,
               img_height: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Calcula g(r) usando el estimador de dos acumuladores, el más robusto para
    sistemas con N pequeño y variable entre fotogramas.

    Principio matemático
    --------------------
    Para cada fotograma con N partículas en área A:

        g(r) = Σ_frames [hist_pairs(r)]
               ──────────────────────────────────────────
               Σ_frames [N(N-1)/2  ·  (2π·r·Δr / A)]

    El denominador es la expectativa de gas ideal: cuántos pares esperamos
    en el anillo [r, r+dr] si las partículas estuvieran distribuidas al azar.
    Dividir numerador y denominador acumulados —en lugar de promediar g(r)
    Calcula la Función de Distribución Radial g(r) usando el estimador
    de dos acumuladores (numerador y denominador separados).

    Nota: este estimador no incluye corrección de borde para ventana
    rectangular finita. Para distancias r cercanas al borde de la ventana,
    el histograma de pares puede estar infracontado mientras la normalización
    asume área completa del anillo, lo que produce g(r) < 1 artificialmente.
    La importancia del sesgo depende de la distancia r y de la geometría de
    la ventana; ver docs/diagnostico_correccion_borde.md para detalles.

    Parámetros
    ----------
    df         : DataFrame con columnas ['x', 'y', 'frame']
    bin_width  : Ancho de bin en píxeles
    img_width  : Ancho de la imagen en píxeles
    img_height : Alto de la imagen en píxeles

    Retorna
    -------
    r_centers  : Centros de los bins de distancia [píxeles]
    gr         : g(r) promediada sobre fotogramas (estimador de dos acumuladores,
                 sin corrección de borde)
    stats      : Diccionario con estadísticas del cálculo
    """
    import time as _time
    area = float(img_width * img_height)              # Área total [px²]
    r_max = min(img_width, img_height) / 2.0          # Radio máximo seguro
    bins = np.arange(0.0, r_max + bin_width, bin_width)
    r_centers = 0.5 * (bins[:-1] + bins[1:])          # Centros de bins
    n_bins = len(r_centers)

    # ── Acumuladores del estimador de dos términos ──────────────────────
    num_acc = np.zeros(n_bins, dtype=np.float64)
    den_acc = np.zeros(n_bins, dtype=np.float64)

    frames_used = 0
    n_particles_list = []

    frames = sorted(df['frame'].unique())
    n_frames_total = len(frames)
    t0 = _time.time()
    report_every = max(1, n_frames_total // 20)   # reportar cada 5%

    for i_frame, frame_id in enumerate(frames):
        pos = df.loc[df['frame'] == frame_id, ['x', 'y']].values
        N = len(pos)

        if N < 2:
            continue                       # Sin pares, saltar

        # ── Distancias con cdist: extrae el triángulo superior (i<j) ──
        dist_mat = cdist(pos, pos, metric='euclidean')
        idx_i, idx_j = np.triu_indices(N, k=1)
        dists = dist_mat[idx_i, idx_j]
        dists = dists[dists < r_max]

        if len(dists) == 0:
            continue

        # ── Histograma de pares observados ──
        counts, _ = np.histogram(dists, bins=bins)

        # ── Expectativa de gas ideal para este fotograma ──
        n_pairs = N * (N - 1) / 2.0
        ideal_per_bin = n_pairs * (2.0 * np.pi * r_centers * bin_width) / area

        num_acc += counts
        den_acc += ideal_per_bin
        frames_used += 1
        n_particles_list.append(N)

        # Reporte de progreso cada 5 % de los fotogramas
        if (i_frame + 1) % report_every == 0 or (i_frame + 1) == n_frames_total:
            elapsed = _time.time() - t0
            pct     = 100.0 * (i_frame + 1) / n_frames_total
            fps_gr  = (i_frame + 1) / elapsed if elapsed > 0 else 0
            eta     = (n_frames_total - (i_frame + 1)) / fps_gr if fps_gr > 0 else 0
            print(f"  g(r): {i_frame+1}/{n_frames_total} frames ({pct:.0f}%)  "
                  f"|  {fps_gr:.0f} fr/s  |  ETA {eta:.0f}s")

    if frames_used == 0:
        raise ValueError(
            "No se encontraron fotogramas con 2 o más partículas. "
            "Verifique el archivo CSV de trayectorias."
        )

    # ── g(r) final: cociente de acumuladores ───────────────────────────
    with np.errstate(invalid='ignore', divide='ignore'):
        gr = np.where(den_acc > 0, num_acc / den_acc, 0.0)

    stats = {
        'frames_used' : frames_used,
        'frames_total': len(frames),
        'n_avg'       : float(np.mean(n_particles_list)),
        'n_min'       : int(np.min(n_particles_list)),
        'n_max'       : int(np.max(n_particles_list)),
        'r_max'       : r_max,
        'area'        : area,
        'rho_avg'     : float(np.mean(n_particles_list)) / area,
        'total_pairs' : int(num_acc.sum()),
    }


    return r_centers, gr, stats



# ──────────────────────────────────────────────────────────────────────────────
# Visualización
# ──────────────────────────────────────────────────────────────────────────────

def plot_gr(r_centers: np.ndarray,
            gr: np.ndarray,
            stats: dict,
            output_path: str,
            csv_stem: str) -> None:
    """
    Genera una gráfica de alta calidad de g(r) y la guarda en output_path.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Curva principal
    ax.plot(r_centers, gr, color='#2563EB', linewidth=1.6, label='g(r) promedio')

    # Línea de referencia g(r)=1 (líquido/gas ideal)
    ax.axhline(1.0, color='#DC2626', linewidth=1.0, linestyle='--',
               alpha=0.8, label='g(r) = 1  (gas ideal)')

    # Sombreado bajo la curva
    ax.fill_between(r_centers, gr, 1.0,
                    where=(gr > 1.0),
                    alpha=0.12, color='#2563EB', label='Correlación positiva')
    ax.fill_between(r_centers, gr, 1.0,
                    where=(gr < 1.0),
                    alpha=0.12, color='#DC2626', label='Correlación negativa')

    ax.set_xlabel('Distancia r  (píxeles)', fontsize=13)
    ax.set_ylabel('g(r)', fontsize=13)
    ax.set_title(
        f'Función de Distribución Radial  —  {csv_stem}\n'
        f'Fotogramas: {stats["frames_used"]}  |  '
        f'⟨N⟩ = {stats["n_avg"]:.1f} partículas  |  '
        f'ρ = {stats["rho_avg"]:.2e} px⁻²',
        fontsize=11
    )

    ax.set_xlim(0, stats['r_max'])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(True, which='major', linestyle='--', alpha=0.45)
    ax.grid(True, which='minor', linestyle=':',  alpha=0.25)
    ax.legend(fontsize=10, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Gráfica guardada en: {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fase 3: Cálculo de la Función de Distribución Radial g(r)."
    )
    parser.add_argument(
        'csv_path',
        nargs='?',
        default=None,
        help="Ruta al archivo CSV de trayectorias (*_trayectorias*.csv). "
             "Si se omite, busca automáticamente en resultados_tracking/. "
             "Si hay más de un candidato, se mostrarán las opciones."
    )
    parser.add_argument(
        '--bin-width', type=float, default=BIN_WIDTH,
        help=f"Ancho de bin en píxeles (default: {BIN_WIDTH})"
    )
    parser.add_argument(
        '--img-width', type=int, default=None,
        help="Ancho del fotograma original en píxeles. "
             "Si se omite, se intenta leer del meta.json generado por preprocess.py."
    )
    parser.add_argument(
        '--img-height', type=int, default=None,
        help="Alto del fotograma original en píxeles. "
             "Si se omite, se intenta leer del meta.json generado por preprocess.py."
    )

    args = parser.parse_args()

    # ── Localizar el CSV ──
    csv_path = args.csv_path
    if not csv_path:
        # Búsqueda genérica: un único *_trayectorias*.csv en resultados_tracking/
        candidatos = sorted(RESULTS_DIR.glob('*_trayectorias*.csv'))
        if len(candidatos) == 1:
            csv_path = str(candidatos[0])
            print(f"[INFO] Usando automáticamente: {candidatos[0].name}")
        elif len(candidatos) == 0:
            print("[ERROR] No se encontró ningún CSV de trayectorias en resultados_tracking/.")
            print("Ejecuta primero: python3 preprocess.py ruta/al/video")
            return
        else:
            print("[ERROR] Se encontraron varios archivos de trayectorias; especifica uno explícitamente.")
            for c in candidatos:
                print(f"  - {c}")
            print("Uso: python3 analisis_estructura.py resultados_tracking/<nombre>_trayectorias_completo.csv")
            return

    if not os.path.exists(csv_path):
        print(f"[ERROR] Archivo no encontrado: {csv_path}")
        return

    # ── Derivar stem ──
    raw_stem = Path(csv_path).stem                         # p.ej. "muestra_01_trayectorias_completo"
    no_tray  = raw_stem.replace('_trayectorias', '')       # "muestra_01_completo"  ó  "muestra_01"
    if no_tray.endswith('_completo'):
        csv_stem   = no_tray[:-len('_completo')]           # "muestra_01"
        out_suffix = '_completo'
    else:
        csv_stem   = no_tray
        out_suffix = ''

    # ── Intentar leer metadatos del video (generados por preprocess.py) ──
    meta_path = Path(csv_path).parent / f"{csv_stem}_meta.json"
    img_width  = args.img_width
    img_height = args.img_height

    if meta_path.exists():
        try:
            with open(meta_path, encoding='utf-8') as fmeta:
                vid_meta = json.load(fmeta)
            if img_width is None:
                img_width  = vid_meta.get('width_px') or None
                if img_width:
                    print(f"[INFO] img_width={img_width} leído de {meta_path.name}")
            if img_height is None:
                img_height = vid_meta.get('height_px') or None
                if img_height:
                    print(f"[INFO] img_height={img_height} leído de {meta_path.name}")
        except Exception as e:
            print(f"[AVISO] No se pudo leer {meta_path.name}: {e}")

    if img_width is None:
        img_width = 1920
        print("[AVISO] img_width no disponible en metadata; usando preset del laboratorio: 1920 px.")

    if img_height is None:
        img_height = 1080
        print("[AVISO] img_height no disponible en metadata; usando preset del laboratorio: 1080 px.")

    # ── Cargar datos ──
    print(f"\nCargando trayectorias desde: {csv_path}")
    df = pd.read_csv(csv_path)

    required_cols = {'x', 'y', 'frame'}
    if not required_cols.issubset(df.columns):
        print(f"[ERROR] El CSV debe contener las columnas: {required_cols}. "
              f"Columnas encontradas: {set(df.columns)}")
        return

    n_frames  = df['frame'].nunique()
    n_total   = df['particle'].nunique() if 'particle' in df.columns else '?'
    print(f"  Fotogramas: {n_frames}  |  Trayectorias únicas: {n_total}  "
          f"|  Filas totales: {len(df)}")

    # ── Calcular g(r) ──
    print(f"\nCalculando g(r) (bin_width={args.bin_width} px, "
          f"imagen {img_width}×{img_height} px)...")

    r_centers, gr, stats = compute_gr(
        df,
        bin_width=args.bin_width,
        img_width=img_width,
        img_height=img_height
    )

    print(f"\n── Estadísticas del cálculo ──────────────────────────────")
    print(f"  Fotogramas analizados : {stats['frames_used']} / {stats['frames_total']}")
    print(f"  ⟨N⟩ por fotograma     : {stats['n_avg']:.2f}  "
          f"(min={stats['n_min']}, max={stats['n_max']})")
    print(f"  Densidad promedio ρ   : {stats['rho_avg']:.4e} px⁻²")
    print(f"  Radio máximo r_max    : {stats['r_max']:.1f} px")

    # Primer pico del g(r): posición de mayor correlación
    peak_idx = np.argmax(gr)
    print(f"  Primer pico g(r)      : r = {r_centers[peak_idx]:.1f} px  "
          f"→  g = {gr[peak_idx]:.3f}")
    print(f"──────────────────────────────────────────────────────────")

    # ── Exportar datos numéricos ──
    # Nombre de salida derivado automáticamente del dataset
    gr_csv_path = RESULTS_DIR / f"{csv_stem}_gr_datos{out_suffix}.csv"
    gr_df = pd.DataFrame({'r_px': r_centers, 'gr': gr})
    gr_df.to_csv(gr_csv_path, index=False, float_format='%.6f')
    print(f"\n  Datos g(r) exportados a: {gr_csv_path}")

    # ── Generar y guardar gráfica ──
    # Nombre de la figura derivado automáticamente del dataset
    plot_path = str(RESULTS_DIR / f"{csv_stem}_gr_bucle{out_suffix}.png")
    plot_gr(r_centers, gr, stats, plot_path, csv_stem)

    print(f"\n[ÉXITO] Fase 3 completada.")


if __name__ == "__main__":
    main()
