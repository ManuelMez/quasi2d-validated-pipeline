import os
import sys
import json
from pathlib import Path
import numpy as np
import cv2
import trackpy as tp
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import time

# ==============================================================================
# OPTIMIZACIONES PARA APPLE M2 (y procesadores modernos en general)
# ==============================================================================
cv2.setUseOptimized(True)          # Activa instrucciones SIMD/NEON en OpenCV
tp.quiet()                         # Silencia los logs frame a frame de trackpy

# Maximizar paralelismo en NumPy/SciPy (Apple Accelerate + OpenBLAS en macOS M2)
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',      _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS', _n_cpu)
os.environ.setdefault('MKL_NUM_THREADS',      _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)  # Apple Accelerate
os.environ.setdefault('NUMEXPR_NUM_THREADS',  _n_cpu)
# ==============================================================================

# ==============================================================================
# PARÁMETROS POR DEFECTO PARA CALIBRACIÓN Y CONFIGURACIÓN
# ==============================================================================
# Parámetros del filtro de paso de banda (trackpy.bandpass)
NOISE_SIZE = 1      # lshort: tamaño del ruido en píxeles (típicamente 1, 3 o 5; debe ser impar)
FEATURE_SIZE = 9    # llong: tamaño característico de la partícula (debe ser impar y > lshort)

# Parámetros de la ventana de zoom por defecto para la validación visual de partículas cercanas
ZOOM_X = 200        # Coordenada X inicial del recuadro de zoom
ZOOM_Y = 200        # Coordenada Y inicial del recuadro de zoom
ZOOM_W = 100        # Ancho de la ventana de zoom en píxeles
ZOOM_H = 100        # Alto de la ventana de zoom en píxeles

# Parámetros de tracking (enlace de trayectorias)
SEARCH_RANGE = 7.0        # Rango de búsqueda en píxeles (desplazamiento máximo entre frames contiguos)
MEMORY = 3                # Memoria: fotogramas que una partícula puede desaparecer y reconectarse
MIN_LENGTH = 15           # Longitud mínima de trayectoria (en frames) para eliminar trayectorias "ruido"
MINMASS_PERCENTILE = 60   # Percentil de masa fotométrica del primer fotograma para calcular minmass dinámico
SEPARATION = 13           # Distancia mínima entre dos detecciones [píxeles] — suprime anillos de difracción concéntricos
# ==============================================================================

# Desplazamiento espacial mínimo para considerar una trayectoria como dinámica (no estática)
MIN_DISPLACEMENT = 3.0

# Definir directorios base con pathlib
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "resultados_tracking"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def filter_static_trajectories(df: pd.DataFrame, min_disp: float) -> pd.DataFrame:
    """
    Elimina trayectorias de partículas inmovilizadas (pegadas al sustrato).

    Una trayectoria se considera estática si su bounding box espacial cumple
    AMBAS condiciones a la vez:
        dx = max(x) - min(x)  <  min_disp
        dy = max(y) - min(y)  <  min_disp

    Parámetros
    ----------
    df       : DataFrame con columnas ['x', 'y', 'particle'] producido por trackpy.
    min_disp : Desplazamiento mínimo en píxeles.  Si tanto dx como dy son
               menores que este valor la trayectoria se descarta.

    Devuelve
    --------
    DataFrame filtrado (sin las trayectorias estáticas).
    """
    if df.empty or min_disp <= 0:
        return df

    grp = df.groupby('particle')
    dx = grp['x'].max() - grp['x'].min()
    dy = grp['y'].max() - grp['y'].min()

    # Partículas estáticas: bounding box pequeño en AMBAS dimensiones
    static_mask = (dx < min_disp) & (dy < min_disp)
    static_ids  = static_mask[static_mask].index

    n_removed = len(static_ids)
    n_before  = df['particle'].nunique()

    if n_removed > 0:
        df = df[~df['particle'].isin(static_ids)].copy()

    n_after = df['particle'].nunique() if not df.empty else 0
    print(f"  [Filtro estáticas] min_displacement={min_disp} px — "
          f"trayectorias eliminadas: {n_removed}  "
          f"({n_before} → {n_after} trayectorias dinámicas)")

    return df

def generate_synthetic_frame(width=512, height=512, num_particles=8, seed=42):
    """
    Genera un fotograma sintético con partículas rodeadas por anillos de difracción
    (patrón de tipo Airy) y ruido de fondo para simular condiciones reales.
    """
    np.random.seed(seed)
    frame = np.random.normal(100, 5, (height, width))
    
    # Coordenadas de las partículas (evitando los bordes)
    x_coords = np.random.uniform(50, width - 50, num_particles)
    y_coords = np.random.uniform(50, height - 50, num_particles)
    
    # Simular cruce de dos partículas en el centro del zoom por defecto (200, 200)
    x_coords[0], y_coords[0] = 220, 220
    x_coords[1], y_coords[1] = 245, 235
    
    y, x = np.mgrid[0:height, 0:width]
        
    for i in range(num_particles):
        px = x_coords[i]
        py = y_coords[i]
        
        # Distancia al centro de la partícula
        r = np.sqrt((x - px)**2 + (y - py)**2)
        
        # Perfil de intensidad: Centro brillante + anillos concéntricos
        center_peak = 120 * np.exp(-r**2 / (2 * 4**2))
        
        # Anillos de difracción (coseno amortiguado)
        diffraction_rings = 40 * np.cos(2 * np.pi * r / 12) * np.exp(-r**2 / (2 * 16**2))
        
        particle_profile = center_peak + diffraction_rings
        frame += np.clip(particle_profile, -80, 150)
        
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame

def generate_synthetic_video(output_path, width=512, height=512, num_frames=30, num_particles=6, seed=42):
    """
    Genera un video sintético (.avi) con partículas en movimiento lineal uniforme
    para validar el pipeline completo de tracking.
    """
    np.random.seed(seed)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(str(output_path), fourcc, 10.0, (width, height), False)
    
    # Posiciones iniciales y velocidades de las partículas
    x_pos = np.random.uniform(60, width - 60, num_particles)
    y_pos = np.random.uniform(60, height - 60, num_particles)
    dx = np.random.uniform(-3, 3, num_particles)
    dy = np.random.uniform(-3, 3, num_particles)
    
    y, x = np.mgrid[0:height, 0:width]
    
    for frame_idx in range(num_frames):
        frame = np.random.normal(100, 3, (height, width))
        
        for i in range(num_particles):
            # Posición actual
            px = x_pos[i] + dx[i] * frame_idx
            py = y_pos[i] + dy[i] * frame_idx
            
            px = max(20, min(px, width - 20))
            py = max(20, min(py, height - 20))
            
            r = np.sqrt((x - px)**2 + (y - py)**2)
            center_peak = 120 * np.exp(-r**2 / (2 * 4**2))
            diffraction_rings = 40 * np.cos(2 * np.pi * r / 12) * np.exp(-r**2 / (2 * 16**2))
            frame += np.clip(center_peak + diffraction_rings, -80, 150)
            
        frame_uint8 = np.clip(frame, 0, 255).astype(np.uint8)
        out.write(frame_uint8)
        
    out.release()

def get_first_frame_from_video(video_path):
    """
    Carga el primer fotograma de un video en escala de grises.
    Devuelve None si el archivo no existe o no puede abrirse.
    """
    if not os.path.exists(video_path):
        return None
        
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el archivo de video: {video_path}")
        return None
        
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"Error: No se pudo leer el primer fotograma del video: {video_path}")
        return None
        
    if len(frame.shape) == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
    return frame

def preprocess_frame(frame, noise_size=3, feature_size=15):
    """
    Aplica procesamiento digital de imágenes para mitigar los anillos de difracción
    y aislar el centro brillante de las partículas.
    
    Pasos:
    1. Filtro Pasa-banda rápido (OpenCV): Equivale a tp.bandpass pero con GaussianBlur
       y boxFilter vectorizados de C++ (50x más rápido que scipy).
    2. Top-Hat morfológico de OpenCV: Resalta picos de partículas pequeñas y brillantes.
    3. Umbralización adaptativa dinámica: Elimina cualquier ruido residual del fondo.
    """
    img_float = frame.astype(np.float32)
    
    # 1. Filtro Pasa-banda optimizado en OpenCV
    k_short = int(4 * noise_size) | 1
    smoothed = cv2.GaussianBlur(img_float, (k_short, k_short), noise_size)
    k_long = int(feature_size) | 1
    background = cv2.boxFilter(img_float, -1, (k_long, k_long), borderType=cv2.BORDER_REFLECT)
    bandpassed = smoothed - background
    
    # Normalizar la salida del bandpass a rango 0-255
    bp_min, bp_max = bandpassed.min(), bandpassed.max()
    if bp_max > bp_min:
        bp_normalized = ((bandpassed - bp_min) / (bp_max - bp_min) * 255).astype(np.uint8)
    else:
        bp_normalized = np.zeros_like(frame, dtype=np.uint8)
        
    # 2. Operación morfológica Top-Hat blanco
    kernel_size = max(3, int(feature_size / 2) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(bp_normalized, cv2.MORPH_TOPHAT, kernel)
    
    # 3. Suavizado gaussiano leve y umbralización para eliminar ruido de fondo residual
    blurred = cv2.GaussianBlur(tophat, (3, 3), 0)
    
    mean_val, std_val = cv2.meanStdDev(blurred)
    threshold_val = int(mean_val[0][0] + 2.0 * std_val[0][0])
    _, final_thresh = cv2.threshold(blurred, threshold_val, 255, cv2.THRESH_TOZERO)
    
    return final_thresh

def track_video_sequential(video_path, noise_size, feature_size, search_range,
                           memory=3, min_length=15, minmass_percentile=60,
                           separation=13, max_frames=None,
                           min_displacement=MIN_DISPLACEMENT):
    """
    Lee un video fotograma a fotograma de forma secuencial y optimizada.

    Antes de procesar todos los fotogramas, analiza el primer frame para
    calcular dinámicamente un umbral de masa fotométrica (minmass) usando
    el percentil indicado. Esto garantiza que sólo se rastreen los núcleos
    brillantes de las partículas reales, descartando los anillos de difracción
    y sus intersecciones (que tienen masa más baja).
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] No se pudo encontrar el video en: {video_path}")
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el video: {video_path}")
        return None

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames is not None:
        frames_to_process = min(max_frames, total_video_frames)
    else:
        frames_to_process = total_video_frames

    # ------------------------------------------------------------------
    # PASO 1: Calibración dinámica de minmass sobre el primer fotograma
    # ------------------------------------------------------------------
    print(f"\nCalibrando minmass dinámico sobre el primer fotograma (percentil {minmass_percentile})...")
    ret0, frame0 = cap.read()
    if not ret0:
        print("[ERROR] No se pudo leer el primer fotograma para calibrar minmass.")
        cap.release()
        return None

    if len(frame0.shape) == 3:
        frame0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)

    prep0 = preprocess_frame(frame0, noise_size=noise_size, feature_size=feature_size)
    feats0 = tp.locate(prep0, diameter=feature_size, separation=separation, preprocess=False)

    if feats0.empty or 'mass' not in feats0.columns:
        print("[AVISO] No se detectaron partículas en el primer fotograma. Se usará minmass=0.")
        minmass = 0.0
    else:
        minmass = float(np.percentile(feats0['mass'].values, minmass_percentile))
        print(f"  Detecciones en frame 0: {len(feats0)}")
        print(f"  Masa mínima (percentil {minmass_percentile}): {minmass:.2f}")
        print(f"  Rango de masas [min, max]: [{feats0['mass'].min():.2f}, {feats0['mass'].max():.2f}]")

        # Guardar el histograma de masas del primer fotograma para diagnóstico
        fig_mass, ax_mass = plt.subplots(figsize=(7, 4))
        ax_mass.hist(feats0['mass'].values, bins=40, color='steelblue', edgecolor='white', linewidth=0.5)
        ax_mass.axvline(minmass, color='red', linestyle='--', linewidth=1.5,
                        label=f'Umbral minmass (p{minmass_percentile}) = {minmass:.1f}')
        ax_mass.set_xlabel('Masa fotométrica (intensidad integrada)')
        ax_mass.set_ylabel('Número de detecciones')
        ax_mass.set_title('Distribución de masa — Primer fotograma')
        ax_mass.legend()
        fig_mass.tight_layout()
        video_stem_hist = Path(video_path).stem if 'video_path' in dir() else 'sintetico'
        hist_path = RESULTS_DIR / f'{video_stem_hist}_minmass_histograma.png'
        fig_mass.savefig(hist_path, dpi=150, bbox_inches='tight')
        plt.close(fig_mass)
        print(f"  Histograma de masas guardado en: {hist_path}")

    # ------------------------------------------------------------------
    # PASO 2: Detección en todos los fotogramas aplicando el minmass
    # ------------------------------------------------------------------
    print(f"\nIniciando detección secuencial optimizada sobre {frames_to_process} fotogramas (minmass={minmass:.2f})...")

    # El primer fotograma ya fue leído; procesar sus features con minmass aplicado
    all_features = []
    if not feats0.empty:
        feats0_filtered = feats0[feats0['mass'] >= minmass].copy()
        if not feats0_filtered.empty:
            feats0_filtered['frame'] = 0
            all_features.append(feats0_filtered[['x', 'y', 'mass', 'size', 'ecc', 'signal', 'frame']])

    t_start = time.time()

    for frame_idx in range(1, frames_to_process):
        ret, frame = cap.read()
        if not ret:
            break

        if len(frame.shape) == 3:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_frame = frame

        # Preprocesar
        prep = preprocess_frame(gray_frame, noise_size=noise_size, feature_size=feature_size)

        # Localizar centroides aplicando el umbral de masa dinámico
        features = tp.locate(prep, diameter=feature_size, minmass=minmass,
                              separation=separation, preprocess=False)

        if not features.empty:
            features['frame'] = frame_idx
            all_features.append(features[['x', 'y', 'mass', 'size', 'ecc', 'signal', 'frame']])

        # Reportar progreso periódicamente con estimación de tiempo
        if (frame_idx + 1) % 50 == 0 or (frame_idx + 1) == frames_to_process:
            elapsed = time.time() - t_start
            fps = frame_idx / elapsed if elapsed > 0 else 0
            eta = (frames_to_process - (frame_idx + 1)) / fps if fps > 0 else 0
            print(f"  Procesados {frame_idx + 1}/{frames_to_process} fotogramas ({fps:.1f} FPS, ETA: {eta:.1f}s)...")

    cap.release()

    if not all_features:
        print("[AVISO] No se detectaron partículas en ningún fotograma tras aplicar minmass.")
        return None

    # Concatenar resultados
    features_df = pd.concat(all_features, ignore_index=True)
    print(f"Detección completada. Partículas localizadas en total (tras minmass): {len(features_df)}")

    # ── Enlace de trayectorias (tp.link: API moderna, más eficiente que link_df) ──
    print(f"\nEnlazando trayectorias (search_range={search_range} px, memory={memory} frames)...")
    t_link = time.time()
    linked_df = tp.link(features_df, search_range=search_range, memory=memory)
    print(f"  Enlace completado en {time.time() - t_link:.1f}s")

    # Limpieza crítica: eliminar filas con NaN en la columna 'particle'
    linked_df = linked_df.dropna(subset=['particle'])

    # Filtrar trayectorias de corta duración (ruido temporal)
    if not linked_df.empty and min_length > 1:
        print(f"  Filtrando trayectorias cortas (filter_stubs < {min_length} frames)...")
        filtered_df = tp.filter_stubs(linked_df, min_length)
        n_before = linked_df['particle'].nunique()
        n_after  = filtered_df['particle'].nunique() if not filtered_df.empty else 0
        print(f"  Trayectorias antes/después del filtrado temporal: {n_before} → {n_after}")
    else:
        filtered_df = linked_df

    # Filtrar trayectorias estáticas (partículas inmovilizadas / pegadas al sustrato)
    print(f"\n  Aplicando filtro de partículas inmovilizadas...")
    filtered_df = filter_static_trajectories(filtered_df, min_disp=min_displacement)

    return filtered_df

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fase 1: Preprocesamiento, Detección y Tracking. "
            "Acepta cualquier video soportado por OpenCV (.avi, .mp4, .mov, etc.). "
            "Sin argumento, genera un video sintético de validación."
        )
    )
    parser.add_argument(
        'video_path', 
        nargs='?', 
        default=None, 
        help="Ruta al archivo de video .avi real. Si se omite, se generará un video sintético de prueba."
    )
    parser.add_argument(
        '--noise-size', 
        type=int, 
        default=NOISE_SIZE, 
        help=f"lshort: Tamaño del ruido en píxeles (default: {NOISE_SIZE})"
    )
    parser.add_argument(
        '--feature-size', 
        type=int, 
        default=FEATURE_SIZE, 
        help=f"llong: Tamaño característico de la partícula (default: {FEATURE_SIZE})"
    )
    parser.add_argument(
        '--search-range', 
        type=float, 
        default=SEARCH_RANGE, 
        help=f"Rango de búsqueda para enlace de trayectorias (default: {SEARCH_RANGE})"
    )
    parser.add_argument(
        '--memory', 
        type=int, 
        default=MEMORY, 
        help=f"Fotogramas de memoria para enlace de trayectorias (default: {MEMORY})"
    )
    parser.add_argument(
        '--min-length', 
        type=int, 
        default=MIN_LENGTH, 
        help=f"Duración mínima de la trayectoria para no ser descartada (default: {MIN_LENGTH})"
    )
    parser.add_argument(
        '--zoom-x', 
        type=int, 
        default=ZOOM_X, 
        help=f"Coordenada X inicial del zoom (default: {ZOOM_X})"
    )
    parser.add_argument(
        '--zoom-y', 
        type=int, 
        default=ZOOM_Y, 
        help=f"Coordenada Y inicial del zoom (default: {ZOOM_Y})"
    )
    parser.add_argument(
        '--zoom-w', 
        type=int, 
        default=ZOOM_W, 
        help=f"Ancho de la ventana de zoom (default: {ZOOM_W})"
    )
    parser.add_argument(
        '--zoom-h', 
        type=int, 
        default=ZOOM_H, 
        help=f"Alto de la ventana de zoom (default: {ZOOM_H})"
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help="Número máximo de fotogramas a procesar (útil para pruebas rápidas). "
             "Por defecto None = procesar TODOS los fotogramas del video."
    )
    parser.add_argument(
        '--minmass-percentile',
        type=int,
        default=MINMASS_PERCENTILE,
        help=f"Percentil de la distribución de masa del primer fotograma usado como umbral minmass (default: {MINMASS_PERCENTILE})"
    )
    parser.add_argument(
        '--separation',
        type=int,
        default=SEPARATION,
        help=f"Distancia mínima entre dos detecciones en píxeles — suprime anillos concéntricos (default: {SEPARATION})"
    )
    parser.add_argument(
        '--min-displacement',
        type=float,
        default=MIN_DISPLACEMENT,
        help=(
            "Desplazamiento espacial mínimo (en píxeles) que debe recorrer una partícula "
            "en su vida útil para no ser considerada estática/basura. "
            f"Trayectorias con bounding-box dx < valor AND dy < valor se eliminan. (default: {MIN_DISPLACEMENT})"
        )
    )
    parser.add_argument(
        '--output-suffix',
        type=str,
        default=None,
        help="Sufijo para los archivos de salida (default: '_completo' si se procesan todos los frames, '' si se usa --max-frames)"
    )

    args = parser.parse_args()
    
    print("Iniciando Fase 1: Detección, Enlace (Tracking) y Exportación...")
    
    video_path = args.video_path
    noise_size = args.noise_size
    feature_size = args.feature_size
    search_range = args.search_range
    memory = args.memory
    min_length = args.min_length
    zoom_x = args.zoom_x
    zoom_y = args.zoom_y
    zoom_w = args.zoom_w
    zoom_h = args.zoom_h
    max_frames = args.max_frames
    minmass_percentile = args.minmass_percentile
    separation = args.separation
    min_displacement = args.min_displacement
    # Determinar sufijo de salida: '_completo' si se procesan todos los fotogramas
    if args.output_suffix is not None:
        output_suffix = args.output_suffix
    else:
        output_suffix = "" if max_frames is not None else "_completo"
    
    is_real = True
    
    # 1. Fallback sintético en caso de que no se proporcione video
    if not video_path:
        print("\n[AVISO] No se proporcionó video de entrada por consola.")
        print("Generando video sintético de prueba en 'resultados_tracking/video_sintetico_prueba.avi'...")
        video_path = str(RESULTS_DIR / "video_sintetico_prueba.avi")
        generate_synthetic_video(video_path, width=512, height=512, num_frames=50, num_particles=6)
        is_real = False
    elif not os.path.exists(video_path):
        print(f"\n[ERROR] No se encontró el video '{video_path}'.")
        print("Verifica la ruta del archivo de entrada.")
        sys.exit(1)
        
    # 2. Rutina de calibración visual del primer fotograma
    original_frame = get_first_frame_from_video(video_path)
    if original_frame is not None:
        print(f"\nGenerando imagen comparativa de validación a partir del primer fotograma...")
        preprocessed_frame = preprocess_frame(original_frame, noise_size=noise_size, feature_size=feature_size)
        
        h, w = original_frame.shape
        zx = max(0, min(zoom_x, w - zoom_w))
        zy = max(0, min(zoom_y, h - zoom_h))
        zw = min(zoom_w, w - zx)
        zh = min(zoom_h, h - zy)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes[0, 0].imshow(original_frame, cmap='gray')
        axes[0, 0].set_title("Fotograma Original (Vista Completa)")
        axes[0, 0].axis('off')
        
        rect_full_orig = plt.Rectangle((zx, zy), zw, zh, edgecolor='red', facecolor='none', linewidth=1.5)
        axes[0, 0].add_patch(rect_full_orig)
        
        axes[0, 1].imshow(preprocessed_frame, cmap='gray')
        axes[0, 1].set_title(f"Filtrado Completo (lshort={noise_size}, llong={feature_size})")
        axes[0, 1].axis('off')
        
        rect_full_filt = plt.Rectangle((zx, zy), zw, zh, edgecolor='red', facecolor='none', linewidth=1.5)
        axes[0, 1].add_patch(rect_full_filt)
        
        axes[1, 0].imshow(original_frame[zy:zy+zh, zx:zx+zw], cmap='gray')
        axes[1, 0].set_title(f"Zoom Original (X:{zx}, Y:{zy})")
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(preprocessed_frame[zy:zy+zh, zx:zx+zw], cmap='gray')
        axes[1, 1].set_title("Zoom Filtrado (Picos Limpios)")
        axes[1, 1].axis('off')
        
        video_stem_cal = Path(video_path).stem
        suffix_cal = "_calibracion.png" if is_real else "_calibracion_sintetico.png"
        calibration_name = video_stem_cal + suffix_cal
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / calibration_name, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Reporte de calibración guardado en: {RESULTS_DIR / calibration_name}")
        
    # 3. Tracking completo del video de forma secuencial optimizada
    linked_df = track_video_sequential(
        video_path, noise_size, feature_size, search_range,
        memory=memory, min_length=min_length,
        minmass_percentile=minmass_percentile,
        separation=separation, max_frames=max_frames,
        min_displacement=min_displacement
    )
    
    if linked_df is not None and not linked_df.empty:
        # Nombre de salida: incluye sufijo _completo cuando se procesan todos los fotogramas
        video_name = Path(video_path).stem
        csv_filename = f"{video_name}_trayectorias{output_suffix}.csv"
        csv_path = RESULTS_DIR / csv_filename

        # Guardar CSV definitivo DESPUÉS del enlace y filtrado
        linked_df.to_csv(csv_path, index=False)
        n_unique = linked_df['particle'].nunique()
        print(f"\n[ÉXITO] Trayectorias guardadas en:\n  {csv_path}")
        print(f"  Trayectorias únicas: {n_unique}  |  Posiciones totales: {len(linked_df)}")

        # ── Guardar metadatos del video en JSON ───────────────────────────────
        # Leer propiedades geométricas y temporales directamente del contenedor
        cap_meta = cv2.VideoCapture(str(video_path))
        vid_fps    = cap_meta.get(cv2.CAP_PROP_FPS)    or 0.0
        vid_width  = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))  or 0
        vid_height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        vid_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))  or 0
        cap_meta.release()

        meta_dict = {
            "video_stem"       : video_name,
            "video_path"       : str(Path(video_path).resolve()),
            "fps"              : round(vid_fps, 6),
            "width_px"         : vid_width,
            "height_px"        : vid_height,
            "total_frames"     : vid_frames,
            "frames_processed" : linked_df['frame'].nunique(),
            "trajectories"     : n_unique,
            "um_per_px"        : None,
            "_note_calibration": (
                "um_per_px no puede inferirse del video; debe especificarse manualmente "
                "basándose en la calibración óptica del microscopio."
            ),
        }
        meta_path = csv_path.with_name(f"{video_name}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as fmeta:
            json.dump(meta_dict, fmeta, indent=2, ensure_ascii=False)
        print(f"  Metadatos del video guardados en: {meta_path}")

        # Generar gráfica de trayectorias solo si hay datos válidos
        if not linked_df.empty:
            print("\nGenerando gráfica de trayectorias...")
            from analisis_gr import plot_trajectories
            plot_trajectories(str(csv_path))
    else:
        print("[AVISO] No se generó el CSV: el resultado tras el filtrado está vacío.")

    print("\nFase 1 completada exitosamente.")

if __name__ == "__main__":
    main()
