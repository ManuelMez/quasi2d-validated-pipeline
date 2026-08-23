import os
from pathlib import Path
import numpy as np
import pandas as pd
import trackpy as tp
import matplotlib.pyplot as plt
import argparse

# Definir directorios base con pathlib
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "resultados_tracking"

def plot_trajectories(csv_path):
    """
    Carga el DataFrame de trayectorias enlazadas y dibuja sus rutas en 2D.
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] No se pudo encontrar el archivo CSV en: {csv_path}")
        return False
        
    print(f"Leyendo trayectorias desde: {csv_path}...")
    df = pd.read_csv(csv_path)
    
    if df.empty or 'particle' not in df.columns:
        print("[ERROR] El archivo CSV está vacío o no contiene la columna 'particle'.")
        return False
        
    num_particles = df['particle'].nunique()
    num_frames = df['frame'].nunique()
    print(f"Datos cargados exitosamente:")
    print(f"  - Fotogramas en total: {num_frames}")
    print(f"  - Trayectorias de partículas únicas: {num_particles}")
    print(f"  - Coordenadas de partículas totales: {len(df)}")
    
    # Crear la visualización
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Utilizar el graficador estándar de trackpy para trayectorias
    # label=False para no sobrecargar el gráfico con números de partículas
    tp.plot_traj(df, ax=ax, label=False)
    
    ax.set_title(f"Trayectorias 2D de Partículas ({num_particles} trayectorias, {num_frames} frames)")
    ax.set_xlabel("Coordenada X (píxeles)")
    ax.set_ylabel("Coordenada Y (píxeles)")
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Nombre del archivo de salida
    csv_name = Path(csv_path).stem
    # Eliminar '_trayectorias' del nombre si existe para mantenerlo limpio
    base_name = csv_name.replace("_trayectorias", "")
    output_filename = f"{base_name}_plot_trayectorias.png"
    output_path = RESULTS_DIR / output_filename
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"\n[ÉXITO] Gráfica de trayectorias guardada en:\n  - {output_path}")
    return True

def main():
    parser = argparse.ArgumentParser(
        description="Visualización de trayectorias 2D de partículas rastreadas."
    )
    parser.add_argument(
        'csv_path', 
        nargs='?', 
        default=None, 
        help="Ruta al archivo CSV de trayectorias (*_trayectorias*.csv, salida de preprocess.py). "
             "Si se omite, busca automáticamente en resultados_tracking/. "
             "Si hay más de un candidato, se mostrarán las opciones y se pedirá la ruta explícitamente."
    )
    
    args = parser.parse_args()
    
    csv_path = args.csv_path

    if not csv_path:
        # Búsqueda genérica: cualquier *_trayectorias*.csv en resultados_tracking/
        candidatos = sorted(RESULTS_DIR.glob('*_trayectorias*.csv'))
        if len(candidatos) == 1:
            csv_path = str(candidatos[0])
            print(f"[INFO] Usando automáticamente: {candidatos[0].name}")
        elif len(candidatos) == 0:
            print("[ERROR] No se encontró ningún CSV de trayectorias en resultados_tracking/.")
            print("Ejecuta primero: python3 preprocess.py ruta/al/video")
            print("Luego: python3 analisis_gr.py resultados_tracking/<nombre>_trayectorias_completo.csv")
            return
        else:
            print("[ERROR] Se encontraron varios archivos de trayectorias; especifica uno explícitamente.")
            for c in candidatos:
                print(f"  - {c}")
            print("Uso: python3 analisis_gr.py resultados_tracking/<nombre>_trayectorias_completo.csv")
            return
            
    plot_trajectories(csv_path)

if __name__ == "__main__":
    main()
