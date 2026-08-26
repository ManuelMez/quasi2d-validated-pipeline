"""
analisis_interaccion.py
=======================
Etapa A: Potencial de fuerza media (PMF) y ajuste Yukawa efectivo (opcional)

Lee el CSV de g(r) generado por analisis_estructura.py y calcula:

    beta W(r) = -ln[ g(r) ]

El ajuste a un modelo Yukawa efectivo es opcional; requiere proporcionar
kappa como parametro fijo externo. No se calcula ninguna carga efectiva.

ADVERTENCIA CIENTIFICA - PMF vs. potencial de interaccion par
-------------------------------------------------------------
beta W(r) = -ln[g(r)] es el POTENCIAL DE FUERZA MEDIA (PMF). A densidad
finita incluye contribuciones de correlaciones colectivas (tripletes,
cuadrupletes, etc.) y efectos many-body. NO es el potencial de interaccion
par desnudo u(r), salvo en el limite de dilucion infinita. La identificacion
W(r) aprox u(r) es una aproximacion (superposicion de Kirkwood) que debe
justificarse explicitamente si se usa.

ADVERTENCIA CIENTIFICA - Modelo Yukawa efectivo
-----------------------------------------------
El modelo beta U_Y(r) = Gamma * exp[-kappa*(r-sigma)] / (r/sigma) es un
modelo efectivo fenomenologico. Sus parametros no se derivan de primeros
principios. La eleccion del modelo depende de la fisica del medio, la
geometria de las interfaces y la propagacion del campo electrostatico, y
NO unicamente de la dimensionalidad de las trayectorias de las particulas.

Uso:
    # Solo PMF (en pixeles, sin calibracion):
    python3 analisis_interaccion.py

    # Solo PMF (en um):
    python3 analisis_interaccion.py resultados_tracking/muestra_gr_datos_completo.csv \\
        --um-per-px 0.06667

    # PMF + ajuste Yukawa:
    python3 analisis_interaccion.py resultados_tracking/muestra_gr_datos_completo.csv \\
        --um-per-px 0.06667 --kappa-um-inv 1.5 --sigma-um 1.0 \\
        --fit-r-min-um 1.2 --fit-r-max-um 5.0
"""

import os
import sys
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import curve_fit

# Maximizar paralelismo en NumPy (Apple Accelerate + OpenBLAS en macOS M2)
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',        _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS',   _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)
os.environ.setdefault('NUMEXPR_NUM_THREADS',    _n_cpu)

# ==============================================================================
# CONSTANTES
# ==============================================================================
BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / 'resultados_tracking'
MIN_FIT_BINS = 5   # Minimo de bins validos para el ajuste Yukawa


# ==============================================================================
# CARGA DEL CSV DE g(r)
# ==============================================================================

def load_gr_csv(csv_path):
    """
    Carga y valida el CSV de g(r) producido por analisis_estructura.py.

    Columnas requeridas: 'r_px', 'gr'.
    El archivo de entrada NO se modifica.

    Parametros
    ----------
    csv_path : str o Path

    Retorna
    -------
    DataFrame con columnas 'r_px' y 'gr' como float.
    """
    path = Path(csv_path)
    if not path.exists():
        sys.exit(f"[ERROR] Archivo no encontrado: {csv_path}")

    df = pd.read_csv(path)

    if df.empty:
        sys.exit(f"[ERROR] El CSV esta vacio: {csv_path}")

    required = {'r_px', 'gr'}
    missing  = required - set(df.columns)
    if missing:
        sys.exit(
            f"[ERROR] El CSV debe contener las columnas {required}. "
            f"Columnas faltantes: {missing}. "
            f"Columnas encontradas: {set(df.columns)}"
        )

    df['r_px'] = df['r_px'].astype(float)
    df['gr']   = df['gr'].astype(float)
    return df


# ==============================================================================
# CALCULO DEL PMF
# ==============================================================================

def compute_pmf(gr):
    """
    Calcula beta W(r) = -ln[g(r)] bin a bin.

    Regla de exclusion (nunca se llama a log con argumento <= 0):
        g(r) > 0  ->  pmf = -ln(g)
        g(r) = 0  ->  pmf = NaN  (log divergente; se registra como NaN)
        g(r) < 0  ->  pmf = NaN  (fisicamente imposible; se registra como NaN)

    Parametros
    ----------
    gr : ndarray de float

    Retorna
    -------
    pmf : ndarray de float, misma forma que gr. NaN donde g <= 0.
    """
    gr   = np.asarray(gr, dtype=float)
    pmf  = np.full_like(gr, np.nan)
    valid = gr > 0.0
    pmf[valid] = -np.log(gr[valid])
    return pmf


def report_excluded_bins(r_arr, gr, pmf, unit_label):
    """
    Reporta en stdout los bins excluidos del PMF por g(r) <= 0.

    Parametros
    ----------
    r_arr      : ndarray, posiciones (px o um)
    gr         : ndarray, valores de g(r)
    pmf        : ndarray, valores de PMF (NaN donde g <= 0)
    unit_label : str, 'px' o 'um'
    """
    excluded = ~np.isfinite(pmf)
    n_excl   = int(excluded.sum())
    n_total  = len(gr)

    if n_excl == 0:
        print(f"  Bins excluidos (g <= 0): 0 de {n_total}")
        return

    print(f"  [AVISO] Bins excluidos (g <= 0): {n_excl} de {n_total}")
    n_zero  = int((gr == 0.0).sum())
    n_neg   = int((gr  < 0.0).sum())
    if n_zero > 0:
        print(f"    - g(r) = 0 exactamente: {n_zero} bins "
              f"(r en [{r_arr[gr == 0.0].min():.3f}, "
              f"{r_arr[gr == 0.0].max():.3f}] {unit_label})")
    if n_neg > 0:
        print(f"    - g(r) < 0 (fisicamente imposible): {n_neg} bins "
              f"(r en [{r_arr[gr < 0.0].min():.3f}, "
              f"{r_arr[gr < 0.0].max():.3f}] {unit_label})")
    print("    Estos bins tienen PMF = NaN y no participan en ningun ajuste.")


# ==============================================================================
# MODELO YUKAWA EFECTIVO
# ==============================================================================

def make_yukawa_model(kappa, sigma):
    """
    Construye la funcion del modelo Yukawa con kappa y sigma fijos.

    Parametrizacion:
        beta U_Y(r) = Gamma * exp[-kappa * (r - sigma)] / (r / sigma)

    Unidades:
        r, sigma   [um]
        kappa      [um^-1]
        kappa*(r-sigma)  [adimensional]
        r/sigma          [adimensional]
        Gamma            [adimensional]
        beta U_Y(r)      [adimensional]

    Interpretacion de Gamma:
        A r = sigma:  beta U_Y(sigma) = Gamma * exp(0) / 1 = Gamma
        Gamma es la energia de interaccion efectiva en r = sigma en
        unidades de k_B T.

    Forma alternativa (con unidades de longitud):
        A [um] = Gamma * sigma * exp(kappa * sigma)
        tal que beta U(r) = A * exp(-kappa*r) / r

    Parametros
    ----------
    kappa : float, [um^-1], FIJO durante el ajuste.
    sigma : float, [um],    FIJO durante el ajuste. Debe ser el diametro
                            fisico de la particula proporcionado externamente.

    Retorna
    -------
    model : callable(r, Gamma) -> beta U_Y(r)
    """
    def model(r, Gamma):
        return Gamma * np.exp(-kappa * (r - sigma)) / (r / sigma)
    return model


# ==============================================================================
# AJUSTE YUKAWA
# ==============================================================================

def fit_yukawa(r_um, pmf_kbt, kappa, sigma, r_min_um, r_max_um):
    """
    Ajusta Gamma al PMF en el intervalo [r_min_um, r_max_um].

    kappa y sigma son parametros FIJOS: no son grados de libertad del ajuste.
    El unico parametro ajustado es Gamma (ajuste monoparametrico, sin bounds).

    DOMINIO FISICO
    --------------
    El modelo Yukawa efectivo se aplica unicamente para separaciones fuera
    de contacto (r >= sigma). Se exige fit_r_min_um >= sigma_um. Si no se
    cumple, la funcion aborta con mensaje explicativo.

    GAMMA_FORMAL_SE
    ---------------
    'Gamma_formal_se' = sqrt(pcov[0,0]) del ajuste no ponderado con curve_fit.
    Es la incertidumbre estandar FORMAL del ajuste, condicionada al modelo
    elegido, al intervalo elegido y a kappa/sigma fijos.
      - NO es incertidumbre experimental de Gamma.
      - NO incorpora incertidumbre de g(r) bin a bin.
      - NO incorpora incertidumbre en kappa.
      - NO incorpora incertidumbre en sigma.
      - NO incorpora incertidumbre en um_per_px.
      - NO demuestra independencia estadistica entre bins de g(r).
    Solo refleja la curvatura de la superficie de chi^2 bajo el modelo y
    los parametros fijos dados.

    METRICAS DE AJUSTE
    ------------------
    RMSE, max_abs_resid y R^2 son indicadores descriptivos de la calidad
    numerica del ajuste. Son adimensionales (beta W = W/k_B T es adimensional).
    No son pruebas estadisticas formales ni validacion del modelo fisico,
    porque el CSV de g(r) no contiene barras de error por bin.

    ARQUITECTURA FIJA
    -----------------
    Esta funcion NO agrega: offset constante, ajuste de kappa, ajuste de sigma,
    conversion a carga efectiva, potencial zeta ni longitud de Debye inferida.
    Solo Gamma es el parametro ajustado.

    Parametros
    ----------
    r_um       : ndarray, distancias en um.
    pmf_kbt    : ndarray, beta W(r) = -ln[g(r)], adimensional. NaN donde g <= 0.
    kappa      : float, [um^-1], FIJO.
    sigma      : float, [um], FIJO. Diametro fisico de la particula.
                 Define el dominio del modelo: r >= sigma.
    r_min_um   : float, limite inferior del intervalo [um]. Debe ser >= sigma.
    r_max_um   : float, limite superior del intervalo [um].

    Retorna
    -------
    result : dict con Gamma, Gamma_formal_se, gamma_nonrepulsive, metricas
             adimensionales, parametros fijos y arrays internos para la figura.
    """
    # --- Validacion de dominio fisico ----------------------------------------
    if r_min_um < sigma:
        sys.exit(
            f"\n[ERROR] fit_r_min_um={r_min_um} um < sigma_um={sigma} um.\n"
            f"  El modelo Yukawa efectivo se aplica UNICAMENTE para separaciones\n"
            f"  fuera de contacto (r >= sigma). No se usan bins con r < sigma.\n"
            f"  Ajusta --fit-r-min-um a un valor >= {sigma} um."
        )

    mask   = (r_um >= r_min_um) & (r_um <= r_max_um) & np.isfinite(pmf_kbt)
    r_fit  = r_um[mask]
    pmf_fit_data = pmf_kbt[mask]

    n_in_range = int(((r_um >= r_min_um) & (r_um <= r_max_um)).sum())
    n_bins     = len(r_fit)
    n_excluded = n_in_range - n_bins

    print(f"  Bins en intervalo [{r_min_um}, {r_max_um}] um : {n_in_range}")
    print(f"  Bins excluidos (PMF no finito en intervalo)    : {n_excluded}")
    print(f"  Bins usados en el ajuste                       : {n_bins}")

    if n_bins < MIN_FIT_BINS:
        sys.exit(
            f"\n[ERROR] Solo {n_bins} bins validos en [{r_min_um}, {r_max_um}] um "
            f"(minimo requerido: {MIN_FIT_BINS}).\n"
            f"  Ajusta --fit-r-min-um y --fit-r-max-um para incluir mas bins "
            f"con g(r) > 0."
        )

    model  = make_yukawa_model(kappa, sigma)

    try:
        popt, pcov = curve_fit(
            model,
            r_fit,
            pmf_fit_data,
            p0=[10.0],
            maxfev=20000,
        )
    except RuntimeError as exc:
        sys.exit(f"[ERROR] El ajuste Yukawa no convergio: {exc}")

    Gamma           = float(popt[0])
    Gamma_formal_se = (float(np.sqrt(pcov[0, 0]))
                       if np.isfinite(pcov[0, 0]) else float('nan'))

    # Diagnostico: Gamma <= 0 indica que el ajuste no representa una
    # interaccion Yukawa repulsiva electrostatica positiva.
    gamma_nonrepulsive = (Gamma <= 0.0)

    # Forma alternativa con unidades de longitud
    A_um = Gamma * sigma * math.exp(kappa * sigma)

    # Metricas descriptivas del ajuste numerico (adimensionales; beta W = W/kBT)
    pmf_predicted = model(r_fit, Gamma)
    residuals     = pmf_predicted - pmf_fit_data

    rmse          = float(np.sqrt(np.mean(residuals**2)))
    max_abs_resid = float(np.max(np.abs(residuals)))
    ss_res        = float(np.sum(residuals**2))
    ss_tot        = float(np.sum((pmf_fit_data - np.mean(pmf_fit_data))**2))
    r2            = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float('nan')

    return {
        'Gamma'              : Gamma,
        'Gamma_formal_se'    : Gamma_formal_se,
        'gamma_nonrepulsive' : gamma_nonrepulsive,
        'A_um'               : A_um,
        'kappa_um_inv_fixed' : kappa,
        'sigma_um'           : sigma,
        'r_min_fit_um'       : r_min_um,
        'r_max_fit_um'       : r_max_um,
        'n_points_fit'       : n_bins,
        'rmse_pmf'           : rmse,
        'max_abs_resid'      : max_abs_resid,
        'r2_pmf'             : r2,
        # arrays internos para la figura
        '_r_fit'             : r_fit,
        '_pmf_fit_data'      : pmf_fit_data,
        '_pmf_predicted'     : pmf_predicted,
        '_residuals'         : residuals,
    }


# ==============================================================================
# DIAGNOSTICO DE SESGO DE BORDE
# ==============================================================================

def warn_edge_bias(r_max_fit_um, img_width_px, img_height_px, um_per_px):
    """
    Emite advertencias sobre el posible sesgo de borde del estimador de g(r).

    El estimador de analisis_estructura.py no incluye correccion de borde.
    Esta funcion solo proporciona contexto diagnostico; NO modifica g(r),
    el PMF ni el intervalo de ajuste.

    El umbral geometrico min(W,H)/4 es unicamente un umbral heuristico/
    conservador de diagnostico. No es un limite matematico seguro. El sesgo
    de borde puede existir tambien por debajo de este umbral.

    Parametros
    ----------
    r_max_fit_um   : float o None, limite superior del intervalo de ajuste.
    img_width_px   : int o None
    img_height_px  : int o None
    um_per_px      : float o None
    """
    print("\n[AVISO SESGO DE BORDE]")
    print("  El estimador de g(r) de analisis_estructura.py no incorpora")
    print("  correccion explicita de borde. Para r suficientemente grandes,")
    print("  g(r) puede estar infracontado, produciendo un PMF artificialmente")
    print("  positivo. El intervalo de ajuste debe justificarse con este sesgo")
    print("  en mente.")
    print("  NOTA: la geometria del FOV es solo diagnostico; NO modifica")
    print("  g(r), el PMF ni el intervalo de ajuste.")

    if (img_width_px is not None and img_height_px is not None
            and um_per_px is not None):
        W_um = img_width_px  * um_per_px
        H_um = img_height_px * um_per_px
        r_heuristic_um = min(W_um, H_um) / 4.0
        print(f"  FOV: {img_width_px} x {img_height_px} px  "
              f"= {W_um:.2f} x {H_um:.2f} um")
        print(f"  Umbral heuristico/conservador de diagnostico (min(W,H)/4): "
              f"{r_heuristic_um:.3f} um")
        print(f"  ADVERTENCIA: el sesgo de borde puede existir tambien por")
        print(f"  debajo de este umbral.")
        if r_max_fit_um is not None and r_max_fit_um > r_heuristic_um:
            print(f"  [!] r_max_fit_um={r_max_fit_um} um supera el umbral "
                  f"heuristico de {r_heuristic_um:.3f} um.")
            print("      Aumenta la preocupacion por sesgo de borde en el ajuste.")
        elif r_max_fit_um is not None:
            print(f"  r_max_fit_um={r_max_fit_um} um no supera el umbral "
                  f"heuristico ({r_heuristic_um:.3f} um).")
            print("      Esto no garantiza ausencia de sesgo de borde.")
    else:
        print("  Para cuantificar el sesgo, proporciona --img-width y --img-height.")


# ==============================================================================
# SALIDAS: CSV
# ==============================================================================

def save_csv_pmf(df_out, out_path):
    """
    Guarda el CSV principal con r, g(r) y PMF.

    Columnas siempre presentes : r_px, gr, pmf_kbt
    Columnas opcionales        : r_um (si calibracion)
                                 pmf_fit_kbt, in_fit_range (si ajuste Yukawa)

    Compatible directamente con pandas.read_csv() sin preprocesamiento.
    """
    df_out.to_csv(out_path, index=False, float_format='%.6e')
    print(f"  CSV PMF guardado en       : {out_path}")


def save_csv_yukawa_params(fit_result, um_per_px, temp_K, out_path):
    """
    Guarda el CSV de parametros del ajuste Yukawa (una sola fila).

    Las metricas rmse_pmf, max_abs_resid y r2_pmf son indicadores descriptivos
    de la calidad numerica del ajuste. Son adimensionales (beta W = W/k_BT es
    adimensional). No son pruebas estadisticas formales ni validacion del
    modelo fisico.

    Gamma_formal_se = sqrt(pcov[0,0]) del ajuste no ponderado. Es la
    incertidumbre estandar FORMAL del ajuste, condicionada al modelo elegido,
    al intervalo elegido y a kappa/sigma fijos. NO es incertidumbre experimental
    de Gamma ni incorpora incertidumbre de g(r), kappa, sigma o um_per_px.

    Compatible directamente con pandas.read_csv() sin preprocesamiento.
    """
    row = {k: v for k, v in fit_result.items() if not k.startswith('_')}
    row['um_per_px']  = um_per_px
    row['temp_K']     = temp_K if temp_K is not None else float('nan')
    row['note_kappa'] = (
        'kappa_um_inv es un parametro de ENTRADA FIJO, '
        'no un resultado del ajuste'
    )
    row['note_sigma'] = (
        'sigma_um es un parametro de ENTRADA FIJO (diametro fisico), '
        'no un resultado del ajuste'
    )
    row['note_model'] = (
        'Ajuste Yukawa efectivo fenomenologico. '
        'Gamma y A_um no se derivan de primeros principios.'
    )
    row['note_pmf'] = (
        'beta W(r) = -ln[g(r)] es el PMF, NO el potencial par desnudo.'
    )
    row['note_gamma_formal_se'] = (
        'Gamma_formal_se = sqrt(pcov[0,0]) del ajuste no ponderado. '
        'Incertidumbre estandar FORMAL condicionada al modelo, al intervalo '
        'elegido y a kappa/sigma fijos. '
        'NO es incertidumbre experimental de Gamma. '
        'NO incorpora incertidumbre de g(r), kappa, sigma ni um_per_px. '
        'NO demuestra independencia estadistica entre bins de g(r).'
    )
    row['note_metrics'] = (
        'rmse_pmf y max_abs_resid son adimensionales '
        '(beta W = W/k_BT es adimensional). '
        'Son indicadores descriptivos del ajuste numerico, no pruebas estadisticas.'
    )
    pd.DataFrame([row]).to_csv(out_path, index=False, float_format='%.6e')
    print(f"  CSV parametros Yukawa en  : {out_path}")


# ==============================================================================
# FIGURA
# ==============================================================================

def plot_results(
    r_arr,
    gr,
    pmf_kbt,
    x_label,
    csv_stem,
    out_path,
    fit_result=None,
):
    """
    Genera la figura de resultados.

    Sin ajuste Yukawa (fit_result=None):
        2 paneles: g(r) superior, beta W(r) inferior.

    Con ajuste Yukawa (fit_result != None):
        3 paneles: g(r) + region sombreada | beta W + curva ajustada | residuos.

    La banda de la region de ajuste y la curva son puramente ilustrativas
    del modelo ajustado; no implican validacion del modelo fisico.
    """
    has_fit = fit_result is not None

    n_panels = 3 if has_fit else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.2 * n_panels),
                              sharex=False)

    # --- Panel 0: g(r) ---
    ax0 = axes[0]
    ax0.plot(r_arr, gr, color='#1E3A5F', linewidth=0.9)
    ax0.axhline(1.0, color='#DC2626', linewidth=0.8, linestyle='--',
                alpha=0.7, label='g(r) = 1')

    if has_fit:
        r_min = fit_result['r_min_fit_um']
        r_max = fit_result['r_max_fit_um']
        ax0.axvspan(r_min, r_max, alpha=0.10, color='#2563EB',
                    label=f'Intervalo de ajuste [{r_min}, {r_max}]')

    ax0.set_ylabel('g(r)', fontsize=11)
    ax0.set_title(
        f'g(r) y PMF  ---  {csv_stem}\n'
        'NOTA: beta W(r) = -ln[g(r)] es el PMF, NO el potencial par desnudo.',
        fontsize=9, loc='left'
    )
    ax0.legend(fontsize=8, framealpha=0.9)
    ax0.grid(True, linestyle='--', alpha=0.35)
    ax0.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax0.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # --- Panel 1: PMF ---
    ax1 = axes[1]
    # Bins validos
    valid_mask = np.isfinite(pmf_kbt)
    ax1.plot(r_arr[valid_mask], pmf_kbt[valid_mask],
             color='#1E3A5F', linewidth=0.9, label='beta W(r) = -ln[g(r)]')
    # Bins excluidos (g <= 0)
    excl_mask = ~valid_mask
    if excl_mask.any():
        ax1.scatter(r_arr[excl_mask],
                    np.zeros(excl_mask.sum()),
                    color='#DC2626', s=20, zorder=5, marker='x',
                    label=f'g(r) <= 0 (excluidos): {excl_mask.sum()} bins')
    ax1.axhline(0.0, color='#6B7280', linewidth=0.7, linestyle=':')

    if has_fit:
        r_fit            = fit_result['_r_fit']
        pmf_pred         = fit_result['_pmf_predicted']
        Gamma            = fit_result['Gamma']
        Gamma_formal_se  = fit_result['Gamma_formal_se']
        kappa_val        = fit_result['kappa_um_inv_fixed']
        sigma_val        = fit_result['sigma_um']
        rmse             = fit_result['rmse_pmf']
        r2               = fit_result['r2_pmf']

        fse_str = (f'{Gamma_formal_se:.3f}' if math.isfinite(Gamma_formal_se)
                   else 'N/A')
        label_fit = (
            f'Yukawa efectivo (fijo: kappa={kappa_val:.3f} um^-1, '
            f'sigma={sigma_val:.3f} um)\n'
            f'Gamma={Gamma:.3f}  formal SE={fse_str}  '
            f'| RMSE={rmse:.4f} (adim.)  | R^2={r2:.4f}'
        )
        ax1.plot(r_fit, pmf_pred, color='#DC2626', linewidth=1.4,
                 linestyle='--', label=label_fit)
        ax1.axvspan(fit_result['r_min_fit_um'], fit_result['r_max_fit_um'],
                    alpha=0.08, color='#2563EB')

    ax1.set_ylabel('beta W(r) = W(r)/(k_B T)  [adimensional]', fontsize=11)
    ax1.legend(fontsize=7.5, framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    if not has_fit:
        ax1.set_xlabel(x_label, fontsize=11)

    # --- Panel 2 (solo ajuste): residuos ---
    if has_fit:
        ax2 = axes[2]
        r_fit     = fit_result['_r_fit']
        residuals = fit_result['_residuals']
        ax2.bar(r_fit, residuals,
                width=(r_fit[1] - r_fit[0]) * 0.8 if len(r_fit) > 1 else 0.05,
                color='#2563EB', alpha=0.65,
                label='Residuo: beta U_Y(r, Gamma) - beta W_data(r)')
        ax2.axhline(0.0, color='#6B7280', linewidth=0.8, linestyle='--')
        ax2.set_xlabel(x_label, fontsize=11)
        ax2.set_ylabel('Residuo  [adimensional]', fontsize=11)
        ax2.legend(fontsize=8, framealpha=0.9)
        ax2.grid(True, linestyle='--', alpha=0.35)
        ax2.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        note_metrics = (
            'RMSE y residuos son adimensionales (beta W = W/k_BT es adimensional). '
            'Indicadores descriptivos del ajuste numerico; no pruebas estadisticas.'
        )
        ax2.set_title(note_metrics, fontsize=7.5, loc='left', color='#6B7280')

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Figura guardada en        : {out_path}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Etapa A: Potencial de fuerza media (PMF) y ajuste Yukawa efectivo.\n\n"
            "Calcula beta W(r) = -ln[g(r)] a partir del CSV de g(r) generado\n"
            "por analisis_estructura.py.\n\n"
            "El ajuste Yukawa es opcional y requiere --kappa-um-inv, --sigma-um,\n"
            "--um-per-px, --fit-r-min-um y --fit-r-max-um.\n\n"
            "ADVERTENCIA: beta W(r) = -ln[g(r)] es el PMF, NO el potencial\n"
            "de interaccion par desnudo. A densidad finita incluye correlaciones\n"
            "colectivas y efectos many-body."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        'gr_csv_path',
        nargs='?',
        default=None,
        help=(
            "Ruta al CSV de g(r) (*_gr_datos*.csv, salida de analisis_estructura.py). "
            "Si se omite, busca automaticamente en resultados_tracking/. "
            "Si hay mas de un candidato, se listan y se aborta."
        ),
    )
    parser.add_argument(
        '--um-per-px',
        type=float,
        default=None,
        help=(
            "Calibracion espacial [um/px]. "
            "Requerido para el ajuste Yukawa (las distancias del modelo son en um). "
            "En modo PMF-only, si se omite, las distancias se reportan en pixeles."
        ),
    )
    parser.add_argument(
        '--kappa-um-inv',
        type=float,
        default=None,
        help=(
            "Inverso de la longitud de apantallamiento kappa [um^-1]. "
            "Parametro experimental FIJO; no se ajusta. "
            "Requerido para activar el ajuste Yukawa."
        ),
    )
    parser.add_argument(
        '--sigma-um',
        type=float,
        default=None,
        help=(
            "Diametro fisico de la particula [um], longitud de referencia "
            "de la parametrizacion Yukawa. "
            "Debe proporcionarse explicitamente; no se infiere de g(r). "
            "Requerido para el ajuste Yukawa."
        ),
    )
    parser.add_argument(
        '--fit-r-min-um',
        type=float,
        default=None,
        help=(
            "Limite inferior del intervalo de ajuste [um]. "
            "Requerido para el ajuste Yukawa. "
            "No se auto-detecta; debe justificarse fisicamente."
        ),
    )
    parser.add_argument(
        '--fit-r-max-um',
        type=float,
        default=None,
        help=(
            "Limite superior del intervalo de ajuste [um]. "
            "Requerido para el ajuste Yukawa. "
            "No se auto-detecta; debe justificarse fisicamente."
        ),
    )
    parser.add_argument(
        '--temp-K',
        type=float,
        default=None,
        help=(
            "Temperatura en Kelvin. Opcional. "
            "Si se omite, el PMF se reporta unicamente en unidades de k_B T "
            "(beta W, adimensional). Si se proporciona, se registra en el CSV "
            "de parametros para trazabilidad."
        ),
    )
    parser.add_argument(
        '--img-width',
        type=int,
        default=None,
        help=(
            "Ancho del FOV en pixeles. Opcional; solo para diagnostico del "
            "posible sesgo de borde del estimador de g(r). "
            "No modifica g(r), el PMF ni el intervalo de ajuste."
        ),
    )
    parser.add_argument(
        '--img-height',
        type=int,
        default=None,
        help=(
            "Alto del FOV en pixeles. Opcional; solo para diagnostico del "
            "posible sesgo de borde del estimador de g(r). "
            "No modifica g(r), el PMF ni el intervalo de ajuste."
        ),
    )
    parser.add_argument(
        '--output-suffix',
        type=str,
        default=None,
        help=(
            "Sufijo para los archivos de salida. "
            "Si se omite, se hereda del nombre del CSV de g(r)."
        ),
    )

    args = parser.parse_args()

    # ── Modo de operacion ─────────────────────────────────────────────────────
    do_yukawa = args.kappa_um_inv is not None

    if do_yukawa:
        # Verificar que todos los argumentos del ajuste estan presentes
        missing_args = []
        if args.sigma_um       is None: missing_args.append('--sigma-um')
        if args.um_per_px      is None: missing_args.append('--um-per-px')
        if args.fit_r_min_um   is None: missing_args.append('--fit-r-min-um')
        if args.fit_r_max_um   is None: missing_args.append('--fit-r-max-um')
        if missing_args:
            sys.exit(
                "[ERROR] El ajuste Yukawa requiere los siguientes argumentos "
                "adicionales:\n  " + '\n  '.join(missing_args)
            )
        if args.sigma_um <= 0:
            sys.exit(
                f"[ERROR] --sigma-um debe ser positivo. "
                f"Obtenido: {args.sigma_um}"
            )
        if args.kappa_um_inv <= 0:
            sys.exit(
                f"[ERROR] --kappa-um-inv debe ser positivo. "
                f"Obtenido: {args.kappa_um_inv}"
            )
        if args.um_per_px <= 0:
            sys.exit(
                f"[ERROR] --um-per-px debe ser positivo. "
                f"Obtenido: {args.um_per_px}"
            )
        if args.fit_r_min_um >= args.fit_r_max_um:
            sys.exit(
                f"[ERROR] --fit-r-min-um ({args.fit_r_min_um}) debe ser "
                f"menor que --fit-r-max-um ({args.fit_r_max_um})."
            )

    # ── Localizar el CSV de g(r) ──────────────────────────────────────────────
    csv_path = args.gr_csv_path
    if not csv_path:
        candidatos = sorted(
            p for p in RESULTS_DIR.glob('*_gr_datos*.csv')
            if not p.name.startswith('._')  # excluir archivos fantasma macOS
        )
        if len(candidatos) == 1:
            csv_path = str(candidatos[0])
            print(f"[INFO] Usando automaticamente: {candidatos[0].name}")
        elif len(candidatos) == 0:
            sys.exit(
                "[ERROR] No se encontro ningun CSV de g(r) en resultados_tracking/.\n"
                "Ejecuta primero: python3 analisis_estructura.py\n"
                "Luego: python3 analisis_interaccion.py "
                "resultados_tracking/<nombre>_gr_datos_completo.csv"
            )
        else:
            print("[ERROR] Se encontraron varios archivos de g(r); "
                  "especifica uno explicitamente:")
            for c in candidatos:
                print(f"  - {c}")
            print(
                "\nUso: python3 analisis_interaccion.py "
                "resultados_tracking/<nombre>_gr_datos_completo.csv"
            )
            sys.exit(1)

    # ── Derivar stem y sufijo ─────────────────────────────────────────────────
    raw_stem = Path(csv_path).stem    # e.g. "UVa_gr_datos_completo"
    if '_gr_datos' in raw_stem:
        parts      = raw_stem.split('_gr_datos', 1)
        csv_stem   = parts[0]         # "UVa"
        out_suffix = parts[1]         # "_completo" o ""
    else:
        csv_stem   = raw_stem
        out_suffix = ''

    if args.output_suffix is not None:
        out_suffix = args.output_suffix

    # ── Advertencias iniciales ────────────────────────────────────────────────
    print("\n" + "=" * 66)
    print("ADVERTENCIA CIENTIFICA")
    print("  beta W(r) = -ln[g(r)] es el POTENCIAL DE FUERZA MEDIA (PMF).")
    print("  A densidad finita incluye correlaciones colectivas y efectos")
    print("  many-body. NO es el potencial de interaccion par desnudo u(r),")
    print("  salvo en el limite de dilucion infinita.")
    print("=" * 66)

    if do_yukawa:
        print("\nADVERTENCIA CIENTIFICA - MODELO YUKAWA EFECTIVO")
        print("  beta U_Y(r) = Gamma * exp[-kappa*(r-sigma)] / (r/sigma)")
        print("  es un modelo efectivo fenomenologico. Sus parametros no se")
        print("  derivan de primeros principios para ninguna geometria especifica.")
        print("  La eleccion del modelo depende de la fisica del medio, la")
        print("  geometria de las interfaces y la propagacion del campo")
        print("  electrostatico.")
        print("  kappa = fijo (parametro de ENTRADA, no ajustado)")
        print("=" * 66)

    if args.temp_K is None:
        print("\n[INFO] --temp-K no proporcionado. El PMF se reportara "
              "como beta W(r) = W(r)/(k_B T), magnitud adimensional.")

    # ── Cargar CSV ────────────────────────────────────────────────────────────
    print(f"\nCargando g(r) desde: {csv_path}")
    df = load_gr_csv(csv_path)
    n_bins_total = len(df)
    print(f"  Bins totales: {n_bins_total}")
    print(f"  r_px rango  : [{df['r_px'].min():.2f}, {df['r_px'].max():.2f}] px")
    print(f"  g(r) rango  : [{df['gr'].min():.4f}, {df['gr'].max():.4f}]")

    # ── Calibracion espacial ──────────────────────────────────────────────────
    r_px = df['r_px'].values
    gr   = df['gr'].values

    if args.um_per_px is not None:
        r_um      = r_px * args.um_per_px
        r_arr     = r_um
        x_label   = 'r  (um)'
        unit_label = 'um'
        print(f"  r_um rango  : [{r_um.min():.4f}, {r_um.max():.4f}] um "
              f"(calibracion: {args.um_per_px} um/px)")
    else:
        r_arr     = r_px
        x_label   = 'r  (px)'
        unit_label = 'px'
        if do_yukawa:
            # Esta condicion ya fue capturada arriba, pero por seguridad:
            sys.exit("[ERROR] El ajuste Yukawa requiere --um-per-px.")
        print("  [INFO] --um-per-px no proporcionado; r en pixeles.")

    # ── Calcular PMF ──────────────────────────────────────────────────────────
    print("\nCalculando PMF: beta W(r) = -ln[g(r)]...")
    pmf_kbt = compute_pmf(gr)
    report_excluded_bins(r_arr, gr, pmf_kbt, unit_label)

    n_valid_pmf = int(np.isfinite(pmf_kbt).sum())
    print(f"  Bins con PMF finito: {n_valid_pmf} de {n_bins_total}")

    # ── Advertencia de sesgo de borde ─────────────────────────────────────────
    warn_edge_bias(
        r_max_fit_um  = args.fit_r_max_um if do_yukawa else None,
        img_width_px  = args.img_width,
        img_height_px = args.img_height,
        um_per_px     = args.um_per_px,
    )

    # ── Construir DataFrame de salida del PMF ─────────────────────────────────
    out_cols = {'r_px': r_px, 'gr': gr, 'pmf_kbt': pmf_kbt}
    if args.um_per_px is not None:
        out_cols['r_um'] = r_arr
    df_out = pd.DataFrame(out_cols)

    # Ordenar columnas de forma coherente
    col_order = ['r_px']
    if 'r_um' in df_out.columns:
        col_order.append('r_um')
    col_order += ['gr', 'pmf_kbt']
    df_out = df_out[col_order]

    # ── Ajuste Yukawa (opcional) ───────────────────────────────────────────────
    fit_result = None
    if do_yukawa:
        print(f"\nAjustando modelo Yukawa en [{args.fit_r_min_um}, "
              f"{args.fit_r_max_um}] um ...")
        print(f"  kappa = {args.kappa_um_inv} um^-1  [FIJO]")
        print(f"  sigma = {args.sigma_um} um        [FIJO]")
        print(f"  Parametro ajustado: Gamma (adimensional)")

        fit_result = fit_yukawa(
            r_um      = r_arr,
            pmf_kbt   = pmf_kbt,
            kappa     = args.kappa_um_inv,
            sigma     = args.sigma_um,
            r_min_um  = args.fit_r_min_um,
            r_max_um  = args.fit_r_max_um,
        )

        # Añadir columnas del ajuste al DataFrame de salida
        model    = make_yukawa_model(args.kappa_um_inv, args.sigma_um)
        pmf_fit  = np.where(
            (r_arr >= args.fit_r_min_um) & (r_arr <= args.fit_r_max_um)
            & np.isfinite(pmf_kbt),
            model(r_arr, fit_result['Gamma']),
            np.nan,
        )
        in_range = (
            (r_arr >= args.fit_r_min_um) & (r_arr <= args.fit_r_max_um)
            & np.isfinite(pmf_kbt)
        )
        df_out['pmf_fit_kbt']  = pmf_fit
        df_out['in_fit_range'] = in_range

        # Imprimir resultados del ajuste
        fse_str = (
            f"{fit_result['Gamma_formal_se']:.4f}"
            if math.isfinite(fit_result['Gamma_formal_se']) else 'N/A'
        )
        print(f"\n-- Resultado del ajuste Yukawa --------------------------------")
        print(f"  Gamma           = {fit_result['Gamma']:.4f}  [adimensional]")
        print(f"  formal SE       = {fse_str}")
        print(f"  (SE formal del ajuste no ponderado, condicionada al modelo,")
        print(f"   al intervalo y a kappa/sigma fijos. NO es incertidumbre")
        print(f"   experimental de Gamma. NO incorpora incertidumbre de g(r),")
        print(f"   kappa, sigma ni um_per_px.)")
        print(f"  A_um            = {fit_result['A_um']:.4f} um "
              f"  (Gamma * sigma * exp(kappa*sigma))")
        print(f"  kappa (fijo)    = {fit_result['kappa_um_inv_fixed']:.4f} um^-1")
        print(f"  sigma (fijo)    = {fit_result['sigma_um']:.4f} um")
        print(f"  Intervalo       : [{fit_result['r_min_fit_um']}, "
              f"{fit_result['r_max_fit_um']}] um")
        print(f"  Bins usados     : {fit_result['n_points_fit']}")
        print(f"  RMSE            = {fit_result['rmse_pmf']:.4e}  [adimensional]")
        print(f"  |residuo| max   = {fit_result['max_abs_resid']:.4e}  [adimensional]")
        print(f"  R^2 (descriptivo) = {fit_result['r2_pmf']:.4f}")
        print(f"  [NOTA] Estas metricas evaluan la calidad numerica del ajuste,")
        print(f"         no la validez del modelo fisico.")
        print(f"---------------------------------------------------------------")

        # --- Advertencia si Gamma <= 0 (gamma_nonrepulsive) ------------------
        if fit_result['gamma_nonrepulsive']:
            print(f"\n[WARNING] Gamma = {fit_result['Gamma']:.4f} <= 0")
            print(f"  El ajuste no corresponde a una interaccion Yukawa repulsiva.")
            print(f"  No debe utilizarse para una futura conversion a carga efectiva")
            print(f"  bajo un modelo electrostatico repulsivo.")
            print(f"  Interpretar el resultado con cautela.")

    # ── Guardar archivos de salida ─────────────────────────────────────────────
    print("\nGuardando archivos de salida...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_pmf_path  = RESULTS_DIR / f"{csv_stem}_pmf{out_suffix}.csv"
    plot_path     = RESULTS_DIR / f"{csv_stem}_pmf{out_suffix}.png"

    save_csv_pmf(df_out, csv_pmf_path)

    if do_yukawa:
        csv_params_path = RESULTS_DIR / f"{csv_stem}_yukawa_params{out_suffix}.csv"
        save_csv_yukawa_params(
            fit_result, args.um_per_px, args.temp_K, csv_params_path
        )

    plot_results(
        r_arr      = r_arr,
        gr         = gr,
        pmf_kbt    = pmf_kbt,
        x_label    = x_label,
        csv_stem   = csv_stem,
        out_path   = plot_path,
        fit_result = fit_result,
    )

    print(f"\n[EXITO] Etapa A completada.")
    print(f"  Nota: beta W(r) es el PMF, NO el potencial par desnudo.")
    if do_yukawa:
        print(f"  Nota: Gamma y A_um son parametros de un modelo efectivo "
              f"fenomenologico.")
        print(f"        No convertir a carga efectiva sin los parametros "
              f"adicionales de la Etapa B.")


if __name__ == "__main__":
    main()
