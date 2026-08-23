"""
analisis_carga.py
=================
Etapa B: Conversión de parámetros Yukawa efectivos a MAGNITUD de carga efectiva.

Lee el CSV de parámetros del ajuste Yukawa generado por analisis_interaccion.py
(*_yukawa_params.csv) y calcula |Z_eff| bajo el modelo de interaccion
electrostatica screened-sphere-3d (esferas en un medio dielectrico 3D homogeneo,
contribucion electrostatica tipo Yukawa apantallada).

ADVERTENCIAS CIENTÍFICAS FUNDAMENTALES
---------------------------------------
1. |Z_eff| es DEPENDIENTE DEL MODELO. No es una medición directa de la carga
   química superficial de la partícula.

2. El ajuste de interaccion determina UNICAMENTE la MAGNITUD |Z_eff|.
   El potencial electrostatico de par entre particulas identicas contiene
   Z_eff^2; por tanto, el signo de la carga NO puede obtenerse de este
   analisis. Los metadatos 'particle_material' y 'surface_functionalization'
   son meramente descriptivos y NO se usan para inferir signo alguno.

3. beta W(r) = -ln[g(r)] es el POTENCIAL DE FUERZA MEDIA (PMF). A densidad
   finita incluye contribuciones de correlaciones colectivas (tripletes,
   cuadrupletes, etc.) y efectos many-body. NO es el potencial de interacción
   par desnudo u(r), salvo en el límite de dilución infinita.

4. El modelo screened-sphere-3d supone un medio dieléctrico homogéneo para
   el campo electrostático. El movimiento quasi-2D de las partículas NO implica
   que el campo electrostático sea 2D.

5. |Z_eff| NO es potencial zeta.

6. |Z_eff| NO se infiere a partir del grupo funcional superficial.

7. Paredes, interfaces, regulación de carga, efectos many-body y otras
   interacciones pueden hacer que el modelo no describa completamente el sistema.

8. NO presentar |Z_eff| como una propiedad intrínseca universal de la partícula.
   Su valor depende del modelo, del ajuste al PMF, del intervalo de ajuste
   elegido en Etapa A, y de los parámetros externos kappa, sigma y lambda_B.

Nota sobre terminologia:
   Este modulo implementa UNICAMENTE la contribucion electrostatica del
   potencial de par (screened-sphere Yukawa). NO incluye explicitamente la
   atraccion de van der Waals. No debe denominarse 'DLVO completo'.

Uso:
    # Con longitud de Bjerrum experimental directa:
    python3 analisis_carga.py resultados_tracking/muestra_yukawa_params.csv \\
        --charge-model screened-sphere-3d \\
        --bjerrum-length-nm 0.714

    # Calculando lambda_B desde temperatura y permitividad:
    python3 analisis_carga.py resultados_tracking/muestra_yukawa_params.csv \\
        --charge-model screened-sphere-3d \\
        --temp-K 298.15 --epsilon-r 78.4
"""

import os
import sys
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import constants as SC

# Maximizar paralelismo en NumPy (Apple Accelerate + OpenBLAS en macOS M2)
_n_cpu = str(os.cpu_count() or 8)
os.environ.setdefault('OMP_NUM_THREADS',        _n_cpu)
os.environ.setdefault('OPENBLAS_NUM_THREADS',   _n_cpu)
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', _n_cpu)
os.environ.setdefault('NUMEXPR_NUM_THREADS',    _n_cpu)

# ==============================================================================
# CONSTANTES Y CONFIGURACIÓN
# ==============================================================================
BASE_DIR         = Path(__file__).resolve().parent
RESULTS_DIR      = BASE_DIR / 'resultados_tracking'
SUPPORTED_MODELS = frozenset({'screened-sphere-3d'})


# ==============================================================================
# LONGITUD DE BJERRUM
# ==============================================================================

def compute_bjerrum_um(bjerrum_nm=None, temp_K=None, epsilon_r=None):
    """
    Calcula la longitud de Bjerrum en um.

    Debe usarse exactamente una de dos vias mutuamente excluyentes:

    Via A - valor experimental directo:
        bjerrum_nm : float, longitud de Bjerrum en nm (finito, > 0).

    Via B - calculo desde parametros del medio:
        temp_K     : float, temperatura en Kelvin (finito, > 0).
        epsilon_r  : float, permitividad relativa del medio (finito, > 0).

        lambda_B = e^2 / (4 * pi * epsilon_0 * epsilon_r * k_B * T)

        Constantes fisicas de scipy.constants:
            SC.e         [C]   carga elemental
            SC.epsilon_0 [F/m] permitividad del vacio
            SC.k         [J/K] constante de Boltzmann

    Proporcionar simultaneamente ambas vias o solo una de las dos variables
    de la Via B aborta la ejecucion con mensaje explicativo.

    NOTA: NaN <= 0 es False en Python, por lo que la comprobacion > 0
    no atrapa NaN. Esta funcion verifica math.isfinite() ANTES de cualquier
    comparacion numerica.

    Parametros
    ----------
    bjerrum_nm : float o None
    temp_K     : float o None
    epsilon_r  : float o None

    Retorna
    -------
    (lambda_B_um, source)
        lambda_B_um : float, longitud de Bjerrum en um (finito, > 0).
        source      : str, 'explicit' o 'calculated_from_T_epsilon'.
    """
    has_explicit = bjerrum_nm is not None
    has_T        = temp_K    is not None
    has_eps      = epsilon_r is not None

    # Conflicto: ambas vias simultaneamente
    if has_explicit and (has_T or has_eps):
        sys.exit(
            "\n[ERROR] Ambiguedad en la longitud de Bjerrum.\n"
            "  Se proporcionaron --bjerrum-length-nm y "
            "--temp-K/--epsilon-r simultaneamente.\n"
            "  Use SOLAMENTE una de las dos vias:\n"
            "    Via A: --bjerrum-length-nm VALUE\n"
            "    Via B: --temp-K VALUE --epsilon-r VALUE"
        )

    # Ninguna via proporcionada
    if not has_explicit and not has_T and not has_eps:
        sys.exit(
            "\n[ERROR] La longitud de Bjerrum es obligatoria.\n"
            "  Proporcione EXACTAMENTE una de las dos vias:\n"
            "    Via A: --bjerrum-length-nm VALUE\n"
            "    Via B: --temp-K VALUE --epsilon-r VALUE"
        )

    # Via B incompleta: solo T sin epsilon_r
    if not has_explicit and has_T and not has_eps:
        sys.exit(
            "\n[ERROR] Se proporcionó --temp-K pero falta --epsilon-r.\n"
            "  Para calcular lambda_B se requieren ambos parametros:\n"
            "    --temp-K VALUE --epsilon-r VALUE"
        )

    # Via B incompleta: solo epsilon_r sin T
    if not has_explicit and has_eps and not has_T:
        sys.exit(
            "\n[ERROR] Se proporcionó --epsilon-r pero falta --temp-K.\n"
            "  Para calcular lambda_B se requieren ambos parametros:\n"
            "    --temp-K VALUE --epsilon-r VALUE"
        )

    # Via A: valor experimental directo
    if has_explicit:
        if not math.isfinite(bjerrum_nm):
            sys.exit(
                f"\n[ERROR] --bjerrum-length-nm no es un valor finito: "
                f"{bjerrum_nm}. Debe ser un numero finito > 0."
            )
        if bjerrum_nm <= 0.0:
            sys.exit(
                f"\n[ERROR] --bjerrum-length-nm debe ser > 0. "
                f"Obtenido: {bjerrum_nm}"
            )
        lambda_B_um = bjerrum_nm * 1.0e-3   # nm -> um
        return lambda_B_um, 'explicit'

    # Via B: calculo desde primeros principios
    if not math.isfinite(temp_K):
        sys.exit(
            f"\n[ERROR] --temp-K no es un valor finito: {temp_K}. "
            f"Debe ser un numero finito > 0."
        )
    if temp_K <= 0.0:
        sys.exit(f"\n[ERROR] --temp-K debe ser > 0. Obtenido: {temp_K}")

    if not math.isfinite(epsilon_r):
        sys.exit(
            f"\n[ERROR] --epsilon-r no es un valor finito: {epsilon_r}. "
            f"Debe ser un numero finito > 0."
        )
    if epsilon_r <= 0.0:
        sys.exit(f"\n[ERROR] --epsilon-r debe ser > 0. Obtenido: {epsilon_r}")

    # lambda_B [SI, metros] = e^2 / (4*pi*epsilon_0*epsilon_r*k_B*T)
    lambda_B_m  = (SC.e ** 2) / (
        4.0 * math.pi * SC.epsilon_0 * epsilon_r * SC.k * temp_K
    )
    lambda_B_um = lambda_B_m * 1.0e6   # m -> um

    # Verificacion defensiva del resultado calculado
    if not math.isfinite(lambda_B_um) or lambda_B_um <= 0.0:
        sys.exit(
            f"\n[ERROR] El resultado de lambda_B = {lambda_B_um} um no es "
            f"finito o no es positivo.\n"
            f"  T={temp_K} K, epsilon_r={epsilon_r}.\n"
            f"  Verifica los parametros del medio."
        )

    return lambda_B_um, 'calculated_from_T_epsilon'


# ==============================================================================
# CALCULO DE Z_eff - MODELO screened-sphere-3d
# ==============================================================================

def compute_z_eff_screened_sphere_3d(Gamma, kappa_um_inv, sigma_um, lambda_B_um):
    """
    Calcula |Z_eff| (MAGNITUD) bajo el modelo de interaccion electrostatica
    screened-sphere-3d (potencial Yukawa apantallado entre dos esferas).

    SIGNO DE LA CARGA
    -----------------
    El potencial de par contiene Z_eff^2:

        beta U(r) = Z_eff^2 * lambda_B
                    * [ exp(kappa*a) / (1 + kappa*a) ]^2
                    * exp(-kappa*r) / r

    Por tanto, el ajuste de una interaccion REPULSIVA entre particulas identicas
    determina UNICAMENTE la magnitud |Z_eff|. El signo de la carga NO puede
    obtenerse de este analisis.

    The interaction fit determines only the magnitude of the effective charge
    because the screened electrostatic pair potential depends on Z_eff^2.
    The sign of the charge cannot be inferred from this analysis.

    DERIVACION
    ----------
    Con a = sigma/2  =>  kappa*a = kappa*sigma/2.

    Modelo Yukawa efectivo de Etapa A:

        beta U_Y(r) = Gamma * exp[-kappa*(r-sigma)] / (r/sigma)
                    = Gamma * sigma * exp(kappa*sigma) * exp(-kappa*r) / r

    Igualando prefactores de exp(-kappa*r)/r (con a = sigma/2):

        Gamma * sigma = Z_eff^2 * lambda_B / (1 + kappa*sigma/2)^2

        |Z_eff| = (1 + kappa*sigma/2) * sqrt( Gamma * sigma / lambda_B )

    Consistencia dimensional (todas las longitudes en um):
        kappa*sigma/2   [adimensional]
        Gamma           [adimensional]
        sigma/lambda_B  [adimensional]  =>  |Z_eff| [adimensional]

    NOTA SOBRE TERMINOLOGIA
    -----------------------
    Este modelo implementa UNICAMENTE la contribucion electrostatica Yukawa
    apantallada (screened-sphere electrostatic Yukawa model). NO incluye
    explicitamente la atraccion de van der Waals. No denominar como
    'DLVO completo'.

    Parametros
    ----------
    Gamma        : float, adimensional. Parametro ajustado de Etapa A.
                   Debe ser finito y > 0.
    kappa_um_inv : float, [um^-1]. Inverso de la longitud de Debye. FIJO.
                   Debe ser finito y > 0.
    sigma_um     : float, [um]. Diametro fisico de la particula. FIJO.
                   Debe ser finito y > 0.
    lambda_B_um  : float, [um]. Longitud de Bjerrum del medio.
                   Debe ser finito y > 0.

    Retorna
    -------
    Z_eff_abs : float, MAGNITUD de la carga efectiva en unidades de e.
                El signo NO esta determinado por este analisis.

    Advertencia
    -----------
    |Z_eff| es MODEL-DEPENDENT. No es medicion de carga superficial.
    No es potencial zeta. El modelo supone medio dielectrico 3D homogeneo.
    """
    # Validacion defensiva: esta funcion es autocontenida
    _params = [
        ('Gamma',        Gamma),
        ('kappa_um_inv', kappa_um_inv),
        ('sigma_um',     sigma_um),
        ('lambda_B_um',  lambda_B_um),
    ]
    for _name, _val in _params:
        try:
            _f = float(_val)
        except (TypeError, ValueError):
            sys.exit(
                f"\n[ERROR] compute_z_eff_screened_sphere_3d: "
                f"{_name} no es convertible a float: {_val!r}"
            )
        if not math.isfinite(_f):
            sys.exit(
                f"\n[ERROR] compute_z_eff_screened_sphere_3d: "
                f"{_name} = {_val} no es finito (NaN o Inf)."
            )
        if _f <= 0.0:
            sys.exit(
                f"\n[ERROR] compute_z_eff_screened_sphere_3d: "
                f"{_name} = {_val} debe ser estrictamente > 0."
            )

    # Usar explicitamente los valores float ya validados
    Gamma        = float(Gamma)
    kappa_um_inv = float(kappa_um_inv)
    sigma_um     = float(sigma_um)
    lambda_B_um  = float(lambda_B_um)

    factor    = 1.0 + kappa_um_inv * sigma_um / 2.0
    Z_eff_abs = factor * math.sqrt(Gamma * sigma_um / lambda_B_um)
    return Z_eff_abs


# ==============================================================================
# CARGA DEL CSV DE PARAMETROS YUKAWA
# ==============================================================================

def load_yukawa_params_csv(csv_path):
    """
    Carga y valida el CSV de parametros del ajuste Yukawa.

    Generado por analisis_interaccion.py como *_yukawa_params*.csv.

    Columnas requeridas:
        Gamma               parametro ajustado [adimensional]
        Gamma_formal_se     SE formal del ajuste de Etapa A [adimensional]
        gamma_nonrepulsive  True si Gamma <= 0 en Etapa A
        kappa_um_inv_fixed  inverso de longitud de Debye [um^-1]
        sigma_um            diametro de la particula [um]

    El CSV debe contener exactamente una fila de parametros.

    Parametros
    ----------
    csv_path : str o Path

    Retorna
    -------
    row : dict con las claves requeridas y valores Python nativos.
    """
    path = Path(csv_path)
    if not path.exists():
        sys.exit(f"\n[ERROR] Archivo no encontrado: {csv_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        sys.exit(f"\n[ERROR] No se pudo leer el CSV: {csv_path}\n  {exc}")

    if df.empty:
        sys.exit(f"\n[ERROR] El CSV esta vacio: {csv_path}")

    if len(df) != 1:
        sys.exit(
            f"\n[ERROR] El CSV de parametros Yukawa debe contener exactamente "
            f"una fila de parametros.\n"
            f"  Se encontraron {len(df)} filas en: {csv_path}"
        )

    required = {
        'Gamma', 'Gamma_formal_se', 'gamma_nonrepulsive',
        'kappa_um_inv_fixed', 'sigma_um',
    }
    missing = required - set(df.columns)
    if missing:
        sys.exit(
            f"\n[ERROR] Columnas faltantes en el CSV de parametros Yukawa:\n"
            f"  Faltantes : {sorted(missing)}\n"
            f"  Presentes : {sorted(df.columns.tolist())}\n"
            f"  El CSV fue generado por analisis_interaccion.py "
            f"(version con Gamma_formal_se)?"
        )

    row = df.iloc[0].to_dict()
    return row


# ==============================================================================
# VALIDACIONES FISICAS
# ==============================================================================

def _parse_gamma_nonrepulsive(raw):
    """
    Interpreta de forma ESTRICTA el campo gamma_nonrepulsive.

    Pandas puede entregar este campo como:
    - bool Python / numpy bool_ : False, True
    - int o float exactamente 0 o 1 (y sus equivalentes 0.0, 1.0)
    - str (ignorando mayusculas y espacios): 'false'/'true', '0'/'1'

    IMPORTANTE: bool('False') == True en Python, por lo que no se puede
    usar bool() directamente sobre un string.

    Esta funcion NO acepta valores ambiguos. Rechaza:
    - Enteros fuera de {0, 1}:   2, -1
    - Floats no enteros:         0.5, 1.5
    - Strings no reconocidos:    'yes', 'no', '2', '0.5', ''
    - NaN, Inf (de cualquier tipo)
    - Cualquier otro objeto

    NO existe fallback a bool(). Sin excepcion reconocida => abortar.

    Parametros
    ----------
    raw : valor tal como llega del CSV via pandas.

    Retorna
    -------
    bool : True o False estrictamente.
    """
    # --- bool Python o numpy bool_ ------------------------------------------
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)

    # --- numerico (int o float) ---------------------------------------------
    if isinstance(raw, (int, float, np.integer, np.floating)):
        f = float(raw)
        if not math.isfinite(f):
            sys.exit(
                f"\n[ERROR] gamma_nonrepulsive = {raw!r} no es finito "
                f"(NaN o Inf). Valor invalido."
            )
        if f == 0.0:
            return False
        if f == 1.0:
            return True
        sys.exit(
            f"\n[ERROR] gamma_nonrepulsive = {raw!r} es un numero que "
            f"no es exactamente 0 o 1. Valor ambiguo; no se puede "
            f"interpretar como booleano.\n"
            f"  Valores numericos aceptados: 0, 1, 0.0, 1.0."
        )

    # --- string -------------------------------------------------------------
    if isinstance(raw, str):
        normalised = raw.strip().lower()
        if normalised == 'true'  or normalised == '1':
            return True
        if normalised == 'false' or normalised == '0':
            return False
        sys.exit(
            f"\n[ERROR] gamma_nonrepulsive = '{raw}' no es un valor "
            f"reconocido.\n"
            f"  Strings aceptados: 'true', 'false', '1', '0' "
            f"(sin distinguir mayusculas).\n"
            f"  Rechazados: 'yes', 'no', valores vacios, y cualquier otro."
        )

    # --- cualquier otro tipo: rechazar --------------------------------------
    sys.exit(
        f"\n[ERROR] gamma_nonrepulsive = {raw!r} "
        f"(tipo {type(raw).__name__}) no puede interpretarse como booleano.\n"
        f"  Tipos aceptados: bool, int (0/1), float (0.0/1.0), str ('true'/'false'/'0'/'1')."
    )


def validate_yukawa_params_for_charge(row):
    """
    Valida que los parametros del ajuste Yukawa sean aptos para la
    conversion a magnitud de carga efectiva.

    Aborta si:
    - Gamma <= 0  o  gamma_nonrepulsive == True:
        el ajuste no representa una interaccion Yukawa repulsiva positiva.
    - sigma_um <= 0  o  no finito (NaN, Inf).
    - kappa_um_inv_fixed <= 0  o  no finito.
    - Gamma no finito (NaN, Inf).

    No modifica, reescala ni reinterpreta Gamma, sigma ni kappa.

    Parametros
    ----------
    row : dict, fila del CSV de parametros Yukawa.

    Retorna
    -------
    (Gamma, sigma_um, kappa_um_inv, gamma_nonrepulsive)
        Todos los valores validados como Python float/bool.
    """
    Gamma        = float(row['Gamma'])
    sigma_um     = float(row['sigma_um'])
    kappa_um_inv = float(row['kappa_um_inv_fixed'])

    # Lectura robusta de gamma_nonrepulsive (evita bool('False') == True)
    gamma_nonrepulsive = _parse_gamma_nonrepulsive(row['gamma_nonrepulsive'])

    # Verificar finitud de parametros fisicos antes de cualquier comparacion
    for name, val in [('Gamma', Gamma), ('sigma_um', sigma_um),
                      ('kappa_um_inv_fixed', kappa_um_inv)]:
        if not math.isfinite(val):
            sys.exit(
                f"\n[ERROR] {name} = {val} no es un valor finito (NaN o Inf).\n"
                f"  Revise el CSV de parametros de Etapa A."
            )

    # Gamma <= 0 o indicador no-repulsivo
    if Gamma <= 0.0 or gamma_nonrepulsive:
        reasons = []
        if Gamma <= 0.0:
            reasons.append(f"Gamma = {Gamma:.6f} <= 0")
        if gamma_nonrepulsive:
            reasons.append("gamma_nonrepulsive = True")
        sys.exit(
            "\n[ERROR] El ajuste de Etapa A no representa una interaccion "
            "Yukawa repulsiva positiva.\n"
            "  Razon(es): " + " ; ".join(reasons) + "\n"
            "  Este resultado NO es apto para conversion a carga efectiva\n"
            "  bajo el modelo screened-sphere-3d.\n"
            "  Revise el ajuste en analisis_interaccion.py antes de continuar."
        )

    if sigma_um <= 0.0:
        sys.exit(
            f"\n[ERROR] sigma_um = {sigma_um} <= 0.\n"
            f"  El diametro fisico de la particula debe ser "
            f"estrictamente positivo y finito."
        )

    if kappa_um_inv <= 0.0:
        sys.exit(
            f"\n[ERROR] kappa_um_inv_fixed = {kappa_um_inv} <= 0.\n"
            f"  El inverso de la longitud de Debye debe ser "
            f"estrictamente positivo y finito."
        )

    return Gamma, sigma_um, kappa_um_inv, gamma_nonrepulsive


# ==============================================================================
# GUARDADO DEL CSV DE SALIDA
# ==============================================================================

def save_csv_effective_charge(result, out_path):
    """
    Guarda el CSV de carga efectiva (una sola fila).

    Compatible con pandas.read_csv() sin preprocesamiento.

    Parametros
    ----------
    result   : dict con todos los campos de salida.
    out_path : Path o str.
    """
    pd.DataFrame([result]).to_csv(out_path, index=False, float_format='%.6e')
    print(f"  CSV carga efectiva en     : {out_path}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Etapa B: Conversion de parametros Yukawa efectivos a magnitud de carga efectiva.\n\n"
            "Lee *_yukawa_params.csv (salida de analisis_interaccion.py) y\n"
            "calcula la magnitud |Z_eff| bajo el modelo electrostatico especificado.\n\n"
            "ADVERTENCIA: Z_eff es MODEL-DEPENDENT. No es una medicion directa\n"
            "de la carga quimica superficial. Vease el docstring del modulo."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        'yukawa_csv_path',
        nargs='?',
        default=None,
        help=(
            "Ruta al CSV de parametros Yukawa (*_yukawa_params*.csv). "
            "Si se omite, busca automaticamente en resultados_tracking/. "
            "Si hay cero o mas de un candidato, aborta."
        ),
    )
    parser.add_argument(
        '--charge-model',
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS),
        dest='charge_model',
        help=(
            "Modelo electrostatico para la conversion. "
            "Unico valor valido actualmente: screened-sphere-3d. "
            "Argumento obligatorio."
        ),
    )
    # Via A: longitud de Bjerrum directa
    parser.add_argument(
        '--bjerrum-length-nm',
        type=float,
        default=None,
        dest='bjerrum_length_nm',
        help=(
            "Longitud de Bjerrum del medio [nm]. "
            "Mutuamente excluyente con --temp-K/--epsilon-r."
        ),
    )
    # Via B: calcular lambda_B desde T y epsilon_r
    parser.add_argument(
        '--temp-K',
        type=float,
        default=None,
        dest='temp_K',
        help=(
            "Temperatura del medio [K]. "
            "Requerida junto con --epsilon-r para calcular lambda_B. "
            "Incompatible con --bjerrum-length-nm."
        ),
    )
    parser.add_argument(
        '--epsilon-r',
        type=float,
        default=None,
        dest='epsilon_r',
        help=(
            "Permitividad relativa del medio (adimensional). "
            "Requerida junto con --temp-K para calcular lambda_B. "
            "Incompatible con --bjerrum-length-nm."
        ),
    )
    # Metadatos opcionales (no participan en ningun calculo)
    parser.add_argument(
        '--particle-material',
        type=str, default=None, dest='particle_material',
        help="Material de la particula (metadato; no afecta el calculo).",
    )
    parser.add_argument(
        '--surface-functionalization',
        type=str, default=None, dest='surface_functionalization',
        help="Funcionalizacion superficial (metadato; no afecta el calculo).",
    )
    parser.add_argument(
        '--particle-label',
        type=str, default=None, dest='particle_label',
        help="Etiqueta libre para identificar la muestra (metadato).",
    )
    parser.add_argument(
        '--sigma-source',
        type=str, default=None, dest='sigma_source',
        help="Fuente de sigma (p.ej. 'DLS', 'SEM', 'fabricante') (metadato).",
    )
    parser.add_argument(
        '--kappa-source',
        type=str, default=None, dest='kappa_source',
        help="Fuente de kappa (p.ej. 'conductimetria') (metadato).",
    )
    parser.add_argument(
        '--medium',
        type=str, default=None, dest='medium',
        help="Descripcion del medio dispersante (metadato).",
    )
    parser.add_argument(
        '--output-suffix',
        type=str, default=None, dest='output_suffix',
        help="Sufijo para el archivo de salida.",
    )

    args = parser.parse_args()

    # Advertencias cientificas iniciales
    print("\n" + "=" * 68)
    print("ETAPA B: CONVERSION YUKAWA -> MAGNITUD DE CARGA EFECTIVA")
    print("=" * 68)
    print("ADVERTENCIAS CIENTIFICAS FUNDAMENTALES:")
    print("  1. Z_eff es MODEL-DEPENDENT. NO es medicion directa de la")
    print("     carga quimica superficial de la particula.")
    print("  2. beta W(r)=-ln[g(r)] es el PMF, NO el potencial par desnudo.")
    print("     A densidad finita incluye correlaciones colectivas (many-body).")
    print("  3. Modelo screened-sphere-3d: supone medio dielectrico homogeneo.")
    print("     Movimiento quasi-2D de particulas =/= campo electrostatico 2D.")
    print("  4. Z_eff =/= potencial zeta.")
    print("  5. Z_eff no se infiere del grupo funcional superficial.")
    print("  6. Paredes, interfaces, regulacion de carga y efectos many-body")
    print("     pueden hacer que el modelo no describa completamente el sistema.")
    print("  7. NO presentar Z_eff como propiedad intrinseca universal.")
    print("=" * 68)

    # Localizar el CSV de parametros Yukawa
    csv_path = args.yukawa_csv_path
    if not csv_path:
        candidatos = sorted(
            p for p in RESULTS_DIR.glob('*_yukawa_params*.csv')
            if not p.name.startswith('._')
        )
        if len(candidatos) == 1:
            csv_path = str(candidatos[0])
            print(f"\n[INFO] Usando automaticamente: {candidatos[0].name}")
        elif len(candidatos) == 0:
            sys.exit(
                "\n[ERROR] No se encontro ningun CSV de parametros Yukawa "
                "en resultados_tracking/.\n"
                "  Ejecuta primero: python3 analisis_interaccion.py ...\n"
                "  Luego: python3 analisis_carga.py "
                "resultados_tracking/<nombre>_yukawa_params.csv"
            )
        else:
            print("\n[ERROR] Se encontraron varios archivos de parametros "
                  "Yukawa; especifica uno explicitamente:")
            for c in candidatos:
                print(f"  - {c}")
            sys.exit(1)

    # Derivar stem y sufijo
    raw_stem = Path(csv_path).stem
    if '_yukawa_params' in raw_stem:
        parts      = raw_stem.split('_yukawa_params', 1)
        csv_stem   = parts[0]
        out_suffix = parts[1]
    else:
        csv_stem   = raw_stem
        out_suffix = ''

    if args.output_suffix is not None:
        out_suffix = args.output_suffix

    # Cargar CSV de parametros Yukawa
    print(f"\nCargando parametros Yukawa desde: {csv_path}")
    row = load_yukawa_params_csv(csv_path)
    print(f"  Gamma              = {row['Gamma']}")
    print(f"  Gamma_formal_se    = {row['Gamma_formal_se']}")
    print(f"  gamma_nonrepulsive = {row['gamma_nonrepulsive']}")
    print(f"  kappa_um_inv_fixed = {row['kappa_um_inv_fixed']} um^-1")
    print(f"  sigma_um           = {row['sigma_um']} um")

    # Validar parametros para conversion
    Gamma, sigma_um, kappa_um_inv, gamma_nonrepulsive = (
        validate_yukawa_params_for_charge(row)
    )

    # Calcular longitud de Bjerrum
    print("\nCalculando longitud de Bjerrum ...")
    lambda_B_um, bjerrum_source = compute_bjerrum_um(
        bjerrum_nm = args.bjerrum_length_nm,
        temp_K     = args.temp_K,
        epsilon_r  = args.epsilon_r,
    )
    lambda_B_nm = lambda_B_um * 1.0e3   # um -> nm (para reporte)

    if bjerrum_source == 'explicit':
        print(f"  lambda_B = {lambda_B_nm:.6f} nm  "
              f"(fuente: valor explicito --bjerrum-length-nm)")
    else:
        print(f"  lambda_B = {lambda_B_nm:.6f} nm  "
              f"(calculado: T={args.temp_K} K, epsilon_r={args.epsilon_r})")

    if not math.isfinite(lambda_B_um) or lambda_B_um <= 0.0:
        sys.exit(
            f"\n[ERROR] lambda_B = {lambda_B_um} um no es finito o no es "
            f"positivo. Verifica los parametros del medio."
        )

    # Calcular |Z_eff| (magnitud; el signo no esta determinado)
    print(f"\nCalculando |Z_eff|  |  modelo: {args.charge_model} ...")
    Z_eff_abs   = compute_z_eff_screened_sphere_3d(
        Gamma, kappa_um_inv, sigma_um, lambda_B_um
    )
    Q_eff_abs_C = Z_eff_abs * SC.e

    # Imprimir resultados
    print("\n" + "=" * 68)
    print("RESULTADO  (MODEL-DEPENDENT -- leer advertencias completas)")
    print("=" * 68)
    print(f"  Gamma              = {Gamma:.6f}          [adimensional]")
    print(f"  kappa              = {kappa_um_inv:.6f}  [um^-1]")
    print(f"  sigma              = {sigma_um:.6f}  [um]")
    print(f"  lambda_B           = {lambda_B_nm:.6f}  [nm]"
          f"  ({bjerrum_source})")
    print(f"  Modelo             : {args.charge_model}")
    print(f"  |Z_eff|            = {Z_eff_abs:.4f}  [unidades de e]  (MAGNITUD)")
    print(f"  |Q_eff|            = {Q_eff_abs_C:.4e}  [C]            (MAGNITUD)")
    print("=" * 68)
    print("INTERPRETACION:")
    print("  |Z_eff| es MODEL-DEPENDENT. No es medicion de carga superficial.")
    print("  No es potencial zeta. El modelo supone campo 3D homogeneo.")
    print("  SIGNO: El potencial de par contiene Z_eff^2. El ajuste de una")
    print("  interaccion repulsiva entre particulas identicas determina")
    print("  UNICAMENTE la magnitud |Z_eff|. El signo de la carga NO puede")
    print("  obtenerse de este analisis.")
    print("  Funcionaliz. y material son metadatos; NO se usan para inferir signo.")
    print("  La incertidumbre fisica de |Z_eff| requiere considerar ademas las")
    print("  incertidumbres de sigma, kappa y lambda_B, y las limitaciones")
    print("  del modelo. No se propaga en esta version.")
    print("  Gamma_formal_se (Etapa A) se registra en el CSV solo como")
    print("  trazabilidad; no se propaga a |Z_eff|.")
    print("=" * 68)

    # Construir resultado para CSV
    result = {
        'charge_model'               : args.charge_model,
        'Gamma'                      : Gamma,
        'Gamma_formal_se'            : float(row['Gamma_formal_se']),
        'gamma_nonrepulsive'         : gamma_nonrepulsive,
        'kappa_um_inv'               : kappa_um_inv,
        'sigma_um'                   : sigma_um,
        'bjerrum_length_nm'          : lambda_B_nm,
        'bjerrum_source'             : bjerrum_source,
        'temp_K'                     : (args.temp_K
                                        if args.temp_K    is not None
                                        else float('nan')),
        'epsilon_r'                  : (args.epsilon_r
                                        if args.epsilon_r is not None
                                        else float('nan')),
        'Z_eff_abs_e'                : Z_eff_abs,
        'Q_eff_abs_C'                : Q_eff_abs_C,
        # Metadatos opcionales (no afectan el calculo; no se usan para inferir signo)
        'particle_material'          : args.particle_material         or '',
        'surface_functionalization'  : args.surface_functionalization or '',
        'particle_label'             : args.particle_label            or '',
        'sigma_source'               : args.sigma_source              or '',
        'kappa_source'               : args.kappa_source              or '',
        'medium'                     : args.medium                    or '',
        # Notas cientificas
        'note_model'                 : (
            'screened-sphere-3d: modelo de interaccion electrostatica Yukawa '
            'apantallada (screened-sphere electrostatic Yukawa model), dos '
            'esferas identicas de radio a=sigma/2, medio dielectrico 3D homogeneo. '
            '|Z_eff| = (1+kappa*sigma/2)*sqrt(Gamma*sigma/lambda_B). '
            'UNICAMENTE contribucion electrostatica; no incluye van der Waals. '
            '|Z_eff| es MODEL-DEPENDENT.'
        ),
        'note_sign'                  : (
            'The interaction fit determines only the magnitude of the effective '
            'charge because the screened electrostatic pair potential depends on '
            'Z_eff^2. The sign of the charge cannot be inferred from this analysis. '
            'particle_material and surface_functionalization are descriptive metadata '
            'only; they are NOT used to infer the charge sign.'
        ),
        'note_pmf'                   : (
            'Gamma proviene del ajuste Yukawa al PMF beta W = -ln[g(r)]. '
            'El PMF NO es el potencial par desnudo a densidad finita. '
            'Incluye contribuciones de correlaciones colectivas (many-body).'
        ),
        'note_z_eff'                 : (
            '|Z_eff| NO es medicion directa de la carga superficial. '
            'NO es potencial zeta. NO se infiere del grupo funcional. '
            'No supone material, tamano nominal ni funcionalizacion especifica. '
            'NO presentar como propiedad intrinseca universal de la particula.'
        ),
        'note_gamma_formal_se'       : (
            'Gamma_formal_se = sqrt(pcov[0,0]) del ajuste no ponderado de '
            'Etapa A. Es trazabilidad; NO se propaga a |Z_eff| en esta version. '
            'La incertidumbre fisica de |Z_eff| requiere considerar ademas las '
            'incertidumbres en sigma, kappa, lambda_B y las limitaciones del modelo.'
        ),
        'note_3d_vs_quasi2d'         : (
            'El modelo screened-sphere-3d supone un campo electrostatico en '
            'un medio 3D homogeneo. El movimiento quasi-2D de las particulas '
            'NO implica que el campo electrostatico sea 2D.'
        ),
    }

    # Guardar CSV
    print("\nGuardando archivos de salida ...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_out_path = RESULTS_DIR / f"{csv_stem}_effective_charge{out_suffix}.csv"
    save_csv_effective_charge(result, csv_out_path)

    print(f"\n[EXITO] Etapa B completada.")
    print(f"  |Z_eff| = {Z_eff_abs:.4f} e  (MAGNITUD; modelo: {args.charge_model})")
    print(f"  |Q_eff| = {Q_eff_abs_C:.4e} C  (MAGNITUD)")
    print(f"  SIGNO: no determinado por este analisis (el potencial contiene Z^2).")
    print(f"  ADVERTENCIA: resultado MODEL-DEPENDENT.")
    print(f"  Leer las notas en el CSV antes de reportar.")


if __name__ == "__main__":
    main()
