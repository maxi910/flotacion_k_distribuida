import numpy as np
import pandas as pd

from data_simulada import generar_data_simulada
from modelos_flotacion import ajustar_gamma  # o ajustar_klimpel, según lo que quieras estudiar


def elegir_indices_tiempo(t_array, n_puntos, estrategia="uniforme"):
    """
    Devuelve índices del array t_array según la estrategia de muestreo elegida.
    t_array: vector de tiempos (por ejemplo t_obs)
    n_puntos: cantidad de puntos de muestreo que quieres (ej: 15)
    estrategia: 'uniforme', 'inicio', 'final'
    """
    t_min = float(t_array.min())
    t_max = float(t_array.max())

    if estrategia == "uniforme":
        t_target = np.linspace(t_min, t_max, n_puntos)

    elif estrategia == "inicio":
        # Más denso al inicio: mapeo cuadrático
        u = np.linspace(0.0, 1.0, n_puntos)
        t_target = t_min + (t_max - t_min) * (u**2)

    elif estrategia == "final":
        # Más denso al final: espejo del caso anterior
        u = np.linspace(0.0, 1.0, n_puntos)
        t_target = t_min + (t_max - t_min) * (1.0 - (1.0 - u)**2)

    else:
        raise ValueError(f"Estrategia no reconocida: {estrategia}")

    # Para cada t_target, buscar el índice más cercano en t_array
    idx = np.searchsorted(t_array, t_target)
    idx = np.clip(idx, 0, len(t_array) - 1)

    return np.unique(idx)


def montecarlo_muestreo_gamma(
    R_inf_true=0.78,
    alpha_true=0.73,
    theta_true=6.66,
    t_max=300.0,
    dt=0.1,
    M0=1.0,
    sigma_mass_rel=0.03,
    sigma_time=0.25,
    n_puntos=15,
    estrategia="uniforme",
    n_rep=200,
):
    """
    Monte Carlo para estudiar el efecto de la estrategia de muestreo
    en la estimación de los parámetros del modelo Gamma.
    Devuelve un DataFrame con los parámetros estimados en cada repetición.
    """

    resultados = []

    params_base = {
        "R_inf": R_inf_true,
        "alpha": alpha_true,
        "theta": theta_true,
    }

    for rep in range(n_rep):
        # 1) Generar datos simulados en malla fina
        df = generar_data_simulada(
            t_max=t_max,
            dt=dt,
            M0=M0,
            modelo_base="gamma",
            params_base=params_base,
            sigma_mass_rel=sigma_mass_rel,
            sigma_time=sigma_time,
            random_seed=None,  # para que cada rep tenga ruido distinto
        )

        t_obs = df["t_obs"].values
        R_obs = df["R_obs"].values

        # 2) Elegir índices según la estrategia de muestreo
        idx = elegir_indices_tiempo(t_obs, n_puntos, estrategia=estrategia)

        t_sub = t_obs[idx]
        R_sub = R_obs[idx]

        # Ordenar por tiempo
        orden = np.argsort(t_sub)
        t_sub = t_sub[orden]
        R_sub = R_sub[orden]

        # 3) Ajustar modelo Gamma a los puntos submuestreados
        popt, pcov = ajustar_gamma(t_sub, R_sub)
        R_inf_hat, alpha_hat, theta_hat = popt

        resultados.append([R_inf_hat, alpha_hat, theta_hat])

    resultados = np.array(resultados)

    df_res = pd.DataFrame(
        {
            "R_inf_hat": resultados[:, 0],
            "alpha_hat": resultados[:, 1],
            "theta_hat": resultados[:, 2],
        }
    )

    return df_res


def resumen_montecarlo_gamma(df_res, R_inf_true, alpha_true, theta_true):
    medias = df_res.mean()
    desv = df_res.std(ddof=1)

    bias_R = medias["R_inf_hat"] - R_inf_true
    bias_a = medias["alpha_hat"] - alpha_true
    bias_t = medias["theta_hat"] - theta_true

    print("=== Resumen Monte Carlo (Gamma) ===")
    print(f"Media R_inf_hat  = {medias['R_inf_hat']:.6f}  ± {desv['R_inf_hat']:.6f}")
    print(f"Media alpha_hat  = {medias['alpha_hat']:.6f}  ± {desv['alpha_hat']:.6f}")
    print(f"Media theta_hat  = {medias['theta_hat']:.6f}  ± {desv['theta_hat']:.6f}")
    print()
    print(f"Sesgo R_inf  = {bias_R:.6e}")
    print(f"Sesgo alpha  = {bias_a:.6e}")
    print(f"Sesgo theta  = {bias_t:.6e}")

if __name__ == "__main__":
    # Parámetros verdaderos (los que ya usas)
    R_inf_true = 0.78
    alpha_true = 0.73
    theta_true = 6.66

    # Mismo nivel de ruido para todas las estrategias
    sigma_mass_rel = 0.03
    sigma_time = 0.25
    n_rep = 200
    n_puntos = 15

    # Estrategia 1: uniforme
    df_uni = montecarlo_muestreo_gamma(
        R_inf_true, alpha_true, theta_true,
        sigma_mass_rel=sigma_mass_rel,
        sigma_time=sigma_time,
        n_puntos=n_puntos,
        estrategia="uniforme",
        n_rep=n_rep,
    )
    print("\n>>> Estrategia uniforme")
    resumen_montecarlo_gamma(df_uni, R_inf_true, alpha_true, theta_true)

    # Estrategia 2: concentrada al inicio
    df_ini = montecarlo_muestreo_gamma(
        R_inf_true, alpha_true, theta_true,
        sigma_mass_rel=sigma_mass_rel,
        sigma_time=sigma_time,
        n_puntos=n_puntos,
        estrategia="inicio",
        n_rep=n_rep,
    )
    print("\n>>> Estrategia concentrada al inicio")
    resumen_montecarlo_gamma(df_ini, R_inf_true, alpha_true, theta_true)

    # Estrategia 3: concentrada al final
    df_fin = montecarlo_muestreo_gamma(
        R_inf_true, alpha_true, theta_true,
        sigma_mass_rel=sigma_mass_rel,
        sigma_time=sigma_time,
        n_puntos=n_puntos,
        estrategia="final",
        n_rep=n_rep,
    )
    print("\n>>> Estrategia concentrada al final")
    resumen_montecarlo_gamma(df_fin, R_inf_true, alpha_true, theta_true)
