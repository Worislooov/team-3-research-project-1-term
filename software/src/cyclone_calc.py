"""Расчётные формулы для бумажного макета циклона ЦН-15."""

from __future__ import annotations

import numpy as np
from scipy import optimize

# Параметры воздуха (20 C) и растворимого кофе
RHO_G = 1.2             # плотность воздуха, кг/м3
MU_G = 1.81e-5          # вязкость воздуха, Па*с
NU_G = MU_G / RHO_G     # кинематическая вязкость, м2/с
RHO_P = 600.0           # плотность частиц кофе, кг/м3
D_MED_MEAS_UM = 588.0   # счётная медиана D50 по 3 фото на миллиметровке, мкм
D_MED_CASE_UM = 107.0   # ориентировочный размер из примера кейса, мкм
G = 9.81                # ускорение свободного падения, м/с2

# Размеры макета ЦН-15
D_C_MM = 65.2           # внутренний диаметр корпуса, мм
D_C = D_C_MM / 1000.0
V_OPT = 3.5             # паспортная скорость ЦН-15, м/с
XI_BASE = 120.0
A_C = np.pi * D_C**2 / 4.0

# Эффективные параметры тракта (вентилятор питался от 10 В / 0.5 А;
# прибавка от разгона в модели списана на утечки и негерметичность корпуса)
Q_MAX_M3_MIN = 0.25     # м3/мин
P_STALL_DEFAULT = 80.0  # Па (базовый расчёт из диапазона 50-80 Па)
P_STALL_LOW = 50.0      # Па (нижняя граница для проверки)
CD_DEFAULT = 0.65       # коэффициент истечения картонной втулки

# Показатель степени при свёртке формул (7)-(8) к сигмоиду Хилла
GAMMA_HILL = 1.655 / (2.0 * 0.658 * np.log(10.0))


def velocity_cyclone(q_m3_min: float, d_c_m: float = D_C) -> float:
    """Скорость потока в цилиндрической части циклона, м/с."""
    return float((q_m3_min / 60.0) / (np.pi * d_c_m**2 / 4.0))


def velocity_inlet(q_m3_min: float, d_in_mm: float | None) -> float:
    """Средняя скорость воздуха в отверстии входного кольца, м/с."""
    if d_in_mm is None:
        return float("nan")
    a_in = np.pi * (d_in_mm / 1000.0) ** 2 / 4.0
    return float((q_m3_min / 60.0) / a_in)


def xi_cyclone(v: float, v_opt: float = V_OPT, xi_base: float = XI_BASE) -> float:
    """Коэффициент сопротивления циклона по формуле (6)."""
    return float(xi_base * (v / v_opt) ** 2)


def pressure_drop_cyclone(q_m3_min: float, d_c_m: float = D_C) -> float:
    """Потери давления на циклоне по формуле (5), Па."""
    v = velocity_cyclone(q_m3_min, d_c_m)
    return float(xi_cyclone(v) * RHO_G * v**2 / 2.0)


def pressure_drop_inlet(q_m3_min: float, d_in_mm: float | None, cd: float = CD_DEFAULT) -> float:
    """Потери давления на входном кольце, Па."""
    if d_in_mm is None:
        return 0.0
    v_in = velocity_inlet(q_m3_min, d_in_mm)
    return float((1.0 / cd**2 - 1.0) * RHO_G * v_in**2 / 2.0)


def fan_pressure(
    q_m3_min: float,
    p_stall: float = P_STALL_DEFAULT,
    q_max: float = Q_MAX_M3_MIN,
) -> float:
    """Напор вентилятора P_fan(Q), Па."""
    return float(p_stall * (1.0 - q_m3_min / q_max))


def solve_equilibrium_q(
    d_in_mm: float | None,
    p_stall: float = P_STALL_DEFAULT,
    q_max: float = Q_MAX_M3_MIN,
    cd: float = CD_DEFAULT,
) -> float:
    """Находит рабочий расход Q (м3/мин), где напор вентилятора равен сумме потерь."""
    def residual(q: float) -> float:
        return fan_pressure(q, p_stall, q_max) - (
            pressure_drop_cyclone(q) + pressure_drop_inlet(q, d_in_mm, cd)
        )
    return float(optimize.brentq(residual, 1e-8, q_max))


def dimensionless_params(
    p_stall: float = P_STALL_DEFAULT,
    q_max: float = Q_MAX_M3_MIN,
    cd: float = CD_DEFAULT,
) -> tuple[float, float]:
    """Коэффициенты Pi_c и D* (мм) для уравнения Pi_c*q^4 + (D*/D)^4*q^2 + q - 1 = 0."""
    q_max_s = q_max / 60.0
    pi_c = (XI_BASE * RHO_G * q_max_s**4) / (2.0 * V_OPT**2 * A_C**4 * p_stall)
    d_star_m = (8.0 * RHO_G * (1.0 / cd**2 - 1.0) * q_max_s**2 / (np.pi**2 * p_stall)) ** 0.25
    return float(pi_c), float(d_star_m * 1000.0)


def cut_diameter_d50(
    v: float,
    d_c_m: float = D_C,
    mu_g: float = MU_G,
    rho_p: float = RHO_P,
) -> float:
    """Диаметр отсечки d50 по формуле (7), мкм."""
    num = 3.5 * 1930.0 * d_c_m * mu_g
    den = 0.6 * 2.22e-5 * rho_p * v
    return float(4.5 * np.sqrt(num / den))


def efficiency_cn15(d_p_um: float, d50_um: float) -> float:
    """Теоретический КПД по формуле (8) в долях (0..1)."""
    x = (np.log10(d_p_um / d50_um) / 0.658) - 0.01868
    return float(1.0 / (1.0 + np.exp(-1.655 * x)))


def efficiency_sigmoid_q(q_m3_min: float, d_med_um: float = D_MED_MEAS_UM) -> float:
    """Свёрнутый вид формул (7)-(8) как сигмоид от расхода Q, %."""
    c_d50 = cut_diameter_d50(1.0)
    k_c0_q = (c_d50 * np.sqrt(60.0 * A_C) * 10.0 ** (0.658 * 0.01868)) ** (2.0 * GAMMA_HILL)
    return float(100.0 / (1.0 + k_c0_q * (d_med_um ** (-2.0 * GAMMA_HILL)) * (q_m3_min ** (-GAMMA_HILL))))


def relaxation_time(d_um: float, rho_p: float = RHO_P, mu_g: float = MU_G) -> float:
    """Время релаксации частицы, с."""
    d_m = d_um * 1e-6
    return float(rho_p * d_m**2 / (18.0 * mu_g))


def stokes_number(v: float, d_um: float = D_MED_MEAS_UM, d_c_m: float = D_C) -> float:
    """Число Стокса Stk = tau_p * v / D_c."""
    return float(relaxation_time(d_um) * v / d_c_m)


def reynolds_number(v: float, d_c_m: float = D_C) -> float:
    """Число Рейнольдса потока в корпусе."""
    return float(v * d_c_m / NU_G)


def archimedes_number(
    d_um: float,
    rho_p: float = RHO_P,
    rho_g: float = RHO_G,
    mu_g: float = MU_G,
) -> float:
    """Число Архимеда для частицы."""
    d_m = d_um * 1e-6
    return float(G * d_m**3 * rho_g * (rho_p - rho_g) / (mu_g**2))


def summarize_mode(
    d_in_mm: float | None,
    p_stall: float = P_STALL_DEFAULT,
    cd: float = CD_DEFAULT,
    d_med_um: float = D_MED_MEAS_UM,
) -> dict[str, float]:
    """Считает основные параметры режима для одного диаметра кольца."""
    q_eq = solve_equilibrium_q(d_in_mm, p_stall=p_stall, cd=cd)
    v_c = velocity_cyclone(q_eq)
    v_in = velocity_inlet(q_eq, d_in_mm)
    dp_c = pressure_drop_cyclone(q_eq)
    dp_in = pressure_drop_inlet(q_eq, d_in_mm, cd=cd)
    d50 = cut_diameter_d50(v_c)
    eta_pct = efficiency_cn15(d_med_um, d50) * 100.0
    a_c = v_c**2 / (D_C / 2.0)
    return {
        "D_in_mm": float("nan") if d_in_mm is None else float(d_in_mm),
        "Q_eq_m3_min": q_eq,
        "v_c_m_s": v_c,
        "v_in_m_s": v_in,
        "dP_c_Pa": dp_c,
        "dP_in_Pa": dp_in,
        "d50_um": d50,
        "eta_cn15_pct": eta_pct,
        "a_c_g": a_c / G,
        "Re": reynolds_number(v_c),
        "Stk": stokes_number(v_c, d_um=d_med_um),
    }


if __name__ == "__main__":
    for ps in [P_STALL_DEFAULT, P_STALL_LOW]:
        pi_c, d_star = dimensionless_params(p_stall=ps)
        print(f"P_stall = {ps:.0f} Па: Pi_c = {pi_c:.4f}, D* = {d_star:.2f} мм")
        for d in [20, 30, 40, 54]:
            s = summarize_mode(d, p_stall=ps)
            print(
                f"  D={d:2d} мм | Q={s['Q_eq_m3_min']:.3f} | v={s['v_c_m_s']:.2f} | "
                f"dP_вх={s['dP_in_Pa']:5.2f} | dP_ц={s['dP_c_Pa']:4.2f} | "
                f"d50={s['d50_um']:.2f} | КПД_теор={s['eta_cn15_pct']:.2f}% | Stk={s['Stk']:.2f}"
            )
