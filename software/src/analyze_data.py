"""Обработка data/raw/data.xlsx, подгонка сигмоида Хилла, Excel с формулами и графики."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software" / "src"))

import cyclone_calc as cc  # noqa: E402

RAW_XLSX = ROOT / "data" / "raw" / "data.xlsx"
PARTICLE_CSV = ROOT / "data" / "processed" / "частицы_сводка.csv"
PROC_DIR = ROOT / "data" / "processed"
SPREAD_DIR = ROOT / "analysis" / "spreadsheets"
FIG_DIR = ROOT / "analysis" / "figures"

SIGMA_M_G = 0.1  # шаг лабораторных весов, г


def read_measured_d50() -> float:
    """Берёт счётную медиану D50 из сводки фотоанализатора."""
    if PARTICLE_CSV.exists():
        df_p = pd.read_csv(PARTICLE_CSV)
        tot = df_p[df_p["Файл"].astype(str).str.startswith("Итого")]
        if not tot.empty:
            val = float(tot["D50 (счётный), мкм"].iloc[0])
            if np.isfinite(val) and val > 0:
                return val
    return cc.D_MED_MEAS_UM


def hill_sigmoid(q: np.ndarray | float, c_eff: float, gamma_eff: float) -> np.ndarray | float:
    """Сигмоид Хилла от расхода Q: eta(Q) = 100 / (1 + C * Q^(-gamma))."""
    return 100.0 / (1.0 + c_eff * np.power(q, -gamma_eff))


def fit_hill_sigmoid(q_vals: np.ndarray, y_vals: np.ndarray) -> dict[str, object]:
    """Подбирает параметры (C, gamma_eff) сигмоида Хилла по опытным прогонам."""
    popt, pcov = optimize.curve_fit(
        hill_sigmoid,
        q_vals,
        y_vals,
        p0=[0.4, 1.0],
        bounds=([1e-4, 0.05], [100.0, 5.0]),
    )
    c_eff, g_eff = float(popt[0]), float(popt[1])
    y_hat = hill_sigmoid(q_vals, c_eff, g_eff)
    ss_res = float(np.sum((y_vals - y_hat) ** 2))
    ss_tot = float(np.sum((y_vals - y_vals.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    r_val, p_val = stats.pearsonr(y_hat, y_vals)
    q_50 = float(c_eff ** (1.0 / g_eff))
    return {
        "c_eff": c_eff,
        "gamma_eff": g_eff,
        "pcov": pcov,
        "r": float(r_val),
        "r2": float(r2),
        "p_value": float(p_val),
        "q_50": q_50,
    }


def hill_ci_band(q_grid: np.ndarray, fit: dict[str, object], n_obs: int) -> np.ndarray:
    """95% доверительная полоса сигмоида (дельта-метод по ковариационной матрице)."""
    c_eff = float(fit["c_eff"])
    g_eff = float(fit["gamma_eff"])
    pcov = np.asarray(fit["pcov"], dtype=float)
    f = hill_sigmoid(q_grid, c_eff, g_eff)
    q_neg_g = np.power(q_grid, -g_eff)
    denom = (1.0 + c_eff * q_neg_g) ** 2
    df_dc = -100.0 * q_neg_g / denom
    df_dg = 100.0 * c_eff * q_neg_g * np.log(q_grid) / denom
    J = np.column_stack([df_dc, df_dg])
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, pcov, J), 0.0))
    t_crit = stats.t.ppf(0.975, n_obs - 2)
    return t_crit * se


def load_runs(path: Path, d_med_um: float) -> pd.DataFrame:
    """Читает первичный Excel и считает КПД, ошибку весов и параметры модели."""
    xls = pd.ExcelFile(path)
    df_raw = pd.read_excel(path, sheet_name=xls.sheet_names[0])
    rows = []
    for _, row in df_raw.iterrows():
        d_mm = int(row.iloc[0])
        m80 = cc.summarize_mode(d_mm, p_stall=cc.P_STALL_DEFAULT, d_med_um=d_med_um)
        m80_case = cc.summarize_mode(d_mm, p_stall=cc.P_STALL_DEFAULT, d_med_um=cc.D_MED_CASE_UM)
        for run_idx, (cb, ca) in enumerate([(1, 2), (3, 4), (5, 6)], start=1):
            mb = float(row.iloc[cb])
            ma = float(row.iloc[ca])
            removed = mb - ma
            eta = (removed / mb) * 100.0
            sig = (ma / mb) * np.sqrt((SIGMA_M_G / ma) ** 2 + (SIGMA_M_G / mb) ** 2) * 100.0
            rows.append({
                "Диаметр кольца, мм": d_mm,
                "Прогон": run_idx,
                "Масса до, г": mb,
                "Масса после, г": ma,
                "Удержано, г": round(removed, 2),
                "КПД, %": round(eta, 2),
                "Погрешность весов, п.п.": round(sig, 2),
                "Расход Q_eq (80 Па), м3/мин": round(m80["Q_eq_m3_min"], 4),
                "Скорость v_c, м/с": round(m80["v_c_m_s"], 3),
                "Порог d50, мкм": round(m80["d50_um"], 2),
                "КПД паспортный ЦН-15 (фото D50), %": round(m80["eta_cn15_pct"], 2),
                "КПД паспортный ЦН-15 (107 мкм), %": round(m80_case["eta_cn15_pct"], 2),
                "_eta_exact": eta,
                "_sig_exact": sig,
                "_q_exact": m80["Q_eq_m3_min"],
                "_eta_cn15_exact": m80["eta_cn15_pct"],
            })
    return pd.DataFrame(rows)


def build_summary(df: pd.DataFrame, d_med_um: float, fit: dict[str, object]) -> pd.DataFrame:
    """Сводка по четырём диаметрам входного кольца."""
    out = []
    for d_mm, grp in df.groupby("Диаметр кольца, мм", sort=True):
        m80 = cc.summarize_mode(float(d_mm), p_stall=cc.P_STALL_DEFAULT, d_med_um=d_med_um)
        m80_107 = cc.summarize_mode(float(d_mm), p_stall=cc.P_STALL_DEFAULT, d_med_um=cc.D_MED_CASE_UM)
        s_mean = float(np.sqrt(np.sum(grp["_sig_exact"] ** 2)) / len(grp))
        sb = float(grp["Масса до, г"].sum())
        sa = float(grp["Масса после, г"].sum())
        y_sig = float(hill_sigmoid(m80["Q_eq_m3_min"], float(fit["c_eff"]), float(fit["gamma_eff"])))
        out.append({
            "Диаметр кольца, мм": int(d_mm),
            "Число прогонов": int(len(grp)),
            "Средний КПД, %": round(float(grp["_eta_exact"].mean()), 2),
            "Медиана КПД, %": round(float(grp["_eta_exact"].median()), 2),
            "Стд. отклонение SD, п.п.": round(float(grp["_eta_exact"].std(ddof=1)), 2),
            "Мин КПД, %": round(float(grp["_eta_exact"].min()), 2),
            "Макс КПД, %": round(float(grp["_eta_exact"].max()), 2),
            "Взвешенный КПД, %": round((sb - sa) / sb * 100.0, 2),
            "Ошибка весов на среднее, п.п.": round(s_mean, 2),
            "Расход Q_eq (80 Па), м3/мин": round(m80["Q_eq_m3_min"], 4),
            "Скорость v_c, м/с": round(m80["v_c_m_s"], 2),
            "Потери на кольце dP_вх, Па": round(m80["dP_in_Pa"], 2),
            "Потери на циклоне dP_ц, Па": round(m80["dP_c_Pa"], 2),
            "Порог d50, мкм": round(m80["d50_um"], 2),
            "КПД по сигмоиду макета, %": round(y_sig, 2),
            "КПД паспортный ЦН-15 (фото D50), %": round(m80["eta_cn15_pct"], 2),
            "КПД паспортный ЦН-15 (107 мкм), %": round(m80_107["eta_cn15_pct"], 2),
            "Число Рейнольдса Re": round(m80["Re"], 0),
            "Ускорение a_c / g": round(m80["a_c_g"], 1),
            "_mean_exact": float(grp["_eta_exact"].mean()),
            "_sd_exact": float(grp["_eta_exact"].std(ddof=1)),
            "_q_exact": m80["Q_eq_m3_min"],
            "_y_sig_exact": y_sig,
        })
    return pd.DataFrame(out)


def build_correlations(df: pd.DataFrame, df_sum: pd.DataFrame, fit: dict[str, object]) -> pd.DataFrame:
    """Считает итоговую таблицу корреляций (сигмоид Хилла + контрольные проверки)."""
    c_eff, g_eff = float(fit["c_eff"]), float(fit["gamma_eff"])
    y = df["_eta_exact"].to_numpy()
    q = df["_q_exact"].to_numpy()
    y_hat_12 = hill_sigmoid(q, c_eff, g_eff)
    y_hat_4 = df_sum["_y_sig_exact"].to_numpy()
    y_mean_4 = df_sum["_mean_exact"].to_numpy()

    r4_sig, p4_sig = stats.pearsonr(y_hat_4, y_mean_4)
    r2_4_sig = 1.0 - float(np.sum((y_mean_4 - y_hat_4) ** 2) / np.sum((y_mean_4 - y_mean_4.mean()) ** 2))

    df_no3 = df[~((df["Диаметр кольца, мм"] == 20) & (df["Прогон"] == 3))]
    y_hat_11 = hill_sigmoid(df_no3["_q_exact"].to_numpy(), c_eff, g_eff)
    r11_sig, p11_sig = stats.pearsonr(y_hat_11, df_no3["_eta_exact"].to_numpy())
    r2_11_sig = float(r11_sig**2)

    rows = [
        {
            "Проверяемая связь": f"Сигмоид Хилла 100 / (1 + {c_eff:.3f} * Q^(-{g_eff:.3f})) (все прогоны)",
            "Число точек n": 12,
            "Корреляция r": round(float(fit["r"]), 4),
            "Коэффициент детерминации R^2": round(float(fit["r2"]), 4),
            "Значимость p-value": round(float(fit["p_value"]), 4),
        },
        {
            "Проверяемая связь": "Сигмоид Хилла по 4 средним значениям",
            "Число точек n": 4,
            "Корреляция r": round(float(r4_sig), 4),
            "Коэффициент детерминации R^2": round(r2_4_sig, 4),
            "Значимость p-value": round(float(p4_sig), 4),
        },
        {
            "Проверяемая связь": "Устойчивость без прогона 20 мм №3 (13.4 г): сигмоид Хилла",
            "Число точек n": 11,
            "Корреляция r": round(float(r11_sig), 4),
            "Коэффициент детерминации R^2": round(r2_11_sig, 4),
            "Значимость p-value": round(float(p11_sig), 4),
        },
    ]

    extra_pairs = [
        ("КПД от расчётного расхода Q_eq при 80 Па (все прогоны)", q, y),
        ("КПД от диаметра кольца D_вх (линейный ориентир, все прогоны)", df["Диаметр кольца, мм"].to_numpy(float), y),
        ("Проверка навески: КПД от массы до m_до (все прогоны)", df["Масса до, г"].to_numpy(float), y),
        ("Проверка дрейфа: КПД от номера прогона (все прогоны)", df["Прогон"].to_numpy(float), y),
    ]
    for label, xv, yv in extra_pairs:
        lr = stats.linregress(xv, yv)
        rows.append({
            "Проверяемая связь": label,
            "Число точек n": int(len(xv)),
            "Корреляция r": round(float(lr.rvalue), 4),
            "Коэффициент детерминации R^2": round(float(lr.rvalue**2), 4),
            "Значимость p-value": round(float(lr.pvalue), 4),
        })

    return pd.DataFrame(rows)


def build_excel(df: pd.DataFrame, df_sum: pd.DataFrame, d_med_um: float, fit: dict[str, object], out_path: Path) -> None:
    """Создаёт книгу Excel на русском языке с живыми формулами сигмоида и корреляций."""
    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1E3A5F")
    sub_fill = PatternFill("solid", fgColor="334155")
    header_font = Font(color="FFFFFF", bold=True)

    # Лист 1: Прогоны
    ws = wb.active
    ws.title = "Прогоны"
    headers = [
        "Диаметр кольца, мм", "Прогон", "Масса до, г", "Масса после, г",
        "Удержано, г", "КПД, %", "Погрешность весов, п.п.",
        "Расход Q_eq (80 Па), м3/мин", "Скорость v_c, м/с", "Порог d50, мкм",
        "КПД по сигмоиду макета, %", "КПД паспортный ЦН-15, %"
    ]
    ws.append(headers)
    for c_i in range(1, len(headers) + 1):
        cell = ws.cell(1, c_i)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for i, r in df.iterrows():
        rn = i + 2
        ws.append([
            int(r["Диаметр кольца, мм"]),
            int(r["Прогон"]),
            float(r["Масса до, г"]),
            float(r["Масса после, г"]),
            f"=C{rn}-D{rn}",
            f"=(C{rn}-D{rn})/C{rn}*100",
            f"=(D{rn}/C{rn})*SQRT((Параметры_модели!$B$13/D{rn})^2+(Параметры_модели!$B$13/C{rn})^2)*100",
            round(float(r["_q_exact"]), 4),
            round(float(r["Скорость v_c, м/с"]), 3),
            round(float(r["Порог d50, мкм"]), 2),
            f"=100/(1+Параметры_модели!$B$15*(H{rn}^(-Параметры_модели!$B$16)))",
            round(float(r["_eta_cn15_exact"]), 2),
        ])
        for c_i in [5, 6, 7, 11, 12]:
            ws.cell(rn, c_i).number_format = "0.00"

    # Лист 2: Сводка_и_корреляции
    ws2 = wb.create_sheet("Сводка_и_корреляции")
    sum_headers = [
        "Диаметр кольца, мм", "Прогонов", "Средний КПД, %", "Медиана КПД, %",
        "SD, п.п.", "Взвешенный КПД, %", "Сумма до, г", "Сумма после, г",
        "Расход Q_eq, м3/мин", "КПД по сигмоиду, %"
    ]
    ws2.append(sum_headers)
    for c_i in range(1, len(sum_headers) + 1):
        cell = ws2.cell(1, c_i)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for i, r in df_sum.iterrows():
        rn = i + 2
        ws2.append([
            int(r["Диаметр кольца, мм"]),
            f"=COUNTIF(Прогоны!$A$2:$A$13,A{rn})",
            f"=AVERAGEIF(Прогоны!$A$2:$A$13,A{rn},Прогоны!$F$2:$F$13)",
            float(r["Медиана КПД, %"]),
            float(r["Стд. отклонение SD, п.п."]),
            f"=(G{rn}-H{rn})/G{rn}*100",
            f"=SUMIF(Прогоны!$A$2:$A$13,A{rn},Прогоны!$C$2:$C$13)",
            f"=SUMIF(Прогоны!$A$2:$A$13,A{rn},Прогоны!$D$2:$D$13)",
            round(float(r["_q_exact"]), 4),
            f"=100/(1+Параметры_модели!$B$15*(I{rn}^(-Параметры_модели!$B$16)))",
        ])
        for c_i in [3, 4, 5, 6, 10]:
            ws2.cell(rn, c_i).number_format = "0.00"

    ws2.append([])
    ws2.append(["Проверяемая связь", "Пирсон r", "R^2"])
    for c_i in range(1, 4):
        cell = ws2.cell(7, c_i)
        cell.fill = sub_fill
        cell.font = header_font

    corr_formulas = [
        ("Сигмоид Хилла (все 12 прогонов)", "=PEARSON(Прогоны!F2:F13,Прогоны!K2:K13)", "=RSQ(Прогоны!F2:F13,Прогоны!K2:K13)"),
        ("Сигмоид Хилла (по 4 средним)", "=PEARSON(C2:C5,J2:J5)", "=RSQ(C2:C5,J2:J5)"),
        ("КПД от расхода Q_eq (12 прогонов)", "=PEARSON(Прогоны!F2:F13,Прогоны!H2:H13)", "=RSQ(Прогоны!F2:F13,Прогоны!H2:H13)"),
        ("КПД от диаметра кольца D_вх (12 прогонов)", "=PEARSON(Прогоны!F2:F13,Прогоны!A2:A13)", "=RSQ(Прогоны!F2:F13,Прогоны!A2:A13)"),
        ("КПД от массы навески m_до (12 прогонов)", "=PEARSON(Прогоны!F2:F13,Прогоны!C2:C13)", "=RSQ(Прогоны!F2:F13,Прогоны!C2:C13)"),
        ("КПД от номера прогона (12 прогонов)", "=PEARSON(Прогоны!F2:F13,Прогоны!B2:B13)", "=RSQ(Прогоны!F2:F13,Прогоны!B2:B13)"),
    ]
    for idx, cf in enumerate(corr_formulas, start=8):
        ws2.append(list(cf))
        for c_i in [2, 3]:
            ws2.cell(idx, c_i).number_format = "0.0000"

    # Лист 3: Параметры_модели
    ws3 = wb.create_sheet("Параметры_модели")
    ws3.append(["Параметр", "Значение", "Единица", "Пояснение"])
    for c_i in range(1, 5):
        cell = ws3.cell(1, c_i)
        cell.fill = header_fill
        cell.font = header_font

    params = [
        ("Диаметр корпуса D_c", 65.2, "мм", "Внутренний диаметр циклона ЦН-15"),
        ("Паспортная скорость v_опт", 3.5, "м/с", "Оптимальная скорость ЦН-15"),
        ("Базовый коэффициент xi_баз", 120.0, "-", "Коэффициент сопротивления по кейсу"),
        ("Плотность воздуха rho_g", 1.2, "кг/м3", "При 20 C"),
        ("Вязкость воздуха mu_g", 1.81e-5, "Па*с", "При 20 C"),
        ("Плотность кофе rho_p", 600.0, "кг/м3", "Из условия задачи"),
        ("Медиана D50 (по 3 фото)", round(d_med_um, 1), "мкм", "Счётная медиана из particle_analyzer"),
        ("Медиана D50 (пример кейса)", 107.0, "мкм", "Ориентир для сравнения"),
        ("Эффективный расход Q_max", 0.25, "м3/мин", "С учётом утечек и негерметичности"),
        ("Давление торможения P_stall", 80.0, "Па", "База из диапазона 50-80 Па"),
        ("Коэффициент истечения Cd", 0.65, "-", "Для картонных входных колец"),
        ("Дискретность весов sigma_m", 0.1, "г", "Шаг лабораторных весов"),
        ("Питание вентилятора (факт)", "10 В / 0.5 А", "5.0 Вт", "Штатный вентилятор 5 В / 0.3 А"),
        ("Коэффициент сигмоида C", round(float(fit["c_eff"]), 4), "-", "В формуле 100 / (1 + C * Q^(-gamma))"),
        ("Показатель сигмоида gamma_eff", round(float(fit["gamma_eff"]), 4), "-", "В формуле 100 / (1 + C * Q^(-gamma))"),
        ("Полуэффективный расход Q_50", round(float(fit["q_50"]), 3), "м3/мин", "Расход, при котором КПД = 50%"),
    ]
    for p_row in params:
        ws3.append(list(p_row))

    for sh in [ws, ws2, ws3]:
        for col in sh.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            sh.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 46)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_path))


def make_figures(df: pd.DataFrame, df_sum: pd.DataFrame, fit: dict[str, object]) -> None:
    """Строит отдельные аккуратные графики (по одному графику на файл, без легенд)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 160,
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    d_colors = {20: "#d62728", 30: "#ff7f0e", 40: "#1f77b4", 54: "#2ca02c"}
    c_eff, g_eff = float(fit["c_eff"]), float(fit["gamma_eff"])

    # 1. Рабочие точки системы (вентилятор + тракт)
    q_grid = np.linspace(0.001, cc.Q_MAX_M3_MIN, 300)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(q_grid, [cc.fan_pressure(q, 80.0) for q in q_grid], "k-", lw=2.3)
    ax.plot(q_grid, [cc.fan_pressure(q, 50.0) for q in q_grid], "k--", lw=1.5, alpha=0.65)
    ax.text(0.012, 78.5, "Вентилятор (80 Па)", fontsize=9.0, fontweight="bold", color="#111827")
    ax.text(0.012, 48.5, "Вентилятор (50 Па)", fontsize=8.8, color="#4b5563")

    point_offsets = {20: (8, 8), 30: (8, 7), 40: (-4, 10), 54: (6, 8)}
    for d_in in [54, 40, 30, 20]:
        col = d_colors[d_in]
        p_sys = [cc.pressure_drop_cyclone(q) + cc.pressure_drop_inlet(q, d_in) for q in q_grid]
        ax.plot(q_grid, p_sys, color=col, lw=2.0)
        q_eq = cc.solve_equilibrium_q(d_in, p_stall=80.0)
        p_eq = cc.fan_pressure(q_eq, 80.0)
        ax.scatter([q_eq], [p_eq], color=col, s=66, zorder=5, edgecolor="black", lw=0.7)
        dx, dy = point_offsets[d_in]
        ax.annotate(f"{d_in} мм", xy=(q_eq, p_eq), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9.0, fontweight="bold", color=col)

    ax.set_xlim(0, 0.258)
    ax.set_ylim(0, 88)
    ax.set_xlabel("Расход воздуха Q, м3/мин")
    ax.set_ylabel("Перепад давления dP, Па")
    ax.set_title("Рабочие точки системы при разных диаметрах входного кольца")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_fan_cyclone_points.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Зависимость расчётного расхода от диаметра кольца
    d_grid = np.linspace(16, 60, 180)
    q80_grid = [cc.solve_equilibrium_q(d, 80.0) for d in d_grid]
    q50_grid = [cc.solve_equilibrium_q(d, 50.0) for d in d_grid]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(d_grid, q80_grid, color="#1f77b4", lw=2.3)
    ax.plot(d_grid, q50_grid, color="#1f77b4", ls="--", lw=1.7, alpha=0.70)
    ax.text(55.5, q80_grid[-1] + 0.004, "80 Па", color="#1f77b4", fontsize=9.0, fontweight="bold")
    ax.text(55.5, q50_grid[-1] - 0.008, "50 Па", color="#475569", fontsize=8.8)
    for d_in in [20, 30, 40, 54]:
        q_pt = cc.solve_equilibrium_q(d_in, 80.0)
        ax.scatter([d_in], [q_pt], color=d_colors[d_in], s=70, zorder=5, edgecolor="black", lw=0.7)
        dy = 10 if d_in in (20, 30) else 10
        ax.annotate(f"{d_in} мм ({q_pt:.3f})", xy=(d_in, q_pt), xytext=(0, dy),
                    textcoords="offset points", ha="center", fontsize=8.8, color=d_colors[d_in], fontweight="bold")
    ax.set_xlim(15, 62)
    ax.set_ylim(0.08, 0.245)
    ax.set_xlabel("Диаметр входного кольца D_вх, мм")
    ax.set_ylabel("Равновесный расход Q_eq, м3/мин")
    ax.set_title("Зависимость расчётного расхода воздуха от диаметра кольца")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_flow_vs_diameter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Главный график: КПД от диаметра кольца с одним чистым сигмоидом Хилла
    d_curve = np.linspace(16.5, 58.0, 240)
    q_curve = np.array([cc.solve_equilibrium_q(d, 80.0) for d in d_curve])
    y_curve = hill_sigmoid(q_curve, c_eff, g_eff)
    ci_curve = hill_ci_band(q_curve, fit, len(df))

    fig, ax = plt.subplots(figsize=(9.0, 5.3))
    ax.fill_between(d_curve, y_curve - ci_curve, y_curve + ci_curve, color="#1f77b4", alpha=0.13)
    ax.plot(d_curve, y_curve, color="#1f77b4", lw=2.4)
    ax.errorbar(
        df_sum["Диаметр кольца, мм"], df_sum["_mean_exact"], yerr=df_sum["_sd_exact"],
        fmt="s", ms=7.8, color="#0f172a", ecolor="#334155", elinewidth=1.7,
        capsize=6, capthick=1.5, zorder=5
    )
    off = {1: -1.0, 2: 0.0, 3: 1.0}
    for _, r in df.iterrows():
        dv = int(r["Диаметр кольца, мм"])
        ax.scatter(dv + off[int(r["Прогон"])], r["_eta_exact"], color=d_colors[dv], edgecolor="white", lw=0.8, s=58, zorder=6)

    for _, r in df_sum.iterrows():
        dv = int(r["Диаметр кольца, мм"])
        if dv == 20:
            y_pos = min(r["_mean_exact"] - r["_sd_exact"], r["Мин КПД, %"]) - 1.3
            ax.text(dv, y_pos, f"{r['_mean_exact']:.1f}%", ha="center", va="top", fontweight="bold", fontsize=9.8, color="#0f172a")
        else:
            y_pos = max(r["_mean_exact"] + r["_sd_exact"], r["Макс КПД, %"]) + 1.1
            ax.text(dv, y_pos, f"{r['_mean_exact']:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.8, color="#0f172a")

    ax.set_xticks([20, 30, 40, 54])
    ax.set_xticklabels(["20 мм", "30 мм", "40 мм", "54 мм"])
    ax.set_xlim(16, 58)
    ax.set_ylim(15, 53)
    ax.set_xlabel("Диаметр входного кольца D_вх, мм")
    ax.set_ylabel("КПД очистки, %")
    ax.set_title(
        f"КПД очистки от диаметра входного кольца\n"
        f"Сигмоид Хилла: 100 / (1 + {c_eff:.3f} * Q^(-{g_eff:.3f})), r = {fit['r']:.3f}, R^2 = {fit['r2']:.3f}, p = {fit['p_value']:.4f}",
        fontsize=10.6, pad=10
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_eta_vs_diameter_sigmoid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. КПД от расчётного расхода Q_eq с тем же сигмоидом Хилла
    q_line = np.linspace(0.115, 0.230, 200)
    y_q_line = hill_sigmoid(q_line, c_eff, g_eff)
    ci_q_line = hill_ci_band(q_line, fit, len(df))

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.fill_between(q_line, y_q_line - ci_q_line, y_q_line + ci_q_line, color="#1f77b4", alpha=0.13)
    ax.plot(q_line, y_q_line, color="#1f77b4", lw=2.4)
    ax.errorbar(
        df_sum["_q_exact"], df_sum["_mean_exact"], yerr=df_sum["_sd_exact"],
        fmt="s", ms=7.6, color="#0f172a", ecolor="#334155", elinewidth=1.6, capsize=5, zorder=5
    )
    qoff = {1: -0.0018, 2: 0.0, 3: 0.0018}
    for _, r in df.iterrows():
        dv = int(r["Диаметр кольца, мм"])
        ax.scatter(r["_q_exact"] + qoff[int(r["Прогон"])], r["_eta_exact"], color=d_colors[dv], edgecolor="white", s=56, zorder=6)

    label_y = {20: 19.3, 30: 47.4, 40: 41.2, 54: 46.8}
    for _, r in df_sum.iterrows():
        dv = int(r["Диаметр кольца, мм"])
        ax.text(r["_q_exact"], label_y[dv], f"{dv} мм", ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=d_colors[dv])

    ax.set_xlim(0.115, 0.232)
    ax.set_ylim(15, 53)
    ax.set_xlabel("Расчётный расход Q_eq (80 Па), м3/мин")
    ax.set_ylabel("КПД очистки, %")
    ax.set_title(
        f"Зависимость КПД очистки от расчётного расхода Q_eq\n"
        f"Сигмоид Хилла: r = {fit['r']:.3f}, R^2 = {fit['r2']:.3f}, p = {fit['p_value']:.4f}",
        fontsize=10.6, pad=10
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_eta_vs_flow_sigmoid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Проверка влияния массы навески m_до
    y = df["_eta_exact"].to_numpy()
    xm = df["Масса до, г"].to_numpy(float)
    lr_m = stats.linregress(xm, y)
    xm_line = np.linspace(4.2, 14.0, 100)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for dv in [20, 30, 40, 54]:
        sub = df[df["Диаметр кольца, мм"] == dv]
        ax.scatter(sub["Масса до, г"], sub["_eta_exact"], color=d_colors[dv], edgecolor="black", lw=0.6, s=74, zorder=5)
    ax.plot(xm_line, lr_m.slope * xm_line + lr_m.intercept, color="#64748b", ls="--", lw=1.7)
    for _, r in df[(df["Диаметр кольца, мм"] == 20) & (df["Масса до, г"] > 7.0)].iterrows():
        ax.annotate(
            f"20 мм, прогон {int(r['Прогон'])}: {r['Масса до, г']:.1f} г",
            xy=(r["Масса до, г"], r["_eta_exact"]),
            xytext=(-18 if r["Масса до, г"] > 10 else 0, -18),
            textcoords="offset points", ha="center", va="top", fontsize=8.5, color="#991b1b"
        )
    ax.set_xlim(4.0, 14.5)
    ax.set_ylim(15, 53)
    ax.set_xlabel("Начальная масса навески m_до, г")
    ax.set_ylabel("КПД очистки, %")
    ax.set_title(
        f"Проверка влияния массы навески на КПД\n"
        f"r = {lr_m.rvalue:.3f}, R^2 = {lr_m.rvalue**2:.3f}, p = {lr_m.pvalue:.4f}",
        fontsize=10.6, pad=10
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_eta_vs_mass.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    SPREAD_DIR.mkdir(parents=True, exist_ok=True)

    d_med_um = read_measured_d50()
    df = load_runs(RAW_XLSX, d_med_um)
    fit = fit_hill_sigmoid(df["_q_exact"].to_numpy(), df["_eta_exact"].to_numpy())
    df_sum = build_summary(df, d_med_um, fit)
    df_corr = build_correlations(df, df_sum, fit)

    # Добавляем столбец расчёта сигмоида в прогоны.csv
    df["КПД по сигмоиду макета, %"] = np.round(
        hill_sigmoid(df["_q_exact"].to_numpy(), float(fit["c_eff"]), float(fit["gamma_eff"])), 2
    )

    df[[c for c in df.columns if not c.startswith("_")]].to_csv(PROC_DIR / "прогоны.csv", index=False)
    df_sum[[c for c in df_sum.columns if not c.startswith("_")]].to_csv(PROC_DIR / "сводка_по_диаметрам.csv", index=False)
    df_corr.to_csv(PROC_DIR / "корреляции.csv", index=False)

    build_excel(df, df_sum, d_med_um, fit, SPREAD_DIR / "cyclone_calculations.xlsx")
    make_figures(df, df_sum, fit)

    print(f"Готово. D50 = {d_med_um:.1f} мкм")
    print(f"Сигмоид Хилла: 100 / (1 + {fit['c_eff']:.3f} * Q^(-{fit['gamma_eff']:.3f})), Q_50 = {fit['q_50']:.3f} м3/мин")
    print(f"r = {fit['r']:.4f}, R^2 = {fit['r2']:.4f}, p = {fit['p_value']:.4f}")
    print("\n=== Корреляции ===")
    print(df_corr.to_string(index=False))


if __name__ == "__main__":
    main()
