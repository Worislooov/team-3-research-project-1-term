"""Пакетный анализатор размера частиц (D10, D50, D90) по всем фото в папке."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_scale import detect_grid_px_per_mm, imread_unicode  # noqa: E402

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    """Сохраняет картинку с поддержкой русских символов в пути."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Не получилось сохранить картинку: {path}")
    buf.tofile(str(path))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Считает взвешенный квантиль (нужно для массового D50 по d^3)."""
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    tot = float(np.sum(w_s))
    if tot <= 0:
        return float("nan")
    cum = np.cumsum(w_s) / tot
    return float(np.interp(q, cum, v_s))


def fit_paper_background(L: np.ndarray, grid_n: int = 8) -> np.ndarray:
    """Выравнивает неравномерный свет по листу, чтобы тени не путались с кофе."""
    h, w = L.shape
    pts_x, pts_y, pts_v = [], [], []
    global_p95 = float(np.percentile(L, 95))
    th_h, th_w = h / grid_n, w / grid_n
    for gy in range(grid_n):
        for gx in range(grid_n):
            y0, y1 = int(gy * th_h), int((gy + 1) * th_h)
            x0, x1 = int(gx * th_w), int((gx + 1) * th_w)
            tile = L[y0:y1, x0:x1]
            p95 = float(np.percentile(tile, 95))
            if p95 > max(global_p95 - 55.0, 145.0):
                pts_x.append(((x0 + x1) / 2.0) / w)
                pts_y.append(((y0 + y1) / 2.0) / h)
                pts_v.append(p95)
    if len(pts_v) < 6:
        return np.full_like(L, global_p95, dtype=np.float32)
    px, py, pv = np.array(pts_x), np.array(pts_y), np.array(pts_v)
    if (px.max() - px.min() < 0.45) or (py.max() - py.min() < 0.45):
        return np.full_like(L, float(np.median(pv)), dtype=np.float32)
    X = np.column_stack([np.ones_like(px), px, py])
    coef, _, _, _ = np.linalg.lstsq(X, pv, rcond=None)
    resid = pv - X @ coef
    keep = resid > -12.0
    if np.sum(keep) >= 6:
        coef, _, _, _ = np.linalg.lstsq(X[keep], pv[keep], rcond=None)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = (coef[0] + coef[1] * (xx / float(w)) + coef[2] * (yy / float(h))).astype(np.float32)
    return np.clip(bg, max(global_p95 - 65.0, 135.0), min(global_p95 + 15.0, 245.0))


def segment_image(
    img_bgr: np.ndarray,
    px_per_mm: float,
    use_watershed: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Выделяет частицы кофе в Lab и делит слипшиеся кучи через watershed."""
    h0, w0 = img_bgr.shape[:2]
    factor = 2 if max(h0, w0) > 2200 else 1
    if factor > 1:
        ds = cv2.resize(img_bgr, (w0 // factor, h0 // factor), interpolation=cv2.INTER_AREA)
    else:
        ds = img_bgr.copy()
    scale_back = w0 / ds.shape[1]
    px_mm_ds = px_per_mm / scale_back

    lab = cv2.cvtColor(ds, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A = lab[:, :, 0], lab[:, :, 1]
    bg_L = fit_paper_background(L)
    rel_dark = bg_L - L

    paper_mask = rel_dark < 22.0
    a_bg = float(np.median(A[paper_mask])) if np.any(paper_mask) else 128.0

    mask = ((rel_dark > 50.0) | ((rel_dark > 32.0) & (A >= a_bg + 2.5))).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3, iterations=1)

    if not use_watershed:
        _, labels = cv2.connectedComponents(mask)
        return labels.astype(np.int32), ds, scale_back, px_mm_ds

    no_crevice = ((mask > 0) & (L > 55.0)).astype(np.uint8)
    no_crevice = cv2.morphologyEx(no_crevice, cv2.MORPH_OPEN, k3, iterations=1)
    dist = ndi.distance_transform_edt(no_crevice > 0)

    min_dist = int(np.clip(round(px_mm_ds * 0.28), 4, 24))
    dist_sig = float(np.clip(min_dist * 0.15, 0.8, 3.2))
    dist_s = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), sigmaX=dist_sig)

    coords = peak_local_max(
        dist_s,
        min_distance=min_dist,
        threshold_abs=max(min_dist * 0.14, 1.4),
        labels=(no_crevice > 0),
    )
    markers = np.zeros_like(no_crevice, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    num_cc, cc_labels = cv2.connectedComponents(mask)
    next_id = len(coords) + 1
    min_area = 6 if factor == 2 else 4
    for cc_id in range(1, num_cc):
        ys, xs = np.where(cc_labels == cc_id)
        if len(ys) >= min_area and np.max(markers[ys, xs]) == 0:
            markers[int(np.mean(ys)), int(np.mean(xs))] = next_id
            next_id += 1

    labels_ws = watershed(-dist_s, markers, mask=(mask > 0)).astype(np.int32)
    return labels_ws, ds, scale_back, px_mm_ds


def compute_stats_row(diam_um: np.ndarray, name: str, px_per_mm: float | None) -> Dict[str, object]:
    """Собирает строку сводки на русском языке."""
    if len(diam_um) == 0:
        return {
            "Файл": name,
            "Масштаб, px/мм": px_per_mm if px_per_mm is not None else float("nan"),
            "Число частиц": 0,
            "D10 (счётный), мкм": float("nan"),
            "D50 (счётный), мкм": float("nan"),
            "D90 (счётный), мкм": float("nan"),
            "Средний диаметр, мкм": float("nan"),
            "D10 (массовый d^3), мкм": float("nan"),
            "D50 (массовый d^3), мкм": float("nan"),
            "D90 (массовый d^3), мкм": float("nan"),
        }
    w3 = np.power(np.maximum(diam_um, 0.0), 3)
    return {
        "Файл": name,
        "Масштаб, px/мм": round(px_per_mm, 2) if px_per_mm is not None else float("nan"),
        "Число частиц": int(len(diam_um)),
        "D10 (счётный), мкм": round(float(np.percentile(diam_um, 10)), 1),
        "D50 (счётный), мкм": round(float(np.percentile(diam_um, 50)), 1),
        "D90 (счётный), мкм": round(float(np.percentile(diam_um, 90)), 1),
        "Средний диаметр, мкм": round(float(np.mean(diam_um)), 1),
        "D10 (массовый d^3), мкм": round(weighted_quantile(diam_um, w3, 0.10), 1),
        "D50 (массовый d^3), мкм": round(weighted_quantile(diam_um, w3, 0.50), 1),
        "D90 (массовый d^3), мкм": round(weighted_quantile(diam_um, w3, 0.90), 1),
    }


def analyze_photo(
    img_path: Path,
    fixed_px_per_mm: float | None,
    overlay_path: Path | None,
    use_watershed: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Обрабатывает одно фото, возвращает массив диаметров в мкм и строку сводки."""
    img = imread_unicode(img_path)
    if fixed_px_per_mm is not None:
        px_mm = fixed_px_per_mm
    else:
        px_mm = detect_grid_px_per_mm(img)
        if px_mm is None:
            px_mm = 500.0
            print(f"[!] Для {img_path.name} сетка не найдена, взят запасной масштаб 500 px/мм.")

    labels, ds, scale_back, px_mm_ds = segment_image(img, px_mm, use_watershed=use_watershed)
    h, w = ds.shape[:2]
    vis = ds.copy()
    min_area = 6 if scale_back > 1.5 else 4
    max_area = max(int(25.0 * (px_mm_ds**2)), 200)

    diams_um: List[float] = []
    for lbl in range(1, int(labels.max()) + 1):
        m = (labels == lbl).astype(np.uint8)
        area_ds = int(m.sum())
        if area_ds < min_area or area_ds > max_area:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        ca = float(cv2.contourArea(cnt))
        if ca < max(min_area - 1, 2):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        touches_border = x <= 1 or y <= 1 or (x + bw) >= w - 1 or (y + bh) >= h - 1
        ha = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = ca / ha if ha > 0 else 0.0
        if touches_border or solidity < 0.45:
            cv2.drawContours(vis, [cnt], -1, (0, 0, 220), 1)
            continue

        d_px = 2.0 * np.sqrt(ca / np.pi) * scale_back
        diams_um.append(d_px / (px_mm / 1000.0))
        cv2.drawContours(vis, [cnt], -1, (0, 220, 0), 2)

    if overlay_path is not None:
        imwrite_unicode(overlay_path, vis)

    arr = np.array(diams_um, dtype=float)
    row = compute_stats_row(arr, img_path.name, px_mm)
    return arr, row


def save_particle_plots(all_diam: np.ndarray, figures_dir: Path) -> None:
    """Сохраняет два отдельных графика (гистограмму и кумулятивные кривые) без легенд."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 160,
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    w3 = np.power(np.maximum(all_diam, 0.0), 3)
    d50_num = float(np.percentile(all_diam, 50))
    d50_mass = weighted_quantile(all_diam, w3, 0.50)
    upper = max(float(np.percentile(all_diam, 99.0)), d50_mass * 1.18)

    # График 6: гистограмма размеров
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bins = np.linspace(0, upper, 36)
    counts, _, _ = ax.hist(all_diam, bins=bins, color="#3b82f6", alpha=0.82, edgecolor="white", linewidth=0.6)
    ymax = float(np.max(counts)) * 1.16 if len(counts) else 10.0
    ax.set_ylim(0, ymax)
    ax.axvline(d50_num, color="#dc2626", ls="--", lw=2.0)
    ax.axvline(d50_mass, color="#15803d", ls=":", lw=2.2)
    ax.text(d50_num + upper * 0.018, ymax * 0.90, f"D50 счётный = {d50_num:.0f} мкм",
            color="#b91c1c", fontsize=9.3, fontweight="bold", va="top")
    ax.text(d50_mass + upper * 0.018, ymax * 0.72, f"D50 массовый = {d50_mass:.0f} мкм",
            color="#15803d", fontsize=9.3, fontweight="bold", va="top")
    ax.set_xlim(0, upper)
    ax.set_xlabel("Эквивалентный диаметр частицы, мкм")
    ax.set_ylabel("Число частиц")
    ax.set_title(f"Распределение размеров частиц кофе по 3 фото (N = {len(all_diam)})")
    plt.tight_layout()
    fig.savefig(figures_dir / "fig6_particles_hist.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # График 7: кумулятивные кривые
    order = np.argsort(all_diam)
    ds = all_diam[order]
    c_num = np.arange(1, len(ds) + 1) / len(ds) * 100.0
    c_vol = np.cumsum(ds**3) / np.sum(ds**3) * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(ds, c_num, color="#2563eb", lw=2.2)
    ax.plot(ds, c_vol, color="#16a34a", lw=2.2)
    ax.axhline(50.0, color="#64748b", ls="--", lw=1.1)
    ax.scatter([d50_num, d50_mass], [50.0, 50.0], color=["#dc2626", "#15803d"], s=58, zorder=5)

    ax.annotate(f"По числу\nD50 = {d50_num:.0f} мкм", xy=(d50_num, 50.0),
                xytext=(16, 16), textcoords="offset points", color="#1d4ed8", fontsize=9.2, fontweight="bold")
    ax.annotate(f"По массе (d^3)\nD50 = {d50_mass:.0f} мкм", xy=(d50_mass, 50.0),
                xytext=(14, -26), textcoords="offset points", color="#15803d", fontsize=9.2, fontweight="bold")

    ax.set_xlim(0, upper)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Эквивалентный диаметр частицы, мкм")
    ax.set_ylabel("Кумулятивная доля, %")
    ax.set_title("Кумулятивные кривые распределения частиц")
    plt.tight_layout()
    fig.savefig(figures_dir / "fig7_particles_cdf.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def collect_images(input_dir: Path | None, single_image: Path | None) -> List[Path]:
    """Находит все картинки в папке или берёт один указанный файл."""
    if single_image is not None:
        if not single_image.exists():
            raise FileNotFoundError(f"Файл не найден: {single_image}")
        return [single_image]
    if input_dir is None or not input_dir.is_dir():
        raise NotADirectoryError(f"Папка с фото не найдена: {input_dir}")
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if not paths:
        raise FileNotFoundError(f"В папке {input_dir} нет фото.")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализатор размера частиц D50 по папке с фото")
    parser.add_argument("--input-dir", type=Path, default=Path("media/photos"), help="Папка с фото")
    parser.add_argument("--image", type=Path, default=None, help="Одно фото вместо папки")
    parser.add_argument("--scale-mm", type=float, default=None, help="Общий масштаб px/мм (если не задан, ищется по миллиметровке)")
    parser.add_argument("--scale", type=float, default=None, help="Общий масштаб px/мкм")
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/частицы_сводка.csv"), help="Куда сохранить сводку")
    parser.add_argument("--overlays-dir", type=Path, default=Path("data/processed/разметка_фото"), help="Куда сохранить фото с контурами")
    parser.add_argument("--figures-dir", type=Path, default=Path("analysis/figures"), help="Куда сохранить графики")
    parser.add_argument("--no-watershed", action="store_true", help="Отключить разделение слипшихся частиц")
    args = parser.parse_args()

    fixed_px_mm = None
    if args.scale_mm is not None:
        fixed_px_mm = args.scale_mm
    elif args.scale is not None:
        fixed_px_mm = args.scale * 1000.0

    paths = collect_images(args.input_dir, args.image)
    all_diams: List[np.ndarray] = []
    rows: List[Dict[str, object]] = []

    print(f"Найдено фото: {len(paths)}")
    for p in paths:
        ov_path = args.overlays_dir / f"{p.stem}_разметка.png" if args.overlays_dir else None
        arr, row = analyze_photo(p, fixed_px_mm, ov_path, use_watershed=not args.no_watershed)
        rows.append(row)
        if len(arr) > 0:
            all_diams.append(arr)

    merged = np.concatenate(all_diams) if all_diams else np.array([], dtype=float)
    total_row = compute_stats_row(merged, f"Итого ({len(paths)} фото)", None)
    rows.append(total_row)

    df_sum = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(args.output_csv, index=False)

    if len(merged) > 0 and args.figures_dir is not None:
        save_particle_plots(merged, args.figures_dir)

    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
