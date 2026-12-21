"""Определение масштаба (px/мм и px/мкм) по миллиметровке или эталонному отрезку."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path: Path) -> np.ndarray:
    """Читает картинку, даже если в пути есть русские буквы."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не получилось открыть файл: {path}")
    return img


def detect_grid_px_per_mm(
    img_bgr: np.ndarray,
    min_px: int = 10,
    max_px: int = 260,
) -> float | None:
    """Ищет шаг сетки миллиметровки (1 мм) по краям кадра через автокорреляцию."""
    b = img_bgr[:, :, 0].astype(np.float32)
    h, w = b.shape
    strips = [
        (b[: max(h // 7, 60), :], 0),
        (b[-max(h // 7, 60) :, :], 0),
        (b[:, : max(w // 7, 60)], 1),
        (b[:, -max(w // 7, 60) :], 1),
    ]
    vals = []
    for strip, axis in strips:
        p85 = float(np.percentile(strip, 85))
        thr = max(p85 - 55.0, 90.0)
        if float(np.mean(strip > thr)) < 0.55:
            continue
        med_val = float(np.median(strip[strip > thr]))
        clean = np.where(strip > thr, strip, med_val)
        prof = clean.mean(axis=axis)
        prof = prof - np.mean(prof)
        ac = np.correlate(prof, prof, mode="full")[len(prof) - 1 :]
        ac = ac / (ac[0] + 1e-9)
        hi = min(max_px, len(ac) // 3)
        if hi <= min_px + 2:
            continue
        peaks = [
            (lag, float(ac[lag]))
            for lag in range(min_px, hi)
            if ac[lag] > ac[lag - 1] and ac[lag] > ac[lag + 1] and ac[lag] > 0.15
        ]
        if not peaks:
            continue
        max_ac = max(p[1] for p in peaks)
        lag1 = next(p[0] for p in peaks if p[1] >= 0.45 * max_ac)
        refined = float(lag1)
        lag5 = 5 * lag1
        if lag5 + 6 < len(ac):
            win = ac[lag5 - 6 : lag5 + 7]
            best5 = (lag5 - 6) + int(np.argmax(win))
            if ac[best5] > 0.25:
                refined = best5 / 5.0
        vals.append(refined)
    return float(np.median(vals)) if vals else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Калибровка масштаба по фото")
    parser.add_argument("--image", required=True, help="Путь к фото")
    parser.add_argument("--pixels", type=float, default=None, help="Длина отрезка в пикселях")
    parser.add_argument("--known-mm", type=float, default=None, help="Реальная длина отрезка в мм")
    args = parser.parse_args()

    img = imread_unicode(Path(args.image))
    h, w = img.shape[:2]
    print(f"Файл: {args.image} ({w}x{h} px)")

    if args.pixels is not None and args.known_mm is not None:
        if args.pixels <= 0 or args.known_mm <= 0:
            raise ValueError("Параметры --pixels и --known-mm должны быть > 0.")
        px_mm = args.pixels / args.known_mm
        print(f"По отрезку: {px_mm:.2f} px/мм ({px_mm / 1000.0:.5f} px/мкм)")
        print(f"Поле кадра: {w / px_mm:.1f} x {h / px_mm:.1f} мм")
        return

    px_mm = detect_grid_px_per_mm(img)
    if px_mm is None:
        print("Сетку миллиметровки автоматически найти не удалось. Задайте --pixels и --known-mm вручную.")
        return
    print(f"Автооценка по миллиметровке (шаг 1 мм): {px_mm:.2f} px/мм ({px_mm / 1000.0:.5f} px/мкм)")
    print(f"Поле кадра: {w / px_mm:.1f} x {h / px_mm:.1f} мм")


if __name__ == "__main__":
    main()
