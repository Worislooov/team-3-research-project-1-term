# Программное обеспечение и скрипты обработки (`software/`)

Все программы написаны на **Python 3.10+** и используют относительные пути от корня репозитория.

## Назначение компонентов

| Компонент | Назначение | Входные файлы | Выходные файлы |
| --- | --- | --- | --- |
| `software/src/particle_analyzer/find_scale.py` | Автоматическое определение масштаба (`px/мм`) по шагу сетки миллиметровой бумаги (1 мм) через автокорреляцию синего канала либо по эталонному отрезку | Фотографии `media/photos/*.jpg` | Вывод масштаба в консоль / передача в `main.py` |
| `software/src/particle_analyzer/main.py` | Пакетный гранулометрический анализатор: выравнивание фона в пространстве Lab, сегментация, разделение слипшихся частиц методом `watershed`, расчёт счётных и массовых (d³) квантилей | `media/photos/*.jpg` | `data/processed/частицы_сводка.csv`, `data/processed/разметка_фото/*_разметка.png`, `analysis/figures/fig6_particles_hist.png`, `fig7_particles_cdf.png` |
| `software/src/cyclone_calc.py` | Модуль расчётных формул модели ЦН-15 (НИИОГаз): скорости, потери давления, баланс давлений с вентилятором (`brentq`), диаметр отсечки d_50, критерии Stk, Re, Ar | Параметры модели в коде | Библиотечные функции / сводка режимов в консоль |
| `software/src/analyze_data.py` | Полный пайплайн обработки эксперимента: расчёт КПД, перенос погрешности весов, подгонка сигмоида Хилла (`curve_fit`), 95% ДИ (дельта-метод), контрольные корреляции, генерация Excel с формулами и графиков | `data/raw/data.xlsx`, `data/processed/частицы_сводка.csv` | `data/processed/прогоны.csv`, `сводка_по_диаметрам.csv`, `корреляции.csv`, `analysis/spreadsheets/cyclone_calculations.xlsx`, `analysis/figures/fig1_*.png`–`fig5_*.png` |
| `software/notebooks/hypothesis_inlet_size.ipynb` | Интерактивный Jupyter-блокнот проверки гипотезы и визуализации | `data/raw/data.xlsx`, `data/processed/частицы_сводка.csv` | Вывод таблиц и графиков в ячейках |

## Установка зависимостей

Из корня репозитория:

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Список зависимостей зафиксирован в корневом `requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`, `opencv-python`, `scikit-image`, `openpyxl`, `jupyter`).

## Команды запуска

Все команды выполняются из **корневого каталога репозитория**:

```bash
# 1. Анализ размеров частиц по фото
python software/src/particle_analyzer/main.py

# 2. Консольная проверка расчётных режимов циклона (80 Па и 50 Па)
python software/src/cyclone_calc.py

# 3. Полная обработка опытов, генерация CSV, Excel и графиков
python software/src/analyze_data.py

# 4. Запуск интерактивного блокнота (опционально)
jupyter notebook software/notebooks/hypothesis_inlet_size.ipynb
```

Для `software/src/particle_analyzer/main.py` также поддерживаются флаги `--input-dir`, `--image`, `--scale-mm`, `--no-watershed`.
