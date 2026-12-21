

# Инструкция по сборке отчёта (`report/`)

## 1. Состав каталога

* `report/report.pdf` — готовый итоговый отчёт в формате PDF (открывается без предварительной сборки).
* `report/main.tex` — главный исходный файл отчёта в формате LaTeX.
* `report/references.bib` — библиографическая база использованных источников (BibTeX).
* `report/figures/setup_scheme.png` — схематическое изображение экспериментальной установки и геометрии макета ЦН-15.

Остальные иллюстрации (`fig1`–`fig7` и контрольные маски разметки частиц) подключаются из `../analysis/figures/` и `../data/processed/разметка_фото/` по относительным путям без дублирования файлов.

## 2. Требования к среде LaTeX

* Дистрибутив TeX Live 2022+ (или MiKTeX / Overleaf) с установленной поддержкой кириллицы (`texlive-lang-cyrillic`, кодировка `T2A`, пакет `babel` с опцией `russian`).
* Используемые стандартные пакеты: `fontenc`, `inputenc`, `babel`, `geometry`, `setspace`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `array`, `longtable`, `float`, `caption`, `subcaption`, `hyperref`, `xcolor`, `enumitem`.

## 3. Последовательность сборки

Выполнить команды из каталога `report/`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Или с помощью `latexmk`:

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

После сборки переименуйте `main.pdf` в `report.pdf` (или задайте `-jobname=report`).
