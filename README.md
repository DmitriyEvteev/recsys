# Рекомендательные системы

**Студент** — Евтеев Дмитрий Дмитриевич

| Задание | Папка | Описание |
|---|---|---|
| ДЗ 1 | [`hw1/`](hw1/) | пять моделей (ItemKNN, iALS, EASE, FM, iALS с кастомным таргетом) на Yambda-50M; данные - [`hw1/DATA.md`](hw1/DATA.md), эксперименты - [`hw1/experiments.ipynb`](hw1/experiments.ipynb) |
| ДЗ 2 | [`hw2/`](hw2/) | Рекомендации статей Дзена. Граф и текстовые i2i-списки, фильтр релевантности, PairLogit и персональный бустинг. [Данные](hw2/DATA.md) · [Эксперименты и результаты](hw2/experiments.ipynb) |

## Запуск ДЗ 1

```bash
cd hw1
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace experiments.ipynb
```

## Запуск ДЗ 2

Скачайте архив по [инструкции](hw2/DATA.md) и положите его в `hw2/data/zen_dataset.tar.gz`.

```bash
cd hw2
python -m pip install -r requirements.txt
python -m unittest -v
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 experiments.ipynb
```
