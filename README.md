# Ранжирование — решение (NDCG@10 = 0.28670058)

Финальный сабмит на Stepik: **0.28670058** (10 466 выдач). Бленд `0.6 * LightGBM + 0.4 * CatBoost`, внутри каждого `search_id` — `zscore`. На локальной валидации по `day=4` это дало `0.295967`. Пробовал крутить пост-обработку (`clip`, `tanh`, `pctr` в `06_eval_postproc.py`), но стабильного прироста не было, в прод не брал.

## Что где лежит
- `ranking/src/ranking/` — фичи, сплит по дням, метрика, сборка сабмита
- `ranking/scripts/02_validate.py` — LightGBM (обучение + валидация)
- `ranking/scripts/04_train_catboost.py` — CatBoost
- `ranking/scripts/05_blend_submission.py` — бленд и выгрузка предсказаний
- `ranking/scripts/03_make_submission.py`, `ranking/pack_submission.py` — выравнивание и нарезка топ-10 под формат Stepik
- `ranking/outputs/metrics/` — json-ы с метриками по `day=4`

## Как запускать
Зависимости — `ranking/requirements.txt` или `ranking/pyproject.toml`. Сырые файлы (`train.csv.gz`, `test.csv.gz`, `sample_submission.csv`) кладутся в `ranking/data/raw/`.

python ranking/scripts/02_validate.py
python ranking/scripts/04_train_catboost.py
python ranking/scripts/05_blend_submission.py --norm zscore --weight-cb 0.40 --make-submission
python ranking/pack_submission.py ranking/outputs/submission.csv --candidates ranking/data/raw/test.csv.gz --output ranking/outputs/submission-top10.txt

Сам `submission-top10.txt` залит на предыдущем шаге на Stepik.
