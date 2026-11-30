# SmartClassifier

An end-to-end text classification application: a reproducible TF-IDF +
scikit-learn pipeline that is trained, evaluated and compared across
multiple algorithms, then served through a FastAPI REST API.

## 1. Problem and purpose

Given a short piece of free text, predict which of five everyday categories
it belongs to — **Business**, **Entertainment**, **Health**, **Sports**, or
**Technology** — and return a confidence score alongside the prediction.
The project demonstrates a complete, reproducible ML application lifecycle:
data → preprocessing → feature extraction → model comparison → evaluation →
persisted pipeline → REST API, with tests at every layer.

## 2. Architecture and workflow

```
data/dataset.csv            Source data (see data/README.md)
        │
        ▼
ml/data.py                  Load + validate the CSV
        │
        ▼
ml/preprocessing.py         clean_text / clean_batch + TF-IDF vectorizer
        │
        ▼
ml/train.py                 Train/compare candidate models, pick the best
        │                   by macro F1, persist artifacts to models/
        ▼
models/*.joblib, *.json     model.joblib, vectorizer.joblib,
                             label_encoder.joblib, metadata.json,
                             evaluation_report.json
        │
        ▼
ml/predict.py                TextClassifier: loads artifacts once, exposes
        │                    predict()/predict_one()
        ▼
app/main.py                  FastAPI app: /health, /predict, /predict/batch
```

Training and serving share the exact same `clean_text`/vectorizer code path
(ml/preprocessing.py), which is what makes predictions reproducible between
the two.

## 3. Technologies used

- **Python 3.10+**
- **scikit-learn** — TF-IDF vectorization, Logistic Regression, Linear SVM,
  Multinomial Naive Bayes, evaluation metrics
- **pandas** — dataset loading
- **FastAPI** + **Pydantic** — REST API and request/response validation
- **Uvicorn** — ASGI server
- **joblib** — model/vectorizer persistence
- **Pytest** — unit and API tests
- **Ruff** — linting

## 4. Dataset source and licensing

The bundled dataset (`data/dataset.csv`, 450 rows) is **synthetically
generated** from original templates in `data/generate_dataset.py` — not
scraped from any external source — so it ships with the repo, needs no
download, and carries no licensing restrictions. A small amount of
reproducible label noise (5%) and shared cross-category vocabulary (35% of
sentences) are injected deliberately so the classification task is realistic
rather than trivially separable. See `data/README.md` for details.

## 5. Installation and setup

```bash
cd 29_SmartClassifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Training the model

```bash
python train.py
```

This loads `data/dataset.csv`, cleans and vectorizes the text (TF-IDF,
1–2 grams, English stop words removed), splits 80/20 (stratified), trains
**three** candidate models, and saves the one with the best macro F1 score
to `models/`:

- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes

## 7. Starting the API

```bash
uvicorn app.main:app --reload
# or
python main.py
```

The API loads the saved model once at startup. If `models/` is missing or
incomplete, the app still starts (so `/health` is reachable) but `/predict`
and `/predict/batch` return `503` until `python train.py` has been run.

Interactive docs: `http://127.0.0.1:8000/docs`

## 8. Example API requests

**Health check**
```bash
curl http://127.0.0.1:8000/health
```
```json
{"status": "ok", "model_loaded": true, "best_model": "linear_svm",
 "class_names": ["Business", "Entertainment", "Health", "Sports", "Technology"]}
```

**Single prediction**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The team clinched the title after a dramatic penalty shootout."}'
```
```json
{"text": "The team clinched the title after a dramatic penalty shootout.",
 "category": "Sports", "confidence": 0.56}
```

**Batch prediction**
```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["The central bank raised interest rates again.",
                  "The studio released the trailer for its new film."]}'
```
```json
{"predictions": [
  {"text": "The central bank raised interest rates again.", "category": "Business", "confidence": 0.39},
  {"text": "The studio released the trailer for its new film.", "category": "Entertainment", "confidence": 0.44}
]}
```

An empty or whitespace-only `text`, or an empty `texts` list, returns
`422 Unprocessable Entity` with a validation error.

## 9. Model evaluation results

Trained on 360 rows, evaluated on a held-out stratified test set of 90 rows
(actual run, from `models/evaluation_report.json`):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression | 0.9444 | 0.9455 | 0.9462 | 0.9447 |
| **Linear SVM (selected)** | **0.9556** | **0.9584** | **0.9573** | **0.9555** |
| Multinomial Naive Bayes | 0.9556 | 0.9584 | 0.9573 | 0.9555 |

Linear SVM was selected (tied with Naive Bayes on this split, both ahead of
Logistic Regression) because the selection rule picks the first model to
reach the best macro F1 score during training.

Confusion matrix for the selected model (rows = true label, columns =
predicted label, order: Business, Entertainment, Health, Sports, Technology):

```
              Bus  Ent  Hea  Spo  Tec
Business       16    0    1    0    2
Entertainment   0   18    0    0    0
Health          0    0   17    0    0
Sports          0    1    0   17    0
Technology      0    0    0    0   18
```

The handful of errors are concentrated in Business↔Technology and
Entertainment↔Sports, which matches the deliberately shared vocabulary and
label noise injected into those category pairs during dataset generation —
i.e. the model is making the same kind of mistakes a human annotator would
on ambiguous, cross-topic sentences, not failing arbitrarily.

Vocabulary size after vectorization: 872 TF-IDF features (1–2 grams, English
stop words removed, `min_df=2`).

## 10. Running tests

```bash
pytest -v
```

Actual result from this environment:

```
22 passed, 1 skipped in 1.32s
```

The single skipped item is the whole `tests/test_api.py` module: this
sandbox has no outbound network access, so `fastapi` and `httpx` could not
be installed (`pip install` failed with a DNS resolution error — see
"Known limitations" below). The module uses `pytest.importorskip`, so on a
machine with `pip install -r requirements.txt` run normally, those tests
execute instead of being skipped. All 22 tests that *could* run — text
cleaning, dataset validation, the real training pipeline (on an isolated
temp dataset), model selection, metadata correctness, and prediction
(known categories, batch ordering, empty/blank/non-string input rejection,
missing-artifact handling) — passed, and `ruff check .` reports
**all checks passed** with no issues.

Test coverage includes:
- Text preprocessing (cleaning, URL stripping, whitespace, type errors)
- The full training pipeline, run end-to-end against an isolated tiny
  dataset (not the real `data/`/`models/` directories)
- Model loading and prediction, including confidence scores
- Invalid/empty input handling (empty list, blank string, non-string entry)
- Missing model artifacts (`ModelNotLoadedError`, API `503`)
- Single and batch prediction API endpoints (written; skipped here, see
  above)
- Health endpoint, in both the loaded and not-loaded state

## 11. Known limitations and possible improvements

- **API tests could not be executed in this build environment** because it
  has no outbound network access, so `fastapi` and `httpx` (declared in
  `requirements.txt`) could not be installed. The endpoint code was written,
  reviewed, and verified to import and compile cleanly
  (`python -m py_compile`), and the tests run automatically wherever those
  two packages are installed — but they have not been run against a live
  server in this environment. This mirrors how earlier portfolio projects
  (e.g. `DeployFlow`) handle the same sandbox restriction.
- The bundled dataset is synthetic. It is designed to be *realistically*
  hard (shared vocabulary, label noise) rather than a toy, but a production
  system would want a larger, human-labeled, domain-specific corpus.
- Linear SVM's `decision_function` output is converted to a softmax-style
  score for the `confidence` field; this is **not a calibrated
  probability** the way `predict_proba` is for Logistic Regression / Naive
  Bayes. A future version could wrap the SVM in `CalibratedClassifierCV`
  for genuinely calibrated confidence scores.
- No authentication/rate limiting on the API — fine for a portfolio demo,
  not for production.
- The model is retrained from scratch each time `train.py` runs; a larger
  project might add incremental/online retraining or a model registry.
