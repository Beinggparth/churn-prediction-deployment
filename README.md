# Churn Prediction: Lab to Production

An end-to-end ML deployment: a trained scikit-learn pipeline served by a **FastAPI** backend, a **Streamlit** frontend, packaged with **Docker**, and deployable to **Render** (or Railway / Cloud Run).

> **Honest scope note:** the bundled model is trained on **synthetic data** to demonstrate the deployment pipeline. Its metrics say nothing about real-world churn. See [Swapping in your own model](#swapping-in-your-own-model).

**Live API:** `https://churn-api-g4mb.onrender.com` &nbsp;|&nbsp; **Live UI:** `https://churn-ui-n3yo.onrender.com` &nbsp;|&nbsp; **Demo video:** `https://youtu.be/aqVdQ_vcEGs`

## Architecture

```
Streamlit UI  --HTTP/JSON-->  FastAPI (/predict)  -->  ChurnModel  -->  sklearn Pipeline (scaler + model)
 frontend/                      app/main.py            app/predictor.py      model/*.joblib + metadata.json
```

## Repository layout

```
app/                FastAPI service (main.py, schemas.py, predictor.py, config.py)
model/              churn_pipeline.joblib + model_metadata.json (provenance, metrics, checksum)
frontend/           streamlit_app.py
scripts/            train_model.py (builds the artifact), smoke_test.py (checks a live URL)
tests/              pytest suite (API + predictor)
Dockerfile          API image          (Dockerfile.ui = Streamlit image)
docker-compose.yml  Run API + UI together with one command
Makefile            Shortcuts: make setup | test | api | ui | smoke | up
docs/               postman_collection.json, SUBMISSION_CHECKLIST.md
render.yaml         One-click Render blueprint (API + UI)
.github/workflows/  CI: tests + Docker build + container smoke test
requirements*.txt   runtime (API) / UI / dev
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/train_model.py                              # creates model/ (re-run if your scikit-learn version differs)

uvicorn app.main:app --reload --port 8000                  # terminal 1: API  -> http://localhost:8000/docs
streamlit run frontend/streamlit_app.py                    # terminal 2: UI   -> http://localhost:8501
```
The UI reads the backend address from `API_BASE_URL` (default `http://localhost:8000`).

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness. Always `200 {"status":"ok"}` if the process is up |
| GET | `/ready` | Readiness. `200` when the model is loaded, otherwise `503` |
| GET | `/model-info` | Model version, training date, features, metrics, artifact SHA-256 |
| POST | `/predict` | Returns churn probability for one customer |

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"tenure_months": 12, "monthly_charges_usd": 70}'
```
```json
{"churn_probability": 0.2505, "prediction": 1, "risk_level": "medium", "model_version": "1.0.0"}
```

**Input contract** (enforced by Pydantic, strict types):

| Field | Type | Range |
|---|---|---|
| `tenure_months` | integer | 0 to 120 |
| `monthly_charges_usd` | number | 0 to 500 |

**Error responses:** `422` invalid payload (missing/extra keys, strings, bools, null, NaN/Infinity, out of range, malformed JSON), `413` body over 1 KB, `411` missing Content-Length, `503` model not loaded, `500` unexpected error. Error bodies list field names and reasons but never echo the submitted values.

`risk_level`: `low` = below the model's decision threshold, `medium` = flagged but under 50%, `high` = 50% or more.

## Tests

```bash
python -m pytest -v
```
Covers valid requests, boundary values, missing keys, extra keys, strings, bools, nulls, `NaN`/`Infinity`, malformed JSON, oversized bodies, wrong HTTP method, model-not-loaded (503), unexpected-error handling (500), no input echo in errors, and artifact tamper detection.

For a running server (local or deployed): `python scripts/smoke_test.py https://your-api-url`.
Import `docs/postman_collection.json` into Postman and set the `base_url` variable for the demo video.

## Docker

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
python scripts/smoke_test.py http://localhost:8000
```
**Whole stack in one command:** `docker compose up --build`, then open http://localhost:8501 (UI) and http://localhost:8000/docs (API).

The API image runs as a non-root user, honours the `$PORT` variable that cloud hosts inject, and has a built-in health check. It **re-trains the model during build** so the pickled artifact always matches the scikit-learn version installed in the image.

## Deploy (Render)

1. Push this repo to GitHub.
2. Render dashboard: **New + > Blueprint**, select the repo. `render.yaml` creates two services: `churn-api` (Docker) and `churn-ui` (Streamlit).
3. After `churn-api` is live, open `churn-ui` > Environment and set `API_BASE_URL` to the API's public URL (no trailing path, e.g. `https://churn-api.onrender.com`). Redeploy the UI.
4. Verify: `python scripts/smoke_test.py https://churn-api.onrender.com`, then paste both URLs at the top of this README.

Free-tier services sleep when idle; the first request can take 30 to 60 seconds. Open the URL once before your demo. `autoDeploy: true` plus the GitHub Actions workflow gives you CI/CD: every push to `main` is tested and redeployed.

Railway / Cloud Run: deploy the same `Dockerfile`; both set `$PORT` automatically.

## Operational features

- **Input validation:** strict Pydantic schema, unknown fields forbidden, ranges enforced twice (schema and predictor).
- **Size limit:** requests over `MAX_BODY_BYTES` (default 1024) get `413`.
- **Logging:** one line per request (id, method, path, status, latency). Payload values are never logged.
- **Model provenance:** `model_metadata.json` records version, training time, library versions, data source, metrics, threshold and SHA-256.
- **Integrity check:** the API refuses to load a model whose checksum does not match the metadata (joblib/pickle can run code on load, so only load files you trust).
- **Probes:** `/health` (liveness) and `/ready` (readiness).

Configuration (environment variables): `MODEL_PATH`, `METADATA_PATH`, `MAX_BODY_BYTES`, `LOG_LEVEL`, and `API_BASE_URL` (UI only).

## Model provenance

| | |
|---|---|
| Model | StandardScaler + LogisticRegression in one sklearn Pipeline |
| Features (in order) | `tenure_months`, `monthly_charges_usd` |
| Data | Synthetic, 5,000 rows, seed 42; tenure 0 to 72, charges around 65 (SD 25) |
| Split | 60/20/20 train/validation/test, stratified |
| Threshold | Chosen on the validation set to maximise F1 (churn is the minority class) |
| Metrics | See `GET /model-info` or `model/model_metadata.json` |
| Limits | Inputs outside the training range (tenure above 72, charges above about 150) are extrapolation |

## Swapping in your own model

To deploy your own churn model from the earlier project:

1. Save the **fitted preprocessing and model together** as one Pipeline (`joblib.dump(pipeline, "model/churn_pipeline.joblib")`). A bare model without its scaler gives wrong predictions.
2. Update `model/model_metadata.json`: `features` in training order, `threshold`, `metrics`, `training_data`, `framework` versions, and the file's `sha256` (`sha256sum model/churn_pipeline.joblib`).
3. Update `app/schemas.py` and `ChurnModel.predict` if your features differ, and the `INPUT_LIMITS` ranges.
4. Delete the `RUN python scripts/train_model.py` line in the `Dockerfile` and pin your exact `scikit-learn` version in `requirements.txt`.
5. Run `python -m pytest`.

## Demo video checklist

1. Postman: `/health`, `/predict` (valid), then a string value, an out-of-range value and an extra key (each returns 422).
2. Browser: the Streamlit UI, a successful prediction, then a stopped API to show the error message.
3. Show the public URL working, and `/docs`.
