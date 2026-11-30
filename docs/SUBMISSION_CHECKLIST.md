# Submission checklist

## Code (done in this repo; verify on your machine)
- [ ] `python -m pytest -v` passes
- [ ] `docker build -t churn-api .` succeeds and `python scripts/smoke_test.py http://localhost:8000` passes against the container
- [ ] `docker compose up --build` shows the UI at :8501 talking to the API
- [ ] Repo contains `/model`, `/app/main.py`, `Dockerfile`, `requirements.txt`, `README.md`

## Model (your decision)
- [ ] Decided: keep the synthetic demo model, OR swapped in your own trained model (README, "Swapping in your own model")
- [ ] `model/model_metadata.json` checksum matches the artifact (tests catch this)
- [ ] README provenance table matches reality (data source, metrics)

## Deployment
- [ ] Repo pushed to GitHub (public, or shared with the instructor)
- [ ] API live on Render/Railway/Cloud Run; `python scripts/smoke_test.py <API URL>` passes
- [ ] UI live; `API_BASE_URL` set to the API URL
- [ ] Both URLs pasted at the top of the README
- [ ] Opened the URLs shortly before submitting (free tiers sleep)

## Demo video (screen recording)
- [ ] Postman: `/health`, valid `/predict`, and 3 error cases (string, out of range, extra key)
- [ ] Browser: Streamlit prediction, then the error state with the API stopped
- [ ] Shows the public URL, `/docs`, and a passing test run
- [ ] Link added to the README

## Write-up talking points (be upfront about limits)
- Why pipeline-as-one-artifact (scaler can't drift from model)
- Why the threshold is not 0.5 (minority class, chosen on validation)
- Known limits: synthetic data, 2 features, no auth or rate limiting, free-tier cold starts
