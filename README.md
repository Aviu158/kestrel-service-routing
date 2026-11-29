# Kestrel Home — Service-Request Routing

Automated service-request router for Kestrel Home Appliances. Designed to replace the Rs 3.2 lakh/year vendor routing bot (pending a 1-week shadow pilot) using a local ensemble (`LogisticRegression` + `CalibratedClassifierCV(LinearSVC)`) trained on verified resolution outcomes (`final_team` from `resolution_log.csv`) rather than the old bot's initial queue (`team_label`), with no paid third-party AI/API key required.

## Key Results
- **Old vendor bot accuracy:** 77.17% overall across 15 months (`2025-04-01` to `2026-06-30`, `n = 10,822`; 76.67% on Apr–Jun 2026; 74.15% in June 2026).
- **New model (confident tier, `confidence >= 0.50`, 85.15% of Q2 holdout):** **95.05% accuracy** on Q2 2026 chronological holdout (**95.80%** at **84.87% coverage** on supplementary 5-fold CV).
- **New model (forced 7-class on all tickets including vague callbacks):** **84.64% accuracy** (+7.97 pp rounded / +7.96 pp unrounded over old bot) on Q2 holdout; **84.55%** on 5-fold CV.
- **Incidental payment fix (Ops Policy §3, Q2 2026 subset `n = 127`):** Accuracy on tickets mentioning `"paid by"` / `"already paid"` improved from **3.94%** (old bot) to **85.04%**.
- **Low-confidence tickets (`< 0.50`, ~14.9% of volume):** The live API flags `needs_clarification: true` with a clarifying question; for batch scoring, `predictions.csv` still assigns one of the 7 team labels to every test row.

---

## Quick Start (Clean Machine, No Paid API Key Required)

```bash
# 1. Create and activate a virtual environment (Python 3.10+)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the web service & UI
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser to use the interactive routing screen, or visit **http://127.0.0.1:8000/docs** for the interactive OpenAPI docs.

> **Note:** No OpenAI/Anthropic/Gemini API key is needed. The pre-trained `model_bundle.joblib` is included so the service starts immediately without needing raw training data. If `model_bundle.joblib` is removed, the API starts and returns a polite `503` message instructing you to run `python train_and_predict.py`.

---

## API Endpoints

- `GET /` — Single-page web UI that calls `POST /route`
- `GET /health` — Service & model status (`paid_api_required: false`)
- `GET /teams` — List of the 7 current Kestrel teams
- `POST /route` — Route a single service request and return plain-English reasons

Example `POST /route` request:
```bash
curl -X POST http://127.0.0.1:8000/route \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "SR-TEST-01",
    "channel": "whatsapp",
    "product_family": "Water Purifier",
    "warranty_status": "out_of_warranty",
    "request_text": "water purifier leaking from bottom pipe, already paid technician visit fee via upi"
  }'
```

---

## Retraining & Regenerating `predictions.csv`
If you have the internal dataset files (`train.csv`, `resolution_log.csv`, `test_unlabelled.csv`, `sample_submission.csv`) in the working directory:
```bash
python eda.py                 # Audit data quality, UTC->IST fix, old bot errors, team workload
python train_and_predict.py   # Evaluate time holdout + 5-fold CV, save model_bundle.joblib & predictions.csv
```
Per Ops Policy §10, raw customer/operational files are excluded via `.gitignore` and must not be committed to a public repository.

---

## Repository Contents
- `predictions.csv` — Final routed predictions for all 2,178 rows of `test_unlabelled.csv`
- `memo.md` — One-page non-technical executive memo for Ritu Deshpande
- `evaluation_report.md` — Validation metrics, confusion matrix, error analysis, and rupee savings
- `app.py` & `static/index.html` — FastAPI service (`POST /route`) + single-page web UI
- `routing_utils.py` — Shared text cleaning, policy regex flags, and plain-English explanation generator
- `train_and_predict.py` — Training, time-holdout + 5-fold CV evaluation, and `predictions.csv` generation
- `eda.py` — Data audit & cost analysis script
- `model_bundle.joblib` — Trained local model artifact
- `requirements.txt` — Python dependencies

