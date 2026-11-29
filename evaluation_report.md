# Model Evidence & Error Analysis Report

## 1. Why We Trained on `final_team` Instead of `team_label`
Audit of `train.csv` + `resolution_log.csv` (10,822 requests, `2025-04-01` to `2026-06-30`) showed:
- `train.csv`'s `team_label` equals `resolution_log.csv`'s `first_team` on **100.00%** of rows — it is the **old vendor bot's initial assignment**, not ground truth.
- Against `final_team` (normalized for the Jan 15, 2026 renames: `Installations` -> `Installs & Demo`, `Consumables` -> `Filters & Consumables`), the old bot achieved only **77.17%** accuracy overall (and **74.15%** in June 2026).
- Training on `team_label` would replicate the bot's mistakes. We trained exclusively on `final_team`.

---

## 2. Validation Results (Old Bot vs. New Calibrated Ensemble)

**Model architecture:** Soft-voting calibrated ensemble (`0.5 * LogisticRegression(C=1.0)` + `0.5 * CalibratedClassifierCV(LinearSVC(C=0.25), cv=5)`) over:
- Word n-grams `(1, 2)` TF-IDF on cleaned text + structured product/warranty/channel tokens
- Character n-grams `(3, 5)` TF-IDF on cleaned text (robust to typos/transliteration)
- One-hot encoded `channel`, `product_family`, `warranty_status`
- Policy-aware numeric features (`text_len`, `word_count`, incidental-payment regex, explicit-billing regex, vague-callback regex)

| Evaluation Split | Sample Size | Old Bot Acc | New Model Overall Acc (Forced 7-Class) | New Model Macro-F1 | Confident Tier (`conf >= 0.50`) Coverage | Confident Tier Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **Q2 2026 Chronological Holdout** (`2026-04-01` to `2026-06-30`) | 2,135 | 76.67% | **84.64%** (+7.97 pp) | **0.8473** | **85.15%** (1,818 / 2,135) | **95.05%** |
| **5-Fold Stratified CV** (`2025-04-01` to `2026-06-30`, secondary) | 10,822 | 77.17% | **84.55%** (+7.38 pp) | **0.8462** | **84.87%** (9,185 / 10,822) | **95.80%** |
| **Unlabelled Test Set** (`2026-07-01` to `2026-09-30`) | 2,178 | — | — | — | **85.12%** (1,854 / 2,178) | — |

> **Confidence score note:** Averaging `LogisticRegression` and `CalibratedClassifierCV(LinearSVC)` produces a practical **model confidence score** (not a mathematically guaranteed calibrated probability). The chronological Q2 2026 holdout is the primary generalisation benchmark; 5-fold CV is supplementary because random folds mix dates. Post-clarification accuracy after a customer answers the clarifying question has **not** yet been measured in live A/B testing.

### Confidence Threshold Sensitivity (Q2 2026 Holdout, n = 2,135)

| Confidence Threshold | Coverage | Routed Count | Accuracy |
|---:|---:|---:|---:|
| `>= 0.40` | 87.40% | 1,866 / 2,135 | 93.68% |
| `>= 0.50` (selected) | 85.15% | 1,818 / 2,135 | 95.05% |
| `>= 0.60` | 82.39% | 1,759 / 2,135 | 96.13% |
| `>= 0.70` | 80.80% | 1,725 / 2,135 | 96.75% |

### Incidental Payment Fix (Ops Policy §3)
- Across the full 10,822-row history, 626 requests contained incidental payment phrases (`paid by`, `paid via`, `already paid`, etc.); the old bot sent **83.87%** of them to `Billing`, even though only **1 of 626** belonged to `Billing`.
- On the 127 incidental-payment requests in the 3-month time holdout:
  - Old Bot Accuracy: **3.94%**
  - New Model Accuracy: **85.04%** (+81.10 pp)

---

## 3. Per-Team Performance (Time-Based Holdout, n = 2,135)

| Team | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Installs & Demo | 0.8701 | 0.8349 | 0.8521 | 321 |
| Repairs | 0.7806 | 0.9217 | 0.8453 | 498 |
| Filters & Consumables | 0.9053 | 0.8309 | 0.8665 | 207 |
| Billing | 0.8775 | 0.8706 | 0.8740 | 255 |
| Returns & Replacement | 0.8608 | 0.8160 | 0.8378 | 326 |
| Warranty Claims | 0.8413 | 0.8185 | 0.8297 | 259 |
| Product Advice | 0.8851 | 0.7732 | 0.8254 | 269 |
| **Macro Avg** | **0.8601** | **0.8380** | **0.8473** | **2,135** |

### Q2 2026 Holdout Confusion Matrix (rows = actual `final_team`, cols = predicted)

| Actual \ Predicted | Installs & Demo | Repairs | Filters & Consumables | Billing | Returns & Replacement | Warranty Claims | Product Advice |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Installs & Demo** | **268** | 26 | 4 | 3 | 9 | 6 | 5 |
| **Repairs** | 7 | **459** | 1 | 7 | 12 | 7 | 5 |
| **Filters & Consumables** | 7 | 14 | **172** | 1 | 4 | 4 | 5 |
| **Billing** | 6 | 15 | 4 | **222** | 1 | 3 | 4 |
| **Returns & Replacement** | 5 | 30 | 3 | 8 | **266** | 10 | 4 |
| **Warranty Claims** | 7 | 16 | 2 | 7 | 11 | **212** | 4 |
| **Product Advice** | 8 | 28 | 4 | 5 | 6 | 10 | **208** |

---

## 4. Error Analysis: How Often It Fails & Why

Overall forced 7-class error rate on the holdout is **15.36%** (328 / 2,135). Those errors fall into three distinct buckets:

1. **Underspecified / Vague Callback Requests (~14.85% of all tickets, `conf < 0.50`):**
   - Examples: `"sir please call back regarding product reg no SR36609"`, `"namaste, need help with my purifier thanks"`, `"someone contact me about induction cooktop thanks"`.
   - When forced to pick 1 of 7 teams without context, accuracy on these 317 holdout tickets is **24.92%**.
   - **Mitigation in the live service:** When `confidence < 0.50`, the API flags `needs_clarification: true` and returns a single clarifying question for the customer/intake UI instead of blindly routing.
2. **Repairs Default Gravity (on remaining ~4.95% errors in the confident tier):**
   - `Repairs` is the largest team (23.4% of true volume), so ambiguous complaints (`"issue with mixer grinder order KO2603933"`, `"complaint about air fryer"`) default toward `Repairs` (precision 78.06%, recall 92.17%).
3. **Multi-Intent & Boundary Cases:**
   - Tickets combining two intents (e.g., `"need warranty certificate mixer grinder, box was open, mixer grinder scratched"`) sit between `Warranty Claims` and `Returns & Replacement`.
   - Occasional label noise / unrecorded call-context shifts (e.g., customer initially asked a `Product Advice` question in text, then resolved a `Billing` issue on the call).

---

## 5. Financial Impact (Ops Policy §4)
- **Observed Transfer Evidence (`resolution_log.csv`):**
  - Across all 14.95 months (`n = 10,822`), observed transfers = **3,902** × Rs 305 = **Rs 11,90,110** (**Rs 9.55 lakh/year**).
  - In Q2 2026, **94.18%** of misrouted tickets (`first_team != final_team`) had `transfers > 0` (averaging **1.418** transfers/ticket), compared to **3.97%** (`avg 0.040`) for correctly routed tickets.
- **Observed vs. Estimated Annualised Old-Bot Cost:**
  - **Directly supported by data:** **Rs 12.75 lakh/year** (**Rs 9.55 lakh/year** observed transfers + **Rs 3.20 lakh/year** vendor licence).
  - **Ops Policy §4 extra-contact estimate (unverified assumption):** Up to **Rs 5.16 lakh/year** (`2,471` misrouted tickets × Rs 260 over 14.95 months = Rs 6,42,460), assuming each misroute triggers 1 extra contact (`resolution_log.csv` records `transfers`, not `extra_contact_count`).
- **Projected New Model Impact (conditional on pilot validation):**
  - **Eliminates Rs 3.20 lakh/year** vendor bot licence once switched off (no paid third-party AI/API fees; local hosting/maintenance only).
  - **Forced 100% auto-routing (84.64% acc):** cuts misroutes by ~33%, projecting **~Rs 3.1 lakh/year** in transfer savings alone (**~Rs 6.3 lakh/year** combined with the licence, or **~Rs 8.0 lakh/year** including the policy extra-contact estimate).
  - **Confidence-gated routing (85.15% auto-routed at 95.05% acc + 14.85% flagged for clarification):** designed to reduce blind guessing on vague requests; actual post-clarification transfer and extra-contact savings should be measured directly during the 1-week shadow pilot.

---

## 6. Clean-Environment Verification (Fresh `.venv` Smoke Test)
Verified clean-machine reproducibility in an isolated Python 3.12 virtual environment (`.venv`) installed from `requirements.txt`:
- `pip check`: **0 broken requirements** (resolving the global NumPy/SciPy mismatch).
- `uvicorn` startup + `GET /health`: `status: "ok"`, `model_loaded: true`, `paid_api_required: false`, `confidence_threshold: 0.50`.
- `GET /teams`: returned all 7 current Kestrel teams.
- `POST /route` (`CLEAN-ENV-001`, leaking water purifier + noisy motor + incidental UPI payment): routed to **`Repairs`** (`confidence: 0.9663`, `needs_clarification: false`), with Ops Policy §3 explanation identifying the UPI mention as incidental rather than Billing. *(Functional smoke test; not an independent accuracy estimate.)*

