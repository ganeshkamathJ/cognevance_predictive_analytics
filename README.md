# Telco Customer Churn

A local predictive analytics project for evaluating and demonstrating a retention-review queue. It uses the [IBM Telco Customer Churn sample](data/README.md): **7,043 accounts × 21 columns**, including 1,869 churn labels (26.5%). IBM describes the business as fictional. The model estimates resemblance to observed churn cases; it is not validated as a forecast of future customer behavior.

## Reproduce the project

Use Python 3.13 from the project root. Set up an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data --download
python -m src.train
```

On macOS/Linux use `source .venv/bin/activate`. The download verifies the pinned CSV digest. Training rebuilds `models/best_model.joblib` and updates the model metadata, metrics and charts. The raw file and joblib are deliberately excluded from Git. A trained local joblib bundle is present in the submission workspace; load only artifacts you trust.

**Architecture:** IBM CSV → schema checks and stratified splits → scikit-learn preprocessing and classifier → local joblib bundle → shared inference in FastAPI and Streamlit. The API loads once per worker; Streamlit calls the inference code directly and also reads the historical CSV and saved evaluation evidence.

## What was measured

The seed-42 fit/calibration/policy/test partitions contain 4,225 / 704 / 705 / 1,409 rows. The [EDA notebook](notebooks/01_exploratory_data_analysis.ipynb) uses only fit data. IDs and targets are excluded from model inputs. The 11 blank totals in the full sample all occur at zero tenure; these become zero. Other missing numeric values use a fold median; missing categories use a fold mode. Scaling and one-hot encoding are also fitted inside each CV fold. Unseen string categories use an all-zero encoding for that field, and are not guaranteed to yield reliable scores.

| Candidate | Five-fold mean AP | AP fold SD | Mean ROC-AUC | Mean Brier ↓ |
|---|---:|---:|---:|---:|
| Prior baseline | .2653 | .0005 | .5000 | .1949 |
| Logistic regression | .6665 | .0247 | .8481 | .1346 |
| Logistic regression + engineered | .6663 | .0236 | .8481 | .1346 |
| Random forest | .6708 | .0092 | .8475 | .1343 |
| Random forest + engineered | .6712 | .0073 | .8485 | .1342 |

The forest with add-on count and monthly charge gap had the highest mean average precision (AP). The forest’s gain was about .0004, and logistic regression did not improve: **the incremental value of feature engineering is inconclusive**. Sigmoid calibration was fitted on the calibration partition and compared on policy validation; raw scores had lower Brier (.1364 versus .1367) and were retained. The .35 threshold minimized an illustrative cost of `3 × FN + FP` over the validation grid. Neither choice used the test labels.

On the frozen holdout, **AP .6525, ROC-AUC .8416, Brier .1367** versus the constant-prior baseline’s **.2654, .5000, .1950**. AP is a summary of the precision–recall curve, not a trapezoidal PR area. At the .35 cutoff, precision was **55.5%**, recall **71.4%**, F1 **.6246**, and accuracy **77.2%** (TP 267, FP 214, FN 107, TN 821). Compared to .50, it caught 95 more churn cases at the cost of 128 more false positives. These are benchmark decisions, not estimated retention savings.

Global permutation importance ranked tenure, contract and total charges highest. This measures reliance on shuffled variables, not causation or the reason for an individual prediction. See [full metrics](reports/metrics/evaluation.json), [figures](reports/figures/), and the [technical report](reports/project_report.pdf).

## Run the local dashboard and API

Run each command in a separate terminal with the project environment active:

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
python -m streamlit run app/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

- [Dashboard](http://127.0.0.1:8501): Business Overview, Customer Risk Analysis, Individual Customer Prediction, Batch Prediction, and Model Evaluation. Download the batch template; its example row is illustrative.
- [Swagger UI](http://127.0.0.1:8000/docs): `GET /health`, `POST /predict`, `POST /predict/batch`. Send all 19 fields, using `null` for unknown values or the exact category labels where available. The batch endpoint accepts `{"customers": [...]}` with 1–1,000 rows and returns results in order. IDs and target labels are rejected.

```powershell
python -m scripts.smoke_http
```

The smoke script sends real localhost HTTP requests and saves the [complete example requests and responses](reports/metrics/http_verification.json). Actual `POST /predict` response for the illustrative single record:

```json
{"churn_probability":0.6392108711061862,"flagged":true,"threshold":0.35,"model_version":"telco-1-16320c9c"}
```

Docker support is provided: run `docker compose up --build` after acquiring data and training. The services mount the artifacts read-only and bind published ports to loopback. **Docker was not available for execution in the verification environment.** No cloud deployment is claimed. Do not expose the unauthenticated demo or upload real customer data.

[Business Overview screenshot](reports/screenshots/business_overview.png) · [Model Evaluation screenshot](reports/screenshots/model_evaluation.png)

![Locally verified Business Overview dashboard](reports/screenshots/business_overview.png)

## Tests and submission materials

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m scripts.build_documents
```

Building the documents requires the outputs of training and `scripts.smoke_http`. See [BUILD_STATUS.md](BUILD_STATUS.md) for verification results and scope, the [editable slides](reports/presentation.pptx) for the demo, and the [viva guide](VIVA_GUIDE.md) for code references and discussion.

## Limits and next steps

The data does not provide observation dates or a verified future label window. Billing inputs must be checked against an as-of timestamp in real use. Thirteen holdout rows share predictor profiles with distinct fit-set IDs; temporal and profile-grouped tests would be stronger checks. Demographic and service features can act as proxies, and subgroup errors differed on the holdout. Before any operational use, validate using newer labeled cohorts, monitor calibration and error rates, and test retention actions against actual costs and outcomes.

**Student:** Ganesh Kamath J. **Data attribution:** IBM. **AI assistance:** AI was used to generate and revise code, documentation and submission materials. Metrics, API examples and screenshots come from recorded local executions.
