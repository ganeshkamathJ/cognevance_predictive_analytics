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

On macOS/Linux use `source .venv/bin/activate`. A fresh clone contains the evaluation JSON, figures and metadata, but deliberately not the IBM CSV or joblib binary. The download verifies the pinned CSV digest. Training regenerates `models/best_model.joblib`, `models/model_metadata.json`, the current evaluation and EDA JSON, and the figures. The archived original results are not overwritten. Load only artifacts you trust.

![Pipeline diagram from pinned CSV through training, evaluation, and shared local inference](reports/figures/architecture.png)

The API loads once per worker; Streamlit calls the shared inference code directly. The dashboard also reads the historical CSV and saved evaluation evidence.

## What was measured

The seed-42 fit/calibration/policy/test partitions contain 4,225 / 704 / 705 / 1,409 rows. The [EDA notebook](notebooks/01_exploratory_data_analysis.ipynb) uses only fit data. IDs and targets are excluded from model inputs. The 11 blank totals in the full sample all occur at zero tenure; these become zero. Other missing numeric values use a fold median; missing categories use a fold mode. Scaling and one-hot encoding are also fitted inside each CV fold. Unseen string categories use an all-zero encoding for that field, and are not guaranteed to yield reliable scores.

| Candidate | Five-fold mean AP | AP fold SD | Mean ROC-AUC | Mean Brier ↓ | Mean accuracy |
|---|---:|---:|---:|---:|---:|
| Prior baseline | .2653 | .0005 | .5000 | .1949 | .7347 |
| Logistic regression | .6665 | .0247 | .8481 | .1346 | .8026 |
| Logistic regression + engineered | .6663 | .0236 | .8481 | .1346 | .8024 |
| Random forest | .6708 | .0092 | .8475 | .1343 | .8066 |
| Random forest + engineered | .6712 | .0073 | .8485 | .1342 | .8047 |
| Gradient boosting | **.6719** | .0181 | .8499 | .1337 | .8040 |
| MLP | .6424 | .0347 | .8335 | .1405 | .7920 |

The expanded experiment kept the original fit partition and five folds. Two fixed configurations were added on the base features: 100 shallow gradient-boosting stages and a 24-unit single-hidden-layer MLP (at most 180 iterations, with early stopping on an internal subset of the fold-training rows). No TensorFlow, new dependencies, or hyperparameter search. Accuracy uses each estimator’s default class decision; **mean AP** selects the winner. Gradient boosting led the original engineered forest by about .0006 AP, small relative to fold variability. The original feature ablations still show no clear benefit. See the [unaltered original evaluation](reports/metrics/evaluation_original.json).

Raw probabilities had lower policy-validation Brier than sigmoid (.1365 vs .1369). The **.25** threshold minimized the illustrative `3 × FN + FP` cost over the validation grid. Neither choice used test labels. The fixed holdout was reused after freezing the expanded model and policy; it is not a new blind test.

On the holdout, **AP .6677, ROC-AUC .8462, Brier .1352** versus the constant-prior baseline’s **.2654, .5000, .1950**. At .25, precision was **51.0%**, recall **79.4%**, F1 **.6213**, and accuracy **74.3%** (TP 297, FP 285, FN 77, TN 750). Compared to .50, it caught 110 more churn cases and added 189 false positives. These are benchmark decisions, not estimated retention savings.

Global permutation importance ranked tenure, contract and internet service highest. Importance measures reliance, not causation or the reason for an individual prediction. See [expanded metrics](reports/metrics/evaluation.json), [figures](reports/figures/), and the [technical report](reports/project_report.pdf).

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
{"churn_probability":0.6256876986137332,"flagged":true,"threshold":0.25,"model_version":"telco-2-16320c9c"}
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
