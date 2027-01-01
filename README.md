# ChurnSense AI — Telco Customer Churn

**Author:** Ganesh Kamath J. · AIML internship project

A retention team with limited time needs to decide which accounts to review first. This project tests whether a churn classifier can rank accounts better than a constant-prior baseline and measures how a review threshold changes the number of missed churn cases and unnecessary reviews. FastAPI serves the model locally, and Streamlit separates observed churn from model scores.

The [IBM Telco Customer Churn sample](data/README.md) describes a fictional business: **7,043 accounts, 19 predictors, one ID, and one churn label**. The positive class contains 1,869 accounts (26.5%). The data has no dated observation or outcome window, so the scores are not validated forecasts of future churn.

## Reproduce the project

Use Python 3.13 from the project root. Set up an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data --download
python -m src.train
```

On macOS/Linux use `source .venv/bin/activate`. The IBM CSV and joblib file are not distributed in Git. The download verifies the pinned CSV digest, and training builds `models/best_model.joblib` and regenerates the current evaluation artifacts. The [archived original evaluation](reports/metrics/evaluation_original.json) is not overwritten. Only load joblib artifacts you trust.

## System architecture

![Pipeline diagram from pinned CSV through training, evaluation, and shared local inference](reports/figures/architecture.png)

Training produces a fitted preprocessing pipeline and classifier, a selected cutoff, and version metadata. FastAPI loads the bundle once per worker. Streamlit calls the shared scoring functions directly and uses the source CSV and evaluation JSON for its analysis views.

## Preprocessing and model evaluation

The seed-42 fit, calibration, policy and test partitions contain 4,225 / 704 / 705 / 1,409 rows. The [EDA notebook](notebooks/01_exploratory_data_analysis.ipynb) uses only fit data. The ID and target are excluded from model inputs. Blank total charges become zero only for zero-tenure accounts. Otherwise, missing numeric values use the fitted median and missing categories use the fitted mode. Imputation, scaling and one-hot encoding are fitted inside each CV training fold; unseen string categories encode as all zeros for that field.

The engineered variants test two signals: the number of active service add-ons and the difference between current monthly charges and average historical charges per month. The latter is undefined at zero tenure and is handled by imputation. The ablation did not show a clear benefit.

| Candidate | Five-fold mean AP | AP fold SD | Mean ROC-AUC | Mean Brier ↓ | Mean accuracy |
|---|---:|---:|---:|---:|---:|
| Prior baseline | .2653 | .0005 | .5000 | .1949 | .7347 |
| Logistic regression | .6665 | .0247 | .8481 | .1346 | .8026 |
| Logistic regression + engineered | .6663 | .0236 | .8481 | .1346 | .8024 |
| Random forest | .6708 | .0092 | .8475 | .1343 | .8066 |
| Random forest + engineered | .6712 | .0073 | .8485 | .1342 | .8047 |
| Gradient boosting | **.6719** | .0181 | .8499 | .1337 | .8040 |
| MLP | .6424 | .0347 | .8335 | .1405 | .7920 |

The expanded experiment added fixed gradient boosting and MLP configurations to the original five folds. Accuracy uses each estimator’s default class decision; selection uses **mean average precision (AP)**. Gradient boosting led the engineered forest by about .0006 AP, small relative to fold variability.

Raw probabilities had lower policy-validation Brier than sigmoid (.1365 vs .1369). The **.25** threshold minimized the illustrative `3 × FN + FP` cost over the validation grid. Neither choice used test labels. The fixed holdout was reused after freezing the expanded model and policy; it is not a new blind test.

On the holdout, **AP .6677, ROC-AUC .8462, Brier .1352** versus the constant-prior baseline’s **.2654, .5000, .1950**. At .25, precision was **51.0%**, recall **79.4%**, F1 **.6213**, and accuracy **74.3%** (TP 297, FP 285, FN 77, TN 750). Compared to .50, it caught 110 more churn cases and added 189 false positives. These are benchmark decisions, not estimated retention savings.

Global permutation importance ranked tenure, contract and internet service highest. Importance measures model reliance, not causation or the reason for an individual prediction. See the [evaluation results](reports/metrics/evaluation.json) and [technical report](reports/project_report.pdf).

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

![Locally verified Business Overview dashboard](reports/screenshots/business_overview.png)

[Model Evaluation screenshot](reports/screenshots/model_evaluation.png)

## Project structure

| Path | Contents |
|---|---|
| [`src/`](src/) | Data validation, preprocessing, training, evaluation and inference |
| [`app/`](app/) | FastAPI service and Streamlit dashboard |
| [`notebooks/`](notebooks/) | Exploratory analysis of the fit partition |
| [`models/`](models/) | Model metadata; trained joblib is generated locally |
| [`reports/`](reports/) | Evaluation data, figures, screenshots, report and presentation |
| [`tests/`](tests/) and [`scripts/`](scripts/) | Test suite, HTTP smoke check and report generation |

## Tests and submission materials

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m scripts.build_documents
```

Building the documents requires the outputs of training and `scripts.smoke_http`. See the [internship requirements and deliverables](docs/submission.md), [editable slides](reports/presentation.pptx), and [viva guide](VIVA_GUIDE.md).

## Limits and next steps

The data does not provide observation dates or a verified future label window. Billing inputs must be checked against an as-of timestamp in real use. Thirteen holdout rows share predictor profiles with distinct fit-set IDs; temporal and profile-grouped tests would be stronger checks. Demographic and service features can act as proxies, and subgroup errors differed on the holdout. Before any operational use, validate using newer labeled cohorts, monitor calibration and error rates, and test retention actions against actual costs and outcomes.

## References and disclosure

- [IBM dataset provenance, pinned source and redistribution notes](data/README.md).
- scikit-learn documentation: [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [probability calibration](https://scikit-learn.org/stable/modules/calibration.html) and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

**AI assistance:** AI was used to generate and revise code, documentation and submission materials. Metrics, API examples and screenshots come from recorded local executions.
