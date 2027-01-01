# Build and verification status

- **Workspace:** `C:\cognevance internship\cognevance_predictive_analytics`
- **Verified locally:** Windows, Python 3.13.5, scikit-learn 1.9.0.
- **Publication:** Local Git only. GitHub CLI confirmed account `ganeshkamathJ`; the lookup for `ganeshkamathJ/cognevance_predictive_analytics` returned no repository. No remote was created and nothing was pushed.

## Run evidence

| Check | Observed result |
|---|---|
| Dataset | IBM fictional telco benchmark; 7,043 × 21, 1,869 observed churn; pinned SHA-256 validated |
| Expanded experiment | Seven fixed configurations on the original partitions and folds, including GradientBoostingClassifier and MLPClassifier. First expanded run took 73.3 s with single-thread settings. The [original evaluation](reports/metrics/evaluation_original.json) is unchanged; its five candidates reproduced the same original CV results |
| Clean checkout reproduction | A clean export of the staged tree contained the evaluation files but no raw CSV or model. Download and training recreated the joblib and byte-identical expanded evaluation; all 28 tests also passed in the export |
| Test | **28 passed**; schema, split, feature derivation, original versus expanded protocol, artifact loading, single/batch consistency, and API validation |
| Lint and formatting | `python -m ruff check .` and `python -m ruff format --check .` passed |
| EDA notebook | Four code cells executed successfully; saved outputs contain aggregate information only |
| Live FastAPI HTTP | Gradient boosting bundle `telco-2-16320c9c`; `/health`, `/predict`, `/predict/batch`, `/docs`, `/openapi.json` returned 200; missing and invalid prediction payloads returned 422; live single and batch scores matched |
| Model unavailability | 503 for health and prediction verified with an automated startup-failure fixture |
| Live Streamlit | `/_stcore/health` returned 200. Chromium verified the expanded ranking table, updated individual score/version and a two-record CSV whose scores matched the API. CSV download completed. The original UI verification covered all five sections, cohort filtering and calibration |
| Submission artifacts | PDF parsed and rendered: 11 pages; editable PPTX opened and exported successfully in Microsoft PowerPoint: 12 slides. Both layouts visually reviewed |
| Docker and CI | Compose and workflow YAML parsed. Docker executable unavailable; container runtime and hosted CI not verified |

See [HTTP evidence](reports/metrics/http_verification.json), [overview capture](reports/screenshots/business_overview.png) and [evaluation capture](reports/screenshots/model_evaluation.png). In the restricted Windows runner, Pytest needed an approved temporary path:

```powershell
python -m pytest --basetemp "$env:LOCALAPPDATA\Temp\opencode\churn-pytest-$PID"
```

## Internship checklist

### Eight task areas

| # | Original requirement | Evidence / status |
|---:|---|---|
| 1 | Collect large datasets related to business, healthcare, finance, or sales. | [IBM business dataset](data/README.md): 7,043 sample accounts; a modest single-business benchmark, not big data |
| 2 | Perform advanced data preprocessing and feature engineering. | [Preprocessing](src/preprocessing.py), fit-only imputation and encoding; two engineered features tested via ablation |
| 3 | Train multiple machine learning models using Scikit-learn or TensorFlow. | [Training](src/train.py): logistic regression, random forest, gradient boosting and MLP, plus dummy baseline |
| 4 | Compare model accuracy and performance metrics. | [Seven-candidate evaluation](reports/metrics/evaluation.json) includes CV accuracy, AP, ROC-AUC and Brier; selection by CV AP |
| 5 | Implement deep learning or predictive analytics techniques. | Predictive classification, probability evaluation and a validation-based decision policy; the MLP is shallow, not a deep-learning claim |
| 6 | Deploy the trained model using Flask, FastAPI, or cloud platforms. | [FastAPI](app/api.py) with verified local HTTP; no cloud deployment claim |
| 7 | Create dashboards and reports for prediction analysis. | [Streamlit](app/dashboard.py), [report](reports/project_report.pdf) and [screenshots](reports/screenshots/) |
| 8 | Document complete AI pipeline architecture and workflow. | [Architecture diagram](reports/figures/architecture.png), [README](README.md) and report |

### Seven deliverable groups

| # | Deliverable | Evidence / status |
|---:|---|---|
| 1 | Complete ML project source code | [Training and inference](src/), [tests](tests/) |
| 2 | Trained AI model | `models/best_model.joblib` locally; clone regenerates it via the documented commands. [Metadata](models/model_metadata.json) and [metrics](reports/metrics/) are tracked |
| 3 | Deployment files/API | [FastAPI](app/api.py), [Dockerfile](Dockerfile), [Compose](docker-compose.yml), [live local responses](reports/metrics/http_verification.json) |
| 4 | Visualization dashboards | [Streamlit](app/dashboard.py), [browser captures](reports/screenshots/) |
| 5 | Project documentation | [README](README.md), [data source and permissions](data/README.md), [notebook](notebooks/01_exploratory_data_analysis.ipynb), [viva guide](VIVA_GUIDE.md) |
| 6 | Presentation/report | [12-slide editable PPTX](reports/presentation.pptx) and [11-page PDF](reports/project_report.pdf) |
| 7 | GitHub repository link | **Pending approval.** No link is claimed until the public repository exists |

## Scope and audit notes

- No cloud or production deployment claim. The authenticated account and proposed repo name were checked read-only; GitHub publication still needs explicit approval.
- Raw sample rows and serialized models are local/ignored; Git keeps aggregate evidence and submission media. Never load a joblib model from an untrusted source. The local API has no authentication and should not be bound publicly.
- All 20 direct dependency pins match the verified environment. Transitive dependencies are resolved by pip and are not fully locked. No new dependencies were added for the expansion.
- The dataset lacks temporal and intervention data. Feature-engineering gains are inconclusive, calibration was not improved by the evaluated sigmoid, and subgroup results do not certify fairness.
