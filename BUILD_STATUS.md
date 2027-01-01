# Build and verification status

- **Workspace:** `C:\cognevance internship\cognevance_predictive_analytics`
- **Verified locally:** Windows, Python 3.13.5, scikit-learn 1.9.0.
- **Publication:** Local Git only. GitHub CLI confirmed account `ganeshkamathJ`; the lookup for `ganeshkamathJ/cognevance_predictive_analytics` returned no repository. No remote was created and nothing was pushed.

## Run evidence

| Check | Observed result |
|---|---|
| Dataset | IBM fictional telco benchmark; 7,043 × 21, 1,869 observed churn; pinned SHA-256 validated |
| Reproducibility | Second training run produced a byte-identical `reports/metrics/evaluation.json` |
| Test | **27 passed in 16.51 s** with Pytest 8.4.2; schema, split, nulls, derivation, unknowns, artifact loading, single/batch consistency, and API errors |
| Lint and formatting | `python -m ruff check .` and `python -m ruff format --check .` passed |
| EDA notebook | Four code cells executed successfully; saved outputs contain aggregate information only |
| Live FastAPI HTTP | `/health`, `/predict`, `/predict/batch`, `/docs`, `/openapi.json` returned 200; missing and invalid prediction payloads returned 422; Swagger rendered in the browser |
| Model unavailability | 503 for health and prediction verified with an automated startup-failure fixture |
| Live Streamlit | `/_stcore/health` returned 200; all five sections opened in Chromium; selecting the two-year risk filter returned 336 holdout accounts; individual submit showed `Review`; a two-row illustrative CSV produced a prediction table and a completed CSV download; calibration showed its reliability chart |
| Submission artifacts | PDF parsed and rendered: 11 pages; editable PPTX opened and exported successfully in Microsoft PowerPoint: 12 slides. Both layouts visually reviewed |
| Docker and CI | Compose and workflow YAML parsed. Docker executable unavailable; container runtime and hosted CI not verified |

See [HTTP evidence](reports/metrics/http_verification.json), [overview capture](reports/screenshots/business_overview.png) and [evaluation capture](reports/screenshots/model_evaluation.png). In the restricted Windows runner, Pytest needed an approved temporary path:

```powershell
python -m pytest --basetemp "$env:LOCALAPPDATA\Temp\opencode\churn-pytest-$PID"
```

## Internship checklist

The original eight task titles and seven deliverable names were not included in the workspace or request. The tables map the implementation to the stated engineering contract; they cannot certify a separate rubric.

### Eight task areas

| # | Area | Evidence / status |
|---:|---|---|
| 1 | Acquire and validate data | [Source notes](data/README.md); IBM file pinned and verified |
| 2 | Investigate data | [Executed EDA notebook](notebooks/01_exploratory_data_analysis.ipynb); fit-only and full summary artifacts |
| 3 | Preprocess and engineer features | [`preprocessing.py`](src/preprocessing.py); fold-local imputation/scaling/encoding and ablation |
| 4 | Train, compare and select | [`train.py`](src/train.py); prior, logistic and forest candidates on identical stratified folds |
| 5 | Evaluate and explain | [Evaluation JSON](reports/metrics/evaluation.json); held-out metrics, reliability, validation cutoff, subgroup slices and global importance |
| 6 | Deploy prediction service | [FastAPI](app/api.py); local HTTP verified; Docker configuration present but runtime unverified |
| 7 | Build dashboard | [Streamlit](app/dashboard.py); five local sections visually and interactively verified |
| 8 | Verify and prepare submission | Tests, lint, visual document audit and local Git; public release waits for owner approval |

### Seven deliverable groups

| # | Deliverable | Evidence / status |
|---:|---|---|
| 1 | Source package and instructions | [README](README.md), [tests](tests/), containers and CI config; local Git |
| 2 | Dataset provenance and executed notebook | [Data notes](data/README.md), [notebook](notebooks/01_exploratory_data_analysis.ipynb) |
| 3 | Trained model and experiment evidence | `models/best_model.joblib` built locally; [metadata](models/model_metadata.json), [metrics](reports/metrics/) |
| 4 | Local inference API | [Source](app/api.py), [real HTTP outputs](reports/metrics/http_verification.json) |
| 5 | Interactive dashboard and screenshots | [Source](app/dashboard.py), [browser captures](reports/screenshots/) |
| 6 | Technical report | [11-page PDF](reports/project_report.pdf) |
| 7 | Presentation and interview prep | [12-slide editable PPTX](reports/presentation.pptx), [viva guide](VIVA_GUIDE.md) |

## Scope and audit notes

- No cloud or production deployment claim. The authenticated account and proposed repo name were checked read-only; GitHub publication still needs explicit approval.
- Raw sample rows and serialized models are local/ignored; Git keeps aggregate evidence and submission media. Never load a joblib model from an untrusted source. The local API has no authentication and should not be bound publicly.
- The dataset lacks temporal and intervention data. Feature-engineering gains are inconclusive, calibration was not improved by the evaluated sigmoid, and subgroup results do not certify fairness.
