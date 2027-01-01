# Internship requirements and deliverables

## Requirements

| Requirement | Project evidence |
|---|---|
| Collect large datasets related to business, healthcare, finance, or sales. | [IBM business dataset](../data/README.md): 7,043 accounts. A single-business benchmark, not big data. |
| Perform advanced data preprocessing and feature engineering. | [Fold-local preprocessing](../src/preprocessing.py) and comparison with and without derived features. |
| Train multiple machine learning models using Scikit-learn or TensorFlow. | [Training script](../src/train.py): logistic regression, random forest, gradient boosting and MLP, plus a prior baseline. |
| Compare model accuracy and performance metrics. | [Results](../reports/metrics/evaluation.json): CV accuracy, AP, ROC-AUC and Brier score; holdout results are reported separately. |
| Implement deep learning or predictive analytics techniques. | Predictive classification, probability evaluation and a validation-based review cutoff. The MLP is shallow; no deep-learning claim. |
| Deploy the trained model using Flask, FastAPI, or cloud platforms. | [FastAPI](../app/api.py) and [verified local HTTP responses](../reports/metrics/http_verification.json). No cloud deployment claim. |
| Create dashboards and reports for prediction analysis. | [Streamlit dashboard](../app/dashboard.py), [screenshots](../reports/screenshots/) and [report](../reports/project_report.pdf). |
| Document complete AI pipeline architecture and workflow. | [Pipeline diagram](../reports/figures/architecture.png) and [reproduction workflow](../README.md). |

## Deliverables

| Deliverable | Location |
|---|---|
| Complete ML project source code | [`src/`](../src/), [`app/`](../app/) and [`tests/`](../tests/) |
| Trained AI model | `models/best_model.joblib`, generated with [`python -m src.train`](../README.md#reproduce-the-project); [model metadata](../models/model_metadata.json) is tracked. |
| Deployment files/API | [FastAPI](../app/api.py), [Dockerfile](../Dockerfile) and [Compose configuration](../docker-compose.yml). Docker execution was not verified. |
| Visualization dashboards | [Streamlit](../app/dashboard.py) and [browser captures](../reports/screenshots/) |
| Project documentation | [README](../README.md), [EDA notebook](../notebooks/01_exploratory_data_analysis.ipynb) and [viva guide](../VIVA_GUIDE.md) |
| Presentation/report | [Editable PowerPoint](../reports/presentation.pptx) and [PDF report](../reports/project_report.pdf) |
| GitHub repository link | [Public repository](https://github.com/ganeshkamathJ/cognevance_predictive_analytics) |

The [GitHub Actions run for the last code change](https://github.com/ganeshkamathJ/cognevance_predictive_analytics/actions/runs/53181458843) passed. The [HTTP examples](../reports/metrics/http_verification.json) document separate local verification of FastAPI and Streamlit.
