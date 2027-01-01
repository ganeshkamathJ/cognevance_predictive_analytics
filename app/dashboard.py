"""Streamlit views for observed churn, estimated risk, and experiment evidence."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import (
    CHOICES,
    DATA_PATH,
    FEATURES,
    FN_COST,
    METRICS,
    MODEL_PATH,
    NUMERIC,
    NUMERIC_LIMITS,
    TARGET,
)
from src.data import load_dataset, observed_by, split_dataset
from src.predict import (
    EXAMPLE_CUSTOMER,
    ArtifactError,
    Customer,
    load_model,
    predict_customers,
    read_batch,
    score_frame,
)

NAVY = "#173552"
TEAL = "#287c76"
SLATE = "#586981"
PAGES = (
    "Business Overview",
    "Customer Risk Analysis",
    "Individual Customer Prediction",
    "Batch Prediction",
    "Model Evaluation",
)


@st.cache_data
def dataset(modified: int) -> pd.DataFrame:
    return load_dataset()


@st.cache_resource
def model(path: str, modified: int) -> dict:
    return load_model(Path(path))


@st.cache_data
def evaluation(path: str, modified: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def chart(spec) -> None:
    st.altair_chart(spec.properties(height=260), width="stretch")


def segment_chart(frame: pd.DataFrame, feature: str) -> None:
    summary = observed_by(frame, feature)
    chart(
        alt.Chart(summary)
        .mark_bar(color=NAVY)
        .encode(
            y=alt.Y(f"{feature}:N", title=None, sort="-x"),
            x=alt.X(
                "churn_rate:Q",
                title="Observed churn rate",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip(f"{feature}:N", title="Segment"),
                alt.Tooltip("customers:Q", format=",", title="Customers"),
                alt.Tooltip("churned:Q", format=",", title="Observed churn"),
                alt.Tooltip("churn_rate:Q", format=".1%", title="Observed rate"),
            ],
        )
    )


def overview(frame: pd.DataFrame) -> None:
    st.write("Historical labels in IBM’s fictional telecommunications sample.")
    left, center, right = st.columns(3)
    left.metric("Sample customers", f"{len(frame):,}")
    center.metric("Observed churn", f"{frame[TARGET].eq('Yes').mean():.1%}")
    right.metric("Median tenure (mo.)", f"{frame['tenure'].median():.0f}")
    st.subheader("Observed churn by segment")
    feature = st.selectbox("Segment by", ("Contract", "InternetService", "PaymentMethod"))
    segment_chart(frame, feature)
    st.caption("Rates use all labeled rows in each segment; they are associations, not effects.")
    st.dataframe(
        observed_by(frame, feature)
        .sort_values("churn_rate", ascending=False)
        .rename(
            columns={
                feature: "Segment",
                "customers": "Customers",
                "churned": "Observed churn",
                "churn_rate": "Rate (%)",
            }
        )
        .assign(**{"Rate (%)": lambda df: df["Rate (%)"].mul(100)}),
        hide_index=True,
        column_config={"Rate (%)": st.column_config.NumberColumn(format="%.1f")},
    )


def risk_analysis(frame: pd.DataFrame, bundle: dict) -> None:
    st.write(
        "Estimated risk for the held-out benchmark cohort. These scores are generated from "
        "features, not historical churn labels; they do not represent a live portfolio."
    )
    cohort = split_dataset(frame)["test"]
    contract = st.selectbox("Contract filter", ("All contracts", *CHOICES["Contract"]))
    if contract != "All contracts":
        cohort = cohort[cohort["Contract"].eq(contract)]
    scores = score_frame(bundle, cohort)
    threshold = bundle["metadata"]["threshold"]
    left, center, right = st.columns(3)
    left.metric("Scored cohort", f"{len(scores):,}")
    center.metric("Mean estimated risk", f"{scores.mean():.1%}")
    right.metric("Flagged for review", f"{(scores >= threshold).sum():,}")
    st.subheader("Distribution of predicted risk")
    positions = pd.DataFrame({"probability": scores})
    hist = (
        alt.Chart(positions)
        .mark_bar(color=TEAL)
        .encode(
            x=alt.X(
                "probability:Q",
                bin=alt.Bin(step=0.1, extent=[0, 1]),
                title="Estimated churn probability",
                axis=alt.Axis(format=".0%"),
            ),
            y=alt.Y("count():Q", title="Customers"),
            tooltip=[
                alt.Tooltip(
                    "probability:Q",
                    bin=alt.Bin(step=0.1, extent=[0, 1]),
                    format=".0%",
                    title="Risk interval",
                ),
                alt.Tooltip("count():Q", title="Customers"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(
            color=NAVY,
            strokeDash=[5, 3],
            strokeWidth=2,
        )
        .encode(x="threshold:Q")
    )
    chart(hist + rule)
    st.caption(f"Dashed line: the {threshold:.0%} validation-selected review threshold.")
    st.info(
        "Retention guideline (not a model explanation): check service history and contact "
        "eligibility before acting on a flag. There is no evidence here of an offer’s effect."
    )


def individual(bundle: dict) -> None:
    st.write("Score one account snapshot. The prefilled values are an illustrative input.")
    with st.form("individual"):
        columns = st.columns(3)
        values = {}
        for i, name in enumerate(FEATURES):
            label = {
                "tenure": "Tenure (months)",
                "MonthlyCharges": "Monthly charges",
                "TotalCharges": "Total charges",
                "SeniorCitizen": "Senior citizen",
            }.get(name, name)
            with columns[i % 3]:
                if name in NUMERIC:
                    if name == "tenure":
                        values[name] = st.number_input(
                            label,
                            min_value=0,
                            max_value=NUMERIC_LIMITS[name],
                            value=8,
                            step=1,
                        )
                    else:
                        values[name] = st.number_input(
                            label,
                            min_value=0.0,
                            max_value=float(NUMERIC_LIMITS[name]),
                            value=EXAMPLE_CUSTOMER[name],
                            step=0.01,
                            help="Clear the field to submit an unknown value.",
                        )
                else:
                    options = (*CHOICES[name], None)
                    values[name] = st.selectbox(
                        label,
                        options,
                        index=options.index(EXAMPLE_CUSTOMER[name]),
                        format_func=lambda x: (
                            "Unknown / missing"
                            if x is None
                            else "Yes"
                            if x == 1
                            else "No"
                            if x == 0
                            else x
                        ),
                    )
        submitted = st.form_submit_button("Score customer", type="primary")
    if submitted:
        prediction = predict_customers(bundle, [Customer.model_validate(values)])[0]
        left, right = st.columns(2)
        left.metric("Estimated churn probability", f"{prediction.churn_probability:.1%}")
        right.metric("Decision", "Review" if prediction.flagged else "Below threshold")
        st.caption(f"Threshold {prediction.threshold:.0%} · Model {prediction.model_version}")
        st.info("No local explanation is produced. Global importance cannot explain this row.")


def batch(bundle: dict) -> None:
    st.write(
        "Upload a UTF-8 CSV with the template columns, no IDs, and at most 1,000 rows. "
        "Blank cells are imputed. Outputs preserve input order. Do not upload personal data."
    )
    template = pd.DataFrame([EXAMPLE_CUSTOMER], columns=list(FEATURES)).to_csv(index=False)
    st.download_button(
        "Download template with illustrative row", template, "churn_template.csv", mime="text/csv"
    )
    upload = st.file_uploader("Customer CSV", type="csv")
    if upload is None:
        return
    try:
        customers = read_batch(upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    predictions = predict_customers(bundle, customers)
    result = pd.DataFrame(p.model_dump() for p in predictions)
    result.insert(0, "row", range(1, len(result) + 1))
    st.write(f"Scored **{len(result):,}** rows; **{int(result['flagged'].sum()):,}** flagged.")
    st.dataframe(
        result,
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.NumberColumn("Estimated risk", format="percent"),
            "threshold": st.column_config.NumberColumn("Threshold", format="percent"),
        },
    )
    st.download_button(
        "Download prediction CSV",
        result.to_csv(index=False),
        "churn_predictions.csv",
        mime="text/csv",
    )


def model_evaluation(metrics: dict) -> None:
    test, policy = metrics["test"], metrics["policy"]
    st.write(f"**{metrics['model']['model']}** · selected by mean fit-only CV average precision.")
    st.caption("Expanded comparison: seven configurations on the original five training folds.")
    left, center, right = st.columns(3)
    left.metric("Test average precision", f"{test['scores']['average_precision']:.3f}")
    center.metric("Test ROC-AUC", f"{test['scores']['roc_auc']:.3f}")
    right.metric(
        "Test Brier score",
        f"{test['scores']['brier']:.3f}",
        help="Mean squared probability error; lower is better.",
    )
    ranking, calibration, decisions, explain = st.tabs(
        ["Ranking", "Calibration", "Threshold", "Global importance"],
    )
    with ranking:
        st.caption(
            f"Constant-prior test baseline: AP {test['baseline']['average_precision']:.3f}, "
            f"ROC-AUC {test['baseline']['roc_auc']:.3f}, Brier {test['baseline']['brier']:.3f}."
        )
        cv = pd.DataFrame(metrics["cv"])[
            ["model", "ap_mean", "ap_std", "roc_auc_mean", "brier_mean", "accuracy_mean"]
        ]
        cv.columns = [
            "Model",
            "Mean AP",
            "AP fold SD",
            "Mean ROC-AUC",
            "Mean Brier",
            "Mean accuracy",
        ]
        st.dataframe(cv.round(4), hide_index=True)
        pr = pd.DataFrame(test["curves"]["pr"]).reset_index(names="order")
        chart(
            alt.Chart(pr)
            .mark_line(color=NAVY)
            .encode(
                x=alt.X("recall:Q", title="Recall"),
                y=alt.Y("precision:Q", title="Precision"),
                order="order:Q",
            )
        )
    with calibration:
        st.caption(
            f"Policy validation Brier: raw {policy['brier']['raw']:.4f}, sigmoid "
            f"{policy['brier']['sigmoid']:.4f}. Served: {metrics['model']['probability_method']}."
        )
        st.caption(
            f"Held-out Brier: raw {test['brier_by_method']['raw']:.4f}, "
            f"sigmoid {test['brier_by_method']['sigmoid']:.4f}. Not used to choose the method."
        )
        points = pd.concat(
            [pd.DataFrame(rows).assign(method=key) for key, rows in test["reliability"].items()]
        )
        diagonal = (
            alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
            .mark_line(
                color=SLATE,
                strokeDash=[4, 3],
            )
            .encode(x="x:Q", y="y:Q")
        )
        line = (
            alt.Chart(points)
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "mean_probability:Q",
                    title="Mean predicted probability",
                    axis=alt.Axis(format=".0%"),
                ),
                y=alt.Y(
                    "observed_rate:Q", title="Observed positive rate", axis=alt.Axis(format=".0%")
                ),
                color=alt.Color("method:N", scale=alt.Scale(range=[NAVY, TEAL]), title="Method"),
                tooltip=[
                    "method:N",
                    "n:Q",
                    alt.Tooltip("mean_probability:Q", format=".1%"),
                    alt.Tooltip("observed_rate:Q", format=".1%"),
                ],
            )
        )
        chart(diagonal + line)
    with decisions:
        st.write(
            f"Validation policy valued a missed churn case at {FN_COST}× an unnecessary "
            "review. This ratio is illustrative, not an estimated retention ROI."
        )
        grid = pd.DataFrame(policy["grid"])
        grid = grid.melt(
            "threshold", value_vars=["fp", "fn"], var_name="Error", value_name="Customers"
        )
        grid["Error"] = grid["Error"].map({"fp": "False positive", "fn": "False negative"})
        chart(
            alt.Chart(grid)
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", axis=alt.Axis(format=".0%"), title="Validation threshold"),
                y="Customers:Q",
                color=alt.Color("Error:N", scale=alt.Scale(range=[TEAL, NAVY])),
                tooltip=["Error:N", "Customers:Q", alt.Tooltip("threshold:Q", format=".0%")],
            )
        )
        cols = ["threshold", "precision", "recall", "fp", "fn", "tp", "tn"]
        st.dataframe(
            pd.DataFrame(
                [test["decisions"], test["default_decisions"]],
                index=["Selected", "0.50 comparison"],
            )[cols].round(3)
        )
        st.caption("Held-out counts above. A lower threshold flags more accounts for review.")
    with explain:
        st.write(
            "Global importance measures test average precision lost when a raw input is "
            "shuffled. Correlated features can mask one another; this is not a causal effect."
        )
        rows = pd.DataFrame(test["importance"][:10])
        chart(
            alt.Chart(rows)
            .mark_bar(color=NAVY)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("mean:Q", title="Mean drop in average precision"),
                tooltip=[
                    "feature:N",
                    alt.Tooltip("mean:Q", format=".4f"),
                    alt.Tooltip("std:Q", format=".4f", title="Shuffle SD, not confidence interval"),
                ],
            )
        )


def main() -> None:
    st.set_page_config(page_title="Telco Churn Analytics", layout="wide")
    st.sidebar.title("Telco Churn Analytics")
    st.sidebar.caption("IBM sample · Local benchmark")
    page = st.sidebar.radio("Section", PAGES)
    st.title(page)
    try:
        if page in PAGES[:2]:
            frame = dataset(DATA_PATH.stat().st_mtime_ns)
        if page in PAGES[1:4]:
            bundle = model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
        if page == PAGES[0]:
            overview(frame)
        elif page == PAGES[1]:
            risk_analysis(frame, bundle)
        elif page == PAGES[2]:
            individual(bundle)
        elif page == PAGES[3]:
            batch(bundle)
        else:
            path = METRICS / "evaluation.json"
            model_evaluation(evaluation(str(path), path.stat().st_mtime_ns))
    except FileNotFoundError:
        st.error(
            "Project inputs not found. Run `python -m src.data --download` and "
            "`python -m src.train` from the project root."
        )
    except (ArtifactError, ValueError) as exc:
        st.error(f"Could not process the project inputs: {exc}")


if __name__ == "__main__":
    main()
