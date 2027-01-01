"""Build the internship PDF and editable slide deck from verified artifacts."""

import json
import logging
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import DATA_URL, FIGURES, METRICS, REPORTS

NAVY = "#173552"
SLATE = "#455970"
TEAL = "#287c76"
PALE = "#eef3f7"
STUDENT = "Ganesh Kamath J."
IBM_DOC = "https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn"
CREDITS_URL = (
    "https://github.com/ganeshkamathJ/cognevance_predictive_analytics#references-and-disclosure"
)
logger = logging.getLogger(__name__)


def metrics_file(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text(encoding="utf-8"))


def experiments(metrics: dict, *, short: bool = False) -> list[list[str]]:
    return [
        ["Candidate", "Mean AP", "Fold SD", "ROC-AUC", "Brier", "Accuracy"],
        *[
            [
                row["model"].replace("regression", "reg.") if short else row["model"],
                f"{row['ap_mean']:.4f}",
                f"{row['ap_std']:.4f}",
                f"{row['roc_auc_mean']:.4f}",
                f"{row['brier_mean']:.4f}",
                f"{row['accuracy_mean']:.4f}",
            ]
            for row in metrics["cv"]
        ],
    ]


def policy_table(test: dict) -> list[list[str]]:
    return [
        ["Cutoff", "Precision", "Recall", "FP", "FN", "Flagged", "Cost"],
        *[
            [
                f"{row['threshold']:.2f}",
                f"{row['precision']:.1%}",
                f"{row['recall']:.1%}",
                str(row["fp"]),
                str(row["fn"]),
                str(row["tp"] + row["fp"]),
                str(row["illustrative_cost"]),
            ]
            for row in (test["decisions"], test["default_decisions"])
        ],
    ]


def pdf_report(metrics: dict, eda: dict, fit: dict, http: dict) -> None:
    """Write a numbered technical report with tables and cited evaluation figures."""
    path = REPORTS / "project_report.pdf"
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=53,
        leftMargin=53,
        topMargin=74,
        bottomMargin=60,
        title="Telco customer churn",
        author=STUDENT,
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            fontName="Helvetica-Bold",
            fontSize=34,
            leading=40,
            textColor=colors.HexColor(NAVY),
            spaceAfter=21,
        )
    )
    styles.add(
        ParagraphStyle(
            "Section",
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=29,
            textColor=colors.HexColor(NAVY),
            spaceAfter=17,
        )
    )
    styles.add(
        ParagraphStyle(
            "Body",
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            textColor=colors.HexColor(NAVY),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            "CaptionSmall",
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=colors.HexColor(SLATE),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            "Tag",
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor(TEAL),
            spaceAfter=14,
        )
    )
    story = []

    def para(text: str, style: str = "Body") -> None:
        story.append(Paragraph(text, styles[style]))

    def section(index: str, title: str) -> None:
        story.append(PageBreak())
        para(index, "Tag")
        para(title, "Section")

    def table(rows: list[list[str]], widths: list[int]) -> None:
        t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(NAVY)),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(PALE), colors.white]),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.2),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.extend([t, Spacer(1, 14)])

    def image(file: Path, caption: str, *, max_width=480, max_height=280) -> None:
        iw, ih = ImageReader(str(file)).getSize()
        factor = min(max_width / iw, max_height / ih)
        picture = Image(str(file), width=iw * factor, height=ih * factor)
        picture.hAlign = "LEFT"
        story.extend([picture, Spacer(1, 7)])
        para(caption, "CaptionSmall")

    test, policy = metrics["test"], metrics["policy"]
    scores = test["scores"]
    artifact = metrics["model"]
    headline = f"AP {scores['average_precision']:.3f} | ROC-AUC {scores['roc_auc']:.3f}"
    cuts = policy_table(test)

    story.append(Spacer(1, 72))
    para("COGNEVANCE INTERNSHIP PROJECT", "Tag")
    para("Telco customer churn", "ReportTitle")
    para("A reproducible classification benchmark and local retention-review dashboard.")
    para(f"<b>{STUDENT}</b><br/>Technical project report")
    story.append(Spacer(1, 50))
    para("ABSTRACT", "Tag")
    para(
        f"This project scores which accounts resemble observed churn cases using the IBM "
        f"fictional telco sample ({eda['rows']:,} accounts, {eda['churn_rate']:.1%} labeled "
        "churn). The expanded experiment adds gradient boosting and a small MLP to the original "
        "prior, logistic and forest comparisons. Five-fold training cross-validation selected "
        f"{artifact['model'].lower()} by mean average precision. The fixed holdout gave "
        f"{headline} and Brier "
        f"{scores['brier']:.3f}. The report documents the split, probability checks, decision "
        "tradeoffs, global feature reliance, and local application verification."
    )
    para(
        "The benchmark does not establish forecasting validity on future customers.", "CaptionSmall"
    )

    section("01 / BUSINESS QUESTION", "Problem and objectives")
    para(
        "Retention teams have finite review capacity. A score can help order an outreach queue, "
        "but a flag is not a cancellation forecast or a recommendation to offer a discount. "
        "The modeled event is the provided binary Churn label, not treatment response."
    )
    table(
        [
            ["Objective", "How it was checked"],
            ["Beat a no-skill ranking", "Compare AP against a constant training-prior baseline."],
            ["Estimate usable probabilities", "Report Brier score and reliability bins."],
            [
                "Quantify the review workload",
                "Choose a cutoff without testing against holdout labels.",
            ],
            ["Serve repeatable decisions", "Run common scoring through FastAPI and Streamlit."],
            ["Identify model reliance", "Shuffle raw test fields and measure loss of AP."],
        ],
        [170, 304],
    )
    para(
        "<b>Cost framing.</b> A false positive consumes time that could be spent on an account "
        "more likely to churn. A false negative is an observed churn case that would not have "
        "been reviewed. An illustrative 3:1 cost favors recall, but no cost or offer-response "
        "data was available to estimate the actual business impact."
    )

    section("02 / DATA", "Data provenance and exploration")
    para(
        f"IBM’s archived Cloud Pak for Data example supplies the pinned CSV [1]. It has "
        f"{eda['rows']:,} rows and {eda['columns']} columns, including one unique sample ID "
        f"and the Yes/No churn label. There are {eda['churned']:,} positives and "
        f"{eda['rows'] - eda['churned']:,} negatives. IBM describes the sample as fictional [2]."
    )
    numeric = [["Fit feature", "Min", "25%", "Median", "75%", "Max"]]
    for name, stats in fit["numeric"].items():
        numeric.append(
            [name, *[f"{stats[key]:,.2f}" for key in ("min", "25%", "50%", "75%", "max")]]
        )
    table(numeric, [124, 70, 70, 70, 70, 70])
    image(
        FIGURES / "eda.png", "Figure 1. Fit-only exploration: churn varies by contract and tenure."
    )
    segment = fit["segments"]["Contract"]
    para(
        f"On fit data, observed month-to-month churn was {segment[0]['churn_rate']:.1%}, "
        f"compared with {segment[2]['churn_rate']:.1%} on two-year contracts. These rates "
        "motivate monitoring and segmentation; they do not establish that switching a "
        "contract prevents churn. The notebook and EDA JSON provide category counts."
    )

    section("03 / METHODOLOGY", "Preprocessing and features")
    para(
        f"<b>Missing values.</b> The CSV contains {eda['missing']['TotalCharges']} blank totals, "
        "all at zero tenure. Impute zero only for blank totals with zero tenure. Median-impute "
        "remaining numeric gaps and mode-impute nullable categoricals. Preserve explicit service "
        "absence as a distinct category, then one-hot encode. Unknown string levels map to an "
        "all-zero block. Numeric predictors are standardized inside the fitted pipeline."
    )
    table(
        [
            ["Derived input", "Calculation", "Undefined case"],
            ["Add-on count", "Number of six services recorded Yes", "Unknown add-on status"],
            ["Monthly charge gap", "Monthly charge minus total / tenure", "Zero or missing tenure"],
        ],
        [122, 191, 161],
    )
    para(
        "The count tests whether bundled usage simplifies a group of related service flags. "
        "The gap contrasts the billed monthly charge with a tenure-normalized cumulative total; "
        "it is not a literal price change or proof of bill shock. Both require data present "
        "at scoring time. Undefined values are imputed by the numeric pipeline."
    )
    para(
        "<b>Leakage controls.</b> Exclude the identifier and target. Fit preprocessing only on "
        "the fold-training rows and fit the final pipeline only on the fit partition. The "
        "undated CSV cannot prove that billing was recorded before cancellation: a live "
        "implementation would lock an as-of timestamp and a later label window."
    )

    section("04 / ARCHITECTURE", "From source file to local scoring")
    image(FIGURES / "architecture.png", "Figure 2. Offline training, evaluation and local serving.")
    table(
        [
            ["Stage", "Implementation", "Output"],
            ["Acquire", "src.data validates pinned IBM CSV", "Fit-only data audit"],
            ["Fit and compare", "src.train and src.preprocessing", "Fitted pipeline"],
            ["Validate and test", "src.evaluate", "Aggregate metrics and figures"],
            ["Load and score", "src.predict; shared Customer schema", "Versioned predictions"],
            ["Present", "FastAPI routes and Streamlit views", "HTTP or dashboard result"],
        ],
        [115, 186, 173],
    )
    para(
        "The API loads the artifact once per process at startup. Streamlit caches the local "
        "artifact and calls the same inference functions in-process. It does not make an "
        "HTTP call to the API or use an external service. Analysis views read the observed "
        "CSV or saved evaluation artifacts; they never retrain the model."
    )
    para(
        f"<b>Rebuild.</b> Run <font name='Courier'>python -m src.data --download</font>, then "
        f"<font name='Courier'>python -m src.train</font>. The artifact combines the pipeline, "
        f"optional calibration, cutoff, and provenance. Model version: {artifact['version']}. "
        "Joblib can execute code during loading; use only locally produced, trusted artifacts."
    )

    section("05 / TRAINING", "Candidate comparison")
    splits = [["Partition", "Rows", "Positive labels", "Role"]]
    for (key, row), role in zip(
        metrics["splits"].items(),
        (
            "Cross-validation and final fit",
            "Fit sigmoid only",
            "Compare Brier and select cutoff",
            "Frozen performance and permutation",
        ),
        strict=True,
    ):
        splits.append([key.title(), f"{row['n']:,}", f"{row['churned']:,}", role])
    table(splits, [98, 58, 86, 232])
    para(
        "The seed-42 split stratifies by churn; the fit data alone supports five stratified "
        "folds. Logistic regression offers a regularized additive baseline. A 160-tree "
        "forest with eight samples minimum per leaf allows nonlinearities and interactions. "
        "Gradient boosting uses 100 depth-two stages. The single-hidden-layer MLP has 24 units "
        "and stops early on an internal fold-training subset, with a 180-iteration cap. "
        "No hyperparameter search or additional libraries were used."
    )
    table(experiments(metrics), [174, 58, 55, 64, 56, 67])
    cv = metrics["cv"]
    ranked = sorted(cv, key=lambda row: row["ap_mean"], reverse=True)
    para(
        f"{ranked[0]['model']} led by {ranked[0]['ap_mean'] - ranked[1]['ap_mean']:.4f} AP. "
        "The edge is small relative to fold variability. Accuracy uses each estimator's "
        "default class decision, not the eventual review cutoff. The original experiment is "
        "archived separately; the same holdout was reused only after the new policy was frozen. "
        "It is not a new blind test."
    )

    section("06 / TEST RESULTS", "Ranking and probability quality")
    table(
        [
            ["Held-out model", "Average precision", "ROC-AUC", "Brier"],
            [
                artifact["model"],
                f"{scores['average_precision']:.4f}",
                f"{scores['roc_auc']:.4f}",
                f"{scores['brier']:.4f}",
            ],
            [
                "Constant training prior",
                f"{test['baseline']['average_precision']:.4f}",
                f"{test['baseline']['roc_auc']:.4f}",
                f"{test['baseline']['brier']:.4f}",
            ],
        ],
        [160, 110, 102, 102],
    )
    image(
        FIGURES / "evaluation.png",
        "Figure 3. Held-out precision–recall and reliability (nonempty equal-width bins).",
    )
    para(
        "ROC-AUC summarizes positive-versus-negative ranking across cutoffs. AP weights "
        "precision by increases in recall and exposes the minority-class tradeoff against "
        "the prevalence line. Brier evaluates squared probability error; lower is better, "
        "but it is not a calibration-only measure."
    )
    para(
        f"A sigmoid fitted on a separate calibration subset gave policy Brier "
        f"{policy['brier']['sigmoid']:.4f} versus raw {policy['brier']['raw']:.4f}. "
        f"The served method was therefore {artifact['probability_method']}. On the fixed "
        f"holdout the sigmoid gave {test['brier_by_method']['sigmoid']:.4f}; no selection "
        "was changed using this result. Sparse reliability bins are noisy."
    )

    section("07 / DECISION POLICY", "Thresholds and review workload")
    table(cuts, [70, 75, 64, 54, 54, 80, 77])
    image(
        FIGURES / "policy_importance.png",
        "Figure 4. Left: validation cutoff sweep. Right: held-out importance.",
    )
    selected, default = test["decisions"], test["default_decisions"]
    para(
        f"On the policy partition, choose a cutoff from 0.05 to 0.95 in steps of 0.05 "
        f"by minimizing 3 × FN + FP. The selected cutoff is {selected['threshold']:.2f}. "
        f"On the holdout it found {selected['tp'] - default['tp']} more churn cases than "
        f"0.50 at the expense of {selected['fp'] - default['fp']} more unnecessary reviews. "
        f"At {selected['threshold']:.2f}, {selected['flagged_share']:.1%} of customers would "
        "be flagged, versus "
        f"{default['flagged_share']:.1%} at 0.50."
    )
    para(
        "This is a classification-policy comparison, not a measured saving. A real queue "
        "might use a capacity-constrained top-k policy or observed intervention costs."
    )

    section("08 / EXPLAINABILITY", "Global reliance and subgroup checks")
    top = [["Shuffled input", "Mean AP drop", "Shuffle SD"]]
    top.extend(
        [
            [row["feature"], f"{row['mean']:.4f}", f"{row['std']:.4f}"]
            for row in test["importance"][:5]
        ]
    )
    table(top, [200, 137, 137])
    para(
        "Each raw input is shuffled eight times independently on the holdout, then the "
        "pipeline scores the perturbed rows. Derived features are recomputed from the "
        "shuffled inputs, so importance represents combined direct and derived reliance. "
        "The sign of a permutation score does not tell how changing an account changes risk. "
        "Correlated predictors can substitute for one another; shuffles can create "
        "implausible combinations. The SD is not a confidence interval."
    )
    para(
        "The observed association of short tenure and month-to-month contracts with churn "
        "helps contextualize the ranking. There is no local attribution, causal claim, "
        "or customer-specific recommendation produced by the model."
    )
    groups = [["Field", "Group", "Rows", "Recall", "False positive rate"]]
    groups.extend(
        [
            [
                row["feature"],
                row["group"],
                f"{row['n']:,}",
                f"{row['recall']:.1%}",
                f"{row['false_positive_rate']:.1%}",
            ]
            for row in test["subgroups"]
        ]
    )
    table(groups, [128, 67, 60, 73, 146])
    para(
        "The false-positive rate differs by senior status in this sample, and the smaller "
        "senior group has less support. Differences can also arise through billing and "
        "service proxies. These descriptive slices do not establish fairness."
    )

    section("09 / DEMONSTRATION", "Dashboard and API")
    sample = http["single"]["response"]
    para(
        f"Live local HTTP requests verified health, single and batch prediction, validation, "
        f"Swagger and OpenAPI. A labeled illustrative request returned probability "
        f"{sample['churn_probability']:.4f}, threshold {sample['threshold']:.2f}, "
        f"and flagged={str(sample['flagged']).lower()}. Input keys are required, nulls are "
        "imputed and invalid values return 422. The API returns 503 when model loading fails."
    )
    screenshot = REPORTS / "screenshots/business_overview.png"
    if screenshot.exists():
        image(
            screenshot,
            "Figure 5. Browser capture from the locally running dashboard.",
            max_width=425,
            max_height=320,
        )
    para(
        "The five Streamlit sections cover aggregate historical labels, estimated held-out "
        "risk, one-account scoring, ordered CSV batch prediction, and frozen experiment "
        "evidence. Browser interaction was verified locally. Container configuration is "
        "included but not run in this environment; no cloud endpoint is claimed."
    )

    section("10 / CONCLUSION", "Scope, limitations and next steps")
    para(
        f"The holdout supports a ranking baseline ({headline}), not readiness for live "
        "use. Undated snapshots prevent a genuine future-period test, and "
        f"{test['profiles_also_in_fit']} holdout rows share their predictor profile with "
        "at least one fit row but have distinct identifiers. Potential optimism cannot "
        "be ruled out; repeat profile-grouped and time-blocked validation on richer data."
    )
    para(
        "Before deployment, collect dated features and subsequent labels, validate that "
        "features predate outcomes, and compare models with and without sensitive fields. "
        "Monitor missingness, unseen categories, score distributions, calibration and "
        "subgroup decision errors. Validate actual contact cost and use a controlled trial "
        "to measure incremental retention benefit."
    )
    para("REFERENCES", "Tag")
    para(
        f"[1] IBM Labs, <i>Telco Customer Churn on Cloud Pak for Data</i>, "
        f'<link href="{escape(DATA_URL)}" color="{TEAL}">pinned CSV source</link>.'
    )
    para(
        f'[2] IBM Cognos Analytics, <link href="{escape(IBM_DOC)}" color="{TEAL}">'
        "Telco customer churn sample description</link>."
    )
    para(
        f'[3] scikit-learn, <link href="https://scikit-learn.org/stable/modules/calibration.html" '
        f'color="{TEAL}">probability calibration guide</link>.'
    )
    para(
        f'[4] scikit-learn, <link href="https://scikit-learn.org/stable/modules/'
        f'permutation_importance.html" color="{TEAL}">permutation importance guide</link>.'
    )
    para(
        f'<link href="{CREDITS_URL}" color="{TEAL}">Project credits and AI-use disclosure</link>.',
        "CaptionSmall",
    )

    def footer(canvas, layout):
        w, h = A4
        canvas.setStrokeColor(colors.HexColor(PALE))
        canvas.line(53, h - 56, w - 53, h - 56)
        canvas.line(53, 44, w - 53, 44)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.setFont("Helvetica", 8.5)
        canvas.drawString(53, h - 46, "COGNEVANCE  /  PREDICTIVE ANALYTICS")
        canvas.drawString(53, 30, "TELCO CUSTOMER CHURN  /  TECHNICAL REPORT")
        canvas.drawRightString(w - 53, 30, str(layout.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    logger.info("Wrote %s", path)


def slide_deck(metrics: dict, eda: dict, http: dict) -> None:
    """Write a 12-slide deck with editable text and comparison tables."""
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    properties = presentation.core_properties
    properties.author = STUDENT
    properties.title = "Telco customer churn"
    properties.comments = ""
    properties.last_modified_by = ""
    properties.created = properties.modified = datetime.now(UTC)
    test, policy = metrics["test"], metrics["policy"]

    def rgb(value: str):
        return RGBColor.from_string(value.lstrip("#").upper())

    def textbox(slide, x, y, width, height, text, *, size=21, color=NAVY, bold=False):
        frame = slide.shapes.add_textbox(
            Inches(x),
            Inches(y),
            Inches(width),
            Inches(height),
        ).text_frame
        frame.word_wrap = True
        frame.text = text
        for paragraph in frame.paragraphs:
            paragraph.space_after = Pt(8)
            paragraph.font.name = "Aptos"
            paragraph.font.size = Pt(size)
            paragraph.font.bold = bold
            paragraph.font.color.rgb = rgb(color)
        return frame

    def slide(title: str, label: str):
        page = presentation.slides.add_slide(presentation.slide_layouts[6])
        textbox(page, 0.62, 0.32, 12, 0.42, label.upper(), size=13, color=TEAL, bold=True)
        textbox(page, 0.62, 0.91, 12, 0.76, title, size=33, bold=True)
        textbox(
            page,
            0.62,
            7.02,
            12,
            0.34,
            f"COGNEVANCE  /  TELCO CHURN  /  {len(presentation.slides):02d}",
            size=10,
            color=SLATE,
        )
        return page

    def points(page, texts, *, y=2.02, width=11.9, size=23, spacing=0.82):
        for i, text in enumerate(texts):
            textbox(page, 0.68, y + i * spacing, width, spacing, f"•  {text}", size=size)

    def graphic(page, path, x, y, w, h):
        iw, ih = ImageReader(str(path)).getSize()
        f = min(w / iw, h / ih)
        page.shapes.add_picture(
            str(path), Inches(x), Inches(y), width=Inches(iw * f), height=Inches(ih * f)
        )

    def editable_table(page, rows, widths, *, y=2.05):
        grid = page.shapes.add_table(
            len(rows),
            len(widths),
            Inches(0.73),
            Inches(y),
            Inches(sum(widths)),
            Inches(0.49 * len(rows)),
        ).table
        for i, width in enumerate(widths):
            grid.columns[i].width = Inches(width)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = grid.cell(r, c)
                cell.text = value
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else PALE if r % 2 else "#ffffff")
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.name = "Aptos"
                    paragraph.font.size = Pt(16)
                    paragraph.font.bold = r == 0
                    paragraph.font.color.rgb = rgb("#ffffff" if r == 0 else NAVY)

    page = slide("Telco customer churn", "Internship technical presentation")
    textbox(
        page,
        0.68,
        2.15,
        11.5,
        1.35,
        "A benchmark for retention review\nModel selection, decision policy, and local demo",
        size=28,
        color=SLATE,
    )
    textbox(page, 0.68, 4.68, 10, 1.18, STUDENT, size=22, bold=True)

    page = slide("Deciding whom to review", "01 / Business problem")
    points(
        page,
        [
            "Retention teams have limited review capacity.",
            "Rank accounts by similarity to observed churn cases.",
            "A false positive consumes review time; a false negative misses a churn case.",
            "A score is not a causal recommendation or a measure of offer response.",
        ],
    )

    page = slide("What the project tests", "02 / Objectives")
    points(
        page,
        [
            "Can fitted models improve on a constant churn prior?",
            "Do two available-at-scoring features materially improve cross-validation?",
            "Are risk scores reliable enough to display with caveats?",
            "Can the same validated model support interactive and batch scoring?",
        ],
    )

    page = slide("Shorter tenure and monthly contracts stand out", "03 / Fit-only exploration")
    textbox(
        page,
        0.68,
        1.82,
        12,
        0.69,
        f"IBM fictional sample: {eda['rows']:,} rows, {eda['columns']} columns, "
        f"{eda['churn_rate']:.1%} observed churn.",
        size=20,
    )
    graphic(page, FIGURES / "eda.png", 0.72, 2.58, 11.9, 3.84)
    textbox(
        page,
        0.74,
        6.40,
        12,
        0.45,
        "Association, not evidence of a contract intervention.",
        size=14,
        color=SLATE,
    )

    page = slide("One fitted pipeline, two interfaces", "04 / Architecture")
    graphic(page, FIGURES / "architecture.png", 0.72, 1.98, 11.85, 4.05)
    textbox(
        page,
        0.74,
        6.14,
        11.8,
        0.58,
        "FastAPI returns JSON; Streamlit uses the same inference functions in-process.",
        size=17,
        color=SLATE,
    )

    page = slide("Treat missing values before scoring", "05 / Preprocessing")
    points(
        page,
        [
            "Blank total + zero tenure becomes zero; otherwise median/mode imputation.",
            "Fold-local numeric scaling and one-hot encoding; unknown levels ignored.",
            "Test add-on count and monthly charge minus tenure-normalized cumulative bill.",
            "Exclude the ID and label; never construct features from future account data.",
        ],
    )

    page = slide("Freeze choices before the holdout", "06 / Training methodology")
    editable_table(
        page,
        [
            ["Partition", "Rows", "Purpose"],
            *[
                [name.title(), f"{row['n']:,}", purpose]
                for (name, row), purpose in zip(
                    metrics["splits"].items(),
                    (
                        "Five-fold CV and final fit",
                        "Fit sigmoid",
                        "Select Brier winner and threshold",
                        "Assess frozen model and policy",
                    ),
                    strict=True,
                )
            ],
        ],
        [2.5, 1.45, 7.8],
    )
    textbox(
        page,
        0.74,
        5.19,
        11.8,
        1.1,
        "Same seed-42 split and five training folds. AP selects the model; the reused "
        "holdout does not select or tune it.",
        size=20,
    )

    page = slide("Expanded comparison: seven configurations", "07 / Model comparison")
    editable_table(
        page, experiments(metrics, short=True), [3.80, 1.55, 1.50, 1.55, 1.50, 1.65], y=1.88
    )
    textbox(
        page,
        0.74,
        5.95,
        11.8,
        1.12,
        f"{metrics['model']['model']} selected on CV; the lead is small. Held-out "
        f"AP {test['scores']['average_precision']:.3f}; ROC-AUC {test['scores']['roc_auc']:.3f}.",
        size=17,
    )

    page = slide("A lower cutoff trades precision for recall", "08 / Risk policy")
    editable_table(page, policy_table(test), [1.4, 1.82, 1.65, 1.4, 1.4, 1.8, 1.8], y=1.98)
    graphic(page, FIGURES / "evaluation.png", 0.74, 3.64, 9.15, 3.14)
    textbox(
        page,
        9.95,
        3.8,
        2.88,
        2.48,
        f"Served: {metrics['model']['probability_method']}.\n\nPolicy Brier:\n"
        f"raw {policy['brier']['raw']:.4f}\n"
        f"sigmoid {policy['brier']['sigmoid']:.4f}",
        size=17,
        color=SLATE,
    )

    page = slide("Global feature reliance", "09 / Explainability")
    graphic(page, FIGURES / "policy_importance.png", 0.73, 2.11, 11.7, 4.13)
    textbox(
        page,
        0.74,
        6.22,
        11.8,
        0.55,
        "Eight shuffles per input. Importance is neither causal nor an account explanation.",
        size=17,
        color=SLATE,
    )

    page = slide("Local dashboard and API demonstration", "10 / Demonstration")
    sample = http["single"]["response"]
    points(
        page,
        [
            "Observed overview and estimated cohort risk are separate.",
            "Score the labeled example or upload a CSV with the template headers.",
            f"API example: {sample['churn_probability']:.1%} risk; cutoff "
            f"{sample['threshold']:.0%}.",
            "Swagger, batch, and invalid-input handling verified locally.",
        ],
        y=1.99,
        width=5.35,
        size=17,
        spacing=0.89,
    )
    screenshot = REPORTS / "screenshots/business_overview.png"
    if screenshot.exists():
        graphic(page, screenshot, 6.13, 1.97, 6.47, 4.85)

    page = slide("Useful benchmark, not a live forecasting claim", "11 / Conclusion")
    points(
        page,
        [
            "The selected model improved ranking versus the constant prior on the held-out sample.",
            "Undated, fictional data limits temporal validation and transfer to other businesses.",
            "Next: dated snapshots, group and drift audits, and a randomized retention test.",
        ],
        size=21,
        spacing=0.86,
    )
    credits = textbox(
        page,
        0.74,
        5.02,
        11.7,
        1.20,
        "Sources: IBM Telco Customer Churn sample; scikit-learn documentation.\n"
        "Project credits and AI-use disclosure",
        size=17,
        color=SLATE,
    )
    credits.paragraphs[-1].runs[0].hyperlink.address = CREDITS_URL
    path = REPORTS / "presentation.pptx"
    presentation.save(path)
    logger.info("Wrote %s", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    metrics, eda, fit, http = map(
        metrics_file,
        ("evaluation", "eda_full", "eda_fit", "http_verification"),
    )
    if http["health"]["response"]["model_version"] != metrics["model"]["version"]:
        raise ValueError("HTTP evidence is stale. Restart both servers and run scripts.smoke_http.")
    pdf_report(metrics, eda, fit, http)
    slide_deck(metrics, eda, http)


if __name__ == "__main__":
    main()
