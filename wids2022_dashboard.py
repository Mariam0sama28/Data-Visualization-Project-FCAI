"""WiDS Datathon 2022 regression dashboard."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, dash_table, dcc, html
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN = pd.read_csv(PROJECT_ROOT / "train.csv")
TEST = pd.read_csv(PROJECT_ROOT / "test.csv")
ARTIFACT_PATH = PROJECT_ROOT / "models" / "wids2022_dashboard_artifacts.joblib"

if not ARTIFACT_PATH.exists():
    raise FileNotFoundError(
        "Model artifacts are missing. Run python build_wids2022_dashboard_models.py first."
    )

ARTIFACTS = joblib.load(ARTIFACT_PATH)
MODEL_RESULTS = ARTIFACTS["model_results"]
RESULTS_BY_NAME = {row["model_name"]: row for row in MODEL_RESULTS}
BEST_MODEL_NAME = ARTIFACTS["best_model_name"]
BEST_PIPELINE = ARTIFACTS["best_pipeline"]
VALIDATION_ACTUAL = ARTIFACTS["validation_actual"]
VALIDATION_PREDICTIONS = ARTIFACTS["validation_predictions"]
FEATURE_IMPORTANCES = ARTIFACTS["feature_importances"]
FEATURE_META = ARTIFACTS["feature_metadata"]
SPLIT_INFO = ARTIFACTS["split_info"]
SHAP_STATUS = ARTIFACTS["shap_status"]

# The color palette, Flatly theme, cards, and top navigation follow the reference.
PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
MODEL_COLORS = {
    "Linear Regression": "#2563EB",
    "Decision Tree Regressor": "#F59E0B",
    "Random Forest Regressor": "#10B981",
}
TARGET = "site_eui"

NUMERIC_FEATURES = [
    column
    for column in TRAIN.select_dtypes(include="number").columns
    if column not in [TARGET, "id", "Year_Factor"]
]
NUMERIC_FILTERS = [
    column
    for column in TRAIN.select_dtypes(include="number").columns
    if column not in [TARGET, "id"]
]
WEATHER_FEATURES = [
    column
    for column in [
        "heating_degree_days",
        "cooling_degree_days",
        "avg_temp",
        "precipitation_inches",
        "snowfall_inches",
    ]
    if column in TRAIN.columns
]
STATE_OPTIONS = sorted(TRAIN["State_Factor"].dropna().unique().tolist())
CLASS_OPTIONS = sorted(TRAIN["building_class"].dropna().unique().tolist())
YEAR_OPTIONS = sorted(TRAIN["Year_Factor"].dropna().unique().tolist())
RELATIONSHIP_FEATURES = NUMERIC_FEATURES

# Feature-quality summaries use shared predictors only; test has no target analysis.
COMMON_FEATURES = [
    column for column in TRAIN.columns if column in TEST.columns and column != "id"
]
MISSING_FEATURES = [
    column
    for column in COMMON_FEATURES
    if TRAIN[column].isna().any() or TEST[column].isna().any()
]
MISSING_TABLE = pd.DataFrame(
    {
        "feature": MISSING_FEATURES,
        "Train missing (%)": [
            100 * TRAIN[column].isna().mean() for column in MISSING_FEATURES
        ],
        "Test missing (%)": [
            100 * TEST[column].isna().mean() for column in MISSING_FEATURES
        ],
    }
).sort_values("Train missing (%)", ascending=False)

OUTLIER_ROWS = []
for column in NUMERIC_FEATURES + [TARGET]:
    values = TRAIN[column].dropna()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    flagged = int(((values < low_fence) | (values > high_fence)).sum())
    OUTLIER_ROWS.append(
        {
            "feature": column,
            "flagged_count": flagged,
            "flagged_percent": 100 * flagged / len(values),
        }
    )
OUTLIER_TABLE = pd.DataFrame(OUTLIER_ROWS).sort_values(
    "flagged_percent", ascending=False
)

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="WiDS 2022 Building Energy Dashboard",
    suppress_callback_exceptions=True,
)
server = app.server


def kpi_card(title, value, subtitle, accent="#2563EB"):
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    title.upper(),
                    className="text-uppercase text-muted fw-semibold kpi-label",
                ),
                html.H3(value, className="fw-bold my-1", style={"color": accent}),
                html.Div(subtitle, className="text-muted small"),
            ]
        ),
        className="wids-card h-100",
        style={"borderTop": f"4px solid {accent}"},
    )


def style_figure(figure, height=380):
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 42, "r": 24, "t": 54, "b": 44},
        font={
            "family": "Inter, system-ui, -apple-system, sans-serif",
            "size": 12,
            "color": "#334155",
        },
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        hovermode="closest",
    )
    return figure


def empty_figure(message):
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, font={"color": "#64748B"}
    )
    return style_figure(figure)


def filter_training_data(states, classes, years):
    filtered = TRAIN
    if states:
        filtered = filtered[filtered["State_Factor"].isin(states)]
    if classes:
        filtered = filtered[filtered["building_class"].isin(classes)]
    if years:
        filtered = filtered[filtered["Year_Factor"].isin(years)]
    return filtered


def build_overview_page():
    class_counts = (
        TRAIN["building_class"]
        .value_counts()
        .rename_axis("Building class")
        .reset_index(name="Buildings")
    )
    class_figure = px.bar(
        class_counts,
        x="Building class",
        y="Buildings",
        color="Building class",
        color_discrete_sequence=PALETTE,
        text_auto=True,
        title="Building Class Distribution",
    )
    class_figure.update_layout(showlegend=False, yaxis_title="Number of records")
    style_figure(class_figure, 360)

    facility_counts = (
        TRAIN["facility_type"]
        .value_counts()
        .head(12)
        .sort_values()
        .rename_axis("Facility type")
        .reset_index(name="Buildings")
    )
    facility_figure = px.bar(
        facility_counts,
        x="Buildings",
        y="Facility type",
        orientation="h",
        text="Buildings",
        color_discrete_sequence=["#6366F1"],
        title="Most Common Facility Types",
    )
    facility_figure.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title="Number of records",
    )
    style_figure(facility_figure, 420)

    numerical_summary = TRAIN[NUMERIC_FEATURES].describe().T.reset_index(
        names="Feature"
    )
    numerical_summary = numerical_summary[
        ["Feature", "mean", "std", "min", "50%", "max"]
    ].round(2)

    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        kpi_card(
                            "Building Records",
                            f"{len(TRAIN):,}",
                            "Unique training rows",
                            "#2563EB",
                        ),
                        md=3,
                        sm=6,
                        className="mb-3",
                    ),
                    dbc.Col(
                        kpi_card(
                            "Predictive Features",
                            str(len(FEATURE_META["feature_order"])),
                            "Excludes ID and target",
                            "#0EA5E9",
                        ),
                        md=3,
                        sm=6,
                        className="mb-3",
                    ),
                    dbc.Col(
                        kpi_card(
                            "Average Site EUI",
                            f"{TRAIN[TARGET].mean():.2f}",
                            "Training data mean",
                            "#10B981",
                        ),
                        md=3,
                        sm=6,
                        className="mb-3",
                    ),
                    dbc.Col(
                        kpi_card(
                            "Best Validation RMSE",
                            f"{RESULTS_BY_NAME[BEST_MODEL_NAME]['rmse']:.2f}",
                            f"{BEST_MODEL_NAME} · Year 6",
                            "#8B5CF6",
                        ),
                        md=3,
                        sm=6,
                        className="mb-3",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(figure=class_figure)),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(figure=facility_figure)),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H5(
                            "Training Data — Numerical Summary",
                            className="fw-bold mb-3",
                        ),
                        dash_table.DataTable(
                            data=numerical_summary.to_dict("records"),
                            columns=[
                                {"name": column, "id": column}
                                for column in numerical_summary.columns
                            ],
                            page_size=10,
                            sort_action="native",
                            style_table={"overflowX": "auto"},
                            style_header={
                                "backgroundColor": "#F1F5F9",
                                "fontWeight": "bold",
                                "border": "none",
                            },
                            style_cell={
                                "textAlign": "left",
                                "padding": "8px 12px",
                                "fontSize": "0.85rem",
                                "borderBottom": "1px solid #E2E8F0",
                            },
                        ),
                    ]
                ),
                className="wids-card",
            ),
        ],
        className="pt-3",
    )


def build_eda_page():
    weather_options = [
        {"label": column.replace("_", " ").title(), "value": column}
        for column in WEATHER_FEATURES
    ]
    return html.Div(
        [
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H6("Interactive Data Filters", className="fw-bold mb-3"),
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.Label(
                                            "State Factor", className="small fw-semibold"
                                        ),
                                        dcc.Dropdown(
                                            id="eda-state-filter",
                                            options=[
                                                {"label": value, "value": value}
                                                for value in STATE_OPTIONS
                                            ],
                                            multi=True,
                                            placeholder="All categories",
                                        ),
                                    ],
                                    md=4,
                                ),
                                dbc.Col(
                                    [
                                        html.Label(
                                            "Building Class",
                                            className="small fw-semibold",
                                        ),
                                        dcc.Dropdown(
                                            id="eda-class-filter",
                                            options=[
                                                {"label": value, "value": value}
                                                for value in CLASS_OPTIONS
                                            ],
                                            multi=True,
                                            placeholder="All classes",
                                        ),
                                    ],
                                    md=4,
                                ),
                                dbc.Col(
                                    [
                                        html.Label(
                                            "Year Factor", className="small fw-semibold"
                                        ),
                                        dcc.Dropdown(
                                            id="eda-year-filter",
                                            options=[
                                                {"label": str(value), "value": value}
                                                for value in YEAR_OPTIONS
                                            ],
                                            multi=True,
                                            placeholder="All training years",
                                        ),
                                    ],
                                    md=4,
                                ),
                            ]
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.Label(
                                            "Weather Feature",
                                            className="small fw-semibold",
                                        ),
                                        dcc.Dropdown(
                                            id="eda-weather-feature",
                                            options=weather_options,
                                            value=WEATHER_FEATURES[0],
                                            clearable=False,
                                        ),
                                    ],
                                    md=4,
                                )
                            ],
                            className="mt-3",
                        ),
                    ]
                ),
                className="wids-card mb-4",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-target-histogram")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-class-violin")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-facility-chart")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-state-chart")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-rating-chart")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(id="eda-weather-chart")),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
        ],
        className="pt-3",
    )


def build_quality_page():
    missing_plot_data = MISSING_TABLE.head(10).melt(
        id_vars="feature",
        var_name="Dataset",
        value_name="Missing (%)",
    )
    missing_figure = px.bar(
        missing_plot_data,
        x="Missing (%)",
        y="feature",
        orientation="h",
        color="Dataset",
        barmode="group",
        color_discrete_sequence=["#2563EB", "#F59E0B"],
        title="Missing Values by Feature",
    )
    missing_figure.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title="Rows missing (%)",
    )
    style_figure(missing_figure, 430)

    top_outliers = OUTLIER_TABLE.head(12).sort_values("flagged_percent")
    outlier_figure = px.bar(
        top_outliers,
        x="flagged_percent",
        y="feature",
        orientation="h",
        text=top_outliers["flagged_percent"].map(lambda value: f"{value:.1f}%"),
        color_discrete_sequence=["#EF4444"],
        title="Potential Outliers by IQR Rule (Flags Only)",
    )
    outlier_figure.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title="Rows outside 1.5 × IQR (%)",
    )
    style_figure(outlier_figure, 430)

    quality_note = (
        f"{len(MISSING_FEATURES)} shared features contain missing values. "
        f"days_with_fog is missing in {TRAIN['days_with_fog'].isna().mean():.1%} "
        f"of training rows and {TEST['days_with_fog'].isna().mean():.1%} "
        "of test rows. IQR values are descriptive flags; rows are not removed."
    )
    return html.Div(
        [
            dbc.Alert(quality_note, color="info", className="mt-3"),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(figure=missing_figure)),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(dcc.Graph(figure=outlier_figure)),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.Div(
                            [
                                html.H6(
                                    "Train vs Test Feature Distribution",
                                    className="fw-bold",
                                ),
                                html.Label(
                                    "Numerical feature",
                                    className="small fw-semibold",
                                ),
                                dcc.Dropdown(
                                    id="quality-feature-select",
                                    options=[
                                        {"label": column, "value": column}
                                        for column in NUMERIC_FILTERS
                                    ],
                                    value="Year_Factor",
                                    clearable=False,
                                ),
                            ],
                            className="mb-3",
                        ),
                        dcc.Graph(id="quality-distribution-chart"),
                    ]
                ),
                className="wids-card",
            ),
            html.P(
                "Site EUI is available only in train.csv. Test target values are not used here.",
                className="text-muted small mt-2",
            ),
        ],
        className="pt-3",
    )


def build_performance_page():
    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("RMSE ↓", "MAE ↓", "R² ↑"),
    )
    model_names = [row["model_name"] for row in MODEL_RESULTS]
    for column_number, metric in enumerate(["rmse", "mae", "r2"], start=1):
        figure.add_trace(
            go.Bar(
                x=model_names,
                y=[row[metric] for row in MODEL_RESULTS],
                marker_color=[MODEL_COLORS[name] for name in model_names],
                showlegend=False,
                hovertemplate="%{x}<br>Score: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=column_number,
        )
        figure.update_xaxes(tickangle=-20, row=1, col=column_number)
    figure.update_layout(title="Regression Model Comparison — Year 6 Validation")
    style_figure(figure, 360)

    return html.Div(
        [
            dbc.Alert(
                "Validation uses Years 1–5 for training and Year 6 for validation. "
                "Metrics and predictions come from fitted regression pipelines.",
                color="info",
                className="mt-3",
            ),
            dbc.Card(
                dbc.CardBody(dcc.Graph(figure=figure)),
                className="wids-card mb-4",
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.Label(
                                            "Inspect model",
                                            className="small fw-semibold",
                                        ),
                                        dcc.Dropdown(
                                            id="performance-model-select",
                                            options=[
                                                {
                                                    "label": row["model_name"],
                                                    "value": row["model_name"],
                                                }
                                                for row in MODEL_RESULTS
                                            ],
                                            value=BEST_MODEL_NAME,
                                            clearable=False,
                                        ),
                                    ],
                                    md=4,
                                )
                            ],
                            className="mb-3",
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    dbc.Card(
                                        dbc.CardBody(
                                            dcc.Graph(
                                                id="performance-actual-predicted"
                                            )
                                        ),
                                        className="wids-card",
                                    ),
                                    lg=6,
                                    className="mb-3",
                                ),
                                dbc.Col(
                                    dbc.Card(
                                        dbc.CardBody(
                                            dcc.Graph(id="performance-residuals")
                                        ),
                                        className="wids-card",
                                    ),
                                    lg=6,
                                    className="mb-3",
                                ),
                            ]
                        ),
                        html.Div(id="performance-metric-cards"),
                    ]
                ),
                className="wids-card",
            ),
        ],
        className="pt-3",
    )


def build_feature_page():
    feature_options = [
        {"label": column, "value": column} for column in RELATIONSHIP_FEATURES
    ]
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.Label(
                                        "Model for feature importance",
                                        className="small fw-semibold",
                                    ),
                                    dcc.Dropdown(
                                        id="feature-model-select",
                                        options=[
                                            {"label": name, "value": name}
                                            for name in FEATURE_IMPORTANCES
                                        ],
                                        value=BEST_MODEL_NAME,
                                        clearable=False,
                                    ),
                                    dcc.Graph(id="feature-importance-chart"),
                                ]
                            ),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.H6(
                                        "SHAP Explainability",
                                        className="fw-bold",
                                    ),
                                    dbc.Alert(SHAP_STATUS, color="info"),
                                    html.P(
                                        "No SHAP values are shown unless calculated "
                                        "from the fitted regression model.",
                                        className="text-muted small",
                                    ),
                                ]
                            ),
                            className="wids-card",
                        ),
                        lg=6,
                        className="mb-4",
                    ),
                ]
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H6(
                            "Feature Relationship Explorer",
                            className="fw-bold mb-3",
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.Label(
                                            "X feature",
                                            className="small fw-semibold",
                                        ),
                                        dcc.Dropdown(
                                            id="relationship-x-select",
                                            options=feature_options,
                                            value=feature_options[0]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                    md=5,
                                ),
                                dbc.Col(
                                    [
                                        html.Label(
                                            "Y feature",
                                            className="small fw-semibold",
                                        ),
                                        dcc.Dropdown(
                                            id="relationship-y-select",
                                            options=feature_options,
                                            value=feature_options[1]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                    md=5,
                                ),
                            ],
                            className="mb-3",
                        ),
                        dcc.Graph(id="feature-relationship-chart"),
                    ]
                ),
                className="wids-card",
            ),
        ],
        className="pt-3",
    )


def prediction_input(label, component):
    return dbc.Col(
        [html.Label(label, className="small fw-semibold"), component],
        md=4,
        className="mb-3",
    )


def build_prediction_page():
    cat_options = FEATURE_META["categorical_options"]
    cat_defaults = FEATURE_META["categorical_defaults"]
    num_defaults = FEATURE_META["numeric_defaults"]
    year_options = sorted(set(cat_options["Year_Factor"]) | {7})

    return html.Div(
        [
            dbc.Alert(
                "State_Factor values are anonymized. Unspecified monthly weather "
                "inputs use training medians, while categories use training modes. "
                "Year_Factor 7 is unseen by training, so its one-hot indicator is ignored.",
                color="warning",
                className="mt-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.H5(
                                        "Building & Climate Parameters",
                                        className="fw-bold mb-3",
                                    ),
                                    html.P(
                                        "Enter the main building and weather values. "
                                        "Remaining features use training medians or modes.",
                                        className="text-muted small",
                                    ),
                                    dbc.Row(
                                        [
                                            prediction_input(
                                                "State Factor (anonymized)",
                                                dcc.Dropdown(
                                                    id="predict-state",
                                                    options=[
                                                        {"label": value, "value": value}
                                                        for value in cat_options[
                                                            "State_Factor"
                                                        ]
                                                    ],
                                                    value=cat_defaults["State_Factor"],
                                                    clearable=False,
                                                ),
                                            ),
                                            prediction_input(
                                                "Building Class",
                                                dcc.Dropdown(
                                                    id="predict-class",
                                                    options=[
                                                        {"label": value, "value": value}
                                                        for value in cat_options[
                                                            "building_class"
                                                        ]
                                                    ],
                                                    value=cat_defaults["building_class"],
                                                    clearable=False,
                                                ),
                                            ),
                                            prediction_input(
                                                "Facility Type",
                                                dcc.Dropdown(
                                                    id="predict-facility",
                                                    options=[
                                                        {"label": value, "value": value}
                                                        for value in cat_options[
                                                            "facility_type"
                                                        ]
                                                    ],
                                                    value=cat_defaults["facility_type"],
                                                    clearable=False,
                                                ),
                                            ),
                                        ]
                                    ),
                                    dbc.Row(
                                        [
                                            prediction_input(
                                                "Year Factor (index)",
                                                dcc.Dropdown(
                                                    id="predict-year-factor",
                                                    options=[
                                                        {"label": str(value), "value": value}
                                                        for value in year_options
                                                    ],
                                                    value=7,
                                                    clearable=False,
                                                ),
                                            ),
                                            prediction_input(
                                                "Energy Star Rating (0–100)",
                                                dbc.Input(
                                                    id="predict-rating",
                                                    type="number",
                                                    min=0,
                                                    max=100,
                                                    value=round(
                                                        float(
                                                            num_defaults[
                                                                "energy_star_rating"
                                                            ]
                                                        ),
                                                        1,
                                                    ),
                                                ),
                                            ),
                                            prediction_input(
                                                "Floor Area (sq ft)",
                                                dbc.Input(
                                                    id="predict-area",
                                                    type="number",
                                                    min=1,
                                                    value=round(
                                                        float(num_defaults["floor_area"])
                                                    ),
                                                ),
                                            ),
                                        ]
                                    ),
                                    dbc.Row(
                                        [
                                            prediction_input(
                                                "Year Built",
                                                dbc.Input(
                                                    id="predict-year-built",
                                                    type="number",
                                                    min=1800,
                                                    max=2026,
                                                    value=int(
                                                        num_defaults["year_built"]
                                                    ),
                                                ),
                                            ),
                                            prediction_input(
                                                "Average Temperature (°F)",
                                                dbc.Input(
                                                    id="predict-avg-temp",
                                                    type="number",
                                                    value=round(
                                                        float(num_defaults["avg_temp"]),
                                                        1,
                                                    ),
                                                ),
                                            ),
                                            prediction_input(
                                                "Heating Degree Days",
                                                dbc.Input(
                                                    id="predict-hdd",
                                                    type="number",
                                                    min=0,
                                                    value=round(
                                                        float(
                                                            num_defaults[
                                                                "heating_degree_days"
                                                            ]
                                                        )
                                                    ),
                                                ),
                                            ),
                                        ]
                                    ),
                                    dbc.Row(
                                        [
                                            prediction_input(
                                                "Cooling Degree Days",
                                                dbc.Input(
                                                    id="predict-cdd",
                                                    type="number",
                                                    min=0,
                                                    value=round(
                                                        float(
                                                            num_defaults[
                                                                "cooling_degree_days"
                                                            ]
                                                        )
                                                    ),
                                                ),
                                            ),
                                            prediction_input(
                                                "Elevation",
                                                dbc.Input(
                                                    id="predict-elevation",
                                                    type="number",
                                                    value=round(
                                                        float(num_defaults["ELEVATION"]),
                                                        1,
                                                    ),
                                                ),
                                            ),
                                            prediction_input(
                                                "Precipitation (in)",
                                                dbc.Input(
                                                    id="predict-precipitation",
                                                    type="number",
                                                    min=0,
                                                    value=round(
                                                        float(
                                                            num_defaults[
                                                                "precipitation_inches"
                                                            ]
                                                        ),
                                                        1,
                                                    ),
                                                ),
                                            ),
                                        ]
                                    ),
                                    dbc.Row(
                                        [
                                            prediction_input(
                                                "Snowfall (in)",
                                                dbc.Input(
                                                    id="predict-snowfall",
                                                    type="number",
                                                    min=0,
                                                    value=round(
                                                        float(
                                                            num_defaults[
                                                                "snowfall_inches"
                                                            ]
                                                        ),
                                                        1,
                                                    ),
                                                ),
                                            )
                                        ]
                                    ),
                                    dbc.Button(
                                        "Predict Site EUI",
                                        id="predict-submit",
                                        color="primary",
                                        className="w-100 fw-semibold mt-2",
                                        n_clicks=0,
                                    ),
                                ]
                            ),
                            className="wids-card h-100",
                        ),
                        lg=7,
                        className="mb-4",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.H5(
                                        "Predicted Site EUI",
                                        className="fw-bold mb-3",
                                    ),
                                    html.Div(id="prediction-output"),
                                ]
                            ),
                            className="wids-card h-100",
                        ),
                        lg=5,
                        className="mb-4",
                    ),
                ]
            ),
        ],
        className="pt-3",
    )


app.layout = dbc.Container(
    [
        dbc.Navbar(
            dbc.Container(
                [
                    dbc.NavbarBrand(
                        "WiDS 2022 — Building Energy Consumption Prediction",
                        className="fw-bold text-white",
                        style={"fontSize": "1.15rem"},
                    ),
                    html.Span(
                        f"Best Model: {BEST_MODEL_NAME} · RMSE "
                        f"{RESULTS_BY_NAME[BEST_MODEL_NAME]['rmse']:.2f}",
                        className="badge bg-light text-dark",
                    ),
                ],
                fluid=True,
            ),
            color="primary",
            dark=True,
            className="wids-navbar mb-4 rounded-bottom shadow-sm",
        ),
        dbc.Tabs(
            id="main-tabs",
            active_tab="tab-overview",
            children=[
                dbc.Tab(label="Overview", tab_id="tab-overview"),
                dbc.Tab(label="Exploratory Data Analysis", tab_id="tab-eda"),
                dbc.Tab(label="Data Quality", tab_id="tab-quality"),
                dbc.Tab(label="Model Performance", tab_id="tab-performance"),
                dbc.Tab(label="Feature Analysis", tab_id="tab-features"),
                dbc.Tab(label="Interactive Prediction", tab_id="tab-prediction"),
            ],
            className="nav-pills mb-2",
        ),
        html.Div(id="tab-content", className="pb-5"),
    ],
    fluid=True,
    className="wids-dashboard",
)


@app.callback(Output("tab-content", "children"), Input("main-tabs", "active_tab"))
def render_page(active_tab):
    page_builders = {
        "tab-overview": build_overview_page,
        "tab-eda": build_eda_page,
        "tab-quality": build_quality_page,
        "tab-performance": build_performance_page,
        "tab-features": build_feature_page,
        "tab-prediction": build_prediction_page,
    }
    return page_builders.get(active_tab, build_overview_page)()


@app.callback(
    Output("eda-target-histogram", "figure"),
    Output("eda-class-violin", "figure"),
    Output("eda-facility-chart", "figure"),
    Output("eda-state-chart", "figure"),
    Output("eda-rating-chart", "figure"),
    Output("eda-weather-chart", "figure"),
    Input("eda-state-filter", "value"),
    Input("eda-class-filter", "value"),
    Input("eda-year-filter", "value"),
    Input("eda-weather-feature", "value"),
)
def update_eda_charts(states, classes, years, weather_feature):
    filtered = filter_training_data(states, classes, years)
    if filtered.empty:
        empty = empty_figure("No records match the selected filters.")
        return empty, empty, empty, empty, empty, empty

    histogram = px.histogram(
        filtered,
        x=TARGET,
        nbins=60,
        color_discrete_sequence=["#2563EB"],
        title="Site EUI Distribution",
    )
    style_figure(histogram, 360)

    violin_data = filtered.sample(n=min(12000, len(filtered)), random_state=42)
    violin = px.violin(
        violin_data,
        x="building_class",
        y=TARGET,
        color="building_class",
        box=True,
        points=False,
        color_discrete_sequence=PALETTE,
        title="Site EUI by Building Class",
    )
    violin.update_yaxes(type="log")
    style_figure(violin, 360)

    facility_summary = (
        filtered.groupby("facility_type")[TARGET]
        .agg(["mean", "size"])
        .sort_values("size", ascending=False)
        .head(12)
        .sort_values("mean")
        .reset_index()
    )
    facility = px.bar(
        facility_summary,
        x="mean",
        y="facility_type",
        orientation="h",
        color_discrete_sequence=["#6366F1"],
        hover_data={"size": True},
        title="Mean Site EUI by Common Facility Type",
    )
    facility.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title="Mean Site EUI",
    )
    style_figure(facility, 420)

    state_sample = filtered.sample(n=min(15000, len(filtered)), random_state=42)
    state_figure = px.box(
        state_sample,
        x="State_Factor",
        y=TARGET,
        color="State_Factor",
        points=False,
        color_discrete_sequence=PALETTE,
        title="Site EUI by State Factor",
    )
    state_figure.update_layout(
        showlegend=False, xaxis_title="State Factor (anonymized)"
    )
    style_figure(state_figure, 360)

    rating_data = filtered[["energy_star_rating", TARGET]].dropna()
    rating_data = rating_data.sample(
        n=min(5000, len(rating_data)), random_state=42
    )
    rating_figure = px.scatter(
        rating_data,
        x="energy_star_rating",
        y=TARGET,
        opacity=0.45,
        color_discrete_sequence=["#2563EB"],
        title="Energy Star Rating vs Site EUI",
    )
    if len(rating_data) > 1:
        slope, intercept = np.polyfit(
            rating_data["energy_star_rating"], rating_data[TARGET], 1
        )
        x_line = np.linspace(
            rating_data["energy_star_rating"].min(),
            rating_data["energy_star_rating"].max(),
            50,
        )
        rating_figure.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name="Linear trend",
                line={"color": "#EF4444", "width": 3},
            )
        )
    style_figure(rating_figure, 360)

    weather_data = (
        filtered[[weather_feature, TARGET]].dropna()
        if weather_feature
        else pd.DataFrame()
    )
    if not weather_data.empty:
        weather_data = weather_data.sample(
            n=min(5000, len(weather_data)), random_state=42
        )
        weather_figure = px.scatter(
            weather_data,
            x=weather_feature,
            y=TARGET,
            opacity=0.4,
            color_discrete_sequence=["#10B981"],
            title=f"Site EUI vs {weather_feature.replace('_', ' ')}",
        )
        style_figure(weather_figure, 360)
    else:
        weather_figure = empty_figure("No weather records for this selection.")

    return (
        histogram,
        violin,
        facility,
        state_figure,
        rating_figure,
        weather_figure,
    )


@app.callback(
    Output("quality-distribution-chart", "figure"),
    Input("quality-feature-select", "value"),
)
def update_quality_distribution(feature):
    if feature not in TRAIN.columns or feature not in TEST.columns:
        return empty_figure("This feature is not shared by train and test.")
    train_values = TRAIN[[feature]].dropna().copy()
    test_values = TEST[[feature]].dropna().copy()
    train_values["Dataset"] = "Train"
    test_values["Dataset"] = "Test"
    combined = pd.concat([train_values, test_values], ignore_index=True)
    figure = px.histogram(
        combined,
        x=feature,
        color="Dataset",
        barmode="overlay",
        opacity=0.62,
        nbins=40,
        color_discrete_sequence=["#2563EB", "#F59E0B"],
        title=f"Train vs Test: {feature}",
    )
    return style_figure(figure, 390)


@app.callback(
    Output("performance-actual-predicted", "figure"),
    Output("performance-residuals", "figure"),
    Output("performance-metric-cards", "children"),
    Input("performance-model-select", "value"),
)
def update_model_details(model_name):
    predictions = np.asarray(VALIDATION_PREDICTIONS[model_name])
    actual = np.asarray(VALIDATION_ACTUAL)
    low = float(min(actual.min(), predictions.min()))
    high = float(max(actual.max(), predictions.max()))

    actual_predicted = go.Figure()
    actual_predicted.add_trace(
        go.Scattergl(
            x=actual,
            y=predictions,
            mode="markers",
            name="Validation rows",
            marker={"color": "#2563EB", "opacity": 0.4, "size": 5},
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
        )
    )
    actual_predicted.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Ideal prediction",
            line={"color": "#EF4444", "dash": "dash"},
        )
    )
    actual_predicted.update_layout(
        title=f"Actual vs Predicted — {model_name}",
        xaxis_title="Actual Site EUI",
        yaxis_title="Predicted Site EUI",
    )
    style_figure(actual_predicted, 390)

    residuals = actual - predictions
    residual_figure = go.Figure(
        go.Scattergl(
            x=predictions,
            y=residuals,
            mode="markers",
            name="Residual",
            marker={"color": "#8B5CF6", "opacity": 0.4, "size": 5},
            hovertemplate="Predicted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        )
    )
    residual_figure.add_hline(y=0, line_dash="dash", line_color="#EF4444")
    residual_figure.update_layout(
        title=f"Residuals — {model_name}",
        xaxis_title="Predicted Site EUI",
        yaxis_title="Actual − predicted",
    )
    style_figure(residual_figure, 390)

    metrics = RESULTS_BY_NAME[model_name]
    metric_cards = dbc.Row(
        [
            dbc.Col(
                kpi_card("RMSE", f"{metrics['rmse']:.2f}", "Lower is better"),
                md=4,
            ),
            dbc.Col(
                kpi_card(
                    "MAE", f"{metrics['mae']:.2f}", "Lower is better", "#10B981"
                ),
                md=4,
            ),
            dbc.Col(
                kpi_card(
                    "R² Score",
                    f"{metrics['r2']:.3f}",
                    "Higher is better",
                    "#8B5CF6",
                ),
                md=4,
            ),
        ]
    )
    return actual_predicted, residual_figure, metric_cards


@app.callback(
    Output("feature-importance-chart", "figure"),
    Input("feature-model-select", "value"),
)
def update_feature_importance(model_name):
    importance_info = FEATURE_IMPORTANCES[model_name]
    importance_data = (
        pd.DataFrame(importance_info["data"])
        .head(15)
        .sort_values("importance")
    )
    figure = px.bar(
        importance_data,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=["#2563EB"],
        title=f"Top Features — {model_name}",
    )
    figure.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title=importance_info["label"],
    )
    return style_figure(figure, 460)


@app.callback(
    Output("feature-relationship-chart", "figure"),
    Input("relationship-x-select", "value"),
    Input("relationship-y-select", "value"),
)
def update_feature_relationship(x_feature, y_feature):
    sample = TRAIN.sample(n=min(5000, len(TRAIN)), random_state=42)
    sample = sample[[x_feature, y_feature, TARGET]].dropna()
    if sample.empty:
        return empty_figure("No complete rows are available for this feature pair.")
    figure = px.scatter(
        sample,
        x=x_feature,
        y=y_feature,
        color=TARGET,
        color_continuous_scale="Viridis",
        opacity=0.65,
        title=f"{y_feature} vs {x_feature} (colored by Site EUI)",
    )
    return style_figure(figure, 430)


@app.callback(
    Output("prediction-output", "children"),
    Input("predict-submit", "n_clicks"),
    State("predict-state", "value"),
    State("predict-class", "value"),
    State("predict-facility", "value"),
    State("predict-year-factor", "value"),
    State("predict-rating", "value"),
    State("predict-area", "value"),
    State("predict-year-built", "value"),
    State("predict-avg-temp", "value"),
    State("predict-hdd", "value"),
    State("predict-cdd", "value"),
    State("predict-elevation", "value"),
    State("predict-precipitation", "value"),
    State("predict-snowfall", "value"),
)
def predict_site_eui(
    n_clicks,
    state_factor,
    building_class,
    facility_type,
    year_factor,
    rating,
    area,
    year_built,
    avg_temp,
    heating_degree_days,
    cooling_degree_days,
    elevation,
    precipitation,
    snowfall,
):
    if not n_clicks:
        return dbc.Alert(
            "Enter building and climate values, then select Predict Site EUI.",
            color="light",
        )

    numeric_values = [
        rating,
        area,
        year_built,
        avg_temp,
        heating_degree_days,
        cooling_degree_days,
        elevation,
        precipitation,
        snowfall,
    ]
    if any(value is None for value in numeric_values):
        return dbc.Alert(
            "Please provide a value for each numeric input.",
            color="warning",
        )

    row = dict(FEATURE_META["numeric_defaults"])
    row.update(FEATURE_META["categorical_defaults"])
    row.update(
        {
            "State_Factor": state_factor,
            "building_class": building_class,
            "facility_type": facility_type,
            "Year_Factor": year_factor,
            "energy_star_rating": rating,
            "floor_area": area,
            "year_built": year_built,
            "avg_temp": avg_temp,
            "heating_degree_days": heating_degree_days,
            "cooling_degree_days": cooling_degree_days,
            "ELEVATION": elevation,
            "precipitation_inches": precipitation,
            "snowfall_inches": snowfall,
        }
    )
    input_frame = pd.DataFrame(
        [row], columns=FEATURE_META["feature_order"]
    )
    prediction = float(BEST_PIPELINE.predict(input_frame)[0])

    return html.Div(
        [
            html.Div(
                "Predicted Site EUI",
                className="text-muted fw-semibold mb-1",
            ),
            html.H2(
                f"{prediction:,.2f}",
                className="fw-bold text-primary",
            ),
            html.P(
                "kBtu per square foot per year",
                className="text-muted small",
            ),
            html.Hr(),
            html.P(f"Model: {BEST_MODEL_NAME}", className="mb-1"),
            html.P(
                "Unspecified fields use training medians or modes.",
                className="text-muted small mb-0",
            ),
        ]
    )


app.layout = dbc.Container(
    [
        dbc.Navbar(
            dbc.Container(
                [
                    dbc.NavbarBrand(
                        "WiDS 2022 — Building Energy Consumption Prediction",
                        className="fw-bold text-white",
                        style={"fontSize": "1.15rem"},
                    ),
                    html.Span(
                        f"Best Model: {BEST_MODEL_NAME} · RMSE "
                        f"{RESULTS_BY_NAME[BEST_MODEL_NAME]['rmse']:.2f}",
                        className="badge bg-light text-dark",
                    ),
                ],
                fluid=True,
            ),
            color="primary",
            dark=True,
            className="wids-navbar mb-4 rounded-bottom shadow-sm",
        ),
        dbc.Tabs(
            id="main-tabs",
            active_tab="tab-overview",
            children=[
                dbc.Tab(label="Overview", tab_id="tab-overview"),
                dbc.Tab(label="Exploratory Data Analysis", tab_id="tab-eda"),
                dbc.Tab(label="Data Quality", tab_id="tab-quality"),
                dbc.Tab(label="Model Performance", tab_id="tab-performance"),
                dbc.Tab(label="Feature Analysis", tab_id="tab-features"),
                dbc.Tab(label="Interactive Prediction", tab_id="tab-prediction"),
            ],
            className="nav-pills mb-2",
        ),
        html.Div(id="tab-content", className="pb-5"),
    ],
    fluid=True,
    className="wids-dashboard",
)


@app.callback(Output("tab-content", "children"), Input("main-tabs", "active_tab"))
def render_page(active_tab):
    page_builders = {
        "tab-overview": build_overview_page,
        "tab-eda": build_eda_page,
        "tab-quality": build_quality_page,
        "tab-performance": build_performance_page,
        "tab-features": build_feature_page,
        "tab-prediction": build_prediction_page,
    }
    return page_builders.get(active_tab, build_overview_page)()


@app.callback(
    Output("eda-target-histogram", "figure"),
    Output("eda-class-violin", "figure"),
    Output("eda-facility-chart", "figure"),
    Output("eda-state-chart", "figure"),
    Output("eda-rating-chart", "figure"),
    Output("eda-weather-chart", "figure"),
    Input("eda-state-filter", "value"),
    Input("eda-class-filter", "value"),
    Input("eda-year-filter", "value"),
    Input("eda-weather-feature", "value"),
)
def update_eda_charts(states, classes, years, weather_feature):
    filtered = filter_training_data(states, classes, years)
    if filtered.empty:
        empty = empty_figure("No records match the selected filters.")
        return empty, empty, empty, empty, empty, empty

    histogram = px.histogram(
        filtered,
        x=TARGET,
        nbins=60,
        color_discrete_sequence=["#2563EB"],
        title="Site EUI Distribution",
    )
    style_figure(histogram, 360)

    violin_data = filtered.sample(n=min(12000, len(filtered)), random_state=42)
    violin = px.violin(
        violin_data,
        x="building_class",
        y=TARGET,
        color="building_class",
        box=True,
        points=False,
        color_discrete_sequence=PALETTE,
        title="Site EUI by Building Class",
    )
    violin.update_yaxes(type="log")
    style_figure(violin, 360)

    facility_summary = (
        filtered.groupby("facility_type")[TARGET]
        .agg(["mean", "size"])
        .sort_values("size", ascending=False)
        .head(12)
        .sort_values("mean")
        .reset_index()
    )
    facility = px.bar(
        facility_summary,
        x="mean",
        y="facility_type",
        orientation="h",
        color_discrete_sequence=["#6366F1"],
        hover_data={"size": True},
        title="Mean Site EUI by Common Facility Type",
    )
    facility.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title="Mean Site EUI",
    )
    style_figure(facility, 420)

    state_sample = filtered.sample(n=min(15000, len(filtered)), random_state=42)
    state_figure = px.box(
        state_sample,
        x="State_Factor",
        y=TARGET,
        color="State_Factor",
        points=False,
        color_discrete_sequence=PALETTE,
        title="Site EUI by State Factor",
    )
    state_figure.update_layout(
        showlegend=False, xaxis_title="State Factor (anonymized)"
    )
    style_figure(state_figure, 360)

    rating_data = filtered[["energy_star_rating", TARGET]].dropna()
    rating_data = rating_data.sample(
        n=min(5000, len(rating_data)), random_state=42
    )
    rating_figure = px.scatter(
        rating_data,
        x="energy_star_rating",
        y=TARGET,
        opacity=0.45,
        color_discrete_sequence=["#2563EB"],
        title="Energy Star Rating vs Site EUI",
    )
    if len(rating_data) > 1:
        slope, intercept = np.polyfit(
            rating_data["energy_star_rating"], rating_data[TARGET], 1
        )
        x_line = np.linspace(
            rating_data["energy_star_rating"].min(),
            rating_data["energy_star_rating"].max(),
            50,
        )
        rating_figure.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name="Linear trend",
                line={"color": "#EF4444", "width": 3},
            )
        )
    style_figure(rating_figure, 360)

    weather_data = (
        filtered[[weather_feature, TARGET]].dropna()
        if weather_feature
        else pd.DataFrame()
    )
    if not weather_data.empty:
        weather_data = weather_data.sample(
            n=min(5000, len(weather_data)), random_state=42
        )
        weather_figure = px.scatter(
            weather_data,
            x=weather_feature,
            y=TARGET,
            opacity=0.4,
            color_discrete_sequence=["#10B981"],
            title=f"Site EUI vs {weather_feature.replace('_', ' ')}",
        )
        style_figure(weather_figure, 360)
    else:
        weather_figure = empty_figure("No weather records for this selection.")

    return (
        histogram,
        violin,
        facility,
        state_figure,
        rating_figure,
        weather_figure,
    )


@app.callback(
    Output("quality-distribution-chart", "figure"),
    Input("quality-feature-select", "value"),
)
def update_quality_distribution(feature):
    if feature not in TRAIN.columns or feature not in TEST.columns:
        return empty_figure("This feature is not shared by train and test.")
    train_values = TRAIN[[feature]].dropna().copy()
    test_values = TEST[[feature]].dropna().copy()
    train_values["Dataset"] = "Train"
    test_values["Dataset"] = "Test"
    combined = pd.concat([train_values, test_values], ignore_index=True)
    figure = px.histogram(
        combined,
        x=feature,
        color="Dataset",
        barmode="overlay",
        opacity=0.62,
        nbins=40,
        color_discrete_sequence=["#2563EB", "#F59E0B"],
        title=f"Train vs Test: {feature}",
    )
    return style_figure(figure, 390)


@app.callback(
    Output("performance-actual-predicted", "figure"),
    Output("performance-residuals", "figure"),
    Output("performance-metric-cards", "children"),
    Input("performance-model-select", "value"),
)
def update_model_details(model_name):
    predictions = np.asarray(VALIDATION_PREDICTIONS[model_name])
    actual = np.asarray(VALIDATION_ACTUAL)
    low = float(min(actual.min(), predictions.min()))
    high = float(max(actual.max(), predictions.max()))

    actual_predicted = go.Figure()
    actual_predicted.add_trace(
        go.Scattergl(
            x=actual,
            y=predictions,
            mode="markers",
            name="Validation rows",
            marker={"color": "#2563EB", "opacity": 0.4, "size": 5},
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
        )
    )
    actual_predicted.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Ideal prediction",
            line={"color": "#EF4444", "dash": "dash"},
        )
    )
    actual_predicted.update_layout(
        title=f"Actual vs Predicted — {model_name}",
        xaxis_title="Actual Site EUI",
        yaxis_title="Predicted Site EUI",
    )
    style_figure(actual_predicted, 390)

    residuals = actual - predictions
    residual_figure = go.Figure(
        go.Scattergl(
            x=predictions,
            y=residuals,
            mode="markers",
            name="Residual",
            marker={"color": "#8B5CF6", "opacity": 0.4, "size": 5},
            hovertemplate="Predicted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        )
    )
    residual_figure.add_hline(y=0, line_dash="dash", line_color="#EF4444")
    residual_figure.update_layout(
        title=f"Residuals — {model_name}",
        xaxis_title="Predicted Site EUI",
        yaxis_title="Actual − predicted",
    )
    style_figure(residual_figure, 390)

    metrics = RESULTS_BY_NAME[model_name]
    metric_cards = dbc.Row(
        [
            dbc.Col(
                kpi_card("RMSE", f"{metrics['rmse']:.2f}", "Lower is better"),
                md=4,
            ),
            dbc.Col(
                kpi_card("MAE", f"{metrics['mae']:.2f}", "Lower is better", "#10B981"),
                md=4,
            ),
            dbc.Col(
                kpi_card("R² Score", f"{metrics['r2']:.3f}", "Higher is better", "#8B5CF6"),
                md=4,
            ),
        ]
    )
    return actual_predicted, residual_figure, metric_cards


@app.callback(
    Output("feature-importance-chart", "figure"),
    Input("feature-model-select", "value"),
)
def update_feature_importance(model_name):
    importance_info = FEATURE_IMPORTANCES[model_name]
    importance_data = (
        pd.DataFrame(importance_info["data"])
        .head(15)
        .sort_values("importance")
    )
    figure = px.bar(
        importance_data,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=["#2563EB"],
        title=f"Top Features — {model_name}",
    )
    figure.update_layout(
        yaxis={"title": "", "autorange": "reversed"},
        xaxis_title=importance_info["label"],
    )
    return style_figure(figure, 460)


@app.callback(
    Output("feature-relationship-chart", "figure"),
    Input("relationship-x-select", "value"),
    Input("relationship-y-select", "value"),
)
def update_feature_relationship(x_feature, y_feature):
    sample = TRAIN.sample(n=min(5000, len(TRAIN)), random_state=42)
    sample = sample[[x_feature, y_feature, TARGET]].dropna()
    if sample.empty:
        return empty_figure("No complete rows are available for this feature pair.")
    figure = px.scatter(
        sample,
        x=x_feature,
        y=y_feature,
        color=TARGET,
        color_continuous_scale="Viridis",
        opacity=0.65,
        title=f"{y_feature} vs {x_feature} (colored by Site EUI)",
    )
    return style_figure(figure, 430)


@app.callback(
    Output("prediction-output", "children"),
    Input("predict-submit", "n_clicks"),
    State("predict-state", "value"),
    State("predict-class", "value"),
    State("predict-facility", "value"),
    State("predict-year-factor", "value"),
    State("predict-rating", "value"),
    State("predict-area", "value"),
    State("predict-year-built", "value"),
    State("predict-avg-temp", "value"),
    State("predict-hdd", "value"),
    State("predict-cdd", "value"),
    State("predict-elevation", "value"),
    State("predict-precipitation", "value"),
    State("predict-snowfall", "value"),
)
def predict_site_eui(
    n_clicks,
    state_factor,
    building_class,
    facility_type,
    year_factor,
    rating,
    area,
    year_built,
    avg_temp,
    heating_degree_days,
    cooling_degree_days,
    elevation,
    precipitation,
    snowfall,
):
    if not n_clicks:
        return dbc.Alert(
            "Enter building and climate values, then select Predict Site EUI.",
            color="light",
        )

    numeric_values = [
        rating,
        area,
        year_built,
        avg_temp,
        heating_degree_days,
        cooling_degree_days,
        elevation,
        precipitation,
        snowfall,
    ]
    if any(value is None for value in numeric_values):
        return dbc.Alert(
            "Please provide a value for each numeric input.",
            color="warning",
        )

    row = dict(FEATURE_META["numeric_defaults"])
    row.update(FEATURE_META["categorical_defaults"])
    row.update(
        {
            "State_Factor": state_factor,
            "building_class": building_class,
            "facility_type": facility_type,
            "Year_Factor": year_factor,
            "energy_star_rating": rating,
            "floor_area": area,
            "year_built": year_built,
            "avg_temp": avg_temp,
            "heating_degree_days": heating_degree_days,
            "cooling_degree_days": cooling_degree_days,
            "ELEVATION": elevation,
            "precipitation_inches": precipitation,
            "snowfall_inches": snowfall,
        }
    )
    input_frame = pd.DataFrame([row], columns=FEATURE_META["feature_order"])
    prediction = float(BEST_PIPELINE.predict(input_frame)[0])

    return html.Div(
        [
            html.Div(
                "Predicted Site EUI",
                className="text-muted fw-semibold mb-1",
            ),
            html.H2(f"{prediction:,.2f}", className="fw-bold text-primary"),
            html.P(
                "kBtu per square foot per year",
                className="text-muted small",
            ),
            html.Hr(),
            html.P(f"Model: {BEST_MODEL_NAME}", className="mb-1"),
            html.P(
                "Unspecified fields use training medians or modes.",
                className="text-muted small mb-0",
            ),
        ]
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
