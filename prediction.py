
from pathlib import Path
from functools import lru_cache

import json
import numpy as np
import pandas as pd

import joblib
import sklearn

from dash import (
    html,
    dcc,
    Input,
    Output,
    ctx
)

import dash_bootstrap_components as dbc


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

DATA_DIR = BASE_DIR / "data" / "processed"

NAVY = "#17324D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"


# ==========================================
# 2. LOAD MODEL AND SUPPORTING DATA
# ==========================================

@lru_cache(maxsize=1)
def load_prediction_resources():

    model_path = MODEL_DIR / "wage_model.joblib"

    metadata_path = (
        MODEL_DIR / "model_metadata.json"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Run train_model.py first."
        )

    with open(
        metadata_path,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    # Verify scikit-learn compatibility.
    if metadata["sklearn_version"] != sklearn.__version__:

        raise RuntimeError(

            "Scikit-learn version mismatch. "

            f"Model version: "
            f"{metadata['sklearn_version']}; "

            f"Current version: "
            f"{sklearn.__version__}. "

            "Use requirements-lock.txt."

        )

    # Load our own locally trained model.
    model = joblib.load(model_path)

    metrics = pd.read_csv(
        MODEL_DIR / "metrics.csv"
    )

    selected = metrics.loc[

        metrics["selected"]
        .astype(str)
        .str.lower()
        .eq("true")

    ]

    if len(selected) != 1:

        raise ValueError(
            "Exactly one selected model is required."
        )

    selected_metrics = (
        selected.iloc[0].to_dict()
    )

    if (

        selected_metrics["model"]

        != metadata["selected_model"]

    ):

        raise ValueError(
            "Model metadata and metrics do not match."
        )

    model_data = pd.read_csv(

        DATA_DIR / "model_data.csv",

        dtype={

            "area_fips": str,

            "state_fips": str

        }

    )

    splits = pd.read_csv(

        MODEL_DIR / "county_splits.csv",

        dtype={"area_fips": str}

    )

    training_counties = set(

        splits.loc[

            splits["split"].eq("train"),

            "area_fips"

        ]

    )

    # Use training observations only for
    # input ranges and supported combinations.
    training_data = model_data.loc[

        model_data["area_fips"].isin(
            training_counties
        )

    ].copy()

    if len(training_data) != metadata["training_rows"]:

        raise ValueError(

            "Training dataset does not match "
            "the saved model metadata."

        )

    return {

        "model": model,

        "metadata": metadata,

        "metrics": selected_metrics,

        "training_data": training_data

    }


# ==========================================
# 3. GET AVAILABLE INPUT OPTIONS
# ==========================================

def get_prediction_options():

    resources = load_prediction_resources()

    metadata = resources["metadata"]

    training = resources["training_data"]

    categories = metadata["category_values"]

    state_records = training[

        ["state_fips", "state_name"]

    ].drop_duplicates()

    state_records = state_records.sort_values(
        "state_name"
    )

    state_options = [

        {

            "label": row["state_name"],

            "value": row["state_fips"]

        }

        for _, row in state_records.iterrows()

    ]

    return {

        "industries": categories["industry"],

        "states": state_options,

        "metro_status": categories["metro_status"]

    }


# ==========================================
# 4. GET DEFAULT PREDICTION INPUTS
# ==========================================

def get_default_inputs():

    resources = load_prediction_resources()

    training = resources["training_data"]

    # Prefer a Michigan manufacturing example.
    subset = training.loc[

        training["industry"].eq("Manufacturing")

        & training["state_fips"].eq("26")

        & training["metro_status"].eq("Metropolitan")

    ]

    if subset.empty:

        subset = training

    # Select a real training observation
    # close to the subgroup's median employment.
    median_employment = subset[
        "annual_avg_emplvl"
    ].median()

    closest = (

        subset["annual_avg_emplvl"]

        .sub(median_employment)

        .abs()

        .idxmin()

    )

    row = subset.loc[closest]

    return {

        "industry": row["industry"],

        "state_fips": row["state_fips"],

        "metro_status": row["metro_status"],

        "employment": float(
            row["annual_avg_emplvl"]
        ),

        "establishments": float(
            row["annual_avg_estabs"]
        )

    }

# ==========================================
# 5. VALIDATE NUMERICAL INPUTS
# ==========================================

def validate_positive_number(value, label):

    if value is None:

        raise ValueError(
            f"{label} is required."
        )

    try:

        number = float(value)

    except (TypeError, ValueError, OverflowError):

        raise ValueError(
            f"{label} must be a valid number."
        )

    if not np.isfinite(number):

        raise ValueError(
            f"{label} must be finite."
        )

    if number <= 0:

        raise ValueError(
            f"{label} must be greater than zero."
        )

    return number


# ==========================================
# 6. PREPARE PREDICTION INPUT
# ==========================================

def build_prediction_input(
    industry,
    state,
    metro,
    employment,
    establishments
):

    resources = load_prediction_resources()

    metadata = resources["metadata"]

    training = resources["training_data"]

    categories = metadata["category_values"]

    if industry not in categories["industry"]:

        raise ValueError(
            "Select a valid industry."
        )

    state = str(state).strip().zfill(2)

    if state not in categories["state_fips"]:

        raise ValueError(
            "Select a valid state."
        )

    if metro not in categories["metro_status"]:

        raise ValueError(
            "Select a valid metropolitan classification."
        )

    employment = validate_positive_number(
        employment,
        "Employment"
    )

    establishments = validate_positive_number(
        establishments,
        "Establishments"
    )

    workers_per_estab = (

        employment / establishments

    )

    if not np.isfinite(workers_per_estab):

        raise ValueError(
            "Invalid workers per establishment."
        )

    # Prepare the same variables used
    # during model training.
    values = {

        "industry": industry,

        "state_fips": state,

        "metro_status": metro,

        "annual_avg_emplvl": employment,

        "annual_avg_estabs": establishments,

        "workers_per_estab": workers_per_estab

    }

    input_df = pd.DataFrame(

        [values],

        columns=metadata["input_features"]

    )

    warnings = []

    selected_features = metadata[
        "selected_features"
    ]

    numerical_ranges = metadata[
        "numerical_ranges"
    ]

    feature_labels = {

        "annual_avg_emplvl": "Employment",

        "annual_avg_estabs": "Establishments",

        "workers_per_estab": "Workplace size"

    }

    # Check whether the numerical inputs
    # fall outside the overall training range.
    for feature, limits in numerical_ranges.items():

        if feature not in selected_features:
            continue

        value = values[feature]

        label = feature_labels.get(
            feature,
            feature
        )

        if (

            value < limits["minimum"]

            or value > limits["maximum"]

        ):

            warnings.append(

                f"{label} ({value:,.2f}) is outside "

                "the model's observed training range "

                f"({limits['minimum']:,.2f} to "

                f"{limits['maximum']:,.2f}). "

                "The prediction may be unreliable."

            )

    # Check whether the particular industry,
    # state and metro combination was observed.
    matching = training.loc[

        training["industry"].eq(industry)

        & training["state_fips"].eq(state)

        & training["metro_status"].eq(metro)

    ]

    if metadata["selected_model"] == "Median Baseline":

        warnings.append(

            "The median baseline was selected. "

            "It returns the same training median wage "

            "regardless of the input characteristics."

        )

    else:

        if matching.empty:

            warnings.append(

                "This industry-state-metro combination "

                "was not observed in the training data. "

                "Interpret the prediction cautiously."

            )

        elif len(matching) < 5:

            warnings.append(

                f"Only {len(matching)} training records "

                "represent this industry-state-metro "

                "combination."

            )

        # Check numerical ranges within
        # the selected geographic subgroup.
        if len(matching) >= 5:

            for feature, label in feature_labels.items():

                if feature not in selected_features:
                    continue

                value = values[feature]

                low = matching[feature].min()

                high = matching[feature].max()

                global_low = numerical_ranges[
                    feature
                ]["minimum"]

                global_high = numerical_ranges[
                    feature
                ]["maximum"]

                if (

                    global_low <= value <= global_high

                    and not low <= value <= high

                ):

                    warnings.append(

                        f"{label} is outside the observed "

                        "range for this particular "

                        "industry-state-metro combination."

                    )

        if metadata["feature_set"] == "Core":

            warnings.append(

                "The selected model uses core features only. "

                "Changing employment or establishment counts "

                "does not affect its predictions."

            )

    return input_df, warnings, len(matching)


# ==========================================
# 7. GENERATE WAGE PREDICTION
# ==========================================

def predict_wage(
    industry,
    state,
    metro,
    employment,
    establishments
):

    resources = load_prediction_resources()

    model = resources["model"]

    metadata = resources["metadata"]

    metrics = resources["metrics"]

    input_df, warnings, matching_count = (

        build_prediction_input(

            industry,

            state,

            metro,

            employment,

            establishments

        )

    )

    # The saved pipeline automatically
    # performs all required preprocessing.
    prediction = float(

        model.predict(input_df)[0]

    )

    if not np.isfinite(prediction):

        raise ValueError(
            "The model produced an invalid prediction."
        )

    if prediction <= 0:

        raise ValueError(

            "The model produced a nonpositive wage. "

            "Try inputs closer to the training data."

        )

    weekly_wage = prediction

    annualized_wage = prediction * 52

    state_code = input_df.iloc[0]["state_fips"]

    state_lookup = resources["training_data"].loc[

        resources["training_data"]["state_fips"].eq(
            state_code
        ),

        "state_name"

    ]

    state_name = (

        state_lookup.iloc[0]

        if not state_lookup.empty

        else state_code

    )

    return {

        "weekly_wage": weekly_wage,

        "annualized_wage": annualized_wage,

        "workers_per_estab": float(

            input_df.iloc[0]["workers_per_estab"]

        ),

        "industry": industry,

        "state": state_name,

        "metro_status": metro,

        "employment": float(employment),

        "establishments": float(establishments),

        "selected_model": metadata["selected_model"],

        "feature_set": metadata["feature_set"],

        "test_mae": float(metrics["test_mae"]),

        "test_rmse": float(metrics["test_rmse"]),

        "test_r2": float(metrics["test_r2"]),

        "cv_mae": float(metrics["cv_mae"]),

        "matching_training_records": matching_count,

        "warnings": warnings

    }

# ==========================================
# 8. HELPER: CREATE METRIC CARD
# ==========================================

def metric_card(label, value, color=BLUE):

    return dbc.Card(

        dbc.CardBody([

            html.Div(

                label,

                className="text-muted small"

            ),

            html.H3(

                value,

                className="mt-2 mb-0",

                style={
                    "color": color,
                    "fontWeight": "700"
                }

            )

        ]),

        className="shadow-sm h-100"

    )


# ==========================================
# 9. BUILD PREDICTION INTERFACE
# ==========================================

def prediction_layout():

    options = get_prediction_options()

    defaults = get_default_inputs()

    resources = load_prediction_resources()

    metadata = resources["metadata"]

    metrics = resources["metrics"]

    return html.Div([

        # Section heading
        html.H3(

            "Interactive County-Industry Wage Predictor",

            style={"color": NAVY}

        ),

        html.P(

            "Explore how industry, geographic location "
            "and workplace characteristics are related "
            "to predicted average weekly wages.",

            className="text-muted"

        ),

        dbc.Badge(

            "Selected model: "
            + metadata["selected_model"],

            color="primary",

            className="mb-3"

        ),

        dbc.Row([

            # ==================================
            # LEFT COLUMN: INPUT CONTROLS
            # ==================================

            dbc.Col(

                dbc.Card(

                    dbc.CardBody([

                        html.H5("Prediction Inputs"),

                        html.Label(
                            "Industry",
                            className="fw-bold mt-3 mb-2"
                        ),

                        dcc.Dropdown(

                            id="wage-industry",

                            options=[

                                {
                                    "label": value,
                                    "value": value
                                }

                                for value in
                                options["industries"]

                            ],

                            value=defaults["industry"],

                            clearable=False

                        ),

                        html.Label(

                            "State",

                            className="fw-bold mt-3 mb-2"

                        ),

                        dcc.Dropdown(

                            id="wage-state",

                            options=options["states"],

                            value=defaults["state_fips"],

                            clearable=False

                        ),

                        html.Label(

                            "Metropolitan status",

                            className="fw-bold mt-3 mb-2"

                        ),

                        dbc.RadioItems(

                            id="wage-metro",

                            options=[

                                {
                                    "label": value,
                                    "value": value
                                }

                                for value in
                                options["metro_status"]

                            ],

                            value=defaults["metro_status"],

                            inline=True

                        ),

                        html.Hr(),

                        html.Label(

                            "Annual average employment",

                            className="fw-bold mb-2"

                        ),

                        dcc.Input(

                            id="wage-employment",

                            type="number",

                            min=1,

                            step=1,

                            value=defaults["employment"],

                            className="form-control"

                        ),

                        html.Small(

                            "Number of jobs in the selected "
                            "county-industry combination.",

                            className="text-muted"

                        ),

                        html.Label(

                            "Annual average establishments",

                            className="fw-bold mt-3 mb-2"

                        ),

                        dcc.Input(

                            id="wage-establishments",

                            type="number",

                            min=1,

                            step=1,

                            value=defaults["establishments"],

                            className="form-control"

                        ),

                        html.Small(

                            "Number of business establishments.",

                            className="text-muted"

                        ),

                        html.Div(

                            id="wage-workplace-size",

                            className="mt-3"

                        ),

                        dbc.Button(

                            "Predict Average Wage",

                            id="wage-predict-button",

                            n_clicks=0,

                            color="primary",

                            className="w-100 mt-3",

                            size="lg"

                        )

                    ]),

                    className="shadow-sm h-100"

                ),

                xs=12,

                lg=5,

                className="mb-3"

            ),

            # ==================================
            # RIGHT COLUMN: PREDICTION RESULTS
            # ==================================

            dbc.Col(

                dbc.Card(

                    dbc.CardBody([

                        html.H5("Prediction Results"),

                        dcc.Loading(

                            html.Div(

                                id="wage-prediction-result",

                                children=dbc.Alert(

                                    "Select your input values "
                                    "and click Predict Average Wage.",

                                    color="info",

                                    className="mt-3"

                                )

                            ),

                            type="circle"

                        ),

                        html.Hr(),

                        html.H5("Selected Model Performance"),

                        dbc.Row([

                            dbc.Col(

                                metric_card(

                                    "Test MAE",

                                    f"${metrics['test_mae']:,.2f}"

                                ),

                                xs=12,

                                md=4,

                                className="mb-2"

                            ),

                            dbc.Col(

                                metric_card(

                                    "Test RMSE",

                                    f"${metrics['test_rmse']:,.2f}"

                                ),

                                xs=12,

                                md=4,

                                className="mb-2"

                            ),

                            dbc.Col(

                                metric_card(

                                    "Test R²",

                                    f"{metrics['test_r2']:.3f}"

                                ),

                                xs=12,

                                md=4,

                                className="mb-2"

                            )

                        ]),

                        html.P(

                            f"The selected model's average absolute "
                            f"prediction error on unseen county-industry "
                            f"records was ${metrics['test_mae']:,.2f} "
                            f"per week.",

                            className="text-muted small mt-2"

                        ),

                        html.Small(

                            "Test MAE is an overall performance "
                            "measurement, not an individual "
                            "prediction confidence interval.",

                            className="text-muted"

                        )

                    ]),

                    className="shadow-sm h-100"

                ),

                xs=12,

                lg=7,

                className="mb-3"

            )

        ]),

        dbc.Alert(

            [

                html.Strong("Research limitation: "),

                "This model estimates county-industry "
                "average weekly wages using disclosed "
                "2024 QCEW records. Predictions do not "
                "represent individual salaries, future wages "
                "or causal effects."

            ],

            color="light",

            className="mt-3"

        )

    ])


# ==========================================
# 10. DISPLAY PREDICTION RESULTS
# ==========================================

def render_prediction(result):

    warning_panel = []

    if result["warnings"]:

        warning_panel = [

            dbc.Alert(

                [

                    html.Strong("Prediction cautions"),

                    html.Ul(

                        [

                            html.Li(message)

                            for message in result["warnings"]

                        ],

                        className="mb-0 mt-2"

                    )

                ],

                color="warning",

                className="mt-3"

            )

        ]

    return html.Div([

        dbc.Row([

            dbc.Col(

                metric_card(

                    "Predicted weekly wage",

                    f"${result['weekly_wage']:,.2f}",

                    BLUE

                ),

                xs=12,

                md=6,

                className="mb-3"

            ),

            dbc.Col(

                metric_card(

                    "Annualized average wage",

                    f"${result['annualized_wage']:,.2f}",

                    GREEN

                ),

                xs=12,

                md=6,

                className="mb-3"

            )

        ]),

        html.H6("Prediction Summary"),

        dbc.Table(

            html.Tbody([

                html.Tr([

                    html.Td("Industry"),

                    html.Td(result["industry"])

                ]),

                html.Tr([

                    html.Td("State"),

                    html.Td(result["state"])

                ]),

                html.Tr([

                    html.Td("Metropolitan status"),

                    html.Td(result["metro_status"])

                ]),

                html.Tr([

                    html.Td("Employment"),

                    html.Td(
                        f"{result['employment']:,.0f}"
                    )

                ]),

                html.Tr([

                    html.Td("Establishments"),

                    html.Td(
                        f"{result['establishments']:,.0f}"
                    )

                ]),

                html.Tr([

                    html.Td("Workers per establishment"),

                    html.Td(
                        f"{result['workers_per_estab']:,.2f}"
                    )

                ]),

                html.Tr([

                    html.Td("Prediction model"),

                    html.Td(result["selected_model"])

                ]),

                html.Tr([

                    html.Td("Selected feature set"),

                    html.Td(result["feature_set"])

                ]),

                html.Tr([

                    html.Td("Matching training records"),

                    html.Td(

                        f"{result['matching_training_records']:,}"

                    )

                ])

            ]),

            striped=True,

            bordered=True,

            responsive=True,

            size="sm"

        ),

        html.P(

            f"The model estimates an average weekly wage "
            f"of ${result['weekly_wage']:,.2f} for "
            f"the selected {result['industry']} scenario "
            f"in {result['state']}.",

            className="mt-3"

        ),

        *warning_panel

    ])


# ==========================================
# 11. REGISTER DASH CALLBACKS
# ==========================================

def register_prediction_callbacks(app):

    # Automatically update workplace size.
    @app.callback(

        Output(

            "wage-workplace-size",

            "children"

        ),

        Input(

            "wage-employment",

            "value"

        ),

        Input(

            "wage-establishments",

            "value"

        )

    )
    def update_workplace_size(
        employment,
        establishments
    ):

        try:

            employment = validate_positive_number(

                employment,

                "Employment"

            )

            establishments = validate_positive_number(

                establishments,

                "Establishments"

            )

            size = employment / establishments

            if not np.isfinite(size):

                raise ValueError(
                    "Invalid workplace size."
                )

            return dbc.Alert(

                [

                    html.Small(
                        "Average workers per establishment"
                    ),

                    html.H4(

                        f"{size:,.2f}",

                        className="mb-0 mt-1"

                    )

                ],

                color="info",

                className="mb-0"

            )

        except ValueError as error:

            return dbc.Alert(

                str(error),

                color="danger",

                className="mb-0"

            )

    # Generate a prediction when the button is clicked.
    @app.callback(

        Output(

            "wage-prediction-result",

            "children"

        ),

        Input(

            "wage-predict-button",

            "n_clicks"

        ),

        Input(

            "wage-industry",

            "value"

        ),

        Input(

            "wage-state",

            "value"

        ),

        Input(

            "wage-metro",

            "value"

        ),

        Input(

            "wage-employment",

            "value"

        ),

        Input(

            "wage-establishments",

            "value"

        ),

        prevent_initial_call=True

    )
    def update_prediction(
        n_clicks,
        industry,
        state,
        metro,
        employment,
        establishments
    ):

        # Clear old predictions when the
        # input scenario changes.
        if ctx.triggered_id != "wage-predict-button":

            return dbc.Alert(

                "Inputs updated. Click Predict Average "
                "Wage to calculate a new estimate.",

                color="info",

                className="mt-3"

            )

        if not n_clicks:

            return dbc.Alert(

                "Click Predict Average Wage.",

                color="info"

            )

        try:

            result = predict_wage(

                industry=industry,

                state=state,

                metro=metro,

                employment=employment,

                establishments=establishments

            )

            return render_prediction(result)

        except ValueError as error:

            return dbc.Alert(

                [

                    html.Strong("Invalid input: "),

                    str(error)

                ],

                color="danger",

                className="mt-3"

            )
