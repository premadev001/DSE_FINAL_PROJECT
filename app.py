
from pathlib import Path

import os
import json

import pandas as pd
import numpy as np

from dash import (
    Dash,
    html,
    dcc,
    Input,
    Output,
    dash_table
)

import dash_bootstrap_components as dbc

import charts as ch

from prediction import (
    prediction_layout,
    register_prediction_callbacks
)
from insights import (
    register_insight_callbacks,
    recommendation_panel
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"

PROJECT_NAME = "The American Wage Landscape"

NAVY = "#17324D"
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"


# ==========================================
# 2. INITIALIZE DASH
# ==========================================

app = Dash(
    __name__,

    external_stylesheets=[
        dbc.themes.FLATLY
    ],

    suppress_callback_exceptions=True,

    title=PROJECT_NAME,

    update_title="Updating analysis...",

    meta_tags=[
        {
            "name": "viewport",
            "content":
                "width=device-width, initial-scale=1"
        }
    ]
)

server = app.server


# ==========================================
# 3. LOAD PROJECT DATA
# ==========================================

DATA = ch.load_data()

COUNTY = DATA["county"]

MONTHLY = DATA["monthly"]

METRICS = DATA["metrics"]

SELECTED = METRICS.loc[
    METRICS["selected"]
    .astype(str)
    .str.lower()
    .eq("true")
].iloc[0]

with open(
    DATA_DIR / "audit.json",
    encoding="utf-8"
) as file:
    AUDIT = json.load(file)


# ==========================================
# 4. RESEARCH QUESTIONS
# ==========================================

RESEARCH_QUESTIONS = {

    1: (
        "How do wages vary across Information "
        "and Technology, Finance, Mining and "
        "Manufacturing industries, and between "
        "metropolitan and nonmetropolitan counties?"
    ),

    2: (
        "Which industries exhibit the largest "
        "differences between unweighted county "
        "median wages and employment-weighted "
        "average wages, and what do these "
        "differences reveal about geographic "
        "employment concentration?"
    ),

    3: (
        "How accurately can industry, geographic "
        "location, metropolitan status, employment "
        "levels and workplace size predict a "
        "county-industry's average weekly wage?"
    ),

    4: (
        "How did the COVID-19 pandemic and "
        "post-pandemic inflation affect workers' "
        "real earnings and purchasing power "
        "across economic periods from 2015 to 2025?"
    ),

    5: (
        "What is the relationship between "
        "labor-market conditions, wage growth "
        "and inflation, and does a tighter labor "
        "market contribute to improved real earnings?"
    )

}


# ==========================================
# 5. DROPDOWN OPTIONS
# ==========================================

INDUSTRY_OPTIONS = [

    {
        "label": industry,
        "value": industry
    }

    for industry in ch.INDUSTRIES

]

ALL_INDUSTRY_OPTIONS = [

    {
        "label": "All industries",
        "value": "All"
    }

] + INDUSTRY_OPTIONS


state_records = (

    COUNTY[
        ["state_fips", "state_name"]
    ]

    .drop_duplicates()

    .sort_values("state_name")

)

STATE_OPTIONS = [

    {
        "label": "All states",
        "value": "All"
    }

] + [

    {
        "label": row["state_name"],
        "value": row["state_fips"]
    }

    for _, row in state_records.iterrows()

]


METRO_OPTIONS = [

    {
        "label": "All classifications",
        "value": "All"
    },

    {
        "label": "Metropolitan",
        "value": "Metropolitan"
    },

    {
        "label": "Nonmetropolitan",
        "value": "Nonmetropolitan"
    }

]


WAGE_MEASURE_OPTIONS = [

    {
        "label": "Unweighted county median",
        "value": "unweighted_median_wage"
    },

    {
        "label": "Unweighted county mean",
        "value": "unweighted_mean_wage"
    },

    {
        "label": "Employment-weighted mean",
        "value": "weighted_avg_wage"
    }

]


# ==========================================
# 6. REUSABLE KPI CARDS
# ==========================================

def kpi_card(label, value, detail=""):

    return html.Div([

        html.Div(
            label,
            className="kpi-label"
        ),

        html.Div(
            value,
            className="kpi-value"
        ),

        html.Div(
            detail,
            className="kpi-detail"
        )

    ], className="kpi-card")


# ==========================================
# 7. RESEARCH SECTION HEADING
# ==========================================

def section_heading(number, title):

    return html.Div([

        html.Div(
            f"RESEARCH QUESTION {number}",
            className="section-eyebrow"
        ),

        html.H2(title),

        html.P(
            RESEARCH_QUESTIONS[number],
            className="research-question"
        )

    ], className="section-heading")


# ==========================================
# 8. REUSABLE DROPDOWN
# ==========================================

def dropdown_field(
    label,
    component_id,
    options,
    value
):

    return html.Div([

        html.Label(
            label,
            className="filter-label",
            htmlFor=component_id
        ),

        dcc.Dropdown(

            id=component_id,

            options=options,

            value=value,

            clearable=False

        )

    ], className="filter-field")


# ==========================================
# 9. REUSABLE YEAR SLIDER
# ==========================================

def year_slider(component_id):

    return html.Div([

        html.Label(
            "Select economic year range",
            className="filter-label"
        ),

        dcc.RangeSlider(

            id=component_id,

            min=2015,

            max=2025,

            step=1,

            value=[2015, 2025],

            marks={

                year: str(year)

                for year in range(2015, 2026)

            },

            allowCross=False,

            updatemode="mouseup",

            tooltip={
                "placement": "bottom"
            }

        )

    ], className="year-slider")


# ==========================================
# 10. REUSABLE CHART CONTAINER
# ==========================================

def graph_card(number, description):

    heights = {
        1: 680,
        5: 650,
        6: 650,
        7: 620,
        10: 680,
        12: 650,
        13: 680,
        14: 650,
        15: 620
    }

    height = heights.get(number, 600)

    return html.Div([

        html.Div(
            f"VISUALIZATION {number:02d}",
            className="chart-number"
        ),

        html.P(
            description,
            className="chart-description"
        ),

        dcc.Loading(
            children=dcc.Graph(
                id=f"chart-{number:02d}",
                responsive=True,

                style={
                    "height": f"{height}px",
                    "width": "100%"
                },

                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "responsive": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename":
                            f"wage_landscape_chart_{number:02d}",
                        "scale": 2
                    }
                }
            ),

            parent_style={
                "height": f"{height}px",
                "width": "100%"
            },

            type="circle"
        ),

        html.Div(
            id=f"insight-{number:02d}",
            className="chart-insight"
        )

    ], className="chart-card")


# def graph_card(number, description):

#     return html.Div([

#         html.Div(
#             f"VISUALIZATION {number:02d}",
#             className="chart-number"
#         ),

#         html.P(
#             description,
#             className="chart-description"
#         ),

#         dcc.Loading(

#             children=dcc.Graph(

#                 id=f"chart-{number:02d}",

#                 responsive=True,

#                 config={

#                     "displaylogo": False,

#                     "scrollZoom": True,

#                     "responsive": True,

#                     "toImageButtonOptions": {

#                         "format": "png",

#                         "filename":
#                             f"wage_landscape_chart_{number:02d}",

#                         "scale": 2

#                     }

#                 }

#             ),

#             type="circle"

#         ),

#         # Dynamic written insights will
#         # be implemented in Phase 10.
#         html.Div(

#             id=f"insight-{number:02d}",

#             className="chart-insight"

#         )

#     ], className="chart-card")


# ==========================================
# 11. REUSABLE DATA TABLE
# ==========================================

def data_table(df, columns=None, page_size=10):

    if columns is not None:

        df = df[columns].copy()

    else:

        df = df.copy()

    # Convert boolean columns into
    # readable text values.
    for column in df.columns:

        if pd.api.types.is_bool_dtype(
            df[column]
        ):

            df[column] = df[column].map({
                True: "Yes",
                False: "No"
            })

    column_definitions = []

    for column in df.columns:

        definition = {

            "name": column.replace(
                "_", " "
            ).title(),

            "id": column

        }

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            definition["type"] = "numeric"

            if (

                "p_value" in column

                or "pvalue" in column

                or column == "hhi"

            ):

                definition["format"] = {
                    "specifier": ".4g"
                }

            elif not pd.api.types.is_integer_dtype(
                df[column]
            ):

                definition["format"] = {
                    "specifier": ",.2f"
                }

        column_definitions.append(
            definition
        )

    # Convert missing values into JSON null.
    records = json.loads(

        df.to_json(
            orient="records"
        )

    )

    return dash_table.DataTable(

        columns=column_definitions,

        data=records,

        page_size=page_size,

        sort_action="native",

        sort_mode="multi",

        style_table={

            "overflowX": "auto"

        },

        style_header={

            "backgroundColor": NAVY,

            "color": "white",

            "fontWeight": "bold",

            "padding": "12px",

            "whiteSpace": "normal",

            "height": "auto"

        },

        style_cell={

            "fontFamily": "Arial, sans-serif",

            "fontSize": "13px",

            "padding": "10px",

            "textAlign": "left",

            "minWidth": "125px",

            "maxWidth": "260px",

            "whiteSpace": "normal",

            "height": "auto",

            "border": "1px solid #E2E8F0"

        },

        style_data_conditional=[

            {

                "if": {
                    "row_index": "odd"
                },

                "backgroundColor": "#F5F7FA"

            }

        ]

    )


# ==========================================
# 12. TABLE SECTION
# ==========================================

def table_section(
    title,
    df,
    columns=None,
    note=""
):

    return html.Div([

        html.H4(title),

        html.P(
            note,
            className="text-muted small"
        ),

        data_table(df, columns)

    ], className="content-card")


# ==========================================
# 13. READ GENERATED RESEARCH FINDINGS
# ==========================================

def read_text(path):

    if not path.exists():

        return (
            "Research output unavailable. "
            "Run the corresponding analysis script."
        )

    return path.read_text(
        encoding="utf-8"
    )


def findings_section(title, path):

    return html.Details([

        html.Summary(title),

        html.Pre(
            read_text(path),
            className="research-text"
        )

    ], className="findings-section")

# ==========================================
# TAB 1: INDUSTRY AND GEOGRAPHY
# ==========================================

def tab_geography():

    industry_test = pd.read_csv(
        DATA_DIR / "industry_test.csv"
    )

    metro_tests = DATA["metro_tests"]

    return html.Div([

        section_heading(
            1,
            "Industry & Geographic Wage Disparities"
        ),

        html.Div([

            dropdown_field(

                "Industry — county map",

                "geo-industry",

                INDUSTRY_OPTIONS,

                "Information"

            ),

            dropdown_field(

                "State",

                "geo-state",

                STATE_OPTIONS,

                "All"

            ),

            dropdown_field(

                "Metro status — map and box plot",

                "geo-metro",

                METRO_OPTIONS,

                "All"

            ),

            dropdown_field(

                "Wage measurement — bar chart",

                "geo-measure",

                WAGE_MEASURE_OPTIONS,

                "unweighted_median_wage"

            )

        ], className="filter-panel filter-grid"),

        graph_card(

            1,

            "Explore county-level average weekly "
            "wages for the selected industry."

        ),

        html.Div([

            graph_card(

                2,

                "Compare metropolitan and "
                "nonmetropolitan wages across industries."

            ),

            graph_card(

                3,

                "Examine industry wage distributions, "
                "quartiles, medians and outliers."

            )

        ], className="chart-grid"),

        table_section(

            "Industry Wage Hypothesis Test",

            industry_test,

            columns=[

                "test",

                "matched_counties",

                "statistic",

                "p_value",

                "kendall_w",

                "significant"

            ],

            note=(

                "Full national sample. The Friedman "
                "test compares industries within "
                "counties with all four wage records."

            )

        ),

        table_section(

            "Metropolitan Wage Hypothesis Tests",

            metro_tests,

            columns=[

                "industry",

                "metro_count",

                "nonmetro_count",

                "metro_median",

                "nonmetro_median",

                "adjusted_p_value",

                "rank_biserial",

                "effect_magnitude",

                "significant"

            ],

            note=(

                "Full national sample. Mann–Whitney "
                "U tests with Holm-adjusted p-values."

            )

        ),

        html.Div(

            "Industry refers to NAICS sectors. "
            "Information is not equivalent to "
            "the entire technology sector. "

            "Results describe disclosed private-sector "
            "county records.",

            className="method-note"

        )

    ], className="tab-content")


# ==========================================
# TAB 2: WAGES AND CONCENTRATION
# ==========================================

def tab_concentration():

    validation = pd.read_csv(
        DATA_DIR / "bls_validation.csv"
    )

    summary = DATA["wages"]

    return html.Div([

        section_heading(

            2,

            "Weighted Wages & Employment Concentration"

        ),

        html.Div([

            dropdown_field(

                "Industry — treemap and Pareto",

                "con-industry",

                INDUSTRY_OPTIONS,

                "Information"

            ),

            dropdown_field(

                "State",

                "con-state",

                STATE_OPTIONS,

                "All"

            ),

            dropdown_field(

                "Metropolitan status",

                "con-metro",

                METRO_OPTIONS,

                "All"

            )

        ], className="filter-panel filter-grid"),

        graph_card(

            4,

            "Compare the unweighted county median "
            "with employment-weighted average wages."

        ),

        html.Div([

            graph_card(

                5,

                "Rectangle size represents employment. "
                "Color represents average weekly wages. "
                "Click a state to explore its counties."

            ),

            graph_card(

                6,

                "Identify the number of counties "
                "accounting for 50% and 80% "
                "of observed industry employment."

            )

        ], className="chart-grid"),

        table_section(

            "National Weighted Wage Comparison",

            summary,

            columns=[

                "industry",

                "county_count",

                "unweighted_median_wage",

                "unweighted_mean_wage",

                "weighted_avg_wage",

                "weighted_median_gap_pct",

                "weighted_mean_gap",

                "mean_median_gap"

            ],

            note=(

                "National results for all four "
                "industries, independent of chart filters. "
                "Wages are measured in dollars per week."

            )

        ),

        table_section(

            "Geographic Employment Concentration",

            summary,

            columns=[

                "industry",

                "hhi",

                "effective_counties",

                "top_10_employment_share_pct",

                "counties_for_50_pct_employment",

                "counties_for_80_pct_employment",

                "employment_wage_spearman"

            ],

            note=(

                "National disclosed county records. "
                "Higher HHI indicates greater observed "
                "geographic employment concentration."

            )

        ),

        table_section(

            "Validation Against Official BLS Figures",

            validation,

            columns=[

                "industry",

                "weighted_avg_wage",

                "reconstructed_weighted_wage",

                "official_bls_wage",

                "validation_gap",

                "validation_gap_pct",

                "employment_coverage_pct",

                "payroll_coverage_pct"

            ],

            note=(

                "Comparison with published national "
                "2024 private-sector QCEW wages. "
                "Suppressed or geographically unallocated "
                "records may explain discrepancies."

            )

        ),

        findings_section(

            "View complete wage research findings",

            DATA_DIR / "research_insights.txt"

        ),

        html.Div(

            "Weighted-median differences reflect "
            "both employment weighting and the shape "
            "of county wage distributions. They do not "
            "independently prove geographic concentration.",

            className="method-note"

        )

    ], className="tab-content")


# ==========================================
# TAB 3: MACHINE LEARNING
# ==========================================

def tab_machine_learning():

    subgroup = pd.read_csv(
        MODEL_DIR / "subgroup_metrics.csv"
    )

    tuning = pd.read_csv(
        MODEL_DIR / "hyperparameter_results.csv"
    )

    feature_comparison = (

        tuning.groupby(
            ["model", "feature_set"],
            as_index=False
        )["cv_mae"]

        .min()

    )

    return html.Div([

        section_heading(

            3,

            "Machine Learning & Wage Prediction"

        ),

        html.Div([

            kpi_card(

                "Selected model",

                SELECTED["model"],

                "Lowest grouped CV MAE"

            ),

            kpi_card(

                "Test MAE",

                f"${SELECTED['test_mae']:,.2f}",

                "Average absolute weekly error"

            ),

            kpi_card(

                "Test RMSE",

                f"${SELECTED['test_rmse']:,.2f}",

                "Root mean squared error"

            ),

            kpi_card(

                "Test R²",

                f"{SELECTED['test_r2']:.3f}",

                "Held-out county performance"

            )

        ], className="kpi-grid"),

        table_section(

            "Machine Learning Model Comparison",

            METRICS,

            columns=[

                "model",

                "feature_set",

                "cv_mae",

                "cv_mae_std",

                "train_mae",

                "test_mae",

                "test_rmse",

                "test_r2",

                "improvement_vs_baseline_pct",

                "selected"

            ],

            note=(

                "Three regression algorithms and "
                "a median baseline. Model selection "
                "uses five-fold county-grouped "
                "cross-validation."

            )

        ),

        html.Div([

            dropdown_field(

                "Test-set industry",

                "ml-industry",

                ALL_INDUSTRY_OPTIONS,

                "All"

            ),

            dropdown_field(

                "Test-set metro status",

                "ml-metro",

                METRO_OPTIONS,

                "All"

            ),

            html.Div([

                html.Label(

                    "Histogram bin count (approx.)",

                    className="filter-label"

                ),

                dcc.Slider(

                    id="ml-bins",

                    min=10,

                    max=60,

                    step=5,

                    value=35,

                    marks={

                        10: "10",

                        35: "35",

                        60: "60"

                    }

                )

            ], className="filter-field")

        ], className="filter-panel filter-grid"),

        html.Div([

            graph_card(

                7,

                "Evaluate how closely predictions "
                "match actual wages in unseen counties."

            ),

            graph_card(

                8,

                "Investigate residuals, large "
                "prediction errors and model bias."

            )

        ], className="chart-grid"),

        html.Div([

            dropdown_field(

                "Feature importance method",

                "ml-importance",

                [

                    {

                        "label": "Individual features",

                        "value": "Individual"

                    },

                    {

                        "label": "Grouped features",

                        "value": "Grouped"

                    }

                ],

                "Individual"

            )

        ], className="filter-panel"),

        graph_card(

            9,

            "Identify which features contribute most "
            "to model performance on the complete "
            "held-out test dataset."

        ),

        table_section(

            "Core vs. Full Feature Set",

            feature_comparison,

            note=(

                "Comparing the minimum cross-validation "
                "MAE achieved by each feature set."

            )

        ),

        table_section(

            "Model Performance by Subgroup",

            subgroup,

            columns=[

                "group_type",

                "group_name",

                "observations",

                "mae",

                "rmse",

                "r2",

                "mean_residual"

            ],

            note=(

                "Selected model performance across "
                "industries and metro classifications."

            )

        ),

        # Integrate the complete working predictor
        # implemented in Phase 8.
        html.Div(

            prediction_layout(),

            className="content-card predictor-section"

        ),

        findings_section(

            "View complete machine learning findings",

            MODEL_DIR / "model_insights.txt"

        )

    ], className="tab-content")

# ==========================================
# TAB 4: INFLATION AND PURCHASING POWER
# ==========================================

def tab_purchasing_power():

    periods = DATA["periods"]

    power = pd.read_csv(

        DATA_DIR / "purchasing_power_summary.csv"

    )

    extremes = pd.read_csv(

        DATA_DIR / "economic_extremes.csv"

    )

    total = power.iloc[0]

    return html.Div([

        section_heading(

            4,

            "Inflation & Purchasing Power"

        ),

        html.Div([

            kpi_card(

                "Nominal earnings change",

                f"{total['nominal_hourly_change_pct']:+.2f}%",

                "January 2015 – December 2025"

            ),

            kpi_card(

                "Consumer price change",

                f"{total['cpi_change_pct']:+.2f}%",

                "January 2015 – December 2025"

            ),

            kpi_card(

                "Real hourly earnings change",

                f"{total['real_hourly_change_pct']:+.2f}%",

                "Inflation-adjusted hourly earnings"

            ),

            kpi_card(

                "Real weekly earnings change",

                f"{total['real_weekly_change_pct']:+.2f}%",

                "Accounting for average weekly hours"

            )

        ], className="kpi-grid"),

        html.Div(

            year_slider("power-years"),

            className="filter-panel"

        ),

        graph_card(

            10,

            "Compare nominal earnings, real earnings "
            "and consumer prices using January 2015 "
            "as the common index base."

        ),

        graph_card(

            11,

            "Identify months when inflation-adjusted "
            "hourly earnings increased or decreased "
            "relative to the same month one year earlier."

        ),

        graph_card(

            12,

            "Explore the cumulative index-point "
            "changes in real hourly earnings across "
            "different economic periods."

        ),

        table_section(

            "Economic Period Comparison",

            periods,

            columns=[

                "economic_period",

                "calendar_months",

                "valid_real_growth_months",

                "avg_inflation",

                "avg_nominal_wage_growth",

                "avg_real_wage_growth",

                "avg_real_weekly_growth",

                "negative_months",

                "cumulative_real_change_pct"

            ],

            note=(

                "Full-period statistics. Growth "
                "measurements are year-over-year "
                "percentages unless otherwise specified."

            )

        ),

        table_section(

            "Economic Turning Points",

            extremes,

            columns=[

                "measurement",

                "date",

                "value"

            ],

            note=(

                "Full 2015–2025 period. Growth and "
                "inflation values are percentages. "
                "Labor-market tightness is a ratio."

            )

        ),

        html.Div(

            "Real earnings measure average purchasing "
            "power after inflation. Changes in the "
            "composition of the workforce may also "
            "affect observed average earnings. "
            "Missing official observations are retained "
            "rather than fabricated.",

            className="method-note"

        )

    ], className="tab-content")


# ==========================================
# TAB 5: LABOR MARKET DYNAMICS
# ==========================================

def tab_labor_market():

    regression = DATA["regression"]

    regression_metrics = DATA[
        "regression_metrics"
    ]

    vif = pd.read_csv(

        DATA_DIR / "regression_vif.csv"

    )

    tightness_results = regression.loc[

        regression["variable"].eq(
            "tightness_lag1"
        )

    ].copy()

    return html.Div([

        section_heading(

            5,

            "Labor Market Dynamics"

        ),

        html.Div([

            year_slider(
                "labor-years"
            ),

            dropdown_field(

                "Correlation method",

                "labor-correlation",

                [

                    {

                        "label":
                            "Pearson — linear correlation",

                        "value": "pearson"

                    },

                    {

                        "label":
                            "Spearman — rank correlation",

                        "value": "spearman"

                    }

                ],

                "pearson"

            )

        ], className="filter-panel"),

        html.Div([

            graph_card(

                13,

                "Investigate the relationships between "
                "unemployment, inflation, hiring, "
                "wage growth and labor-market tightness."

            ),

            graph_card(

                14,

                "Each bubble represents one month. "
                "Bubble size represents hiring rate, "
                "and color represents economic period."

            )

        ], className="chart-grid"),

        html.Div([

            dropdown_field(

                "Regression model — full period",

                "labor-model",

                [

                    {

                        "label":
                            "Real earnings — primary model",

                        "value":
                            "real_growth_primary"

                    },

                    {

                        "label":
                            "Real earnings — extended model",

                        "value":
                            "real_growth_extended"

                    },

                    {

                        "label":
                            "Nominal earnings model",

                        "value":
                            "nominal_growth"

                    },

                    {

                        "label":
                            "Inflation model",

                        "value":
                            "inflation_growth"

                    }

                ],

                "real_growth_extended"

            ),

            html.Small(

                "Regression results use the full "
                "2015–2025 estimation period and "
                "are independent of the year slider.",

                className="text-muted"

            )

        ], className="filter-panel"),

        graph_card(

            15,

            "Examine regression coefficients and "
            "95% HAC confidence intervals. "
            "Intervals crossing zero indicate "
            "insufficient statistical evidence "
            "at the corresponding 5% level."

        ),

        table_section(

            "Labor Market Tightness — Regression Results",

            tightness_results,

            columns=[

                "model",

                "coefficient",

                "std_error",

                "p_value",

                "ci_lower",

                "ci_upper",

                "significant"

            ],

            note=(

                "Coefficients measure percentage-point "
                "changes in outcome growth per "
                "one-standard-deviation increase "
                "in the lagged predictor."

            )

        ),

        table_section(

            "Regression Model Performance",

            regression_metrics,

            columns=[

                "model",

                "observations",

                "r_squared",

                "adjusted_r_squared",

                "hac_lags",

                "rmse_in_sample"

            ],

            note=(

                "These are explanatory regression "
                "models, not the county-level "
                "machine learning prediction models."

            )

        ),

        table_section(

            "Multicollinearity Diagnostics",

            vif,

            columns=[

                "model",

                "variable",

                "vif"

            ],

            note=(

                "VIF values above 5 indicate a potential "
                "multicollinearity concern. Interpret "
                "extended model coefficients cautiously."

            )

        ),

        html.Div(

            "Correlation and lagged regression identify "
            "statistical associations. They do not "
            "establish that labor-market conditions "
            "cause changes in real earnings.",

            className="method-note"

        )

    ], className="tab-content")


# ==========================================
# TAB 6: RESEARCH SUMMARY
# ==========================================

def tab_summary():

    audit_labels = {

        "qcew_original_records":
            "Original QCEW records",

        "county_records_before_cleaning":
            "County records before cleaning",

        "county_exact_duplicates_removed":
            "Exact duplicates removed",

        "county_suppressed_records":
            "Suppressed records excluded",

        "county_invalid_wage_employment_records":
            "Invalid wage/employment records excluded",

        "county_records_without_rucc":
            "Records without RUCC matches",

        "county_records_without_map":
            "Records without county map matches",

        "county_wage_outliers":
            "Wage outliers flagged and retained",

        "county_final_records":
            "Final county-industry records",

        "unique_counties":
            "Unique counties represented",

        "model_ready_records":
            "Machine learning records",

        "national_final_records":
            "National benchmark records",

        "monthly_final_records":
            "Monthly economic calendar records"

    }

    audit_df = pd.DataFrame([

        {

            "data_preparation_step": label,

            "record_count": AUDIT.get(key)

        }

        for key, label in audit_labels.items()

    ])

    industry_df = pd.DataFrame([

        {

            "industry": name,

            "record_count": count

        }

        for name, count in

        AUDIT["industry_counts"].items()

    ])

    metro_df = pd.DataFrame([

        {

            "metro_status": name,

            "record_count": count

        }

        for name, count in

        AUDIT["metro_status_counts"].items()

    ])

    sources = [

        (
            "BLS Quarterly Census of Employment "
            "and Wages (QCEW)",
            "https://www.bls.gov/cew/"
        ),

        (
            "BLS Current Employment Statistics (CES)",
            "https://www.bls.gov/ces/"
        ),

        (
            "BLS Consumer Price Index (CPI-U)",
            "https://www.bls.gov/cpi/"
        ),

        (
            "BLS Current Population Survey (CPS)",
            "https://www.bls.gov/cps/"
        ),

        (
            "BLS Job Openings and Labor Turnover "
            "Survey (JOLTS)",
            "https://www.bls.gov/jlt/"
        ),

        (
            "USDA Rural-Urban Continuum Codes",
            "https://www.ers.usda.gov/data-products/"
            "rural-urban-continuum-codes/"
        ),

        (
            "U.S. Census County Boundaries",
            "https://www.census.gov/geographies/"
            "mapping-files/2024/geo/"
            "carto-boundary-file.html"
        )

    ]

    return html.Div([

        html.Div([

            html.Div(

                "RESEARCH OVERVIEW",

                className="section-eyebrow"

            ),

            html.H2(

                "Research Summary & Methodology"

            ),

            html.P(

                "Review the research findings, data "
                "preparation methods, analytical "
                "approach and project limitations."

            )

        ], className="section-heading"),

        html.Div([

            html.H4(

                "Project Introduction"

            ),

            html.P(

                "The American Wage Landscape "
                "investigates economic disparities "
                "across industries and geographic "
                "regions in the United States. "
                "It also examines purchasing power, "
                "labor-market conditions and "
                "the predictability of county-level wages."

            ),

            html.H5("Research Questions"),

            html.Ol([

                html.Li(question)

                for question in

                RESEARCH_QUESTIONS.values()

            ], className="research-list")

        ], className="content-card"),

        html.Div([

            html.H4("Key Research Findings"),

            findings_section(

                "RQ1 and RQ2 — Wages and concentration",

                DATA_DIR / "research_insights.txt"

            ),

            findings_section(

                "Statistical findings — RQ1, RQ2, RQ4, RQ5",

                DATA_DIR / "statistical_insights.txt"

            ),

            findings_section(

                "RQ3 — Machine learning findings",

                MODEL_DIR / "model_insights.txt"

            )

        ], className="content-card"),

        table_section(

            "Data Cleaning & Preparation Audit",

            audit_df,

            note=(

                "Actual record counts generated "
                "during Task 2 data preparation."

            )

        ),

        html.Div([

            table_section(

                "Final Industry Distribution",

                industry_df

            ),

            table_section(

                "Metropolitan Classification",

                metro_df

            )

        ], className="chart-grid"),

        html.Div([

            html.H4("Data Preparation Methodology"),

            html.Ol([

                html.Li(
                    "Reading large QCEW datasets in chunks."
                ),

                html.Li(
                    "Preserving five-digit geographic FIPS."
                ),

                html.Li(
                    "Filtering 2024 private-sector records."
                ),

                html.Li(
                    "Selecting four NAICS industry sectors."
                ),

                html.Li(
                    "Removing overlapping geographic aggregates."
                ),

                html.Li(
                    "Excluding suppressed or invalid wages."
                ),

                html.Li(
                    "Removing duplicate county-industry records."
                ),

                html.Li(
                    "Merging QCEW with USDA RUCC and "
                    "Census geographic boundaries."
                ),

                html.Li(
                    "Investigating wage outliers with IQR."
                ),

                html.Li(
                    "Engineering workplace size and "
                    "employment-related features."
                ),

                html.Li(
                    "Aligning monthly economic observations."
                ),

                html.Li(
                    "Calculating inflation-adjusted earnings "
                    "and year-over-year growth."
                ),

                html.Li(
                    "Calculating labor-market tightness."
                )

            ], className="research-list")

        ], className="content-card"),

        html.Div([

            html.H4("Analytical Methods"),

            html.Ul([

                html.Li(

                    "RQ1: Descriptive statistics, "
                    "Friedman test, Mann–Whitney U "
                    "tests and effect sizes."

                ),

                html.Li(

                    "RQ2: Weighted and unweighted "
                    "wages, BLS validation, HHI and "
                    "employment concentration analysis."

                ),

                html.Li(

                    "RQ3: Ridge Regression, Random "
                    "Forest, Gradient Boosting and "
                    "county-grouped model validation."

                ),

                html.Li(

                    "RQ4: Inflation adjustment, "
                    "real earnings growth and "
                    "economic period comparisons."

                ),

                html.Li(

                    "RQ5: Pearson and Spearman "
                    "correlation, lagged regression, "
                    "HAC confidence intervals and VIF."

                )

            ], className="research-list")

        ], className="content-card"),
        
        recommendation_panel(),
        
        html.Div([

            html.H4("Practical Applications"),

            html.Ul([

                html.Li(

                    "Helping researchers identify "
                    "geographic wage disparities."

                ),

                html.Li(

                    "Supporting regional workforce "
                    "and economic development studies."

                ),

                html.Li(

                    "Helping employers explore "
                    "industry wage benchmarks."

                ),

                html.Li(

                    "Providing workers with information "
                    "about aggregate purchasing power."

                ),

                html.Li(

                    "Demonstrating how machine learning "
                    "can estimate county-industry wages."

                )

            ], className="research-list")

        ], className="content-card"),

        html.Div([

            html.H4("Research Limitations"),

            html.Ul([

                html.Li(

                    "Suppressed QCEW records reduce "
                    "geographic employment coverage."

                ),

                html.Li(

                    "County-industry average wages "
                    "do not represent individual salaries."

                ),

                html.Li(

                    "Information is not a comprehensive "
                    "definition of the technology industry."

                ),

                html.Li(

                    "National monthly earnings series "
                    "do not separately measure each "
                    "of the four selected industries."

                ),

                html.Li(

                    "Average earnings may change "
                    "because of workforce composition."

                ),

                html.Li(

                    "The machine learning model is "
                    "based on 2024 observations and "
                    "is not a future wage forecast."

                ),

                html.Li(

                    "Regression and correlation results "
                    "do not establish causation."

                )

            ], className="research-list")

        ], className="content-card"),

        html.Div([

            html.H4("Official Data Sources"),

            html.Ul([

                html.Li(

                    html.A(

                        label,

                        href=url,

                        target="_blank",

                        rel="noopener noreferrer"

                    )

                )

                for label, url in sources

            ], className="research-list")

        ], className="content-card"),

        html.Div([

            html.H4("Team Contributions"),

            html.P(

                "Team member names and individual "
                "contributions will be added before "
                "final submission."

            )

        ], className="content-card")

    ], className="tab-content")

# ==========================================
# 14. TAB CONFIGURATION
# ==========================================

TAB_CONFIG = [

    (
        "Industry & Geography",
        "geography"
    ),

    (
        "Wages & Concentration",
        "concentration"
    ),

    (
        "Machine Learning",
        "machine-learning"
    ),

    (
        "Inflation & Purchasing Power",
        "purchasing-power"
    ),

    (
        "Labor Market Dynamics",
        "labor-market"
    ),

    (
        "Research Summary",
        "summary"
    )

]


TAB_BUILDERS = {

    "geography":
        tab_geography,

    "concentration":
        tab_concentration,

    "machine-learning":
        tab_machine_learning,

    "purchasing-power":
        tab_purchasing_power,

    "labor-market":
        tab_labor_market,

    "summary":
        tab_summary

}

# ==========================================
# 14b. ADDITIONAL VISUALIZATIONS (16-19)
# OEWS range plot and bubble chart in a new
# tab; violin plot added to Industry &
# Geography; calendar heatmap added to
# Labor Market Dynamics. See extras.py.
# ==========================================

import extras

TAB_CONFIG.insert(
    5,
    ("Occupations (OEWS)", "occupations")
)

TAB_BUILDERS["occupations"] = extras.tab_occupations

TAB_BUILDERS["geography"] = extras.extend(
    tab_geography, extras.violin_section
)

TAB_BUILDERS["labor-market"] = extras.extend(
    tab_labor_market, extras.heatmap_section
)

extras.register_callbacks(app)


# ==========================================
# 15. WEBSITE HEADER
# ==========================================

def build_header():

    return html.Header([

        html.Div(

            "UNITED STATES ECONOMIC DATA ANALYTICS",

            className="hero-eyebrow"

        ),

        html.H1(

            PROJECT_NAME,

            className="hero-title"

        ),

        html.P(

            "Industry Wages, Employment Concentration, "
            "Labor Markets and Purchasing Power",

            className="hero-subtitle"

        ),

        html.P(

            "Exploring where Americans earn more, "
            "how jobs are geographically distributed, "
            "and whether rising wages translate "
            "into stronger purchasing power.",

            className="hero-description"

        ),

        html.Div([

            html.Span("County analysis: 2024"),

            html.Span("Economic trends: 2015–2025"),

            html.Span("5 research questions"),

            html.Span("19 visualizations")

        ], className="hero-tags")

    ], className="hero")


# ==========================================
# 16. MAIN DASHBOARD KPIs
# ==========================================

def build_overview():

    return html.Div([

        kpi_card(

            "County-industry records",

            f"{len(COUNTY):,}",

            "Disclosed QCEW wage observations"

        ),

        kpi_card(

            "Unique counties",

            f"{COUNTY['area_fips'].nunique():,}",

            "Geographic coverage"

        ),

        kpi_card(

            "Industry sectors",

            str(COUNTY["industry"].nunique()),

            "Information, Finance, Mining, Manufacturing"

        ),

        kpi_card(

            "Selected prediction model",

            SELECTED["model"],

            f"Test MAE: ${SELECTED['test_mae']:,.2f}"

        )

    ], className="kpi-grid")


# ==========================================
# 17. COMPLETE APPLICATION LAYOUT
# ==========================================

app.layout = html.Div([

    build_header(),

    html.Main([

        build_overview(),

        html.Div([

            dcc.Tabs(

                id="research-tabs",

                value="geography",

                children=[

                    dcc.Tab(

                        label=label,

                        value=value,

                        className="research-tab",

                        selected_className=
                            "research-tab-selected"

                    )

                    for label, value in TAB_CONFIG

                ],

                className="research-tabs"

            ),

            # Load the selected research tab
            # instead of rendering all charts at once.
            html.Div(

                id="tab-content"

            )

        ], className="dashboard-navigation")

    ], className="dashboard-main"),

    html.Footer([

        html.H5(

            PROJECT_NAME

        ),

        html.P(

            "Data sources: Bureau of Labor Statistics, "
            "USDA Economic Research Service and "
            "U.S. Census Bureau."

        ),

        html.Small(

            "Academic research project | "
            "Python, Plotly Dash and Scikit-learn"

        )

    ], className="dashboard-footer")

], className="dashboard-wrapper")


# ==========================================
# 18. TAB NAVIGATION CALLBACK
# ==========================================

@app.callback(

    Output(
        "tab-content",
        "children"
    ),

    Input(
        "research-tabs",
        "value"
    )

)
def render_tab(selected_tab):

    builder = TAB_BUILDERS.get(

        selected_tab,

        tab_geography

    )

    return builder()


# ==========================================
# 19. RQ1: GEOGRAPHIC CHART CALLBACKS
# ==========================================

@app.callback(

    Output("chart-01", "figure"),

    Output("chart-02", "figure"),

    Output("chart-03", "figure"),

    Input("geo-industry", "value"),

    Input("geo-state", "value"),

    Input("geo-metro", "value"),

    Input("geo-measure", "value")

)
def update_geography(
    industry,
    state,
    metro,
    measure
):

    map_figure = ch.chart_01_map(

        industry=industry,

        state=state,

        metro=metro

    )

    metro_figure = ch.chart_02_metro(

        state=state,

        measure=measure,

        industry="All"

    )

    box_figure = ch.chart_03_box(

        industry="All",

        state=state,

        metro=metro

    )

    return (

        map_figure,

        metro_figure,

        box_figure

    )


# ==========================================
# 20. RQ2: CONCENTRATION CALLBACKS
# ==========================================

@app.callback(

    Output("chart-04", "figure"),

    Output("chart-05", "figure"),

    Output("chart-06", "figure"),

    Input("con-industry", "value"),

    Input("con-state", "value"),

    Input("con-metro", "value")

)
def update_concentration(
    industry,
    state,
    metro
):

    dumbbell = ch.chart_04_dumbbell(

        state=state,

        metro=metro

    )

    treemap = ch.chart_05_treemap(

        industry=industry,

        state=state,

        metro=metro

    )

    pareto = ch.chart_06_pareto(

        industry=industry,

        state=state,

        metro=metro

    )

    return dumbbell, treemap, pareto


# ==========================================
# 21. RQ3: PREDICTION EVALUATION CALLBACKS
# ==========================================

@app.callback(

    Output("chart-07", "figure"),

    Output("chart-08", "figure"),

    Input("ml-industry", "value"),

    Input("ml-metro", "value"),

    Input("ml-bins", "value")

)
def update_ml_charts(
    industry,
    metro,
    bins
):

    scatter = ch.chart_07_predictions(

        industry=industry,

        metro=metro

    )

    histogram = ch.chart_08_residuals(

        industry=industry,

        metro=metro,

        bins=bins

    )

    return scatter, histogram


@app.callback(

    Output("chart-09", "figure"),

    Input("ml-importance", "value")

)
def update_importance(
    importance_type
):

    return ch.chart_09_importance(

        importance_type=importance_type

    )


# ==========================================
# 22. RQ4: PURCHASING POWER CALLBACKS
# ==========================================

@app.callback(

    Output("chart-10", "figure"),

    Output("chart-11", "figure"),

    Output("chart-12", "figure"),

    Input("power-years", "value")

)
def update_purchasing_power(years):

    start_year, end_year = years

    earnings = ch.chart_10_earnings(

        start_year,

        end_year

    )

    purchasing_power = (

        ch.chart_11_purchasing_power(

            start_year,

            end_year

        )

    )

    waterfall = ch.chart_12_waterfall(

        start_year,

        end_year

    )

    return (

        earnings,

        purchasing_power,

        waterfall

    )


# ==========================================
# 23. RQ5: LABOR MARKET CALLBACKS
# ==========================================

@app.callback(

    Output("chart-13", "figure"),

    Output("chart-14", "figure"),

    Input("labor-years", "value"),

    Input("labor-correlation", "value")

)
def update_labor_market(
    years,
    method
):

    start_year, end_year = years

    heatmap = ch.chart_13_correlation(

        start_year,

        end_year,

        method=method

    )

    bubble = ch.chart_14_tightness(

        start_year,

        end_year

    )

    return heatmap, bubble


@app.callback(

    Output("chart-15", "figure"),

    Input("labor-model", "value")

)
def update_regression(model_name):

    return ch.chart_15_coefficients(

        model=model_name

    )


# ==========================================
# 24. CONNECT INTERACTIVE WAGE PREDICTOR
# ==========================================

register_prediction_callbacks(app)

register_insight_callbacks(app)


# ==========================================
# 25. RUN COMPLETE APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(

        os.environ.get("PORT", 8080)

    )

    app.run(

        host="0.0.0.0",

        port=port,

        debug=False

    )
