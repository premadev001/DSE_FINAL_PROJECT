
from pathlib import Path
from functools import lru_cache

import json
import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"

WAGE = "annual_avg_wkly_wage"

EMPLOYMENT = "annual_avg_emplvl"

INDUSTRIES = [
    "Information",
    "Finance",
    "Mining",
    "Manufacturing"
]

PERIODS = [
    "Pre-pandemic",
    "Pandemic disruption",
    "Recovery and inflation surge",
    "Post-surge adjustment"
]


# ==========================================
# COLORBLIND-FRIENDLY COLORS
# ==========================================

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
RED = "#D55E00"
NAVY = "#17324D"
GRAY = "#78909C"
BACKGROUND = "#F5F7FA"

PALETTE = [
    BLUE,
    ORANGE,
    GREEN,
    PURPLE,
    SKY,
    RED
]

INDUSTRY_COLORS = {
    "Information": BLUE,
    "Finance": GREEN,
    "Mining": ORANGE,
    "Manufacturing": PURPLE
}

METRO_COLORS = {
    "Metropolitan": BLUE,
    "Nonmetropolitan": ORANGE,
    "Unknown": GRAY
}

PERIOD_COLORS = {
    "Pre-pandemic": BLUE,
    "Pandemic disruption": RED,
    "Recovery and inflation surge": ORANGE,
    "Post-surge adjustment": GREEN
}

SOURCE_QCEW = (
    "Source: BLS QCEW 2024, disclosed private-sector records"
)

SOURCE_GEO = (
    "Source: BLS QCEW 2024, USDA RUCC 2023, "
    "U.S. Census county boundaries"
)

SOURCE_ML = (
    "Source: Grouped held-out county test set, QCEW 2024"
)

SOURCE_ECON = (
    "Source: BLS CES and CPI-U, seasonally adjusted"
)

SOURCE_LABOR = (
    "Source: BLS CES, CPI-U, CPS and JOLTS"
)


# ==========================================
# LOAD DATA WITH CACHING
# ==========================================

@lru_cache(maxsize=1)
def load_data():

    data = {}

    county_types = {
        "area_fips": str,
        "state_fips": str,
        "industry_code": str
    }

    data["county"] = pd.read_csv(
        DATA_DIR / "county.csv",
        dtype=county_types
    )

    data["monthly"] = pd.read_csv(
        DATA_DIR / "monthly.csv",
        parse_dates=["date"]
    ).sort_values("date")

    data["wages"] = pd.read_csv(
        DATA_DIR / "wage_summary.csv"
    )

    data["metro"] = pd.read_csv(
        DATA_DIR / "metro_summary.csv"
    )

    data["metro_tests"] = pd.read_csv(
        DATA_DIR / "metro_tests.csv"
    )

    data["concentration"] = pd.read_csv(
        DATA_DIR / "employment_concentration.csv",
        dtype=county_types
    )

    data["periods"] = pd.read_csv(
        DATA_DIR / "period_summary.csv"
    )

    data["regression"] = pd.read_csv(
        DATA_DIR / "regression.csv"
    )

    data["regression_metrics"] = pd.read_csv(
        DATA_DIR / "regression_metrics.csv"
    )

    data["predictions"] = pd.read_csv(
        MODEL_DIR / "test_predictions.csv",
        dtype={
            "area_fips": str,
            "state_fips": str
        }
    )

    data["metrics"] = pd.read_csv(
        MODEL_DIR / "metrics.csv"
    )

    data["importance"] = pd.read_csv(
        MODEL_DIR / "importance.csv"
    )

    data["joint_importance"] = pd.read_csv(
        MODEL_DIR / "joint_importance.csv"
    )

    with open(
        DATA_DIR / "counties.geojson",
        encoding="utf-8"
    ) as file:

        data["geojson"] = json.load(file)

    return data


# ==========================================
# SHARED CHART STYLING
# ==========================================

def style_chart(
    fig,
    title,
    source,
    height=480
):

    fig.update_layout(

        title={
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "font": {
                "size": 19,
                "color": NAVY
            },
            "y": 0.98,
            "yanchor": "top",
        },

        template="plotly_white",

        font={
            "family": "Arial, sans-serif",
            "size": 12,
            "color": NAVY
        },

        paper_bgcolor="#FFFFFF",

        plot_bgcolor="#FFFFFF",

        colorway=PALETTE,

        height=height,

        margin={
            "l": 75,
            "r": 55,
            "t": 150,
            "b": 155
        },

        # legend={
        #     "orientation": "h",
        #     "yanchor": "bottom",
        #     "y": 1.02,
        #     "xanchor": "right",
        #     "x": 1
        # },

        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0,
            "font": {
                "size": 11
            }
        },

        hoverlabel={
            "bgcolor": NAVY,
            "font_color": "#FFFFFF"
        },

        separators=".,"

    )

    fig.add_annotation(

        text=source,

        xref="paper",

        yref="paper",

        x=0,

        y=0,
        yshift=-120,
        yanchor="bottom",

        xanchor="left",

        showarrow=False,

        font={
            "size": 10,
            "color": "#64748B"
        }

    )

    return fig


# ==========================================
# EMPTY CHART HANDLING
# ==========================================

def empty_chart(title, message="No data available."):

    fig = go.Figure()

    fig.add_annotation(

        text=message,

        x=0.5,
        y=0.5,

        xref="paper",
        yref="paper",

        showarrow=False,

        font={
            "size": 16,
            "color": GRAY
        }

    )

    fig.update_xaxes(visible=False)

    fig.update_yaxes(visible=False)

    return style_chart(
        fig,
        title,
        "",
        height=420
    )


# ==========================================
# FILTER COUNTY DATA
# ==========================================

def filter_counties(
    industry="All",
    state="All",
    metro="All"
):

    df = load_data()["county"].copy()

    if industry not in ("All", None):

        df = df[
            df["industry"].eq(industry)
        ]

    if state not in ("All", None):

        df = df[
            df["state_fips"].eq(
                str(state).zfill(2)
            )
            |
            df["state_name"].eq(state)
        ]

    if metro not in ("All", None):

        df = df[
            df["metro_status"].eq(metro)
        ]

    return df.copy()


# ==========================================
# FILTER MONTHLY DATA
# ==========================================

def filter_monthly(
    start_year=2015,
    end_year=2025
):

    df = load_data()["monthly"].copy()

    return df.loc[

        df["date"].dt.year.between(

            int(start_year),

            int(end_year)

        )

    ].copy()


# ==========================================
# FILTER TEST PREDICTIONS
# ==========================================

def filter_predictions(
    industry="All",
    metro="All"
):

    df = load_data()["predictions"].copy()

    if industry not in ("All", None):

        df = df[
            df["industry"].eq(industry)
        ]

    if metro not in ("All", None):

        df = df[
            df["metro_status"].eq(metro)
        ]

    return df.copy()


# ==========================================
# CALCULATE WAGES FOR FILTERED DATA
# ==========================================

def summarize_wages(df, group_columns):

    records = []

    for keys, group in df.groupby(
        group_columns,
        observed=True
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        result = dict(
            zip(group_columns, keys)
        )

        weights = group[EMPLOYMENT]

        result.update({

            "county_count":

                group["area_fips"].nunique(),

            "total_employment":

                weights.sum(),

            "unweighted_median_wage":

                group[WAGE].median(),

            "unweighted_mean_wage":

                group[WAGE].mean(),

            "weighted_avg_wage":

                np.average(
                    group[WAGE],
                    weights=weights
                )

        })

        result["weighted_median_gap_pct"] = (

            (
                result["weighted_avg_wage"]
                / result["unweighted_median_wage"]
                - 1
            ) * 100

        )

        records.append(result)

    return pd.DataFrame(records)


# ==========================================
# METADATA FOR CHARTS
# ==========================================

CHART_TITLES = {

    1: "Geographic Wage Distribution",

    2: "Metropolitan Wage Comparison",

    3: "Industry Wage Distribution",

    4: "Weighted vs. Unweighted Wages",

    5: "Geographic Employment Concentration",

    6: "Cumulative Employment Concentration",

    7: "Actual vs. Predicted Wages",

    8: "Prediction Error Distribution",

    9: "Wage Prediction Feature Importance",

    10: "Nominal Wages, Real Wages and CPI",

    11: "Purchasing Power Gains and Losses",

    12: "Purchasing Power Across Economic Periods",

    13: "Labor Market Correlation Matrix",

    14: "Labor Market Tightness vs. Real Earnings",

    15: "Factors Associated with Real Earnings"

}

# ==========================================
# CHART 1: COUNTY CHOROPLETH MAP
# ==========================================

def chart_01_map(
    industry="Information",
    state="All",
    metro="All"
):

    title = "1. Geographic Wage Distribution"

    # One industry is necessary to avoid
    # overlapping values for the same county.
    if industry in ("All", None):
        industry = "Information"

    df = filter_counties(
        industry,
        state,
        metro
    )

    geojson = load_data()["geojson"]

    available_ids = {

        str(feature["properties"]["GEOID"])

        for feature in geojson["features"]

    }

    df = df[
        df["area_fips"].isin(available_ids)
    ].copy()

    if df.empty:

        return empty_chart(title)

    # Only include geographic features
    # needed for the selected records.
    selected_ids = set(df["area_fips"])

    selected_geojson = {

        "type": "FeatureCollection",

        "features": [

            feature

            for feature in geojson["features"]

            if str(
                feature["properties"]["GEOID"]
            ) in selected_ids

        ]

    }

    fig = px.choropleth(

        df,

        geojson=selected_geojson,

        locations="area_fips",

        featureidkey="properties.GEOID",

        color=WAGE,

        scope="usa",

        color_continuous_scale="Cividis",

        hover_name="county_name",

        hover_data={

            "state_name": True,

            "industry": True,

            "metro_status": True,

            EMPLOYMENT: ":,",

            WAGE: ":$,.0f",

            "area_fips": False

        },

        labels={

            WAGE: "Weekly wage ($)",

            EMPLOYMENT: "Employment",

            "state_name": "State",

            "metro_status": "Metro status"

        }

    )

    fig.update_traces(
        marker_line_width=0.15
    )

    fig.update_geos(

        showlakes=True,

        lakecolor="#EAF1F7"

    )

    fig.update_coloraxes(
        colorbar_tickprefix="$"
    )

    return style_chart(

        fig,

        f"{title} — {industry}",

        SOURCE_GEO,

        height=610

    )


# ==========================================
# CHART 2: GROUPED BAR CHART
# ==========================================

def chart_02_metro(
    state="All",
    measure="unweighted_median_wage",
    industry="All"
):

    title = "2. Metropolitan Wage Comparison"

    df = filter_counties(
        industry=industry,
        state=state
    )

    df = df[
        df["metro_status"].isin([
            "Metropolitan",
            "Nonmetropolitan"
        ])
    ]

    if df.empty:
        return empty_chart(title)

    summary = summarize_wages(

        df,

        ["industry", "metro_status"]

    )

    measure_labels = {

        "unweighted_median_wage":
            "County median weekly wage",

        "unweighted_mean_wage":
            "County mean weekly wage",

        "weighted_avg_wage":
            "Employment-weighted weekly wage"

    }

    if measure not in measure_labels:
        measure = "unweighted_median_wage"

    fig = px.bar(

        summary,

        x="industry",

        y=measure,

        color="metro_status",

        barmode="group",

        color_discrete_map=METRO_COLORS,

        category_orders={
            "industry": INDUSTRIES,
            "metro_status": [
                "Metropolitan",
                "Nonmetropolitan"
            ]
        },

        text_auto="$.0f",

        hover_data={

            "county_count": ":,",

            "total_employment": ":,",

            measure: ":$,.0f"

        },

        labels={

            measure: measure_labels[measure],

            "industry": "Industry",

            "metro_status": "Metro status",

            "county_count": "Counties",

            "total_employment": "Employment"

        }

    )

    fig.update_yaxes(
        tickprefix="$",
        rangemode="tozero"
    )

    return style_chart(

        fig,

        title,

        SOURCE_GEO

    )


# ==========================================
# CHART 3: BOX PLOT
# ==========================================

def chart_03_box(
    industry="All",
    state="All",
    metro="All"
):

    title = "3. Industry Wage Distribution"

    df = filter_counties(
        industry,
        state,
        metro
    )

    if df.empty:
        return empty_chart(title)

    fig = px.box(

        df,

        x="industry",

        y=WAGE,

        color="industry",

        color_discrete_map=INDUSTRY_COLORS,

        category_orders={
            "industry": INDUSTRIES
        },

        points="outliers",

        hover_data=[
            "county_name",
            "state_name",
            "metro_status"
        ],

        labels={

            WAGE: "Average weekly wage ($)",

            "industry": "Industry",

            "county_name": "County",

            "state_name": "State"

        }

    )

    fig.update_traces(
        boxmean=True
    )

    fig.update_layout(
        showlegend=False
    )

    fig.update_yaxes(
        tickprefix="$"
    )

    return style_chart(

        fig,

        title,

        SOURCE_QCEW

    )

# ==========================================
# CHART 4: DUMBBELL CHART
# ==========================================

def chart_04_dumbbell(
    state="All",
    metro="All"
):

    title = "4. Weighted vs. Unweighted Wages"

    df = filter_counties(
        state=state,
        metro=metro
    )

    if df.empty:
        return empty_chart(title)

    summary = summarize_wages(
        df,
        ["industry"]
    )

    summary = summary.sort_values(

        "weighted_median_gap_pct",

        key=lambda values: values.abs()

    )

    fig = go.Figure()

    # Connecting line for each industry.
    for _, row in summary.iterrows():

        fig.add_trace(

            go.Scatter(

                x=[

                    row["unweighted_median_wage"],

                    row["weighted_avg_wage"]

                ],

                y=[
                    row["industry"],
                    row["industry"]
                ],

                mode="lines",

                line={
                    "color": "#B8C5D0",
                    "width": 4
                },

                hoverinfo="skip",

                showlegend=False

            )

        )

    # Unweighted county median markers.
    fig.add_trace(

        go.Scatter(

            x=summary[
                "unweighted_median_wage"
            ],

            y=summary["industry"],

            mode="markers",

            name="Unweighted county median",

            marker={
                "size": 14,
                "color": BLUE,
                "symbol": "circle"
            },

            hovertemplate=(
                "%{y}<br>"
                "County median: $%{x:,.2f}"
                "<extra></extra>"
            )

        )

    )

    # Employment-weighted wage markers.
    fig.add_trace(

        go.Scatter(

            x=summary["weighted_avg_wage"],

            y=summary["industry"],

            mode="markers",

            name="Employment-weighted mean",

            marker={
                "size": 15,
                "color": ORANGE,
                "symbol": "diamond"
            },

            customdata=summary[

                [
                    "weighted_median_gap_pct",
                    "county_count"
                ]

            ].to_numpy(),

            hovertemplate=(

                "%{y}<br>"

                "Weighted wage: $%{x:,.2f}<br>"

                "Gap: %{customdata[0]:+.2f}%<br>"

                "Counties: %{customdata[1]:,.0f}"

                "<extra></extra>"

            )

        )

    )

    fig.update_xaxes(

        title="Average weekly wage ($)",

        tickprefix="$"

    )

    fig.update_yaxes(

        title="Industry",

        categoryorder="array",

        categoryarray=summary[
            "industry"
        ].tolist()

    )

    return style_chart(

        fig,

        title,

        SOURCE_QCEW

    )


# ==========================================
# CHART 5: EMPLOYMENT TREEMAP
# ==========================================

def chart_05_treemap(
    industry="Information",
    state="All",
    metro="All"
):

    title = "5. Geographic Employment Concentration"

    if industry in ("All", None):
        industry = "Information"

    df = filter_counties(
        industry,
        state,
        metro
    )

    if df.empty:
        return empty_chart(title)

    df["county_label"] = (

        df["county_name"]

        + " ("

        + df["area_fips"]

        + ")"

    )

    df["employment_share_pct"] = (

        df[EMPLOYMENT]

        / df[EMPLOYMENT].sum()

        * 100

    )

    fig = px.treemap(

        df,

        path=[
            "state_name",
            "county_label"
        ],

        values=EMPLOYMENT,

        color=WAGE,

        color_continuous_scale="Cividis",

        hover_data={

            EMPLOYMENT: ":,",

            WAGE: ":$,.0f"

        },

        labels={

            EMPLOYMENT: "Employment",

            WAGE: "Weekly wage ($)",

            "state_name": "State",

            "county_label": "County"

        }

    )

    fig.update_traces(

        textinfo="label+percent root",

        root_color="#F1F5F9",

        tiling={
            "pad": 2
        }

    )

    fig.update_coloraxes(
        colorbar_tickprefix="$"
    )

    return style_chart(

        fig,

        f"{title} — {industry}",

        SOURCE_QCEW,

        height=560

    )


# ==========================================
# CHART 6: PARETO CHART
# ==========================================

def chart_06_pareto(
    industry="Information",
    state="All",
    metro="All"
):

    title = "6. Cumulative Employment Concentration"

    if industry in ("All", None):
        industry = "Information"

    df = filter_counties(
        industry,
        state,
        metro
    )

    if df.empty:
        return empty_chart(title)

    df = df.sort_values(

        [EMPLOYMENT, "area_fips"],

        ascending=[False, True]

    ).reset_index(drop=True)

    df["rank"] = np.arange(
        1,
        len(df) + 1
    )

    df["share"] = (

        df[EMPLOYMENT]

        / df[EMPLOYMENT].sum()

        * 100

    )

    df["cumulative"] = (

        df["share"].cumsum()

    )

    counties_50 = int(

        np.searchsorted(
            df["cumulative"].to_numpy(),
            50
        ) + 1

    )

    counties_80 = int(

        np.searchsorted(
            df["cumulative"].to_numpy(),
            80
        ) + 1

    )

    fig = make_subplots(

        specs=[
            [{"secondary_y": True}]
        ]

    )

    fig.add_trace(

        go.Bar(

            x=df["rank"],

            y=df["share"],

            name="County employment share",

            marker_color=BLUE,

            customdata=df[

                [
                    "county_name",
                    "state_name",
                    EMPLOYMENT
                ]

            ].to_numpy(),

            hovertemplate=(

                "Rank: %{x}<br>"

                "%{customdata[0]}, "

                "%{customdata[1]}<br>"

                "Employment: %{customdata[2]:,.0f}<br>"

                "Share: %{y:.2f}%"

                "<extra></extra>"

            )

        ),

        secondary_y=False

    )

    fig.add_trace(

        go.Scatter(

            x=df["rank"],

            y=df["cumulative"],

            mode="lines",

            name="Cumulative employment",

            line={
                "color": ORANGE,
                "width": 3
            },

            hovertemplate=(

                "Counties: %{x:,.0f}<br>"

                "Cumulative share: %{y:.2f}%"

                "<extra></extra>"

            )

        ),

        secondary_y=True

    )

    for threshold, count, color in [

        (50, counties_50, GREEN),

        (80, counties_80, RED)

    ]:

        fig.add_trace(

            go.Scatter(

                x=[count],

                y=[
                    df.loc[
                        count - 1,
                        "cumulative"
                    ]
                ],

                mode="markers",

                name=f"{threshold}%: {count:,} counties",

                marker={
                    "color": color,
                    "size": 11,
                    "symbol": "diamond"
                },

                hovertemplate=(

                    "%{x} counties<br>"

                    "Cumulative share: %{y:.2f}%"

                    "<extra></extra>"

                )

            ),

            secondary_y=True

        )

        fig.add_shape(

            type="line",

            xref="paper",

            yref="y2",

            x0=0,

            x1=1,

            y0=threshold,

            y1=threshold,

            line={
                "color": color,
                "dash": "dash",
                "width": 1
            }

        )

    fig.update_xaxes(

        title="Counties ranked by employment"

    )

    fig.update_yaxes(

        title="County employment share (%)",

        ticksuffix="%",

        rangemode="tozero",

        secondary_y=False

    )

    fig.update_yaxes(

        title="Cumulative employment (%)",

        range=[0, 105],

        ticksuffix="%",

        secondary_y=True

    )

    return style_chart(

        fig,

        f"{title} — {industry}",

        SOURCE_QCEW,

        height=530

    )

# ==========================================
# CHART 7: ACTUAL VS PREDICTED SCATTER
# ==========================================

def chart_07_predictions(
    industry="All",
    metro="All"
):

    title = "7. Actual vs. Predicted Wages"

    df = filter_predictions(
        industry,
        metro
    )

    if df.empty:
        return empty_chart(title)

    fig = px.scatter(

        df,

        x="actual_wage",

        y="predicted_wage",

        color="industry",

        color_discrete_map=INDUSTRY_COLORS,

        hover_name="county_name",

        hover_data={

            "state_name": True,

            "metro_status": True,

            "actual_wage": ":$,.2f",

            "predicted_wage": ":$,.2f",

            "absolute_error": ":$,.2f"

        },

        labels={

            "actual_wage":
                "Actual weekly wage ($)",

            "predicted_wage":
                "Predicted weekly wage ($)",

            "industry": "Industry",

            "absolute_error": "Absolute error"

        },

        opacity=0.65

    )

    lower = float(

        min(
            df["actual_wage"].min(),
            df["predicted_wage"].min()
        )

    )

    upper = float(

        max(
            df["actual_wage"].max(),
            df["predicted_wage"].max()
        )

    )

    padding = max(
        (upper - lower) * 0.05,
        1
    )

    fig.add_trace(

        go.Scatter(

            x=[lower, upper],

            y=[lower, upper],

            mode="lines",

            name="Perfect prediction",

            line={
                "color": GRAY,
                "dash": "dash",
                "width": 2
            }

        )

    )

    fig.update_xaxes(

        tickprefix="$",

        range=[
            lower - padding,
            upper + padding
        ]

    )

    fig.update_yaxes(

        tickprefix="$",

        range=[
            lower - padding,
            upper + padding
        ],

        scaleanchor="x",

        scaleratio=1

    )

    return style_chart(

        fig,

        title,

        SOURCE_ML,

        height=560

    )


# ==========================================
# CHART 8: RESIDUAL HISTOGRAM
# ==========================================

def chart_08_residuals(
    industry="All",
    metro="All",
    bins=35
):

    title = "8. Prediction Error Distribution"

    df = filter_predictions(
        industry,
        metro
    )

    if df.empty:
        return empty_chart(title)

    fig = px.histogram(

        df,

        x="residual",

        nbins=int(bins),

        color_discrete_sequence=[BLUE],

        labels={

            "residual":
                "Residual: actual minus predicted ($)"

        }

    )

    fig.update_traces(

        marker_line_color="white",

        marker_line_width=0.5

    )

    fig.add_vline(

        x=0,

        line_color=GRAY,

        line_dash="dash",

        annotation_text="Zero error"

    )

    mean_residual = df["residual"].mean()

    fig.add_vline(

        x=mean_residual,

        line_color=RED,

        line_width=2,

        annotation_text=(

            f"Mean: ${mean_residual:,.1f}"

        ),

        annotation_position="bottom right"

    )

    fig.update_layout(
        bargap=0.05
    )

    fig.update_xaxes(
        tickprefix="$"
    )

    fig.update_yaxes(
        title="Number of test observations"
    )

    return style_chart(

        fig,

        title,

        SOURCE_ML

    )


# ==========================================
# CHART 9: FEATURE IMPORTANCE
# ==========================================

def chart_09_importance(
    importance_type="Individual"
):

    title = "9. Wage Prediction Feature Importance"

    if importance_type == "Grouped":

        df = load_data()[
            "joint_importance"
        ].copy()

        label_column = "feature_group"

    else:

        df = load_data()[
            "importance"
        ].copy()

        label_column = "feature_label"

    if df.empty:
        return empty_chart(title)

    df = df.sort_values(
        "importance_mean"
    )

    fig = go.Figure(

        go.Bar(

            x=df["importance_mean"],

            y=df[label_column],

            orientation="h",

            marker_color=[

                BLUE if value >= 0 else RED

                for value in df[
                    "importance_mean"
                ]

            ],

            error_x={

                "type": "data",

                "array": df["importance_std"],

                "visible": True,

                "color": GRAY

            },

            text=[

                f"${value:,.2f}"

                for value in df[
                    "importance_mean"
                ]

            ],

            textposition="auto",

            customdata=df[
                ["importance_std"]
            ].to_numpy(),

            hovertemplate=(

                "%{y}<br>"

                "Mean increase in MAE: "

                "$%{x:,.2f}<br>"

                "Permutation SD: "

                "$%{customdata[0]:,.2f}"

                "<extra></extra>"

            )

        )

    )

    fig.add_vline(

        x=0,

        line_color=GRAY,

        line_dash="dash"

    )

    fig.update_xaxes(

        title="Increase in MAE after permutation ($)",

        tickprefix="$"

    )

    fig.update_yaxes(

        title="Predictor",

        automargin=True

    )

    return style_chart(

        fig,

        f"{title} — {importance_type}",

        SOURCE_ML

    )

# ==========================================
# HELPER: ECONOMIC PERIOD BACKGROUNDS
# ==========================================

def add_economic_periods(
    fig,
    start_year,
    end_year
):

    period_ranges = [

        (
            "2015-01-01",
            "2019-12-31",
            BLUE,
            "Pre-pandemic"
        ),

        (
            "2020-01-01",
            "2020-12-31",
            RED,
            "Pandemic"
        ),

        (
            "2021-01-01",
            "2022-12-31",
            ORANGE,
            "Inflation surge"
        ),

        (
            "2023-01-01",
            "2025-12-31",
            GREEN,
            "Post-surge"
        )

    ]

    start = pd.Timestamp(
        f"{start_year}-01-01"
    )

    end = pd.Timestamp(
        f"{end_year}-12-31"
    )

    for x0, x1, color, label in period_ranges:

        left = max(
            pd.Timestamp(x0),
            start
        )

        right = min(
            pd.Timestamp(x1),
            end
        )

        if left <= right:

            fig.add_vrect(

                x0=left,

                x1=right,

                fillcolor=color,

                opacity=0.07,

                line_width=0,

                layer="below"

            )

    return fig


# ==========================================
# CHART 10: MULTI-SERIES LINE CHART
# ==========================================

def chart_10_earnings(
    start_year=2015,
    end_year=2025
):

    title = "10. Nominal Wages, Real Wages and CPI"

    df = filter_monthly(
        start_year,
        end_year
    )

    if df.empty:
        return empty_chart(title)

    fig = go.Figure()

    series = [

        (
            "nominal_earnings_index",
            "Nominal hourly earnings",
            BLUE,
            "solid"
        ),

        (
            "real_earnings_index",
            "Real hourly earnings",
            GREEN,
            "dash"
        ),

        (
            "cpi_index",
            "Consumer prices (CPI-U)",
            ORANGE,
            "dot"
        )

    ]

    for column, name, color, dash in series:

        fig.add_trace(

            go.Scatter(

                x=df["date"],

                y=df[column],

                mode="lines",

                name=name,

                line={

                    "color": color,

                    "width": 3,

                    "dash": dash

                },

                connectgaps=False,

                hovertemplate=(

                    "%{x|%b %Y}<br>"

                    + name

                    + ": %{y:.2f}"

                    + "<extra></extra>"

                )

            )

        )

    fig.add_hline(

        y=100,

        line_dash="dash",

        line_color=GRAY,

        opacity=0.6

    )

    add_economic_periods(

        fig,

        start_year,

        end_year

    )

    fig.update_xaxes(

        title="Year",

        tickformat="%Y",

        rangeslider_visible=True

    )

    fig.update_yaxes(

        title="Index (January 2015 = 100)"

    )

    fig.update_layout(

        hovermode="x unified"

    )

    return style_chart(

        fig,

        title,

        SOURCE_ECON,

        height=570

    )


# ==========================================
# CHART 11: DIVERGING AREA CHART
# ==========================================

def chart_11_purchasing_power(
    start_year=2015,
    end_year=2025
):

    title = "11. Purchasing Power Gains and Losses"

    df = filter_monthly(
        start_year,
        end_year
    )

    if df["real_wage_growth_yoy"].dropna().empty:

        return empty_chart(title)

    # Insert zero crossings between adjacent
    # valid months for accurate area shading.
    points = []

    previous_date = None

    previous_value = None

    for date, value in zip(

        df["date"],

        df["real_wage_growth_yoy"]

    ):

        if (

            previous_date is not None

            and pd.notna(previous_value)

            and pd.notna(value)

            and previous_value * value < 0

        ):

            fraction = (

                abs(previous_value)

                / (
                    abs(previous_value)
                    + abs(value)
                )

            )

            crossing = (

                previous_date

                + (date - previous_date)
                * fraction

            )

            points.append(
                (crossing, 0.0)
            )

        points.append(
            (date, value)
        )

        previous_date = date

        previous_value = value

    area = pd.DataFrame(

        points,

        columns=["date", "growth"]

    )

    positive = area["growth"].clip(
        lower=0
    )

    negative = area["growth"].clip(
        upper=0
    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=area["date"],

            y=positive,

            mode="lines",

            fill="tozeroy",

            name="Purchasing power gain",

            line={
                "color": BLUE,
                "width": 1
            },

            fillcolor="rgba(0,114,178,0.55)",

            connectgaps=False,

            hoverinfo="skip"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=area["date"],

            y=negative,

            mode="lines",

            fill="tozeroy",

            name="Purchasing power loss",

            line={
                "color": RED,
                "width": 1
            },

            fillcolor="rgba(213,94,0,0.55)",

            connectgaps=False,

            hoverinfo="skip"

        )

    )

    # Use original observations for hover labels.
    fig.add_trace(

        go.Scatter(

            x=df["date"],

            y=df["real_wage_growth_yoy"],

            mode="markers",

            marker={
                "size": 5,
                "color": NAVY
            },

            name="Observed monthly value",

            showlegend=False,

            hovertemplate=(

                "%{x|%b %Y}<br>"

                "Real earnings growth: %{y:+.2f}%"

                "<extra></extra>"

            )

        )

    )

    fig.add_hline(

        y=0,

        line_color=GRAY,

        line_dash="dash"

    )

    add_economic_periods(

        fig,

        start_year,

        end_year

    )

    fig.update_xaxes(
        title="Year",
        tickformat="%Y"
    )

    fig.update_yaxes(

        title="Year-over-year real hourly growth (%)",

        ticksuffix="%"

    )

    return style_chart(

        fig,

        title,

        SOURCE_ECON

    )


# ==========================================
# CHART 12: WATERFALL CHART
# ==========================================

def chart_12_waterfall(
    start_year=2015,
    end_year=2025
):

    title = "12. Purchasing Power Across Economic Periods"

    df = filter_monthly(
        start_year,
        end_year
    )

    df = df.dropna(
        subset=["real_earnings_index"]
    )

    if len(df) < 2:

        return empty_chart(
            title,
            "At least two valid months are required."
        )

    start = df.iloc[0]

    end = df.iloc[-1]

    baseline = float(
        start["real_earnings_index"]
    )

    previous_value = baseline

    labels = [
        f"Start<br>{start['date']:%b %Y}"
    ]

    measures = ["absolute"]

    values = [baseline]

    hover_text = [

        f"Starting real earnings index: "

        f"{baseline:.2f}"

    ]

    short_periods = {

        "Pre-pandemic": "Pre-pandemic",

        "Pandemic disruption": "Pandemic",

        "Recovery and inflation surge":
            "Inflation surge",

        "Post-surge adjustment":
            "Post-surge"

    }

    for period in PERIODS:

        group = df[
            df["economic_period"].eq(period)
        ]

        if group.empty:
            continue

        endpoint = group.iloc[-1]

        endpoint_value = float(

            endpoint["real_earnings_index"]

        )

        change = (

            endpoint_value
            - previous_value

        )

        labels.append(

            short_periods[period]

            + f"<br>{endpoint['date']:%b %Y}"

        )

        values.append(change)

        measures.append("relative")

        hover_text.append(

            f"{period}<br>"

            f"Index-point change: {change:+.2f}<br>"

            f"End index: {endpoint_value:.2f}"

        )

        previous_value = endpoint_value

    labels.append(

        f"End<br>{end['date']:%b %Y}"

    )

    measures.append("total")

    values.append(0)

    hover_text.append(

        f"Ending real earnings index: "

        f"{end['real_earnings_index']:.2f}"

    )

    fig = go.Figure(

        go.Waterfall(

            x=labels,

            y=values,

            measure=measures,

            textposition="outside",

            customdata=hover_text,

            hovertemplate=(

                "%{customdata}"

                "<extra></extra>"

            ),

            increasing={

                "marker": {
                    "color": BLUE
                }

            },

            decreasing={

                "marker": {
                    "color": RED
                }

            },

            totals={

                "marker": {
                    "color": GRAY
                }

            },

            connector={

                "line": {
                    "color": "#94A3B8",
                    "dash": "dot"
                }

            }

        )

    )

    fig.update_traces(

        text=[

            f"{baseline:.1f}"

        ] + [

            f"{value:+.1f}"

            for value in values[1:-1]

        ] + [

            f"{end['real_earnings_index']:.1f}"

        ]

    )

    fig.update_yaxes(

        title="Real hourly earnings index",

        rangemode="tozero"

    )

    fig.update_xaxes(

        tickangle=-15

    )

    return style_chart(

        fig,

        title,

        SOURCE_ECON,

        height=540

    )

# ==========================================
# CHART 13: CORRELATION HEATMAP
# ==========================================

def chart_13_correlation(
    start_year=2015,
    end_year=2025,
    method="pearson"
):

    title = "13. Labor Market Correlation Matrix"

    df = filter_monthly(
        start_year,
        end_year
    )

    if len(df) < 12:

        return empty_chart(

            title,

            "At least 12 monthly observations are required."

        )

    variables = [

        "unemployment_rate",

        "labor_market_tightness",

        "hires_rate",

        "quits_rate",

        "layoffs_rate",

        "inflation_yoy",

        "nominal_wage_growth_yoy",

        "real_wage_growth_yoy"

    ]

    labels = [

        "Unemployment",

        "Labor tightness",

        "Hiring rate",

        "Quits rate",

        "Layoffs rate",

        "Inflation",

        "Nominal growth",

        "Real growth"

    ]

    method = str(method).lower()

    if method not in (
        "pearson",
        "spearman"
    ):

        method = "pearson"

    values = df[variables]

    correlation = values.corr(

        method=method,

        min_periods=12

    )

    valid = values.notna().astype(int)

    sample_sizes = valid.T @ valid

    z = correlation.to_numpy()

    text = [

        [

            f"{value:.2f}"

            if np.isfinite(value)

            else "N/A"

            for value in row

        ]

        for row in z

    ]

    fig = go.Figure(

        go.Heatmap(

            z=z,

            x=labels,

            y=labels,

            zmin=-1,

            zmax=1,

            zmid=0,

            colorscale=[

                [0, "#D55E00"],

                [0.5, "#FFFFFF"],

                [1, "#0072B2"]

            ],

            text=text,

            texttemplate="%{text}",

            customdata=sample_sizes.to_numpy(),

            colorbar={
                "title": "Correlation"
            },

            hovertemplate=(

                "%{x} vs. %{y}<br>"

                "Correlation: %{z:.3f}<br>"

                "Available months: %{customdata}"

                "<extra></extra>"

            )

        )

    )

    fig.update_xaxes(

        tickangle=-30,

        automargin=True

    )

    fig.update_yaxes(

        autorange="reversed",

        automargin=True

    )

    return style_chart(

        fig,

        f"{title} — {method.title()}",

        SOURCE_LABOR,

        height=590

    )


# ==========================================
# CHART 14: BUBBLE CHART
# ==========================================

def chart_14_tightness(
    start_year=2015,
    end_year=2025
):

    title = "14. Labor Market Tightness vs. Real Earnings"

    df = filter_monthly(
        start_year,
        end_year
    )

    df = df.dropna(

        subset=[

            "labor_market_tightness",

            "real_wage_growth_yoy",

            "hires_rate"

        ]

    )

    if df.empty:

        return empty_chart(title)

    df["month_label"] = (

        df["date"].dt.strftime("%B %Y")

    )

    fig = px.scatter(

        df,

        x="labor_market_tightness",

        y="real_wage_growth_yoy",

        size="hires_rate",

        color="economic_period",

        color_discrete_map=PERIOD_COLORS,

        category_orders={

            "economic_period": PERIODS

        },

        size_max=30,

        opacity=0.7,

        hover_name="month_label",

        hover_data={

            "unemployment_rate": ":.2f",

            "inflation_yoy": ":.2f",

            "hires_rate": ":.2f",

            "labor_market_tightness": ":.2f",

            "real_wage_growth_yoy": ":+.2f"

        },

        labels={

            "labor_market_tightness":

                "Job openings per unemployed person",

            "real_wage_growth_yoy":

                "Real hourly earnings growth (YoY %)",

            "hires_rate": "Hiring rate (%)",

            "inflation_yoy": "Inflation (%)",

            "unemployment_rate":
                "Unemployment rate (%)",

            "economic_period": "Economic period"

        }

    )

    fig.add_hline(

        y=0,

        line_color=GRAY,

        line_dash="dash"

    )

    fig.add_vline(

        x=1,

        line_color=GRAY,

        line_dash="dot",

        annotation_text="One opening per unemployed person",

        annotation_position="top left"

    )

    fig.update_yaxes(

        ticksuffix="%"

    )

    return style_chart(

        fig,

        title,

        SOURCE_LABOR,

        height=540

    )


# ==========================================
# CHART 15: REGRESSION COEFFICIENT PLOT
# ==========================================

def chart_15_coefficients(
    model="real_growth_extended"
):

    title = "15. Factors Associated with Real Earnings"

    df = load_data()[
        "regression"
    ].copy()

    df = df.loc[

        df["model"].eq(model)

        & df["variable"].ne("const")

    ].copy()

    if df.empty:

        return empty_chart(title)

    variable_labels = {

        "tightness_lag1":
            "Previous-month labor tightness",

        "hires_lag1":
            "Previous-month hiring rate",

        "quits_lag1":
            "Previous-month quits rate",

        "layoffs_lag1":
            "Previous-month layoffs rate",

        "previous_growth":
            "Previous-month outcome growth"

    }

    model_labels = {

        "real_growth_primary":
            "Real earnings — primary model",

        "real_growth_extended":
            "Real earnings — extended model",

        "nominal_growth":
            "Nominal earnings model",

        "inflation_growth":
            "Inflation model"

    }

    df["label"] = (

        df["variable"]

        .map(variable_labels)

        .fillna(df["variable"])

    )

    df = df.sort_values(
        "coefficient"
    )

    fig = go.Figure()

    for significant, group in df.groupby(

        df["p_value"].lt(0.05)

    ):

        color = BLUE if significant else GRAY

        name = (

            "Statistically significant"

            if significant

            else "Not statistically significant"

        )

        fig.add_trace(

            go.Scatter(

                x=group["coefficient"],

                y=group["label"],

                mode="markers",

                name=name,

                marker={

                    "size": 12,

                    "color": color,

                    "symbol": (
                        "circle"
                        if significant
                        else "circle-open"
                    )

                },

                error_x={

                    "type": "data",

                    "symmetric": False,

                    "array": (

                        group["ci_upper"]

                        - group["coefficient"]

                    ),

                    "arrayminus": (

                        group["coefficient"]

                        - group["ci_lower"]

                    ),

                    "color": color,

                    "thickness": 2,

                    "width": 5

                },

                customdata=group[

                    [
                        "p_value",
                        "ci_lower",
                        "ci_upper"
                    ]

                ].to_numpy(),

                hovertemplate=(

                    "%{y}<br>"

                    "Coefficient: %{x:+.3f}<br>"

                    "P-value: %{customdata[0]:.4f}<br>"

                    "95% CI: "

                    "[%{customdata[1]:+.3f}, "

                    "%{customdata[2]:+.3f}]"

                    "<extra></extra>"

                )

            )

        )

    fig.add_vline(

        x=0,

        line_color=RED,

        line_dash="dash",

        line_width=2

    )

    fig.update_xaxes(

        title=(

            "Outcome change in percentage points "

            "per 1 SD increase in predictor"

        )

    )

    fig.update_yaxes(

        title="Regression predictor",

        automargin=True

    )

    return style_chart(

        fig,

        "15. " + model_labels.get(model, model),

        SOURCE_LABOR + " | Full 2015–2025 model, HAC intervals",

        height=500

    )

# ==========================================
# CHART FUNCTION REGISTRY
# ==========================================

CHART_FUNCTIONS = {

    1: chart_01_map,

    2: chart_02_metro,

    3: chart_03_box,

    4: chart_04_dumbbell,

    5: chart_05_treemap,

    6: chart_06_pareto,

    7: chart_07_predictions,

    8: chart_08_residuals,

    9: chart_09_importance,

    10: chart_10_earnings,

    11: chart_11_purchasing_power,

    12: chart_12_waterfall,

    13: chart_13_correlation,

    14: chart_14_tightness,

    15: chart_15_coefficients

}


# ==========================================
# TEST ALL VISUALIZATIONS
# ==========================================

def test_all_charts():

    print("=" * 65)

    print("THE AMERICAN WAGE LANDSCAPE")

    print("VISUALIZATION VALIDATION")

    print("=" * 65)

    passed = 0

    failures = []

    for number, function in CHART_FUNCTIONS.items():

        try:

            figure = function()

            if not isinstance(
                figure,
                go.Figure
            ):

                raise TypeError(
                    "Invalid Plotly figure."
                )

            if len(figure.data) == 0:

                raise ValueError(
                    "Chart contains no data traces."
                )

            # Verify that Plotly can serialize
            # the chart for use in a web application.
            figure.to_json()

            print(

                f"PASS | Chart {number:02d} | "

                f"{CHART_TITLES[number]}"

            )

            passed += 1

        except Exception as error:

            print(

                f"FAIL | Chart {number:02d} | "

                f"{error}"

            )

            failures.append(number)

    print("=" * 65)

    print(
        f"Charts passed: {passed}/15"
    )

    if failures:

        print(
            "Failed charts:",
            failures
        )

        raise SystemExit(1)

    print(

        "\nAll 15 visualizations created successfully."

    )


if __name__ == "__main__":

    test_all_charts()
