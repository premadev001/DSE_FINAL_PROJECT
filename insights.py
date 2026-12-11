
import numpy as np
import pandas as pd

from dash import html, Input, Output

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import charts as ch


# ==========================================
# SHARED CONFIGURATION
# ==========================================

WAGE = "annual_avg_wkly_wage"

EMPLOYMENT = "annual_avg_emplvl"

NO_DATA = (
    "No sufficient observations are available "
    "for the selected filters."
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def money(value):

    if pd.isna(value):
        return "unavailable"

    return f"${value:,.2f}"


def percent(value):

    if pd.isna(value):
        return "unavailable"

    return f"{value:+.2f}%"


def month_label(date):

    return pd.Timestamp(date).strftime("%B %Y")


def percentage_change(start, end):

    if pd.isna(start) or pd.isna(end) or start == 0:
        return np.nan

    return (end / start - 1) * 100


def insight_box(text):

    return html.Div([

        html.Div(
            "RESEARCH INSIGHT",
            className="insight-heading"
        ),

        html.P(
            text,
            className="insight-text"
        )

    ])


def county_label(row):

    return (
        f"{row['county_name']}, "
        f"{row['state_name']}"
    )

# ==========================================
# CHART 1: GEOGRAPHIC WAGE INSIGHT
# ==========================================

def insight_01(industry, state, metro):

    if industry in ("All", None):
        industry = "Information"

    df = ch.filter_counties(
        industry, state, metro
    )

    # Match the geographic coverage of Chart 1.
    available_ids = {

        str(feature["properties"]["GEOID"])

        for feature in
        ch.load_data()["geojson"]["features"]

    }

    df = df[
        df["area_fips"].isin(available_ids)
    ]

    if df.empty:
        return NO_DATA

    highest = df.loc[df[WAGE].idxmax()]

    lowest = df.loc[df[WAGE].idxmin()]

    median = df[WAGE].median()

    ratio = highest[WAGE] / lowest[WAGE]

    return (

        f"Among {len(df):,} mapped counties in "

        f"the {industry} industry, "

        f"{county_label(highest)} has the highest "

        f"observed average weekly wage at "

        f"{money(highest[WAGE])}, while "

        f"{county_label(lowest)} has the lowest "

        f"at {money(lowest[WAGE])}. "

        f"The highest wage is {ratio:.2f} times "

        f"the lowest wage. The county median "

        f"is {money(median)}."

    )


# ==========================================
# CHART 2: METROPOLITAN WAGE INSIGHT
# ==========================================

def insight_02(state, measure):

    df = ch.filter_counties(state=state)

    df = df[
        df["metro_status"].isin([
            "Metropolitan",
            "Nonmetropolitan"
        ])
    ]

    if df.empty:
        return NO_DATA

    summary = ch.summarize_wages(

        df,

        ["industry", "metro_status"]

    )

    valid_measures = {

        "unweighted_median_wage":
            "county median",

        "unweighted_mean_wage":
            "county mean",

        "weighted_avg_wage":
            "employment-weighted mean"

    }

    if measure not in valid_measures:
        measure = "unweighted_median_wage"

    comparison = summary.pivot(

        index="industry",

        columns="metro_status",

        values=measure

    )

    comparison = comparison.reindex(

        columns=[
            "Metropolitan",
            "Nonmetropolitan"
        ]

    ).dropna()

    if comparison.empty:

        return (
            "There are no industries with both "
            "metro and nonmetro observations "
            "under the selected state filter."
        )

    comparison["gap_pct"] = (

        comparison["Metropolitan"]

        / comparison["Nonmetropolitan"]

        - 1

    ) * 100

    industry = comparison[
        "gap_pct"
    ].abs().idxmax()

    row = comparison.loc[industry]

    metro_higher = int(
        comparison["gap_pct"].gt(0).sum()
    )

    return (

        f"Using the {valid_measures[measure]} wage, "

        f"metropolitan wages are higher in "

        f"{metro_higher} of the {len(comparison)} "

        f"comparable industries. "

        f"{industry} has the largest absolute "

        f"metro versus nonmetro percentage gap "

        f"at {percent(row['gap_pct'])}. "

        f"Its metropolitan wage is "

        f"{money(row['Metropolitan'])}, compared "

        f"with {money(row['Nonmetropolitan'])} "

        f"in nonmetropolitan counties."

    )


# ==========================================
# CHART 3: WAGE DISTRIBUTION INSIGHT
# ==========================================

def insight_03(state, metro):

    df = ch.filter_counties(

        state=state,

        metro=metro

    )

    if df.empty:
        return NO_DATA

    grouped = df.groupby("industry")[WAGE]

    medians = grouped.median()

    iqr = (

        grouped.quantile(0.75)

        - grouped.quantile(0.25)

    )

    highest_median = medians.idxmax()

    widest = iqr.idxmax()

    return (

        f"{highest_median} has the highest "

        f"county median weekly wage at "

        f"{money(medians.loc[highest_median])}. "

        f"{widest} has the largest interquartile "

        f"range of {money(iqr.loc[widest])}, "

        f"indicating the greatest wage spread "

        f"within the middle 50% of its observed "

        f"county records. "

        f"The selected data contains "

        f"{len(df):,} county-industry observations."

    )


# ==========================================
# CHART 4: WEIGHTED WAGE INSIGHT
# ==========================================

def insight_04(state, metro):

    df = ch.filter_counties(

        state=state,

        metro=metro

    )

    if df.empty:
        return NO_DATA

    summary = ch.summarize_wages(

        df,

        ["industry"]

    )

    index = summary[
        "weighted_median_gap_pct"
    ].abs().idxmax()

    row = summary.loc[index]

    weighted = row["weighted_avg_wage"]

    median = row["unweighted_median_wage"]

    mean = row["unweighted_mean_wage"]

    weighting_effect = weighted - mean

    distribution_effect = mean - median

    return (

        f"{row['industry']} has the largest "

        f"absolute weighted-median wage gap, "

        f"with a signed difference of "

        f"{percent(row['weighted_median_gap_pct'])}. "

        f"The employment-weighted weekly wage is "

        f"{money(weighted)}, compared with a "

        f"county median of {money(median)}. "

        f"The total dollar gap can be separated "

        f"into an employment-weighting component "

        f"of ${weighting_effect:+,.2f} and a "

        f"mean-versus-median component of "

        f"${distribution_effect:+,.2f}."

    )


# ==========================================
# CHART 5: EMPLOYMENT TREEMAP INSIGHT
# ==========================================

def insight_05(industry, state, metro):

    if industry in ("All", None):
        industry = "Information"

    df = ch.filter_counties(
        industry, state, metro
    )

    if df.empty:
        return NO_DATA

    total_jobs = df[EMPLOYMENT].sum()

    ranked = df.sort_values(
        EMPLOYMENT,
        ascending=False
    )

    top = ranked.iloc[0]

    top_share = (

        top[EMPLOYMENT] / total_jobs * 100

    )

    top_n = min(10, len(ranked))

    top_n_share = (

        ranked.head(top_n)[EMPLOYMENT].sum()

        / total_jobs * 100

    )

    return (

        f"The selected {industry} records "

        f"represent {total_jobs:,.0f} jobs. "

        f"{county_label(top)} has the largest "

        f"observed employment count, accounting "

        f"for {top_share:.2f}% of these jobs, "

        f"with an average weekly wage of "

        f"{money(top[WAGE])}. "

        f"The largest {top_n} counties account "

        f"for {top_n_share:.2f}% of selected "

        f"industry employment."

    )


# ==========================================
# CHART 6: PARETO CONCENTRATION INSIGHT
# ==========================================

def insight_06(industry, state, metro):

    if industry in ("All", None):
        industry = "Information"

    df = ch.filter_counties(
        industry, state, metro
    )

    if df.empty:
        return NO_DATA

    ranked = df.sort_values(

        [EMPLOYMENT, "area_fips"],

        ascending=[False, True]

    )

    shares = (

        ranked[EMPLOYMENT]

        / ranked[EMPLOYMENT].sum()

    )

    cumulative = shares.cumsum().to_numpy()

    n50 = int(
        np.searchsorted(cumulative, 0.50) + 1
    )

    n80 = int(
        np.searchsorted(cumulative, 0.80) + 1
    )

    county_percentage = n80 / len(ranked) * 100

    hhi = shares.pow(2).sum()

    effective_counties = 1 / hhi

    return (

        f"For {industry}, just {n50:,} counties "

        f"account for at least 50% of observed "

        f"employment, while {n80:,} counties "

        f"account for at least 80%. "

        f"These {n80:,} counties represent "

        f"{county_percentage:.2f}% of the "

        f"{len(ranked):,} selected counties. "

        f"The geographic HHI is {hhi:.5f}, "

        f"equivalent to {effective_counties:.1f} "

        f"equally sized employment centers."

    )

# ==========================================
# CHART 7: PREDICTION PERFORMANCE INSIGHT
# ==========================================

def insight_07(industry, metro):

    df = ch.filter_predictions(
        industry,
        metro
    )

    if df.empty:
        return NO_DATA

    actual = df["actual_wage"]

    predicted = df["predicted_wage"]

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(

        mean_squared_error(
            actual, predicted
        )

    )

    if len(df) >= 2 and actual.nunique() > 1:

        r2 = r2_score(
            actual, predicted
        )

        r2_text = f"{r2:.3f}"

    else:

        r2_text = (
            "unavailable because there is "
            "insufficient target variation"
        )

    within_10_pct = (

        df["absolute_percentage_error"]

        .le(10)

        .mean()

        * 100

    )

    return (

        f"Across {len(df):,} selected held-out "

        f"county-industry records, the model's "

        f"mean absolute prediction error is "

        f"{money(mae)} per week. "

        f"The RMSE is {money(rmse)} and "

        f"the R-squared score is {r2_text}. "

        f"{within_10_pct:.2f}% of predictions "

        f"fall within 10% of the actual wage. "

        f"These results describe prediction "

        f"performance for the selected subgroup."

    )


# ==========================================
# CHART 8: PREDICTION ERROR INSIGHT
# ==========================================

def insight_08(industry, metro):

    df = ch.filter_predictions(
        industry,
        metro
    )

    if df.empty:
        return NO_DATA

    residual = df["residual"]

    mean_residual = residual.mean()

    median_residual = residual.median()

    under = residual.gt(0).mean() * 100

    over = residual.lt(0).mean() * 100

    p90_error = (
        residual.abs().quantile(0.90)
    )

    if mean_residual > 0.01:

        direction = "underpredict"

    elif mean_residual < -0.01:

        direction = "overpredict"

    else:

        direction = (
            "produce approximately balanced "
            "signed errors"
        )

    return (

        f"The model tends to {direction} "

        f"on average within the selected records. "

        f"The mean residual is "

        f"${mean_residual:+,.2f}, while the "

        f"median residual is "

        f"${median_residual:+,.2f}. "

        f"Underpredictions account for "

        f"{under:.2f}% of observations and "

        f"overpredictions account for "

        f"{over:.2f}%. "

        f"Approximately 90% of absolute errors "

        f"are at or below {money(p90_error)} "

        f"per week."

    )


# ==========================================
# CHART 9: FEATURE IMPORTANCE INSIGHT
# ==========================================

def insight_09(importance_type):

    if importance_type == "Grouped":

        df = ch.load_data()[
            "joint_importance"
        ].copy()

        label = "feature_group"

    else:

        df = ch.load_data()[
            "importance"
        ].copy()

        label = "feature_label"

    if df.empty:
        return NO_DATA

    ranked = df.sort_values(

        "importance_mean",

        ascending=False

    )

    top = ranked.iloc[0]

    if top["importance_mean"] <= 0:

        return (

            "No evaluated feature has a positive "

            "mean permutation importance. "

            "The model's reliance on these "

            "predictors should be interpreted "

            "cautiously."

        )

    text = (

        f"{top[label]} contributes the largest "

        f"observed permutation importance. "

        f"Shuffling this predictor increases "

        f"the model's mean absolute error by "

        f"{money(top['importance_mean'])} "

        f"on average across permutation repeats. "

    )

    if len(ranked) > 1:

        second = ranked.iloc[1]

        text += (

            f"The next-ranked predictor is "

            f"{second[label]}, with an MAE change "

            f"of {money(second['importance_mean'])}. "

        )

    return text + (

        "These results describe the selected model "

        "on the complete held-out test set, "

        "not a causal influence on wages."

    )

# ==========================================
# CHART 10: EARNINGS AND INFLATION INSIGHT
# ==========================================

def insight_10(start_year, end_year):

    df = ch.filter_monthly(
        start_year,
        end_year
    )

    df = df.dropna(subset=[

        "nominal_earnings_index",

        "real_earnings_index",

        "cpi_index"

    ])

    if len(df) < 2:
        return NO_DATA

    start = df.iloc[0]

    end = df.iloc[-1]

    nominal = percentage_change(

        start["nominal_earnings_index"],

        end["nominal_earnings_index"]

    )

    inflation = percentage_change(

        start["cpi_index"],

        end["cpi_index"]

    )

    real = percentage_change(

        start["real_earnings_index"],

        end["real_earnings_index"]

    )

    if real > 0.01:

        conclusion = (
            "Average hourly purchasing power improved."
        )

    elif real < -0.01:

        conclusion = (
            "Average hourly purchasing power declined."
        )

    else:

        conclusion = (
            "Average hourly purchasing power "
            "was approximately unchanged."
        )

    return (

        f"Between {month_label(start['date'])} "

        f"and {month_label(end['date'])}, "

        f"nominal hourly earnings changed by "

        f"{percent(nominal)}, while consumer "

        f"prices changed by {percent(inflation)}. "

        f"After accounting for inflation, real "

        f"hourly earnings changed by "

        f"{percent(real)}. "

        + conclusion

    )


# ==========================================
# CHART 11: PURCHASING POWER GAINS/LOSSES
# ==========================================

def insight_11(start_year, end_year):

    df = ch.filter_monthly(
        start_year,
        end_year
    )

    calendar_months = len(df)

    df = df.dropna(
        subset=["real_wage_growth_yoy"]
    )

    if df.empty:
        return NO_DATA

    growth = df["real_wage_growth_yoy"]

    negative = int(growth.lt(0).sum())

    positive = int(growth.gt(0).sum())

    share_negative = negative / len(df) * 100

    lowest = df.loc[growth.idxmin()]

    highest = df.loc[growth.idxmax()]

    return (

        f"Real hourly earnings growth was "

        f"negative in {negative} of the "

        f"{len(df)} valid monthly observations "

        f"({share_negative:.2f}%) and positive "

        f"in {positive} months. "

        f"The lowest year-over-year growth was "

        f"{percent(lowest['real_wage_growth_yoy'])} "

        f"in {month_label(lowest['date'])}. "

        f"The highest growth was "

        f"{percent(highest['real_wage_growth_yoy'])} "

        f"in {month_label(highest['date'])}. "

        f"Average growth was {percent(growth.mean())}. "

        f"{calendar_months - len(df)} unavailable "

        f"months were excluded from these calculations."

    )


# ==========================================
# CHART 12: ECONOMIC PERIOD INSIGHT
# ==========================================

def insight_12(start_year, end_year):

    df = ch.filter_monthly(
        start_year,
        end_year
    )

    df = df.dropna(
        subset=["real_earnings_index"]
    )

    if len(df) < 2:
        return NO_DATA

    start = df.iloc[0]

    end = df.iloc[-1]

    previous = float(
        start["real_earnings_index"]
    )

    changes = []

    # Use the same calculation as
    # the waterfall chart in charts.py.
    for period in ch.PERIODS:

        group = df[
            df["economic_period"].eq(period)
        ]

        if group.empty:
            continue

        endpoint = float(

            group.iloc[-1]["real_earnings_index"]

        )

        changes.append({

            "period": period,

            "change": endpoint - previous

        })

        previous = endpoint

    if not changes:
        return NO_DATA

    largest = max(

        changes,

        key=lambda item: abs(item["change"])

    )

    total = (

        end["real_earnings_index"]

        - start["real_earnings_index"]

    )

    total_pct = percentage_change(

        start["real_earnings_index"],

        end["real_earnings_index"]

    )

    return (

        f"The real hourly earnings index changed "

        f"from {start['real_earnings_index']:.2f} "

        f"to {end['real_earnings_index']:.2f}, "

        f"a difference of {total:+.2f} index "

        f"points ({percent(total_pct)}). "

        f"The largest absolute period contribution "

        f"occurred during {largest['period']}, "

        f"with a change of "

        f"{largest['change']:+.2f} index points. "

        f"Period changes are based on the available "

        f"observations within the selected years."

    )


# ==========================================
# CHART 13: CORRELATION INSIGHT
# ==========================================

def insight_13(start_year, end_year, method):

    df = ch.filter_monthly(
        start_year,
        end_year
    )

    method = str(method).lower()

    if method not in ("pearson", "spearman"):
        method = "pearson"

    variables = [

        "labor_market_tightness",

        "real_wage_growth_yoy"

    ]

    pairs = df[variables].dropna()

    if len(pairs) < 12:

        return (

            "At least 12 valid paired months "

            "are required to calculate the "

            "labor-tightness correlation."

        )

    if pairs.nunique().lt(2).any():
        return NO_DATA

    correlation = pairs.corr(
        method=method
    ).iloc[0, 1]

    magnitude = abs(correlation)

    if magnitude < 0.20:

        strength = "very weak"

    elif magnitude < 0.40:

        strength = "weak"

    elif magnitude < 0.60:

        strength = "moderate"

    elif magnitude < 0.80:

        strength = "strong"

    else:

        strength = "very strong"

    direction = (

        "positive"

        if correlation > 0

        else "negative"

        if correlation < 0

        else "zero"

    )

    return (

        f"The {method.title()} correlation between "

        f"labor-market tightness and real hourly "

        f"earnings growth is {correlation:+.3f}, "

        f"based on {len(pairs)} valid paired months. "

        f"This indicates a {strength} "

        f"{direction} association using the "

        f"chosen descriptive interpretation scale. "

        f"Correlation does not establish causation."

    )


# ==========================================
# CHART 14: LABOR MARKET TIGHTNESS INSIGHT
# ==========================================

def insight_14(start_year, end_year):

    df = ch.filter_monthly(
        start_year,
        end_year
    )

    # Match the observations in Chart 14.
    df = df.dropna(subset=[

        "labor_market_tightness",

        "real_wage_growth_yoy",

        "hires_rate"

    ])

    if df.empty:
        return NO_DATA

    tight = df[
        df["labor_market_tightness"].gt(1)
    ]

    other = df[
        df["labor_market_tightness"].le(1)
    ]

    highest = df.loc[

        df["labor_market_tightness"].idxmax()

    ]

    text = (

        f"The selected period contains {len(df)} "

        f"valid monthly observations. "

        f"In {len(tight)} months, there was more "

        f"than one job opening per unemployed person. "

        f"The highest observed tightness ratio "

        f"was {highest['labor_market_tightness']:.2f} "

        f"in {month_label(highest['date'])}. "

    )

    if not tight.empty and not other.empty:

        high_growth = (
            tight["real_wage_growth_yoy"].mean()
        )

        other_growth = (
            other["real_wage_growth_yoy"].mean()
        )

        text += (

            f"Average real earnings growth was "

            f"{percent(high_growth)} when tightness "

            f"exceeded one, compared with "

            f"{percent(other_growth)} in the "

            f"remaining months. "

        )

    else:

        text += (

            "Both tightness groups are not "

            "represented in this selected period. "

        )

    return text + (

        "This comparison is descriptive and "

        "does not control for other economic factors."

    )


# ==========================================
# CHART 15: REGRESSION COEFFICIENT INSIGHT
# ==========================================

def insight_15(model_name):

    data = ch.load_data()

    regression = data["regression"]

    metrics = data["regression_metrics"]

    selected = regression.loc[

        regression["model"].eq(model_name)

        & regression["variable"].eq("tightness_lag1")

    ]

    model_metrics = metrics.loc[

        metrics["model"].eq(model_name)

    ]

    if selected.empty or model_metrics.empty:
        return NO_DATA

    row = selected.iloc[0]

    metric = model_metrics.iloc[0]

    coefficient = row["coefficient"]

    p_value = row["p_value"]

    outcome_labels = {

        "real_growth_primary":
            "real hourly earnings growth",

        "real_growth_extended":
            "real hourly earnings growth",

        "nominal_growth":
            "nominal hourly earnings growth",

        "inflation_growth":
            "inflation"

    }

    outcome = outcome_labels.get(

        model_name,

        row["outcome"]

    )

    if p_value < 0.05:

        direction = (

            "positive" if coefficient > 0
            else "negative"

        )

        conclusion = (

            f"The estimated association is "

            f"{direction} and statistically "

            f"significant at the 5% level."

        )

    else:

        conclusion = (

            "There is insufficient statistical "

            "evidence of a nonzero association "

            "at the 5% level."

        )

    return (

        f"A one-standard-deviation increase in "

        f"previous-month labor-market tightness "

        f"is associated with a "

        f"{coefficient:+.3f} percentage-point "

        f"change in {outcome}, holding the "

        f"included predictors constant. "

        f"The 95% HAC confidence interval is "

        f"[{row['ci_lower']:+.3f}, "

        f"{row['ci_upper']:+.3f}] "

        f"and p = {p_value:.4g}. "

        + conclusion

        + f" The model uses "

        f"{int(metric['observations'])} observations "

        f"and has an in-sample R-squared of "

        f"{metric['r_squared']:.3f}. "

        f"These full-period results do not "

        f"establish causation."

    )

# ==========================================
# EVIDENCE-BASED RECOMMENDATIONS
# ==========================================

def recommendation_panel():

    data = ch.load_data()

    wages = data["wages"]

    metrics = data["metrics"]

    most_concentrated = wages.loc[
        wages["hhi"].idxmax()
    ]

    selected = metrics.loc[

        metrics["selected"]
        .astype(str)
        .str.lower()
        .eq("true")

    ].iloc[0]

    improvement = selected[
        "improvement_vs_baseline_pct"
    ]

    if improvement > 0:

        ml_recommendation = (

            f"The selected {selected['model']} model "

            f"reduces test MAE by {improvement:.2f}% "

            f"relative to the median baseline. "

            f"Use it as an exploratory county-level "

            f"benchmark, while considering its "

            f"observed prediction error."

        )

    else:

        ml_recommendation = (

            "The selected model does not improve "

            "upon the median baseline on the held-out "

            "test set. Additional predictors or "

            "model development are recommended "

            "before practical adoption."

        )

    recommendations = [

        {

            "title": "RQ1 — Regional wage disparities",

            "finding": insight_02(

                "All",

                "unweighted_median_wage"

            ),

            "recommendation": (

                "Investigate industries with substantial "

                "metro and nonmetro wage gaps. Regional "

                "workforce policies should consider "

                "industry composition, occupation and "

                "local living costs before drawing "

                "policy conclusions."

            )

        },

        {

            "title": "RQ2 — Employment concentration",

            "finding": (

                f"{most_concentrated['industry']} has "

                f"the highest observed geographic HHI "

                f"of {most_concentrated['hhi']:.5f}. "

                f"Its ten largest counties account for "

                f"{most_concentrated['top_10_employment_share_pct']:.2f}% "

                f"of disclosed industry employment."

            ),

            "recommendation": (

                "Compare both employment-weighted and "

                "county-median wages when developing "

                "regional wage benchmarks. Examine "

                "geographic concentration and national "

                "employment coverage before designing "

                "regional investment strategies."

            )

        },

        {

            "title": "RQ3 — Predictive wage modeling",

            "finding": insight_07("All", "All"),

            "recommendation": ml_recommendation

        },

        {

            "title": "RQ4 — Inflation and purchasing power",

            "finding": insight_10(2015, 2025),

            "recommendation": (

                "Evaluate compensation growth using "

                "inflation-adjusted earnings rather "

                "than nominal wages alone. Consider "

                "weekly hours when assessing changes "

                "in purchasing power."

            )

        },

        {

            "title": "RQ5 — Labor-market conditions",

            "finding": insight_15(

                "real_growth_primary"

            ),

            "recommendation": (

                "Monitor labor-market tightness alongside "

                "inflation and earnings growth. Compare "

                "the primary and extended regression "

                "results before drawing conclusions. "

                "Further research is needed to identify "

                "causal effects."

            )

        }

    ]

    return html.Div([

        html.H4(
            "Evidence-Based Research Recommendations"
        ),

        html.P(

            "Recommendations based on the full "
            "research sample and held-out model results.",

            className="text-muted small"

        ),

        *[

            html.Div([

                html.H5(item["title"]),

                html.P([

                    html.Strong("Finding: "),

                    item["finding"]

                ]),

                html.P([

                    html.Strong("Recommendation: "),

                    item["recommendation"]

                ])

            ], className="recommendation-card")

            for item in recommendations

        ]

    ], className="content-card")


# ==========================================
# REGISTER ALL DYNAMIC INSIGHT CALLBACKS
# ==========================================

def register_insight_callbacks(app):

    # RQ1: Industry and Geography
    @app.callback(

        Output("insight-01", "children"),

        Output("insight-02", "children"),

        Output("insight-03", "children"),

        Input("geo-industry", "value"),

        Input("geo-state", "value"),

        Input("geo-metro", "value"),

        Input("geo-measure", "value")

    )
    def update_geo_insights(
        industry, state, metro, measure
    ):

        return (

            insight_box(
                insight_01(industry, state, metro)
            ),

            insight_box(
                insight_02(state, measure)
            ),

            insight_box(
                insight_03(state, metro)
            )

        )


    # RQ2: Wages and Concentration
    @app.callback(

        Output("insight-04", "children"),

        Output("insight-05", "children"),

        Output("insight-06", "children"),

        Input("con-industry", "value"),

        Input("con-state", "value"),

        Input("con-metro", "value")

    )
    def update_con_insights(
        industry, state, metro
    ):

        return (

            insight_box(
                insight_04(state, metro)
            ),

            insight_box(
                insight_05(industry, state, metro)
            ),

            insight_box(
                insight_06(industry, state, metro)
            )

        )


    # RQ3: Machine Learning
    @app.callback(

        Output("insight-07", "children"),

        Output("insight-08", "children"),

        Input("ml-industry", "value"),

        Input("ml-metro", "value")

    )
    def update_ml_insights(
        industry, metro
    ):

        return (

            insight_box(
                insight_07(industry, metro)
            ),

            insight_box(
                insight_08(industry, metro)
            )

        )


    @app.callback(

        Output("insight-09", "children"),

        Input("ml-importance", "value")

    )
    def update_importance_insight(
        importance_type
    ):

        return insight_box(

            insight_09(importance_type)

        )


    # RQ4: Inflation and Purchasing Power
    @app.callback(

        Output("insight-10", "children"),

        Output("insight-11", "children"),

        Output("insight-12", "children"),

        Input("power-years", "value")

    )
    def update_power_insights(years):

        start_year, end_year = years

        return (

            insight_box(
                insight_10(start_year, end_year)
            ),

            insight_box(
                insight_11(start_year, end_year)
            ),

            insight_box(
                insight_12(start_year, end_year)
            )

        )


    # RQ5: Labor Market Dynamics
    @app.callback(

        Output("insight-13", "children"),

        Output("insight-14", "children"),

        Input("labor-years", "value"),

        Input("labor-correlation", "value")

    )
    def update_labor_insights(years, method):

        start_year, end_year = years

        return (

            insight_box(

                insight_13(
                    start_year,
                    end_year,
                    method
                )

            ),

            insight_box(

                insight_14(
                    start_year,
                    end_year
                )

            )

        )


    @app.callback(

        Output("insight-15", "children"),

        Input("labor-model", "value")

    )
    def update_regression_insight(model_name):

        return insight_box(

            insight_15(model_name)

        )
