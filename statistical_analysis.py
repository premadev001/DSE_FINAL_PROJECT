
from pathlib import Path

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import (
    friedmanchisquare,
    rankdata,
    mannwhitneyu,
    norm
)

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"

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

WAGE = "annual_avg_wkly_wage"

ALPHA = 0.05

SUMMARY = {}


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def heading(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_csv(df, filename, index=False):

    path = DATA_DIR / filename

    df.to_csv(path, index=index)

    print(f"Saved: {filename} | Shape: {df.shape}")


def pct_change(start, end):

    if pd.isna(start) or pd.isna(end) or start == 0:
        return np.nan

    return (end / start - 1) * 100


# ==========================================
# 3. LOAD CLEANED DATASETS
# ==========================================

def load_data():

    heading("LOADING CLEANED DATASETS")

    county = pd.read_csv(
        DATA_DIR / "county.csv",
        dtype={
            "area_fips": str,
            "state_fips": str
        }
    )

    monthly = pd.read_csv(
        DATA_DIR / "monthly.csv",
        parse_dates=["date"]
    )

    monthly = monthly.sort_values("date")

    monthly = monthly.set_index("date")

    expected_months = pd.date_range(
        "2015-01-01",
        "2025-12-01",
        freq="MS"
    )

    if monthly.index.has_duplicates:
        raise ValueError("Duplicate monthly dates.")

    monthly = monthly.reindex(expected_months)

    monthly.index.name = "date"

    if county.duplicated(
        ["area_fips", "industry"]
    ).any():
        raise ValueError("Duplicate county-industry records.")

    print("County dataset:", county.shape)
    print("Monthly dataset:", monthly.shape)

    return county, monthly


# ==========================================
# 4. RQ1: INDUSTRY WAGE HYPOTHESIS TEST
# ==========================================

def test_industry_wages(county):

    heading("RQ1: FRIEDMAN INDUSTRY WAGE TEST")

    matched = county.pivot(
        index="area_fips",
        columns="industry",
        values=WAGE
    )

    matched = matched.reindex(
        columns=INDUSTRIES
    ).dropna()

    n = len(matched)

    k = len(INDUSTRIES)

    if n < 10:
        raise ValueError(
            "Too few matched counties for industry testing."
        )

    statistic, asymptotic_p = friedmanchisquare(
        *[matched[industry] for industry in INDUSTRIES]
    )

    # Monte Carlo permutation p-value.
    # Shuffle industry labels within each county.
    ranks = rankdata(
        matched.to_numpy(),
        axis=1
    )

    observed = np.square(
        ranks.sum(axis=0)
    ).sum()

    rng = np.random.default_rng(42)

    permutations = 4999

    exceedances = 0

    for _ in range(permutations):

        order = rng.random(
            ranks.shape
        ).argsort(axis=1)

        shuffled = np.take_along_axis(
            ranks,
            order,
            axis=1
        )

        simulated = np.square(
            shuffled.sum(axis=0)
        ).sum()

        if simulated >= observed - 1e-10:
            exceedances += 1

    permutation_p = (
        (exceedances + 1)
        / (permutations + 1)
    )

    kendall_w = statistic / (n * (k - 1))

    result = pd.DataFrame([{

        "test": "Friedman",

        "matched_counties": n,

        "industries": k,

        "statistic": statistic,

        "p_value": permutation_p,

        "asymptotic_p_value": asymptotic_p,

        "kendall_w": kendall_w,

        "significant": permutation_p < ALPHA

    }])

    save_csv(result, "industry_test.csv")

    print(result.to_string(index=False))

    SUMMARY["rq1_industry_test"] = {

        "matched_counties": int(n),

        "p_value": float(permutation_p),

        "effect_size": float(kendall_w),

        "significant": bool(permutation_p < ALPHA)

    }

    return result


# ==========================================
# 5. RQ1: METRO VS NONMETRO TESTS
# ==========================================

def test_metro_wages(county):

    heading("RQ1: METROPOLITAN WAGE TESTS")

    records = []

    for industry in INDUSTRIES:

        subset = county.loc[
            county["industry"].eq(industry)
        ]

        metro = subset.loc[
            subset["metro_status"].eq("Metropolitan"),
            WAGE
        ].dropna()

        nonmetro = subset.loc[
            subset["metro_status"].eq("Nonmetropolitan"),
            WAGE
        ].dropna()

        if len(metro) < 2 or len(nonmetro) < 2:
            continue

        statistic, p_value = mannwhitneyu(

            metro,

            nonmetro,

            alternative="two-sided",

            method="asymptotic"

        )

        # Positive effect means metro wage
        # rankings tend to be higher.
        rank_biserial = (

            2 * statistic

            / (len(metro) * len(nonmetro))

            - 1

        )

        records.append({

            "industry": industry,

            "metro_count": len(metro),

            "nonmetro_count": len(nonmetro),

            "metro_median": metro.median(),

            "nonmetro_median": nonmetro.median(),

            "u_statistic": statistic,

            "p_value": p_value,

            "rank_biserial": rank_biserial,

            "absolute_effect_size": abs(rank_biserial)

        })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError("No metro comparisons available.")

    # Correct for multiple industry comparisons.
    reject, adjusted_p, _, _ = multipletests(

        result["p_value"],

        alpha=ALPHA,

        method="holm"

    )

    result["adjusted_p_value"] = adjusted_p

    result["significant"] = reject

    def effect_label(value):

        if value < 0.10:
            return "Negligible"

        if value < 0.30:
            return "Small"

        if value < 0.50:
            return "Moderate"

        return "Large"

    result["effect_magnitude"] = (

        result["absolute_effect_size"]
        .apply(effect_label)

    )

    save_csv(result, "metro_tests.csv")

    print(result.round(4).to_string(index=False))

    SUMMARY["rq1_significant_metro_industries"] = (

        result.loc[
            result["significant"],
            "industry"
        ].tolist()

    )

    return result


# ==========================================
# 6. RQ2: WAGE GAP DECOMPOSITION
# ==========================================

def analyze_wage_decomposition():

    heading("RQ2: WAGE GAP DECOMPOSITION")

    df = pd.read_csv(
        DATA_DIR / "wage_summary.csv"
    )

    columns = [

        "industry",

        "unweighted_median_wage",

        "unweighted_mean_wage",

        "weighted_avg_wage",

        "weighted_median_gap",

        "weighted_mean_gap",

        "mean_median_gap",

        "weighted_median_gap_pct",

        "hhi",

        "employment_wage_spearman",

        "employment_coverage_pct"

    ]

    result = df[columns].copy()

    result["weighting_component"] = (

        result["weighted_mean_gap"]

    )

    result["distribution_component"] = (

        result["mean_median_gap"]

    )

    result["decomposition_error"] = (

        result["weighted_median_gap"]

        - result["weighting_component"]

        - result["distribution_component"]

    )

    if not np.allclose(
        result["decomposition_error"],
        0
    ):
        raise ValueError("Incorrect wage gap decomposition.")

    save_csv(
        result,
        "wage_decomposition.csv"
    )

    print(result.round(4).to_string(index=False))

    return result


# ==========================================
# 7. RQ4: ECONOMIC PERIOD COMPARISON
# ==========================================

def analyze_economic_periods(monthly):

    heading("RQ4: ECONOMIC PERIOD ANALYSIS")

    rows = []

    periods = [

        (
            "Pre-pandemic",
            "2015-01-01",
            "2019-12-01",
            "2015-01-01"
        ),

        (
            "Pandemic disruption",
            "2020-01-01",
            "2020-12-01",
            "2019-12-01"
        ),

        (
            "Recovery and inflation surge",
            "2021-01-01",
            "2022-12-01",
            "2020-12-01"
        ),

        (
            "Post-surge adjustment",
            "2023-01-01",
            "2025-12-01",
            "2022-12-01"
        )

    ]

    for name, start, end, baseline in periods:

        group = monthly.loc[start:end]

        real_growth = group[
            "real_wage_growth_yoy"
        ].dropna()

        start_index = monthly.loc[
            baseline,
            "real_earnings_index"
        ]

        end_index = monthly.loc[
            end,
            "real_earnings_index"
        ]

        negative_months = int(
            real_growth.lt(0).sum()
        )

        positive_months = int(
            real_growth.gt(0).sum()
        )

        negative_share = (

            negative_months / len(real_growth) * 100

            if len(real_growth) else np.nan

        )

        rows.append({

            "economic_period": name,

            "start_date": start,

            "end_date": end,

            "baseline_date": baseline,

            "calendar_months": len(group),

            "valid_real_growth_months": len(real_growth),

            "missing_real_growth_months":

                len(group) - len(real_growth),

            "avg_inflation":

                group["inflation_yoy"].mean(),

            "avg_nominal_wage_growth":

                group["nominal_wage_growth_yoy"].mean(),

            "avg_real_wage_growth":

                real_growth.mean(),

            "avg_real_weekly_growth":

                group["real_weekly_growth_yoy"].mean(),

            "avg_real_hourly_earnings":

                group["real_hourly_earnings"].mean(),

            "avg_real_weekly_earnings":

                group["real_weekly_earnings"].mean(),

            "negative_months": negative_months,

            "positive_months": positive_months,

            "negative_month_share_pct": negative_share,

            "max_real_wage_growth": real_growth.max(),

            "min_real_wage_growth": real_growth.min(),

            "start_real_index": start_index,

            "end_real_index": end_index,

            "real_index_change_points":

                end_index - start_index,

            "cumulative_real_change_pct":

                pct_change(start_index, end_index)

        })

    result = pd.DataFrame(rows)

    save_csv(result, "period_summary.csv")

    print(

        result[
            [
                "economic_period",
                "avg_inflation",
                "avg_nominal_wage_growth",
                "avg_real_wage_growth",
                "negative_months",
                "cumulative_real_change_pct"
            ]
        ].round(3).to_string(index=False)

    )

    return result


# ==========================================
# 8. RQ4: IDENTIFY ECONOMIC EXTREMES
# ==========================================

def find_economic_extremes(monthly):

    heading("RQ4: ECONOMIC EXTREMES")

    records = []

    variables = {

        "inflation_yoy": "Highest inflation",

        "nominal_wage_growth_yoy":
            "Highest nominal wage growth",

        "real_wage_growth_yoy":
            "Highest real wage growth",

        "labor_market_tightness":
            "Highest labor-market tightness"

    }

    for variable, label in variables.items():

        series = monthly[variable].dropna()

        if series.empty:
            continue

        date = series.idxmax()

        records.append({

            "measurement": label,

            "variable": variable,

            "date": date.strftime("%Y-%m-%d"),

            "value": series.loc[date]

        })

    real_growth = monthly[
        "real_wage_growth_yoy"
    ].dropna()

    if not real_growth.empty:

        date = real_growth.idxmin()

        records.append({

            "measurement": "Lowest real wage growth",

            "variable": "real_wage_growth_yoy",

            "date": date.strftime("%Y-%m-%d"),

            "value": real_growth.loc[date]

        })

    result = pd.DataFrame(records)

    save_csv(result, "economic_extremes.csv")

    print(result.round(3).to_string(index=False))

    return result


# ==========================================
# 9. RQ4: TOTAL PURCHASING POWER CHANGE
# ==========================================

def calculate_total_purchasing_power(monthly):

    heading("RQ4: TOTAL PURCHASING POWER CHANGE")

    start = monthly.loc["2015-01-01"]

    end = monthly.loc["2025-12-01"]

    result = {

        "start_date": "2015-01-01",

        "end_date": "2025-12-01",

        "nominal_hourly_change_pct":

            pct_change(
                start["hourly_earnings"],
                end["hourly_earnings"]
            ),

        "cpi_change_pct":

            pct_change(
                start["cpi"],
                end["cpi"]
            ),

        "real_hourly_change_pct":

            pct_change(
                start["real_hourly_earnings"],
                end["real_hourly_earnings"]
            ),

        "real_weekly_change_pct":

            pct_change(
                start["real_weekly_earnings"],
                end["real_weekly_earnings"]
            )

    }

    df = pd.DataFrame([result])

    save_csv(df, "purchasing_power_summary.csv")

    print(df.round(3).to_string(index=False))

    SUMMARY["rq4_total_change"] = {

        key: None if pd.isna(value) else value

        for key, value in result.items()

    }

    return df


# ==========================================
# 10. RQ5: CORRELATION ANALYSIS
# ==========================================

def analyze_correlations(monthly):

    heading("RQ5: ECONOMIC CORRELATIONS")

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

    data = monthly[variables].copy()

    pearson = data.corr(
        method="pearson",
        min_periods=12
    )

    spearman = data.corr(
        method="spearman",
        min_periods=12
    )

    # Report how many observations contribute
    # to every pairwise correlation.
    available = data.notna().astype(int)

    sample_sizes = available.T @ available

    save_csv(
        pearson,
        "pearson_correlation.csv",
        index=True
    )

    save_csv(
        spearman,
        "spearman_correlation.csv",
        index=True
    )

    save_csv(
        sample_sizes,
        "correlation_sample_sizes.csv",
        index=True
    )

    print("\nPearson correlation:")

    print(pearson.round(3))

    print("\nSpearman correlation:")

    print(spearman.round(3))

    SUMMARY["rq5_pearson_tightness_real"] = float(

        pearson.loc[

            "labor_market_tightness",

            "real_wage_growth_yoy"

        ]

    )

    SUMMARY["rq5_spearman_tightness_real"] = float(

        spearman.loc[

            "labor_market_tightness",

            "real_wage_growth_yoy"

        ]

    )

    return pearson, spearman


# ==========================================
# 11. CALENDAR-AWARE HAC COVARIANCE
# ==========================================

def calendar_hac(model, dates, calendar, maxlags=12):

    """
    Calculate Bartlett-kernel HAC covariance.

    Preserve calendar spacing when economic
    observations are missing.

    Missing months contribute no regression score.
    No missing wages or economic values are imputed.
    """

    x = np.asarray(model.model.exog)

    residuals = np.asarray(model.resid)

    scores = x * residuals[:, None]

    positions = calendar.get_indexer(dates)

    if (positions < 0).any():
        raise ValueError("Regression date outside calendar.")

    full_scores = np.zeros(

        (len(calendar), x.shape[1])

    )

    full_scores[positions] = scores

    meat = full_scores.T @ full_scores

    maxlags = min(
        maxlags,
        len(calendar) - 1
    )

    for lag in range(1, maxlags + 1):

        weight = 1 - lag / (maxlags + 1)

        cross = (

            full_scores[lag:].T

            @ full_scores[:-lag]

        )

        meat += weight * (cross + cross.T)

    bread = np.asarray(
        model.normalized_cov_params
    )

    n, k = x.shape

    covariance = bread @ meat @ bread

    # Small-sample degrees-of-freedom correction.
    covariance *= n / (n - k)

    return covariance


# ==========================================
# 12. RQ5: FIT REGRESSION MODEL
# ==========================================

def fit_regression(
    monthly,
    outcome,
    model_name,
    extended=False,
    common_sample=None
):

    data = pd.DataFrame(
        index=monthly.index
    )

    data["target"] = monthly[outcome]

    # Shift before removing missing rows.
    # Therefore lag 1 means previous month.
    data["tightness_lag1"] = (

        monthly["labor_market_tightness"].shift(1)

    )

    data["previous_growth"] = (

        monthly[outcome].shift(1)

    )

    predictors = [

        "tightness_lag1",

        "previous_growth"

    ]

    if extended:

        data["hires_lag1"] = (
            monthly["hires_rate"].shift(1)
        )

        data["quits_lag1"] = (
            monthly["quits_rate"].shift(1)
        )

        data["layoffs_lag1"] = (
            monthly["layoffs_rate"].shift(1)
        )

        predictors += [

            "hires_lag1",

            "quits_lag1",

            "layoffs_lag1"

        ]

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if common_sample is not None:

        data = data.loc[common_sample]

    data = data.dropna(
        subset=["target"] + predictors
    )

    if len(data) < 40:
        raise ValueError("Too few valid regression months.")

    # Standardize predictors for easier
    # comparison of coefficient magnitudes.
    means = data[predictors].mean()

    stds = data[predictors].std(ddof=0)

    if stds.le(0).any():
        raise ValueError("Constant regression predictor.")

    x = (data[predictors] - means) / stds

    x = sm.add_constant(
        x,
        has_constant="add"
    )

    y = data["target"]

    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Regression predictors are collinear.")

    model = sm.OLS(y, x).fit()

    covariance = calendar_hac(

        model,

        data.index,

        monthly.index,

        maxlags=12

    )

    standard_errors = np.sqrt(

        np.maximum(
            np.diag(covariance),
            0
        )

    )

    if np.any(standard_errors <= 0):
        raise ValueError("Invalid HAC standard errors.")

    coefficients = model.params.to_numpy()

    z_scores = coefficients / standard_errors

    p_values = 2 * norm.sf(
        np.abs(z_scores)
    )

    critical = norm.ppf(0.975)

    result = pd.DataFrame({

        "model": model_name,

        "outcome": outcome,

        "variable": model.params.index,

        "coefficient": coefficients,

        "std_error": standard_errors,

        "p_value": p_values,

        "ci_lower":

            coefficients - critical * standard_errors,

        "ci_upper":

            coefficients + critical * standard_errors,

        "significant": p_values < ALPHA

    })

    metrics = {

        "model": model_name,

        "outcome": outcome,

        "observations": int(model.nobs),

        "r_squared": model.rsquared,

        "adjusted_r_squared": model.rsquared_adj,

        "hac_lags": 12,

        "rmse_in_sample":

            float(np.sqrt(np.mean(model.resid ** 2)))

    }

    vif = pd.DataFrame({

        "model": model_name,

        "variable": predictors,

        "vif": [

            variance_inflation_factor(
                x.to_numpy(),
                x.columns.get_loc(variable)
            )

            for variable in predictors

        ]

    })

    fitted = pd.DataFrame({

        "date": data.index,

        "model": model_name,

        "actual": y.to_numpy(),

        "fitted": model.fittedvalues.to_numpy(),

        "residual": model.resid.to_numpy()

    })

    return result, metrics, vif, fitted


# ==========================================
# 13. RQ5: RUN ALL REGRESSION MODELS
# ==========================================

def analyze_regression(monthly):

    heading("RQ5: LAGGED REGRESSION MODELS")

    # Use the same months for primary and
    # extended real earnings model comparison.
    real_required = pd.DataFrame({

        "target": monthly["real_wage_growth_yoy"],

        "previous_growth":

            monthly["real_wage_growth_yoy"].shift(1),

        "tightness":

            monthly["labor_market_tightness"].shift(1),

        "hires":

            monthly["hires_rate"].shift(1),

        "quits":

            monthly["quits_rate"].shift(1),

        "layoffs":

            monthly["layoffs_rate"].shift(1)

    })

    real_sample = real_required.dropna().index

    configurations = [

        (
            "real_growth_primary",
            "real_wage_growth_yoy",
            False,
            real_sample
        ),

        (
            "real_growth_extended",
            "real_wage_growth_yoy",
            True,
            real_sample
        ),

        (
            "nominal_growth",
            "nominal_wage_growth_yoy",
            False,
            None
        ),

        (
            "inflation_growth",
            "inflation_yoy",
            False,
            None
        )

    ]

    coefficients = []

    metrics = []

    vif_records = []

    fitted_records = []

    for name, outcome, extended, sample in configurations:

        result, metric, vif, fitted = fit_regression(

            monthly,

            outcome=outcome,

            model_name=name,

            extended=extended,

            common_sample=sample

        )

        coefficients.append(result)

        metrics.append(metric)

        vif_records.append(vif)

        fitted_records.append(fitted)

    coefficients = pd.concat(
        coefficients,
        ignore_index=True
    )

    metrics = pd.DataFrame(metrics)

    vif = pd.concat(
        vif_records,
        ignore_index=True
    )

    fitted = pd.concat(
        fitted_records,
        ignore_index=True
    )

    save_csv(coefficients, "regression.csv")

    save_csv(metrics, "regression_metrics.csv")

    save_csv(vif, "regression_vif.csv")

    save_csv(fitted, "regression_fitted.csv")

    print("\nRegression model performance:")

    print(metrics.round(4).to_string(index=False))

    print("\nExtended real earnings regression:")

    print(

        coefficients.loc[

            coefficients["model"].eq(
                "real_growth_extended"
            )

        ].round(4).to_string(index=False)

    )

    print("\nMulticollinearity diagnostics:")

    print(vif.round(3).to_string(index=False))

    return coefficients, metrics, vif


# ==========================================
# 14. AUTOMATIC RESEARCH FINDINGS
# ==========================================

def generate_statistical_insights(
    industry_test,
    metro_tests,
    periods,
    purchasing_power,
    regression,
    metrics,
    vif
):

    heading("GENERATING STATISTICAL FINDINGS")

    industry = industry_test.iloc[0]

    finding = (

        "Evidence of industry wage differences"

        if industry["significant"]

        else "Insufficient evidence of industry differences"

    )

    lines = [

        "THE AMERICAN WAGE LANDSCAPE",

        "STATISTICAL RESEARCH FINDINGS",

        "",

        "RQ1: INDUSTRY AND GEOGRAPHIC WAGES",

        f"Matched counties: "
        f"{int(industry['matched_counties'])}",

        f"Friedman permutation p-value: "
        f"{industry['p_value']:.5f}",

        f"Kendall's W: "
        f"{industry['kendall_w']:.4f}",

        finding + ".",

        "",

        "Metropolitan wage comparisons:"

    ]

    for _, row in metro_tests.iterrows():

        conclusion = (

            "statistically significant"

            if row["significant"]

            else "not statistically significant"

        )

        lines.append(

            f"{row['industry']}: "

            f"adjusted p = "

            f"{row['adjusted_p_value']:.4g}; "

            f"rank-biserial = "

            f"{row['rank_biserial']:+.3f}; "

            f"{conclusion}."

        )

    lines.extend([

        "",

        "RQ2: WEIGHTED WAGES",

        "See research_insights.txt and "
        "wage_decomposition.csv for the complete "
        "weighted wage and concentration findings.",

        "",

        "RQ4: INFLATION AND PURCHASING POWER"

    ])

    for _, row in periods.iterrows():

        lines.append(

            f"{row['economic_period']}: "

            f"average real hourly wage growth = "

            f"{row['avg_real_wage_growth']:+.2f}%; "

            f"negative growth in "

            f"{int(row['negative_months'])} of "

            f"{int(row['valid_real_growth_months'])} "

            f"observed months."

        )

    total = purchasing_power.iloc[0]

    lines.extend([

        "",

        f"2015-2025 nominal hourly earnings change: "

        f"{total['nominal_hourly_change_pct']:+.2f}%.",

        f"2015-2025 consumer price change: "

        f"{total['cpi_change_pct']:+.2f}%.",

        f"2015-2025 real hourly earnings change: "

        f"{total['real_hourly_change_pct']:+.2f}%.",

        f"2015-2025 real weekly earnings change: "

        f"{total['real_weekly_change_pct']:+.2f}%.",

        "",

        "RQ5: LABOR-MARKET CONDITIONS",

        f"Pearson tightness-real growth correlation: "

        f"{SUMMARY['rq5_pearson_tightness_real']:+.3f}.",

        f"Spearman tightness-real growth correlation: "

        f"{SUMMARY['rq5_spearman_tightness_real']:+.3f}."

    ])

    for model_name in [

        "real_growth_primary",

        "real_growth_extended",

        "nominal_growth",

        "inflation_growth"

    ]:

        row = regression.loc[

            regression["model"].eq(model_name)

            & regression["variable"].eq(
                "tightness_lag1"
            )

        ].iloc[0]

        model_metric = metrics.loc[

            metrics["model"].eq(model_name)

        ].iloc[0]

        interpretation = (

            "positive association"

            if row["coefficient"] > 0

            else "negative association"

        )

        significance = (

            "statistically significant"

            if row["significant"]

            else "not statistically significant"

        )

        lines.append(

            f"{model_name}: tightness has a "

            f"{interpretation}, "

            f"coefficient = {row['coefficient']:+.3f} "

            f"percentage points per standard deviation; "

            f"95% CI "

            f"[{row['ci_lower']:+.3f}, "

            f"{row['ci_upper']:+.3f}]; "

            f"p = {row['p_value']:.4g}; "

            f"{significance}; "

            f"R-squared = "

            f"{model_metric['r_squared']:.3f}."

        )

    high_vif = vif.loc[
        vif["vif"].gt(5)
    ]

    lines.extend([

        "",

        "MODEL DIAGNOSTICS",

        f"Predictor-model combinations with VIF > 5: "

        f"{len(high_vif)}.",

        "",

        "RESEARCH LIMITATIONS",

        "Statistical associations do not establish causation.",

        "Monthly economic data may have missing observations.",

        "Average earnings may reflect changes in workforce "
        "composition, not only individual wage increases.",

        "Matched industry tests exclude counties without "
        "disclosed wages for all four industries.",

        "Geographic dependence can affect county-level "
        "hypothesis tests.",

        "Regression coefficients are associations conditional "
        "on the included predictors.",

        "Alternative regression models are exploratory."

    ])

    text = "\n".join(lines)

    path = DATA_DIR / "statistical_insights.txt"

    path.write_text(
        text,
        encoding="utf-8"
    )

    with open(

        DATA_DIR / "statistical_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            SUMMARY,
            file,
            indent=4,
            allow_nan=False
        )

    print(text)


# ==========================================
# 15. MAIN EXECUTION
# ==========================================

def main():

    heading(
        "THE AMERICAN WAGE LANDSCAPE"
        " - STATISTICAL ANALYSIS"
    )

    county, monthly = load_data()

    # RQ1
    industry_test = test_industry_wages(county)

    metro_tests = test_metro_wages(county)

    # RQ2
    analyze_wage_decomposition()

    # RQ4
    periods = analyze_economic_periods(monthly)

    find_economic_extremes(monthly)

    purchasing_power = (
        calculate_total_purchasing_power(monthly)
    )

    # RQ5
    analyze_correlations(monthly)

    regression, metrics, vif = (
        analyze_regression(monthly)
    )

    # Generate written research findings.
    generate_statistical_insights(

        industry_test,

        metro_tests,

        periods,

        purchasing_power,

        regression,

        metrics,

        vif

    )

    heading("PHASE 5 STATISTICAL ANALYSIS COMPLETED")

    print("All results saved in:", DATA_DIR)


if __name__ == "__main__":

    main()
