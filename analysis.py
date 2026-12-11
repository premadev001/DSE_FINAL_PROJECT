
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr


# =============================================
# 1. PROJECT DIRECTORIES
# =============================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================
# 2. PROJECT CONFIGURATION
# =============================================

INDUSTRIES = [
    "Information",
    "Finance",
    "Mining",
    "Manufacturing"
]

WAGE = "annual_avg_wkly_wage"

EMPLOYMENT = "annual_avg_emplvl"

PAYROLL = "total_annual_wages"


# =============================================
# 3. HELPER FUNCTIONS
# =============================================

def heading(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_csv(df, filename):

    path = PROCESSED_DIR / filename

    df.to_csv(
        path,
        index=False
    )

    print(f"\nSaved: {filename}")
    print(f"Shape: {df.shape}")


def percentage_gap(value, reference):

    if pd.isna(reference) or reference == 0:

        return np.nan

    return (
        (value - reference)
        / reference
        * 100
    )


# =============================================
# 4. LOAD PREPARED DATASETS
# =============================================

def load_data():

    heading("LOADING PREPARED DATASETS")

    county = pd.read_csv(

        PROCESSED_DIR / "county.csv",

        dtype={
            "area_fips": str,
            "state_fips": str,
            "industry_code": str
        }

    )

    national = pd.read_csv(

        PROCESSED_DIR / "national.csv",

        dtype={
            "industry_code": str,
            "area_fips": str
        }

    )

    required_columns = [
        "area_fips",
        "industry",
        "metro_status",
        WAGE,
        EMPLOYMENT,
        PAYROLL
    ]

    missing_columns = [

        column for column in required_columns

        if column not in county.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if county.empty:

        raise ValueError(
            "County dataset is empty."
        )

    if county.duplicated(
        ["area_fips", "industry"]
    ).any():

        raise ValueError(
            "Duplicate county-industry records."
        )

    if national["industry"].duplicated().any():

        raise ValueError(
            "Duplicate national industry records."
        )

    for label, data in [
        ("County", county),
        ("National", national)
    ]:

        values = data[
            [WAGE, EMPLOYMENT, PAYROLL]
        ]

        if not np.isfinite(
            values.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"{label} has missing or infinite values."
            )

        if values.le(0).any().any():

            raise ValueError(
                f"{label} has nonpositive wage or employment."
            )

        if set(data["industry"]) != set(INDUSTRIES):

            raise ValueError(
                f"{label} is missing an industry."
            )

    print("County dataset:", county.shape)

    print("National dataset:", national.shape)

    return county, national


# =============================================
# 5. BASIC WAGE STATISTICS
# =============================================

def calculate_wage_statistics(group):

    wages = group[WAGE]

    employment = group[EMPLOYMENT]

    total_employment = employment.sum()

    total_payroll = group[PAYROLL].sum()

    # Unweighted measurements.
    unweighted_median = wages.median()

    unweighted_mean = wages.mean()

    # Employment-weighted published county wages.
    weighted_average = np.average(

        wages,

        weights=employment

    )

    # Reconstructed wage using annual payroll.
    reconstructed_wage = (

        total_payroll

        / (52 * total_employment)

    )

    return {

        "county_count":
            group["area_fips"].nunique(),

        "total_employment":
            total_employment,

        "total_annual_wages":
            total_payroll,

        "unweighted_median_wage":
            unweighted_median,

        "unweighted_mean_wage":
            unweighted_mean,

        "weighted_avg_wage":
            weighted_average,

        "reconstructed_weighted_wage":
            reconstructed_wage,

        "weighted_median_gap":
            weighted_average - unweighted_median,

        "weighted_median_gap_pct":
            percentage_gap(
                weighted_average,
                unweighted_median
            ),

        "weighted_mean_gap":
            weighted_average - unweighted_mean,

        "mean_median_gap":
            unweighted_mean - unweighted_median,

        "minimum_wage":
            wages.min(),

        "maximum_wage":
            wages.max(),

        "wage_std":
            wages.std(),

        "q1_wage":
            wages.quantile(0.25),

        "q3_wage":
            wages.quantile(0.75),

        "weighted_reconstruction_gap":
            weighted_average - reconstructed_wage

    }


# =============================================
# 6. EMPLOYMENT CONCENTRATION
# =============================================

def calculate_concentration(group):

    ranked = group.sort_values(

        by=[EMPLOYMENT, "area_fips"],

        ascending=[False, True]

    ).copy()

    total_employment = ranked[
        EMPLOYMENT
    ].sum()

    # Employment share for each county.
    ranked["employment_share"] = (

        ranked[EMPLOYMENT]

        / total_employment

    )

    ranked["employment_share_pct"] = (

        ranked["employment_share"] * 100

    )

    # Cumulative share for Pareto chart.
    ranked["cumulative_employment_pct"] = (

        ranked["employment_share"]

        .cumsum()

        * 100

    )

    ranked["county_rank"] = np.arange(

        1,

        len(ranked) + 1

    )

    cumulative = ranked[
        "cumulative_employment_pct"
    ].to_numpy()

    # Number of counties required to reach
    # 50% and 80% of observed employment.
    counties_50 = int(

        np.searchsorted(
            cumulative,
            50
        ) + 1

    )

    counties_80 = int(

        np.searchsorted(
            cumulative,
            80
        ) + 1

    )

    # Geographic HHI: 0-1 scale.
    hhi = (

        ranked["employment_share"]

        .pow(2)

        .sum()

    )

    effective_counties = 1 / hhi

    top_10_share = (

        ranked.head(10)[
            "employment_share_pct"
        ].sum()

    )

    # Round upward to at least one county.
    top_5_percent_count = max(

        1,

        int(np.ceil(len(ranked) * 0.05))

    )

    top_5_percent_share = (

        ranked.head(top_5_percent_count)[
            "employment_share_pct"
        ].sum()

    )

    # Spearman correlation between county
    # employment size and county wages.
    if (

        len(group) >= 3

        and group[EMPLOYMENT].nunique() > 1

        and group[WAGE].nunique() > 1

    ):

        correlation = spearmanr(

            group[EMPLOYMENT],

            group[WAGE]

        )

        rho = float(correlation.statistic)

        p_value = float(correlation.pvalue)

    else:

        rho = np.nan

        p_value = np.nan

    metrics = {

        "hhi":
            hhi,

        "hhi_10000":
            hhi * 10000,

        "effective_counties":
            effective_counties,

        "top_10_employment_share_pct":
            top_10_share,

        "top_5_pct_counties":
            top_5_percent_count,

        "top_5_pct_employment_share":
            top_5_percent_share,

        "counties_for_50_pct_employment":
            counties_50,

        "counties_for_80_pct_employment":
            counties_80,

        "county_share_for_80_pct_jobs":
            counties_80 / len(ranked) * 100,

        "employment_wage_spearman":
            rho,

        "employment_wage_pvalue":
            p_value

    }

    return metrics, ranked


# =============================================
# 7. RQ2: INDUSTRY WAGE ANALYSIS
# =============================================

def analyze_industry_wages(county, national):

    heading("RQ2: WEIGHTED AND UNWEIGHTED WAGES")

    results = []

    ranked_counties = []

    for industry in INDUSTRIES:

        group = county.loc[

            county["industry"].eq(industry)

        ].copy()

        if group.empty:

            continue

        wage_stats = calculate_wage_statistics(
            group
        )

        concentration, ranked = (

            calculate_concentration(group)

        )

        ranked_counties.append(ranked)

        # Official national BLS benchmark.
        official = national.loc[

            national["industry"].eq(industry)

        ].iloc[0]

        official_wage = float(
            official[WAGE]
        )

        official_employment = float(
            official[EMPLOYMENT]
        )

        official_payroll = float(
            official[PAYROLL]
        )

        reconstructed = wage_stats[
            "reconstructed_weighted_wage"
        ]

        # Compare reconstructed county wages
        # against official national wages.
        validation_gap = (

            reconstructed - official_wage

        )

        employment_coverage = (

            wage_stats["total_employment"]

            / official_employment

            * 100

        )

        payroll_coverage = (

            wage_stats["total_annual_wages"]

            / official_payroll

            * 100

        )

        result = {

            "industry": industry,

            **wage_stats,

            **concentration,

            "official_bls_wage":
                official_wage,

            "official_bls_employment":
                official_employment,

            "official_bls_payroll":
                official_payroll,

            "validation_gap":
                validation_gap,

            "validation_gap_pct":
                percentage_gap(
                    reconstructed,
                    official_wage
                ),

            "employment_coverage_pct":
                employment_coverage,

            "payroll_coverage_pct":
                payroll_coverage,

            "absolute_wage_gap_pct":
                abs(
                    wage_stats[
                        "weighted_median_gap_pct"
                    ]
                )

        }

        results.append(result)

    summary = pd.DataFrame(results)

    summary = summary.sort_values(

        "absolute_wage_gap_pct",

        ascending=False

    ).reset_index(drop=True)

    summary["wage_gap_rank"] = (

        np.arange(1, len(summary) + 1)

    )

    concentration_data = pd.concat(

        ranked_counties,

        ignore_index=True

    )

    save_csv(

        summary,

        "wage_summary.csv"

    )

    save_csv(

        concentration_data,

        "employment_concentration.csv"

    )

    columns = [

        "industry",

        "county_count",

        "unweighted_median_wage",

        "unweighted_mean_wage",

        "weighted_avg_wage",

        "weighted_median_gap_pct"

    ]

    print("\nWEIGHTED WAGE COMPARISON")

    print(

        summary[columns]

        .round(2)

        .to_string(index=False)

    )

    return summary


# =============================================
# 8. RQ1: METROPOLITAN WAGE ANALYSIS
# =============================================

def analyze_metro_wages(county):

    heading("RQ1: METRO AND NONMETRO WAGES")

    known = county.loc[

        county["metro_status"].isin([

            "Metropolitan",

            "Nonmetropolitan"

        ])

    ].copy()

    records = []

    for (industry, metro), group in known.groupby(

        ["industry", "metro_status"]

    ):

        statistics = calculate_wage_statistics(

            group

        )

        records.append({

            "industry": industry,

            "metro_status": metro,

            **statistics

        })

    metro_summary = pd.DataFrame(records)

    save_csv(

        metro_summary,

        "metro_summary.csv"

    )

    # Compare metro and nonmetro wages
    # separately within each industry.
    gaps = []

    for industry in INDUSTRIES:

        subset = metro_summary.loc[

            metro_summary["industry"].eq(
                industry
            )

        ]

        metro = subset.loc[

            subset["metro_status"].eq(
                "Metropolitan"
            )

        ]

        nonmetro = subset.loc[

            subset["metro_status"].eq(
                "Nonmetropolitan"
            )

        ]

        if metro.empty or nonmetro.empty:

            continue

        m = metro.iloc[0]

        n = nonmetro.iloc[0]

        metro_median = m[
            "unweighted_median_wage"
        ]

        nonmetro_median = n[
            "unweighted_median_wage"
        ]

        metro_weighted = m[
            "weighted_avg_wage"
        ]

        nonmetro_weighted = n[
            "weighted_avg_wage"
        ]

        gaps.append({

            "industry": industry,

            "metro_counties":
                m["county_count"],

            "nonmetro_counties":
                n["county_count"],

            "metro_median_wage":
                metro_median,

            "nonmetro_median_wage":
                nonmetro_median,

            "median_wage_gap":
                metro_median - nonmetro_median,

            "median_wage_gap_pct":
                percentage_gap(
                    metro_median,
                    nonmetro_median
                ),

            "metro_weighted_wage":
                metro_weighted,

            "nonmetro_weighted_wage":
                nonmetro_weighted,

            "weighted_wage_gap":
                metro_weighted - nonmetro_weighted,

            "weighted_wage_gap_pct":
                percentage_gap(
                    metro_weighted,
                    nonmetro_weighted
                )

        })

    metro_gaps = pd.DataFrame(gaps)

    save_csv(

        metro_gaps,

        "metro_gaps.csv"

    )

    print("\nMETROPOLITAN WAGE COMPARISON")

    print(

        metro_gaps.round(2)

        .to_string(index=False)

    )

    return metro_summary, metro_gaps


# =============================================
# 9. STATE-LEVEL WAGE ANALYSIS
# =============================================

def analyze_state_wages(county):

    heading("STATE-LEVEL INDUSTRY ANALYSIS")

    records = []

    for (state, industry), group in county.groupby(

        ["state_name", "industry"]

    ):

        stats = calculate_wage_statistics(
            group
        )

        records.append({

            "state_name": state,

            "industry": industry,

            **stats

        })

    state_summary = pd.DataFrame(records)

    save_csv(

        state_summary,

        "state_summary.csv"

    )

    print("\nState-industry combinations:")

    print(len(state_summary))

    return state_summary


# =============================================
# 10. OFFICIAL BLS VALIDATION REPORT
# =============================================

def create_validation_report(summary):

    heading("VALIDATION AGAINST OFFICIAL BLS")

    columns = [

        "industry",

        "county_count",

        "total_employment",

        "official_bls_employment",

        "employment_coverage_pct",

        "payroll_coverage_pct",

        "weighted_avg_wage",

        "reconstructed_weighted_wage",

        "official_bls_wage",

        "validation_gap",

        "validation_gap_pct",

        "weighted_reconstruction_gap"

    ]

    validation = summary[columns].copy()

    save_csv(

        validation,

        "bls_validation.csv"

    )

    print(

        validation.round(2)

        .to_string(index=False)

    )

    print("\nVALIDATION INTERPRETATION")

    for _, row in validation.iterrows():

        print(

            f"\n{row['industry']}: "

            f"observed employment coverage = "

            f"{row['employment_coverage_pct']:.2f}%; "

            f"county reconstruction differs from "

            f"official BLS wage by "

            f"{row['validation_gap_pct']:+.2f}%."

        )

        if row["employment_coverage_pct"] > 100.1:

            print(

                "WARNING: Employment coverage exceeds "
                "100%. Review data filtering and scope."

            )

        if row["payroll_coverage_pct"] > 100.1:

            print(

                "WARNING: Payroll coverage exceeds "
                "100%. Review data filtering and scope."

            )

    return validation


# =============================================
# 11. GENERATE ACTUAL RESEARCH INSIGHTS
# =============================================

def generate_insights(summary, metro_gaps):

    heading("GENERATING RESEARCH INSIGHTS")

    largest_gap = summary.loc[

        summary["absolute_wage_gap_pct"].idxmax()

    ]

    highest_weighted = summary.loc[

        summary["weighted_avg_wage"].idxmax()

    ]

    highest_median = summary.loc[

        summary["unweighted_median_wage"].idxmax()

    ]

    highest_hhi = summary.loc[

        summary["hhi"].idxmax()

    ]

    lowest_hhi = summary.loc[

        summary["hhi"].idxmin()

    ]

    largest_metro_gap = metro_gaps.loc[

        metro_gaps[
            "median_wage_gap_pct"
        ].abs().idxmax()

    ]

    insights = [

        "THE AMERICAN WAGE LANDSCAPE",

        "RQ1 AND RQ2: QUANTITATIVE FINDINGS",

        "",

        "1. Highest employment-weighted wage:",

        f"{highest_weighted['industry']} has "

        f"the highest observed employment-weighted "

        f"weekly wage at "

        f"${highest_weighted['weighted_avg_wage']:,.2f}.",

        "",

        "2. Highest county median wage:",

        f"{highest_median['industry']} has "

        f"the highest unweighted county median "

        f"weekly wage at "

        f"${highest_median['unweighted_median_wage']:,.2f}.",

        "",

        "3. Largest weighted versus median gap:",

        f"{largest_gap['industry']} has the largest "

        f"absolute percentage difference, with a "

        f"signed gap of "

        f"{largest_gap['weighted_median_gap_pct']:+.2f}%.",

        "",

        "4. Highest geographic employment concentration:",

        f"{highest_hhi['industry']} has the highest "

        f"observed HHI of {highest_hhi['hhi']:.5f}.",

        f"Its largest ten counties account for "

        f"{highest_hhi['top_10_employment_share_pct']:.2f}% "

        f"of observed industry employment.",

        "",

        "5. Lowest geographic employment concentration:",

        f"{lowest_hhi['industry']} has the lowest "

        f"observed HHI of {lowest_hhi['hhi']:.5f}.",

        "",

        "6. Largest metropolitan median wage gap:",

        f"{largest_metro_gap['industry']} has a "

        f"metro versus nonmetro median wage gap of "

        f"{largest_metro_gap['median_wage_gap_pct']:+.2f}%.",

        "",

        "7. Employment concentration by industry:"

    ]

    for _, row in summary.iterrows():

        insights.append(

            f"{row['industry']}: "

            f"{int(row['counties_for_80_pct_employment']):,} "

            f"counties account for 80% of observed "

            f"employment."

        )

    insights.extend([

        "",

        "8. Employment and wage association:"

    ])

    for _, row in summary.iterrows():

        rho = row["employment_wage_spearman"]

        if pd.isna(rho):

            direction = "undefined"

        elif rho > 0:

            direction = "positive"

        elif rho < 0:

            direction = "negative"

        else:

            direction = "zero"

        insights.append(

            f"{row['industry']}: "

            f"Spearman correlation = {rho:.3f}; "

            f"direction = {direction}."

        )

    insights.extend([

        "",

        "9. Research limitations:",

        "Results describe disclosed county records.",

        "Suppressed records and unallocated geographic "
        "employment may reduce national coverage.",

        "County median wages are not individual "
        "worker median wages.",

        "A weighted-median gap reflects both employment "
        "weighting and differences between mean and median.",

        "Correlation does not establish causation.",

        "Metro wage gaps may also reflect occupation, "
        "working hours, local prices and workforce composition."

    ])

    text = "\n".join(insights)

    path = PROCESSED_DIR / "research_insights.txt"

    path.write_text(

        text,

        encoding="utf-8"

    )

    print(text)

    print(f"\nSaved: {path.name}")


# =============================================
# 12. MAIN EXECUTION
# =============================================

def main():

    heading(

        "THE AMERICAN WAGE LANDSCAPE"

        " - WEIGHTED WAGE INVESTIGATION"

    )

    county, national = load_data()

    wage_summary = analyze_industry_wages(

        county,

        national

    )

    metro_summary, metro_gaps = (

        analyze_metro_wages(county)

    )

    analyze_state_wages(county)

    create_validation_report(

        wage_summary

    )

    generate_insights(

        wage_summary,

        metro_gaps

    )

    heading("ANALYSIS COMPLETED")

    print("\nAll analytical results saved in:")

    print(PROCESSED_DIR)


if __name__ == "__main__":

    main()
