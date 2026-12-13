"""
THE AMERICAN WAGE LANDSCAPE
OEWS OCCUPATIONAL WAGE PREPARATION

Cleans the BLS Occupational Employment and Wage Statistics (OEWS)
files and links each project industry to its core occupation family:

    Information   -> SOC 15     Computer and Mathematical
    Finance       -> SOC 13-2   Financial Specialists
    Mining        -> SOC 47-5   Extraction Workers
    Manufacturing -> SOC 51     Production

Inputs  (from the course fetch_bls_data.py):
    data/raw/bls_oews_national.csv
    data/raw/bls_oews_msa.csv

Outputs:
    data/processed/oews_national.csv
    data/processed/oews_areas.csv
    data/processed/oews_cleaning_log.csv

Run:
    python prepare_oews.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"

# Employment floor for metro-level comparisons: tiny areas
# produce extreme location quotients that distort scatter plots.
MIN_AREA_EMPLOYMENT = 500

# Occupation families linked to the four project industries.
FAMILIES = [
    ("Information", "Computer & Mathematical (SOC 15)", "15-"),
    ("Finance", "Financial Specialists (SOC 13-2)", "13-2"),
    ("Mining", "Extraction Workers (SOC 47-5)", "47-5"),
    ("Manufacturing", "Production (SOC 51)", "51-"),
]

NUMERIC = [
    "tot_emp", "loc_quotient", "a_mean", "a_median",
    "a_pct10", "a_pct25", "a_pct75", "a_pct90",
    "h_mean", "h_median",
]

LOG = []


def log(dataset, step, before, after, note):
    LOG.append({
        "dataset": dataset,
        "step": step,
        "rows_before": int(before),
        "rows_after": int(after),
        "note": note,
    })
    print(f"[{dataset}] {step}: {before:,} -> {after:,} ({note})")


def assign_family(occ_code):
    for industry, family, prefix in FAMILIES:
        if str(occ_code).startswith(prefix):
            return industry, family
    return None, None


def clean_area_title(title):
    """'San Jose-Sunnyvale-Santa Clara, CA' -> 'San Jose, CA'."""
    title = str(title)
    if "nonmetropolitan" in title.lower():
        return title.replace(" nonmetropolitan area", " (nonmetro)")
    if "," in title:
        cities, states = title.rsplit(",", 1)
        first_city = cities.split("-")[0].strip()
        first_state = states.strip().split("-")[0]
        return f"{first_city}, {first_state}"
    return title


def prepare(df, name):
    n = len(df)

    # Step 1: one SOC level only, so summary rows (total, major,
    # minor, broad) are never ranked next to individual jobs.
    df = df[df["o_group"].eq("detailed")].copy()
    log(name, "Keep one o_group level", n, len(df),
        "kept o_group == 'detailed' to avoid SOC double counting")

    # Step 2: numeric coercion; BLS suppression (*, #, **) is NaN.
    for col in NUMERIC:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    missing = ", ".join(
        f"{col}={df[col].isna().sum():,}"
        for col in ["a_median", "a_pct10", "a_pct90", "tot_emp", "loc_quotient"]
        if col in df
    )
    log(name, "Document suppression & top-coding", len(df), len(df),
        f"missing values kept as NaN and excluded per chart: {missing}")

    # Step 3: link occupations to the four project industries.
    linked = df["occ_code"].map(assign_family)
    df["industry"] = [pair[0] for pair in linked]
    df["occupation_family"] = [pair[1] for pair in linked]
    n = len(df)
    df = df[df["industry"].notna()].copy()
    log(name, "Link SOC families to industries", n, len(df),
        "SOC 15, 13-2, 47-5 and 51 matched to Information, Finance, "
        "Mining and Manufacturing")
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    national = pd.read_csv(RAW_DIR / "bls_oews_national.csv", dtype=str)
    areas = pd.read_csv(RAW_DIR / "bls_oews_msa.csv", dtype=str)

    national = prepare(national, "oews_national")
    areas = prepare(areas, "oews_areas")

    # Step 4: national pay-spread features (top-coded rows excluded).
    national["dollar_gap"] = national["a_pct90"] - national["a_pct10"]
    national["spread_ratio"] = national["a_pct90"] / national["a_pct10"]
    national["pay_skew"] = (national["a_mean"] - national["a_median"]) / national["a_median"]
    national["top_coded"] = national["a_pct90"].isna()
    log("oews_national", "Engineer spread features", len(national), len(national),
        f"spread_ratio, dollar_gap, pay_skew; {int(national['top_coded'].sum())} "
        "top-coded occupations flagged")

    # Step 5: area labels, metro flag and Metro Pay Premium.
    areas["area"] = areas["area"].str.strip()
    areas["is_metro"] = ~areas["area_title"].str.contains("nonmetropolitan", case=False)
    areas["area_type_label"] = np.where(areas["is_metro"], "Metropolitan", "Nonmetropolitan")
    areas["area_label"] = areas["area_title"].map(clean_area_title)
    areas = areas.merge(
        national[["occ_code", "a_median"]].rename(columns={"a_median": "a_median_nat"}),
        on="occ_code", how="left",
    )
    areas["metro_pay_premium"] = 100 * (areas["a_median"] - areas["a_median_nat"]) / areas["a_median_nat"]
    log("oews_areas", "Join national medians", len(areas), len(areas),
        "Metro Pay Premium = 100 x (area median - national median) / national median")

    # Step 6: employment floor for small-area noise.
    n = len(areas)
    areas["meets_floor"] = (
        areas["tot_emp"].ge(MIN_AREA_EMPLOYMENT)
        & areas["loc_quotient"].gt(0)
        & areas["a_median"].notna()
    )
    log("oews_areas", "Employment floor", n, int(areas["meets_floor"].sum()),
        f"tot_emp >= {MIN_AREA_EMPLOYMENT} with valid loc_quotient and median "
        "for scatter plots")

    keep_nat = ["occ_code", "occ_title", "industry", "occupation_family", "tot_emp",
                "a_mean", "a_median", "a_pct10", "a_pct25", "a_pct75", "a_pct90",
                "dollar_gap", "spread_ratio", "pay_skew", "top_coded"]
    keep_area = ["area", "area_title", "area_label", "area_type_label", "is_metro",
                 "prim_state", "occ_code", "occ_title", "industry", "occupation_family",
                 "tot_emp", "loc_quotient", "a_median", "a_median_nat",
                 "metro_pay_premium", "meets_floor"]

    national[keep_nat].to_csv(OUT_DIR / "oews_national.csv", index=False)
    areas[[c for c in keep_area if c in areas]].to_csv(OUT_DIR / "oews_areas.csv", index=False)
    pd.DataFrame(LOG).to_csv(OUT_DIR / "oews_cleaning_log.csv", index=False)
    print(f"\nSaved oews_national.csv ({len(national):,} rows), "
          f"oews_areas.csv ({len(areas):,} rows) and {len(LOG)} logged steps.")


if __name__ == "__main__":
    main()
