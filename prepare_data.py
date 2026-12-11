
from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd


# =============================================
# 1. PROJECT DIRECTORIES
# =============================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================
# 2. PROJECT CONFIGURATION
# =============================================

INDUSTRIES = {
    "51": "Information",
    "52": "Finance",
    "21": "Mining",
    "31-33": "Manufacturing"
}


# 50 states and Washington, DC
STATE_NAMES = {
    "01": "Alabama",
    "02": "Alaska",
    "04": "Arizona",
    "05": "Arkansas",
    "06": "California",
    "08": "Colorado",
    "09": "Connecticut",
    "10": "Delaware",
    "11": "District of Columbia",
    "12": "Florida",
    "13": "Georgia",
    "15": "Hawaii",
    "16": "Idaho",
    "17": "Illinois",
    "18": "Indiana",
    "19": "Iowa",
    "20": "Kansas",
    "21": "Kentucky",
    "22": "Louisiana",
    "23": "Maine",
    "24": "Maryland",
    "25": "Massachusetts",
    "26": "Michigan",
    "27": "Minnesota",
    "28": "Mississippi",
    "29": "Missouri",
    "30": "Montana",
    "31": "Nebraska",
    "32": "Nevada",
    "33": "New Hampshire",
    "34": "New Jersey",
    "35": "New Mexico",
    "36": "New York",
    "37": "North Carolina",
    "38": "North Dakota",
    "39": "Ohio",
    "40": "Oklahoma",
    "41": "Oregon",
    "42": "Pennsylvania",
    "44": "Rhode Island",
    "45": "South Carolina",
    "46": "South Dakota",
    "47": "Tennessee",
    "48": "Texas",
    "49": "Utah",
    "50": "Vermont",
    "51": "Virginia",
    "53": "Washington",
    "54": "West Virginia",
    "55": "Wisconsin",
    "56": "Wyoming"
}


AUDIT = {}


# =============================================
# 3. HELPER FUNCTIONS
# =============================================

def heading(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def record_count(name, value):

    AUDIT[name] = int(value)

    print(f"{name}: {value:,}")


def save_csv(df, filename):

    path = PROCESSED_DIR / filename

    df.to_csv(
        path,
        index=False
    )

    print(f"\nSaved: {filename}")
    print(f"Shape: {df.shape}")


def remove_duplicates(df, keys, label):

    before = len(df)

    df = df.drop_duplicates().copy()

    record_count(
        f"{label}_exact_duplicates_removed",
        before - len(df)
    )

    conflicts = df.duplicated(
        subset=keys,
        keep=False
    )

    if conflicts.any():

        print(df.loc[conflicts, keys].head(20))

        raise ValueError(
            f"Conflicting duplicate records in {label}."
        )

    return df


# =============================================
# 4. READ AND FILTER QCEW DATA
# =============================================

def load_qcew():

    heading("STEP 1: LOADING QCEW DATA")

    path = RAW_DIR / "qcew_2024.zip"

    county_parts = []
    national_parts = []

    total_records = 0
    filtered_records = 0

    with zipfile.ZipFile(path) as archive:

        csv_files = [
            item
            for item in archive.infolist()
            if item.filename.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No QCEW CSV file found.")

        main_file = max(
            csv_files,
            key=lambda item: item.file_size
        )

        print("Reading:", main_file.filename)

        # Read only the column headers first.
        with archive.open(main_file) as file:

            headers = pd.read_csv(
                file,
                nrows=0
            ).columns.tolist()

        # Support alternative establishment
        # column names found in BLS files.
        if "annual_avg_estabs" in headers:

            establishment_column = (
                "annual_avg_estabs"
            )

        elif "annual_avg_estabs_count" in headers:

            establishment_column = (
                "annual_avg_estabs_count"
            )

        else:

            raise ValueError(
                "Establishment column not found."
            )

        columns = [
            "area_fips",
            "own_code",
            "industry_code",
            "agglvl_code",
            "size_code",
            "year",
            "qtr",
            "disclosure_code",
            establishment_column,
            "annual_avg_emplvl",
            "total_annual_wages",
            "annual_avg_wkly_wage",
            "avg_annual_pay"
        ]

        missing = [
            column
            for column in columns
            if column not in headers
        ]

        if missing:

            raise ValueError(
                f"Missing QCEW columns: {missing}"
            )

        with archive.open(main_file) as file:

            reader = pd.read_csv(

                file,

                usecols=columns,

                dtype=str,

                chunksize=200000

            )

            for chunk_number, chunk in enumerate(
                reader,
                start=1
            ):

                total_records += len(chunk)

                for column in [
                    "area_fips",
                    "own_code",
                    "industry_code",
                    "agglvl_code",
                    "size_code",
                    "year",
                    "qtr"
                ]:

                    chunk[column] = (
                        chunk[column]
                        .str.strip()
                    )

                chunk["area_fips"] = (
                    chunk["area_fips"]
                    .str.upper()
                    .str.zfill(5)
                )

                chunk["disclosure_code"] = (
                    chunk["disclosure_code"]
                    .fillna("")
                    .str.strip()
                    .str.upper()
                )

                # Select year, ownership, industry
                # and establishment size.
                selected = chunk.loc[

                    chunk["year"].eq("2024")

                    & chunk["qtr"].eq("A")

                    & chunk["own_code"].eq("5")

                    & chunk["size_code"].eq("0")

                    & chunk["industry_code"].isin(
                        INDUSTRIES.keys()
                    )

                ].copy()

                filtered_records += len(selected)

                selected = selected.rename(
                    columns={
                        establishment_column:
                        "annual_avg_estabs"
                    }
                )

                # Keep valid numeric county FIPS.
                county_mask = (

                    selected["agglvl_code"].eq("74")

                    & selected["area_fips"]
                    .str.fullmatch(
                        r"[0-9]{5}",
                        na=False
                    )

                    & selected["area_fips"]
                    .str[:2]
                    .isin(STATE_NAMES.keys())

                    & ~selected["area_fips"]
                    .str[-3:]
                    .isin(["000", "999"])

                )

                county = selected.loc[
                    county_mask
                ].copy()

                # Keep national records separately.
                national = selected.loc[

                    selected["agglvl_code"].eq("14")

                    & selected["area_fips"].eq("US000")

                ].copy()

                if not county.empty:

                    county_parts.append(county)

                if not national.empty:

                    national_parts.append(national)

                if chunk_number % 10 == 0:

                    print(
                        f"Processed "
                        f"{total_records:,} records"
                    )

    if not county_parts:

        raise ValueError(
            "No county records found after filtering."
        )

    if not national_parts:

        raise ValueError(
            "No national BLS records found."
        )

    county = pd.concat(
        county_parts,
        ignore_index=True
    )

    national = pd.concat(
        national_parts,
        ignore_index=True
    )

    record_count(
        "qcew_original_records",
        total_records
    )

    record_count(
        "qcew_industry_ownership_filtered_records",
        filtered_records
    )

    record_count(
        "county_records_before_cleaning",
        len(county)
    )

    record_count(
        "national_records_before_cleaning",
        len(national)
    )

    return county, national


# =============================================
# 5. CLEAN QCEW RECORDS
# =============================================

def clean_qcew(df, label):

    heading(
        f"STEP 2: CLEANING {label.upper()} RECORDS"
    )

    df = df.copy()

    df = remove_duplicates(

        df,

        keys=[
            "area_fips",
            "industry_code",
            "year"
        ],

        label=label

    )

    df["industry"] = (
        df["industry_code"]
        .map(INDUSTRIES)
    )

    # A blank disclosure code indicates that
    # the primary employment and wage data
    # are not marked as suppressed.
    suppressed = df["disclosure_code"].ne("")

    record_count(
        f"{label}_suppressed_records",
        suppressed.sum()
    )

    AUDIT[f"{label}_suppressed_by_industry"] = {

        str(key): int(value)

        for key, value in (
            df.loc[suppressed, "industry"]
            .value_counts()
            .items()
        )

    }

    df = df.loc[~suppressed].copy()

    numeric_columns = [

        "annual_avg_estabs",

        "annual_avg_emplvl",

        "total_annual_wages",

        "annual_avg_wkly_wage",

        "avg_annual_pay"

    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(

            df[column],

            errors="coerce"

        )

    df[numeric_columns] = (
        df[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    AUDIT[f"{label}_missing_before_cleaning"] = {

        key: int(value)

        for key, value in (
            df[numeric_columns]
            .isna()
            .sum()
            .items()
        )

    }

    # These variables are essential for
    # valid wage and employment analysis.
    essential = [

        "annual_avg_emplvl",

        "total_annual_wages",

        "annual_avg_wkly_wage"

    ]

    invalid = (

        df[essential].isna().any(axis=1)

        | df[essential].le(0).any(axis=1)

    )

    record_count(
        f"{label}_invalid_wage_employment_records",
        invalid.sum()
    )

    df = df.loc[~invalid].copy()

    # Nonpositive establishment counts cannot
    # be used for calculating workplace size.
    bad_establishments = (

        df["annual_avg_estabs"].isna()

        | df["annual_avg_estabs"].le(0)

    )

    record_count(
        f"{label}_invalid_establishment_records",
        bad_establishments.sum()
    )

    df.loc[
        bad_establishments,
        "annual_avg_estabs"
    ] = np.nan

    df.loc[
        df["avg_annual_pay"].le(0),
        "avg_annual_pay"
    ] = np.nan

    if df.empty:

        raise ValueError(
            f"No usable {label} records remain."
        )

    record_count(
        f"{label}_cleaned_records",
        len(df)
    )

    return df


# =============================================
# 6. LOAD AND CLEAN USDA RUCC
# =============================================

def load_rucc():

    heading("STEP 3: PREPARING USDA RUCC")

    path = RAW_DIR / "rucc_2023.csv"

    try:

        rucc = pd.read_csv(

            path,

            dtype=str,

            encoding="utf-8-sig"

        )

    except UnicodeDecodeError:

        rucc = pd.read_csv(

            path,

            dtype=str,

            encoding="cp1252"

        )

    rucc.columns = (

        rucc.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)

    )

    print("RUCC columns:", rucc.columns.tolist())

    record_count(
        "rucc_original_records",
        len(rucc)
    )

    # Handle the USDA long-format dataset:
    # FIPS, State, County_Name, Attribute, Value.
    if {"attribute", "value"}.issubset(
        rucc.columns
    ):

        rucc = rucc.loc[

            rucc["attribute"]

            .str.strip()

            .str.upper()

            .eq("RUCC_2023")

        ].copy()

        rucc = rucc.rename(
            columns={"value": "rucc_code"}
        )

    # Also support wide-format data.
    elif "rucc_2023" in rucc.columns:

        rucc = rucc.rename(
            columns={
                "rucc_2023": "rucc_code"
            }
        )

    else:

        raise ValueError(
            "Unable to locate RUCC 2023 codes."
        )

    if "fips" not in rucc.columns:

        raise ValueError(
            "FIPS column missing from RUCC."
        )

    rucc["area_fips"] = (

        rucc["fips"]
        .str.strip()
        .str.replace(
            r"\.0$",
            "",
            regex=True
        )
        .str.zfill(5)

    )

    rucc["rucc_code"] = pd.to_numeric(

        rucc["rucc_code"],

        errors="coerce"

    )

    rucc = rucc.loc[

        rucc["rucc_code"].isin(
            range(1, 10)
        )

        & rucc["area_fips"]
        .str.fullmatch(
            r"[0-9]{5}",
            na=False
        )

    ].copy()

    rucc = rucc[
        ["area_fips", "rucc_code"]
    ].copy()

    rucc = remove_duplicates(

        rucc,

        keys=["area_fips"],

        label="rucc"

    )

    rucc["rucc_code"] = (
        rucc["rucc_code"]
        .astype("Int64")
    )

    rucc["metro_status"] = np.where(

        rucc["rucc_code"].le(3),

        "Metropolitan",

        "Nonmetropolitan"

    )

    record_count(
        "rucc_cleaned_records",
        len(rucc)
    )

    print("\nRUCC classification distribution:")

    print(
        rucc["metro_status"].value_counts()
    )

    return rucc


# =============================================
# 7. LOAD COUNTY BOUNDARY IDENTIFIERS
# =============================================

def load_geography():

    heading(
        "STEP 4: PREPARING COUNTY GEOGRAPHY"
    )

    path = (
        PROCESSED_DIR / "counties.geojson"
    )

    with open(

        path,

        "r",

        encoding="utf-8"

    ) as file:

        geojson = json.load(file)

    records = []

    for feature in geojson["features"]:

        properties = feature["properties"]

        records.append({

            "area_fips": str(
                properties["GEOID"]
            ).zfill(5),

            "county_name": properties.get(
                "NAME",
                ""
            )

        })

    geography = pd.DataFrame(records)

    geography = remove_duplicates(

        geography,

        keys=["area_fips"],

        label="geography"

    )

    record_count(
        "geographic_boundary_records",
        len(geography)
    )

    return geography


# =============================================
# 8. MERGE COUNTY DATA
# =============================================

def merge_county_data(county, rucc, geography):

    heading(
        "STEP 5: MERGING COUNTY AND RUCC DATA"
    )

    before = len(county)

    county = county.merge(

        rucc,

        on="area_fips",

        how="left",

        validate="many_to_one"

    )

    county["metro_status"] = (

        county["metro_status"]

        .fillna("Unknown")

    )

    county["rucc_code"] = (

        county["rucc_code"]

        .astype("Int64")

    )

    unknown = county["metro_status"].eq(
        "Unknown"
    )

    record_count(
        "county_records_without_rucc",
        unknown.sum()
    )

    county = county.merge(

        geography,

        on="area_fips",

        how="left",

        validate="many_to_one",

        indicator=True

    )

    county["map_available"] = (

        county["_merge"].eq("both")

    )

    county = county.drop(
        columns="_merge"
    )

    record_count(
        "county_records_without_map",
        (~county["map_available"]).sum()
    )

    county["county_name"] = (

        county["county_name"]

        .fillna(county["area_fips"])

    )

    county["state_fips"] = (

        county["area_fips"].str[:2]

    )

    county["state_name"] = (

        county["state_fips"].map(STATE_NAMES)

    )

    if len(county) != before:

        raise ValueError(
            "Geographic merge changed row count."
        )

    unmatched = county.loc[

        county["metro_status"].eq("Unknown")

        | ~county["map_available"],

        [

            "area_fips",

            "county_name",

            "state_name",

            "metro_status",

            "map_available"

        ]

    ].drop_duplicates()

    save_csv(

        unmatched,

        "geography_unmatched.csv"

    )

    print("\nMetropolitan status:")

    print(
        county["metro_status"].value_counts()
    )

    return county


# =============================================
# 9. COUNTY FEATURE ENGINEERING
# =============================================

def engineer_county_features(county):

    heading(
        "STEP 6: COUNTY FEATURE ENGINEERING"
    )

    county = county.copy()

    # Average establishment size.
    county["workers_per_estab"] = (

        county["annual_avg_emplvl"]

        / county["annual_avg_estabs"]

    )

    # Reconstruct weekly wages from payroll
    # and average employment.
    county["reconstructed_weekly_wage"] = (

        county["total_annual_wages"]

        / (

            52 * county["annual_avg_emplvl"]

        )

    )

    county["wage_calculation_difference"] = (

        county["reconstructed_weekly_wage"]

        - county["annual_avg_wkly_wage"]

    )

    # Log transformations can be useful
    # for highly skewed predictors.
    county["log_employment"] = np.log1p(

        county["annual_avg_emplvl"]

    )

    county["log_establishments"] = np.log1p(

        county["annual_avg_estabs"]

    )

    county["log_workers_per_estab"] = np.log1p(

        county["workers_per_estab"]

    )

    # Indicator used for the modeling dataset.
    county["model_ready"] = (

        county["metro_status"].isin([

            "Metropolitan",

            "Nonmetropolitan"

        ])

        & county["workers_per_estab"]
        .notna()

        & county["workers_per_estab"]
        .gt(0)

    )

    record_count(

        "model_ready_records",

        county["model_ready"].sum()

    )

    return county


# =============================================
# 10. INVESTIGATE WAGE OUTLIERS
# =============================================

def investigate_outliers(county):

    heading(
        "STEP 7: WAGE OUTLIER INVESTIGATION"
    )

    county = county.copy()

    grouped = county.groupby(
        "industry"
    )["annual_avg_wkly_wage"]

    q1 = grouped.transform(

        lambda values: values.quantile(0.25)

    )

    q3 = grouped.transform(

        lambda values: values.quantile(0.75)

    )

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr

    upper = q3 + 1.5 * iqr

    county["wage_outlier"] = (

        county["annual_avg_wkly_wage"].lt(lower)

        | county["annual_avg_wkly_wage"].gt(upper)

    )

    record_count(

        "county_wage_outliers",

        county["wage_outlier"].sum()

    )

    print("\nOutlier counts by industry:")

    print(

        county.groupby("industry")[
            "wage_outlier"
        ].sum()

    )

    outliers = county.loc[
        county["wage_outlier"]
    ].copy()

    save_csv(
        outliers,
        "wage_outliers.csv"
    )

    # Keep valid extreme values because
    # they may represent genuine differences.
    return county


# =============================================
# 11. PREPARE NATIONAL BLS DATA
# =============================================

def prepare_national(national):

    heading(
        "STEP 8: OFFICIAL NATIONAL BENCHMARKS"
    )

    national = clean_qcew(

        national,

        label="national"

    )

    expected = set(INDUSTRIES.values())

    actual = set(national["industry"])

    if actual != expected:

        raise ValueError(

            f"Missing national industries: "
            f"{expected - actual}"

        )

    national = national.sort_values(
        "industry"
    )

    save_csv(
        national,
        "national.csv"
    )

    print("\nOfficial BLS national wages:")

    print(

        national[

            [

                "industry",

                "annual_avg_emplvl",

                "annual_avg_wkly_wage"

            ]

        ].to_string(index=False)

    )

    return national


# =============================================
# 12. CLEAN BLS MONTHLY DATA
# =============================================

def prepare_monthly():

    heading(
        "STEP 9: CLEANING MONTHLY BLS DATA"
    )

    path = RAW_DIR / "bls_monthly.csv"

    df = pd.read_csv(
        path
    )

    record_count(
        "monthly_original_records",
        len(df)
    )

    df["date"] = pd.to_datetime(

        df["date"],

        errors="coerce"

    )

    invalid_dates = df["date"].isna()

    record_count(
        "monthly_invalid_dates",
        invalid_dates.sum()
    )

    df = df.loc[~invalid_dates].copy()

    df["date"] = (

        df["date"]

        .dt.to_period("M")

        .dt.to_timestamp()

    )

    variables = [

        "hourly_earnings",

        "weekly_hours",

        "cpi",

        "unemployed",

        "unemployment_rate",

        "job_openings",

        "hires_rate",

        "quits_rate",

        "layoffs_rate"

    ]

    missing_columns = [

        column for column in variables

        if column not in df.columns

    ]

    if missing_columns:

        raise ValueError(

            f"Missing monthly variables: "
            f"{missing_columns}"

        )

    for column in variables:

        df[column] = pd.to_numeric(

            df[column],

            errors="coerce"

        )

    df[variables] = (

        df[variables]

        .replace([np.inf, -np.inf], np.nan)

    )

    # These variables must be positive
    # before calculating ratios.
    positive_variables = [

        "hourly_earnings",

        "weekly_hours",

        "cpi",

        "unemployed"

    ]

    for column in positive_variables:

        df.loc[

            df[column].le(0),

            column

        ] = np.nan

    df.loc[

        df["job_openings"].lt(0),

        "job_openings"

    ] = np.nan

    rate_variables = [

        "unemployment_rate",

        "hires_rate",

        "quits_rate",

        "layoffs_rate"

    ]

    for column in rate_variables:

        df.loc[

            df[column].lt(0)

            | df[column].gt(100),

            column

        ] = np.nan

    df = remove_duplicates(

        df,

        keys=["date"],

        label="monthly"

    )

    df = df.set_index("date")

    # Keep all months so that a missing month
    # does not change the meaning of lag(12).
    months = pd.date_range(

        start="2014-01-01",

        end="2025-12-01",

        freq="MS"

    )

    df = df.reindex(months)

    df.index.name = "date"

    df = df.reset_index()

    AUDIT["monthly_raw_missing_values"] = {

        key: int(value)

        for key, value in (

            df[variables]

            .isna()

            .sum()

            .items()

        )

    }

    print("\nMissing monthly observations:")

    print(
        df[variables].isna().sum()
    )

    # Do not interpolate missing official
    # economic observations.
    return df


# =============================================
# 13. MONTHLY FEATURE ENGINEERING
# =============================================

def engineer_monthly_features(df):

    heading(
        "STEP 10: ECONOMIC FEATURE ENGINEERING"
    )

    df = df.copy()

    # Use January 2015 as the common
    # purchasing power reference date.
    base = df.loc[

        df["date"].eq(
            pd.Timestamp("2015-01-01")
        )

    ].iloc[0]

    base_cpi = base["cpi"]

    base_hourly = base["hourly_earnings"]

    base_hours = base["weekly_hours"]

    if pd.isna(

        [base_cpi, base_hourly, base_hours]

    ).any():

        raise ValueError(

            "January 2015 base values are missing."

        )

    # Nominal and real hourly earnings.
    df["nominal_hourly_earnings"] = (

        df["hourly_earnings"]

    )

    df["real_hourly_earnings"] = (

        df["hourly_earnings"]

        * base_cpi

        / df["cpi"]

    )

    # Approximate average weekly earnings.
    df["nominal_weekly_earnings"] = (

        df["hourly_earnings"]

        * df["weekly_hours"]

    )

    df["real_weekly_earnings"] = (

        df["nominal_weekly_earnings"]

        * base_cpi

        / df["cpi"]

    )

    # Common index: January 2015 = 100.
    df["nominal_earnings_index"] = (

        df["hourly_earnings"]

        / base_hourly

        * 100

    )

    df["real_earnings_index"] = (

        df["real_hourly_earnings"]

        / base_hourly

        * 100

    )

    df["cpi_index"] = (

        df["cpi"]

        / base_cpi

        * 100

    )

    df["real_weekly_earnings_index"] = (

        df["real_weekly_earnings"]

        / (base_hourly * base_hours)

        * 100

    )

    # Year-over-year percentage changes.
    # fill_method=None prevents missing values
    # from being automatically forward-filled.
    df["inflation_yoy"] = (

        df["cpi"]

        .pct_change(

            periods=12,

            fill_method=None

        )

        * 100

    )

    df["nominal_wage_growth_yoy"] = (

        df["hourly_earnings"]

        .pct_change(

            periods=12,

            fill_method=None

        )

        * 100

    )

    df["real_wage_growth_yoy"] = (

        df["real_hourly_earnings"]

        .pct_change(

            periods=12,

            fill_method=None

        )

        * 100

    )

    df["real_weekly_growth_yoy"] = (

        df["real_weekly_earnings"]

        .pct_change(

            periods=12,

            fill_method=None

        )

        * 100

    )

    # Job openings and unemployment are
    # both measured in thousands of people/jobs.
    df["labor_market_tightness"] = (

        df["job_openings"]

        / df["unemployed"]

    )

    df["year"] = df["date"].dt.year

    df["month"] = df["date"].dt.month

    # Economic period classification.
    conditions = [

        df["year"].between(2014, 2019),

        df["year"].eq(2020),

        df["year"].between(2021, 2022),

        df["year"].between(2023, 2025)

    ]

    labels = [

        "Pre-pandemic",

        "Pandemic disruption",

        "Recovery and inflation surge",

        "Post-surge adjustment"

    ]

    df["economic_period"] = np.select(

        conditions,

        labels,

        default="Other"

    )

    # Replace any undefined calculations.
    df = df.replace(

        [np.inf, -np.inf],

        np.nan

    )

    # Remove the additional 2014 observations
    # only after calculating annual growth.
    df = df.loc[

        df["year"].between(2015, 2025)

    ].copy()

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    record_count(

        "monthly_final_records",

        len(df)

    )

    AUDIT["monthly_final_missing_values"] = {

        key: int(value)

        for key, value in (

            df.isna().sum().items()

        )

    }

    save_csv(

        df,

        "monthly.csv"

    )

    print("\nEconomic period distribution:")

    print(

        df["economic_period"].value_counts()

    )

    return df


# =============================================
# 14. SAVE DATA QUALITY REPORT
# =============================================

def save_audit(county, national, monthly):

    heading(
        "STEP 11: SAVING DATA QUALITY REPORT"
    )

    AUDIT["county_final_records"] = int(

        len(county)

    )

    AUDIT["unique_counties"] = int(

        county["area_fips"].nunique()

    )

    AUDIT["county_final_missing_values"] = {

        key: int(value)

        for key, value in (

            county.isna().sum().items()

        )

    }

    AUDIT["industry_counts"] = {

        str(key): int(value)

        for key, value in (

            county["industry"]

            .value_counts()

            .items()

        )

    }

    AUDIT["metro_status_counts"] = {

        str(key): int(value)

        for key, value in (

            county["metro_status"]

            .value_counts()

            .items()

        )

    }

    AUDIT["national_final_records"] = int(

        len(national)

    )

    AUDIT["monthly_date_start"] = (

        monthly["date"].min().strftime(
            "%Y-%m-%d"
        )

    )

    AUDIT["monthly_date_end"] = (

        monthly["date"].max().strftime(
            "%Y-%m-%d"
        )

    )

    AUDIT["methodology_notes"] = [

        "Private sector only.",

        "50 states and Washington, DC.",

        "Suppressed QCEW values excluded.",

        "Unknown RUCC records retained for "
        "wage analysis but excluded from "
        "metro comparisons and modeling.",

        "Valid wage outliers retained.",

        "Missing monthly observations "
        "were not interpolated.",

        "January 2015 is the base period "
        "for purchasing power.",

        "Primary time-series earnings "
        "measure is average hourly earnings."

    ]

    path = PROCESSED_DIR / "audit.json"

    with open(

        path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            AUDIT,

            file,

            indent=4

        )

    print(f"Audit saved: {path}")


# =============================================
# 15. MAIN EXECUTION
# =============================================

def main():

    heading(

        "THE AMERICAN WAGE LANDSCAPE "
        "- DATA PREPARATION"

    )

    # Load QCEW county and national records.
    county, national = load_qcew()

    # Clean county wage data.
    county = clean_qcew(
        county,
        label="county"
    )

    # Prepare geographic datasets.
    rucc = load_rucc()

    geography = load_geography()

    # Merge wage and geographic data.
    county = merge_county_data(

        county,

        rucc,

        geography

    )

    # Calculate new county features.
    county = engineer_county_features(
        county
    )

    # Investigate outliers.
    county = investigate_outliers(
        county
    )

    county = county.sort_values(

        ["industry", "area_fips"]

    ).reset_index(drop=True)

    if set(county["industry"]) != set(
        INDUSTRIES.values()
    ):

        raise ValueError(
            "One or more industries are missing."
        )

    if county["model_ready"].sum() == 0:

        raise ValueError(
            "No model-ready records. "
            "Check RUCC and workplace features."
        )

    # Save main county analysis dataset.
    save_csv(

        county,

        "county.csv"

    )

    # Save separate model-ready records.
    model_data = county.loc[

        county["model_ready"]

    ].copy()

    save_csv(

        model_data,

        "model_data.csv"

    )

    # Prepare official national benchmarks.
    national = prepare_national(
        national
    )

    # Prepare economic monthly data.
    monthly = prepare_monthly()

    monthly = engineer_monthly_features(
        monthly
    )

    # Save all cleaning statistics.
    save_audit(

        county,

        national,

        monthly

    )

    heading(
        "DATA PREPARATION COMPLETED"
    )

    print(
        "County dataset:",
        county.shape
    )

    print(
        "Model-ready dataset:",
        model_data.shape
    )

    print(
        "National dataset:",
        national.shape
    )

    print(
        "Monthly dataset:",
        monthly.shape
    )

    print(

        "\nAll processed files saved in:",

        PROCESSED_DIR

    )


if __name__ == "__main__":
    main()
