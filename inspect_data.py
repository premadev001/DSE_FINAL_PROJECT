
from pathlib import Path

import json
import zipfile

import pandas as pd


# ==========================================
# 1. Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = (
    BASE_DIR / "data" / "processed"
)


# ==========================================
# 2. Display section headings
# ==========================================

def heading(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ==========================================
# 3. Inspect QCEW dataset
# ==========================================

def inspect_qcew():

    heading("DATASET 1: QCEW 2024")

    path = RAW_DIR / "qcew_2024.zip"

    with zipfile.ZipFile(path) as archive:

        csv_files = [

            item for item in archive.infolist()

            if item.filename.lower().endswith(".csv")

        ]

        if not csv_files:

            raise ValueError(
                "QCEW archive contains no CSV files."
            )

        # The annual single-file archive contains
        # the main annual data CSV.
        main_file = max(
            csv_files,
            key=lambda item: item.file_size
        )

        print("CSV file:", main_file.filename)

        print(
            "Uncompressed file size:",
            round(main_file.file_size / 1024**2, 2),
            "MB"
        )

        with archive.open(main_file) as file:

            sample = pd.read_csv(

                file,

                nrows=10000,

                dtype={
                    "area_fips": str,
                    "industry_code": str,
                    "own_code": str,
                    "agglvl_code": str
                },

                low_memory=False

            )

    print("\nNumber of columns:")
    print(len(sample.columns))

    print("\nColumn names:")

    for column in sample.columns:
        print(column)

    required_columns = [

        "area_fips",
        "own_code",
        "industry_code",
        "agglvl_code",
        "year",
        "qtr",
        "disclosure_code",
        "annual_avg_estabs",
        "annual_avg_emplvl",
        "total_annual_wages",
        "annual_avg_wkly_wage",
        "avg_annual_pay"

    ]

    missing_columns = [
        column for column in required_columns
        if column not in sample.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required QCEW columns missing: "
            f"{missing_columns}"
        )

    print("\nFirst five records:")
    print(
        sample[required_columns]
        .head()
        .to_string(index=False)
    )

    print("\nMissing values in first 10,000 records:")
    print(sample.isna().sum())

    print("\nOwnership codes in sample:")
    print(sample["own_code"].value_counts())

    print("\nData types:")
    print(sample.dtypes)

    print("\nQCEW required columns verified.")


# ==========================================
# 4. Inspect BLS monthly dataset
# ==========================================

def inspect_monthly():

    heading("DATASET 2: BLS MONTHLY TIME SERIES")

    path = RAW_DIR / "bls_monthly.csv"

    df = pd.read_csv(
        path,
        parse_dates=["date"]
    )

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print("\nLast five records:")
    print(df.tail().to_string(index=False))

    print("\nDate range:")

    print("Start:", df["date"].min())
    print("End:", df["date"].max())

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDates with missing observations:")

    missing_rows = df[
        df.isna().any(axis=1)
    ]

    print(
        missing_rows.to_string(index=False)
    )

    print("\nDuplicate dates:")
    print(df["date"].duplicated().sum())

    print("\nDescriptive statistics:")
    print(df.describe().round(2))

    print("\nMonthly observations by year:")

    print(
        df["date"]
        .dt.year
        .value_counts()
        .sort_index()
    )


# ==========================================
# 5. Inspect USDA RUCC dataset
# ==========================================

def inspect_rucc():

    heading("DATASET 3: USDA RUCC 2023")

    path = RAW_DIR / "rucc_2023.csv"

    try:

        df = pd.read_csv(
            path,
            dtype=str,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            path,
            dtype=str,
            encoding="cp1252"
        )

    df.columns = df.columns.str.strip()

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst ten records:")
    print(df.head(10).to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum())

    column_lookup = {
        column.lower(): column
        for column in df.columns
    }

    fips_column = column_lookup.get("fips")

    if fips_column:

        print("\nUnique geographic identifiers:")

        print(
            df[fips_column].nunique()
        )

    attribute_column = column_lookup.get(
        "attribute"
    )

    if attribute_column:

        print("\nAvailable RUCC attributes:")

        print(
            df[attribute_column].value_counts()
        )

        rucc_records = df[

            df[attribute_column]
            .str.strip()
            .str.upper()
            .eq("RUCC_2023")

        ]

        value_column = column_lookup.get(
            "value"
        )

        if value_column:

            print("\nRUCC 2023 code distribution:")

            print(
                rucc_records[value_column]
                .value_counts()
                .sort_index()
            )


# ==========================================
# 6. Inspect geographic boundaries
# ==========================================

def inspect_geojson():

    heading("DATASET 4: COUNTY GEOJSON")

    path = PROCESSED_DIR / "counties.geojson"

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        geojson = json.load(file)

    features = geojson["features"]

    print("\nGeoJSON type:")
    print(geojson["type"])

    print("\nNumber of geographic features:")
    print(len(features))

    print("\nFirst five geographic identifiers:")

    for feature in features[:5]:

        print(
            feature["properties"]["GEOID"],
            feature["properties"]["NAME"]
        )

    ids = [

        feature["properties"]["GEOID"]

        for feature in features

    ]

    print("\nUnique geographic identifiers:")
    print(len(set(ids)))

    print("\nDuplicate geographic identifiers:")
    print(len(ids) - len(set(ids)))

    print("\nFile size:")

    print(
        round(path.stat().st_size / 1024**2, 2),
        "MB"
    )


# ==========================================
# 7. Main function
# ==========================================

def main():

    heading(
        "THE AMERICAN WAGE LANDSCAPE - DATA AUDIT"
    )

    inspect_qcew()

    inspect_monthly()

    inspect_rucc()

    inspect_geojson()

    heading("DATA INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
