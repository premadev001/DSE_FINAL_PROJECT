
from pathlib import Path
import time
import zipfile

import requests
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================
# 1. Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Official data sources
# ==========================================

QCEW_URL = (
    "https://data.bls.gov/cew/data/files/"
    "2024/csv/2024_annual_singlefile.zip"
)

BLS_API = (
    "https://api.bls.gov/publicAPI/"
    "v2/timeseries/data/"
)


# ==========================================
# 3. BLS time-series identifiers
# ==========================================

SERIES = {
    "CES0500000003": "hourly_earnings",
    "CES0500000002": "weekly_hours",
    "CUSR0000SA0": "cpi",
    "LNS13000000": "unemployed",
    "LNS14000000": "unemployment_rate",
    "JTS000000000000000JOL": "job_openings",
    "JTS000000000000000HIR": "hires_rate",
    "JTS000000000000000QUR": "quits_rate",
    "JTS000000000000000LDR": "layoffs_rate"
}


# ==========================================
# 4. Configure internet requests
# ==========================================

session = requests.Session()

retry = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "POST"]
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)

session.headers.update({
    "User-Agent": "AmericanWageLandscape/1.0",
    "Accept": "*/*"
})


# ==========================================
# 5. General file download function
# ==========================================

def download_file(url, destination):

    destination = Path(destination)

    if destination.exists():

        valid = destination.stat().st_size > 0

        if destination.suffix == ".zip":
            valid = zipfile.is_zipfile(destination)

        if valid:
            print(f"Already downloaded: {destination.name}")
            return

    print(f"\nDownloading: {destination.name}")

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:

        with session.get(
            url,
            stream=True,
            timeout=(30, 180)
        ) as response:

            response.raise_for_status()

            downloaded = 0
            next_report = 50 * 1024 * 1024

            with open(temporary, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

                        if downloaded >= next_report:

                            print(
                                f"Downloaded "
                                f"{downloaded / 1024**2:.1f} MB"
                            )

                            next_report += 50 * 1024 * 1024

        if downloaded == 0:
            raise ValueError("Downloaded file is empty.")

        if destination.suffix == ".zip":

            if not zipfile.is_zipfile(temporary):
                raise ValueError(
                    "Downloaded file is not a valid ZIP."
                )

        temporary.replace(destination)

        print(f"Saved: {destination}")
        print(
            f"File size: "
            f"{destination.stat().st_size / 1024**2:.2f} MB"
        )

    finally:

        if temporary.exists():
            temporary.unlink()


# ==========================================
# 6. Download QCEW 2024
# ==========================================

def fetch_qcew():

    destination = RAW_DIR / "qcew_2024.zip"

    download_file(
        QCEW_URL,
        destination
    )

    with zipfile.ZipFile(destination) as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError(
                "No CSV file found inside QCEW ZIP."
            )

        print("\nQCEW CSV files:")

        for name in csv_files[:10]:
            print(name)

    print("\nQCEW download completed.")


# ==========================================
# 7. Download BLS monthly time series
# ==========================================

def fetch_bls_time_series():

    print("\nDownloading BLS monthly time series...")

    records = []

    # Each request covers no more than 10 years.
    year_ranges = [
        (2014, 2023),
        (2024, 2025)
    ]

    for start_year, end_year in year_ranges:

        print(
            f"\nRequesting data: "
            f"{start_year}-{end_year}"
        )

        payload = {
            "seriesid": list(SERIES.keys()),
            "startyear": str(start_year),
            "endyear": str(end_year)
        }

        response = session.post(
            BLS_API,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        if result.get("status") != "REQUEST_SUCCEEDED":

            raise RuntimeError(
                f"BLS API request failed: {result}"
            )

        for message in result.get("message", []):
            print("BLS message:", message)

        returned_series = {
            item["seriesID"]: item
            for item in result["Results"]["series"]
        }

        for series_id, variable in SERIES.items():

            item = returned_series.get(series_id)

            if item is None or not item.get("data"):

                raise RuntimeError(
                    f"No data returned for {series_id}"
                )

            count = 0

            for observation in item["data"]:

                period = observation["period"]

                # Ignore annual-average period M13.
                if period not in [
                    f"M{i:02d}" for i in range(1, 13)
                ]:
                    continue

                year = int(observation["year"])
                month = int(period[1:])

                value = pd.to_numeric(
                    observation["value"],
                    errors="coerce"
                )

                records.append({

                    "date": pd.Timestamp(
                        year=year,
                        month=month,
                        day=1
                    ),

                    "series_id": series_id,
                    "variable": variable,
                    "value": value

                })

                count += 1

            print(f"{variable}: {count} observations")

        time.sleep(1)

    long_df = pd.DataFrame(records)

    # Preserve the original long-format records.
    long_df.to_csv(
        RAW_DIR / "bls_monthly_long.csv",
        index=False
    )

    if long_df.duplicated(
        subset=["date", "variable"]
    ).any():

        raise ValueError(
            "Duplicate BLS date-variable records found."
        )

    # Convert variables into separate columns.
    monthly_df = long_df.pivot(
        index="date",
        columns="variable",
        values="value"
    )

    # Preserve every calendar month, including
    # months with unavailable observations.
    all_months = pd.date_range(
        start="2014-01-01",
        end="2025-12-01",
        freq="MS"
    )

    monthly_df = monthly_df.reindex(all_months)

    monthly_df = monthly_df.reindex(
        columns=list(SERIES.values())
    )

    monthly_df.index.name = "date"

    monthly_df = monthly_df.reset_index()

    monthly_df.to_csv(
        RAW_DIR / "bls_monthly.csv",
        index=False
    )

    print("\nMonthly dataset shape:")
    print(monthly_df.shape)

    print("\nFirst five records:")
    print(monthly_df.head())

    print("\nMissing values:")
    print(monthly_df.isna().sum())

    print("\nBLS time-series download completed.")


# ==========================================
# 8. Main function
# ==========================================

def main():

    print("=" * 60)
    print("THE AMERICAN WAGE LANDSCAPE")
    print("BLS DATA ACQUISITION")
    print("=" * 60)

    fetch_qcew()

    fetch_bls_time_series()

    print("\nAll BLS downloads completed.")
    print(f"Files saved in: {RAW_DIR}")


if __name__ == "__main__":
    main()
