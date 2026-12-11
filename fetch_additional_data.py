
from pathlib import Path
from io import BytesIO

import json
import zipfile

import pandas as pd
import shapefile

from fetch_bls_data import download_file


# ==========================================
# 1. Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Official data URLs
# ==========================================

RUCC_URL = (
    "https://ers.usda.gov/media/5768/"
    "2023-rural-urban-continuum-codes.csv?v=25958"
)

COUNTY_URL = (
    "https://www2.census.gov/geo/tiger/"
    "GENZ2024/shp/cb_2024_us_county_500k.zip"
)


# ==========================================
# 3. Download USDA RUCC dataset
# ==========================================

def fetch_rucc():

    destination = RAW_DIR / "rucc_2023.csv"

    download_file(
        RUCC_URL,
        destination
    )

    try:

        df = pd.read_csv(
            destination,
            dtype=str,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            destination,
            dtype=str,
            encoding="cp1252"
        )

    normalized_columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    if "fips" not in normalized_columns:

        raise ValueError(
            "RUCC dataset does not contain a FIPS column. "
            "Check whether the downloaded file is a valid CSV."
        )

    print("\nRUCC dataset shape:")
    print(df.shape)

    print("\nRUCC columns:")
    print(df.columns.tolist())

    print("\nRUCC sample records:")
    print(df.head(10).to_string(index=False))

    print("\nRUCC download completed.")


# ==========================================
# 4. Download county boundary shapefile
# ==========================================

def fetch_county_boundaries():

    destination = RAW_DIR / "county_boundaries.zip"

    download_file(
        COUNTY_URL,
        destination
    )

    print("\nCounty boundaries downloaded.")

    return destination


# ==========================================
# 5. Convert shapefile into GeoJSON
# ==========================================

def create_geojson(zip_path):

    print("\nConverting county shapefile to GeoJSON...")

    features = []

    with zipfile.ZipFile(zip_path) as archive:

        names = archive.namelist()

        shp_name = next(
            name for name in names
            if name.lower().endswith(".shp")
        )

        base_name = shp_name[:-4]

        with shapefile.Reader(

            shp=BytesIO(
                archive.read(shp_name)
            ),

            shx=BytesIO(
                archive.read(base_name + ".shx")
            ),

            dbf=BytesIO(
                archive.read(base_name + ".dbf")
            ),

            encoding="utf-8",
            encodingErrors="replace"

        ) as reader:

            for shape_record in reader.iterShapeRecords():

                properties = dict(
                    shape_record.record.as_dict()
                )

                fips = str(
                    properties["GEOID"]
                ).zfill(5)

                feature = {

                    "type": "Feature",

                    "id": fips,

                    "properties": {

                        "GEOID": fips,

                        "NAME": properties.get(
                            "NAME", ""
                        ),

                        "STATEFP": properties.get(
                            "STATEFP", ""
                        ),

                        "COUNTYFP": properties.get(
                            "COUNTYFP", ""
                        )

                    },

                    "geometry": (
                        shape_record.shape
                        .__geo_interface__
                    )

                }

                features.append(feature)

    if not features:

        raise ValueError(
            "No geographic features were generated."
        )

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    output_path = (
        PROCESSED_DIR / "counties.geojson"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            geojson,
            file,
            ensure_ascii=False,
            separators=(",", ":")
        )

    print(
        f"Total geographic features: "
        f"{len(features):,}"
    )

    print(f"GeoJSON saved to: {output_path}")


# ==========================================
# 6. Main function
# ==========================================

def main():

    print("=" * 60)
    print("THE AMERICAN WAGE LANDSCAPE")
    print("ADDITIONAL DATA ACQUISITION")
    print("=" * 60)

    fetch_rucc()

    county_zip = fetch_county_boundaries()

    create_geojson(county_zip)

    print("\nAdditional data downloads completed.")


if __name__ == "__main__":
    main()
