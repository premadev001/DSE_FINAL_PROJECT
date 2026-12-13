"""
THE AMERICAN WAGE LANDSCAPE
DOWNLOAD OEWS OCCUPATIONAL WAGE DATA (May 2024)

Downloads the BLS OEWS national file and the metropolitan +
nonmetropolitan area files into data/raw/.

Note: the course starter script reads only the FIRST Excel file in
oesm24ma.zip, which is the nonmetropolitan (BOS) sheet. This script
reads every sheet in the archive so metro areas are included too.

Run:
    python fetch_oews.py
Then:
    python prepare_oews.py
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests


RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; StudentResearchProject/1.0; +https://www.bls.gov)"
}
FILES = {
    "nat": "bls_oews_national.csv",
    "ma": "bls_oews_msa.csv",
}


def download(suffix, year="24"):
    url = f"https://www.bls.gov/oes/special-requests/oesm{year}{suffix}.zip"
    print(f"Downloading {url} ...")
    response = requests.get(url, headers=HEADERS, timeout=180)
    response.raise_for_status()

    frames = []
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".xlsx"):
                with archive.open(name) as file:
                    frame = pd.read_excel(file, engine="openpyxl", dtype=str)
                frame.columns = [c.strip().lower() for c in frame.columns]
                print(f"  read {name}: {len(frame):,} rows")
                frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, filename in FILES.items():
        df = download(suffix)
        df.to_csv(RAW_DIR / filename, index=False)
        print(f"Saved data/raw/{filename} ({len(df):,} rows)\n")


if __name__ == "__main__":
    main()
