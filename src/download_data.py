"""Download the NASA Kepler KOI Cumulative Table from the Exoplanet Archive TAP API."""

from __future__ import annotations

import os
import urllib.request
import urllib.parse

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
OUTPUT_PATH = "data/kepler_koi.csv"

# Columns required by the preprocessing/training pipeline.
FEATURE_COLUMNS = [
    "koi_disposition",
    "koi_period",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
]

# The TAP schema exposes the KOI cumulative table under the name "CUMULATIVE".
TABLE_NAME = "CUMULATIVE"


def build_query(columns: list[str], table_name: str = TABLE_NAME) -> str:
    """Build an ADQL SELECT query for the KOI cumulative table.

    Args:
        columns: List of column names to select.
        table_name: Name of the table in the TAP schema.

    Returns:
        An ADQL SELECT statement string.
    """
    column_list = ", ".join(columns)
    return f"SELECT {column_list} FROM {table_name}"


def download_koi_data(url: str, query: str, output_path: str) -> str:
    """Download KOI data from the NASA TAP API and save it as a CSV file.

    Args:
        url: The TAP sync endpoint URL.
        query: The ADQL SELECT query to execute.
        output_path: Path where the CSV result will be written.

    Returns:
        The path to the saved CSV file.

    Raises:
        RuntimeError: If the API returns an error response (e.g., invalid table).
    """
    params = urllib.parse.urlencode({"query": query, "format": "csv", "lang": "adql"})
    request_url = f"{url}?{params}"

    # Ensure the output directory exists.
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    req = urllib.request.Request(
        request_url,
        headers={"User-Agent": "exoplanet-discovery-data-engineer/1.0"},
    )

    with urllib.request.urlopen(req, timeout=120) as response:
        data = response.read()

    # The TAP API returns VOTABLE XML on error; detect and raise a clear error.
    if data.lstrip().startswith(b"<?xml") or b"QUERY_STATUS" in data[:1024]:
        raise RuntimeError(
            "TAP API returned an error response (likely XML/VOTABLE). "
            "Check the query and table name."
        )

    with open(output_path, "wb") as fh:
        fh.write(data)

    return output_path


def main() -> None:
    """Entry point: fetch the KOI cumulative table and save it locally."""
    query = build_query(FEATURE_COLUMNS)
    saved_path = download_koi_data(TAP_URL, query, OUTPUT_PATH)
    print(f"Downloaded KOI data to {saved_path}")


if __name__ == "__main__":
    main()
