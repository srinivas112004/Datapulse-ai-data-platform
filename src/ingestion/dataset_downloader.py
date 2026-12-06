"""Downloader utility for the UCI Online Retail Dataset (Dataset ID 352)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

from src.config import DATA_RAW_DIR

UCI_ONLINE_RETAIL_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DEFAULT_OUTPUT_FILENAME = "online_retail.xlsx"


def download_uci_online_retail(
    destination_dir: Path | None = None,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download and extract the UCI Online Retail Excel dataset to data/raw/.

    Returns:
        Path to the extracted `.xlsx` file.
    """
    target_dir = destination_dir or DATA_RAW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / DEFAULT_OUTPUT_FILENAME

    if target_path.exists() and target_path.stat().st_size > 0 and not force:
        return target_path

    response = requests.get(UCI_ONLINE_RETAIL_ZIP_URL, timeout=timeout)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        excel_members = [
            name for name in zf.namelist() if name.lower().endswith((".xlsx", ".xls"))
        ]
        if not excel_members:
            raise RuntimeError("No Excel file found inside the UCI Online Retail archive.")

        member_name = excel_members[0]
        with zf.open(member_name) as src, target_path.open("wb") as dst:
            dst.write(src.read())

    return target_path


if __name__ == "__main__":
    print("Downloading UCI Online Retail Dataset...")
    saved_path = download_uci_online_retail()
    print(f"Dataset ready at: {saved_path}")
