"""Download public real-world readmission comparison datasets into archive/real_world/.

These files are git-ignored. They support descriptive comparison with DE-SynPUF
(pattern rates, strata, hospital-level clusters). None of them can be joined to
synthetic patient rows.

Usage (from repo root)::

    python scripts/get_real_world_data.py
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "archive" / "real_world"

# CMS Provider Data Catalog resource URLs change when CMS republishes.
# If a download 404s, open the dataset page and update the URL here.
SOURCES = {
    "Unplanned_Hospital_Visits-Hospital.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "30edc1d0417a34b58affcc2495a02b0a_1792599927/Unplanned_Hospital_Visits-Hospital.csv"
    ),
    "Unplanned_Hospital_Visits-State.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "73ce05bc6ecbb5def0e859818a906f7b_1792599937/Unplanned_Hospital_Visits-State.csv"
    ),
    "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "a171bc36c488d3e0dc33ec63abb469a6_1770163617/"
        "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv"
    ),
    "all-cause-unplanned-30-day-hospital-readmission-rate-california.csv": (
        "https://data.chhs.ca.gov/dataset/25e1dff8-d810-4391-baf8-05fb01a1359b/resource/"
        "8dd44ad7-9e78-4c1a-9910-f58a47e402af/download/"
        "allcauseunplanned30-dayhospitalreadmissionratecalifornia2011_2025.csv"
    ),
}

UCI_ZIP = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dest = OUT / name
        print(f"Fetching {name} ...")
        urlretrieve(url, dest)
        print(f"  -> {dest} ({dest.stat().st_size:,} bytes)")

    uci_dir = OUT / "uci_diabetes"
    uci_dir.mkdir(parents=True, exist_ok=True)
    if not (uci_dir / "diabetic_data.csv").exists():
        print("Fetching UCI Diabetes 130-US Hospitals ...")
        zip_path = OUT / "uci_diabetes.zip"
        urlretrieve(UCI_ZIP, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(uci_dir)
        zip_path.unlink(missing_ok=True)
    print(f"UCI data in {uci_dir}")
    print("Done. Raw files stay under archive/real_world/ (git-ignored).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
