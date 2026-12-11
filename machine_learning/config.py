"""Shared paths and settings for the ML pipeline."""
import os
from pathlib import Path

from dotenv import load_dotenv

ML_DIR = Path(__file__).resolve().parent
ROOT = ML_DIR.parent
load_dotenv(ROOT / ".env")

# Raw DVSA CSVs live outside the repo (set in .env)
RAW_DIR = Path(os.environ["MOT_RAW_DIR"])
RESULTS_DIR = RAW_DIR / "dft_test_result_extracts_2025"
ITEMS_DIR = RAW_DIR / "dft_test_item_extracts_2025"
LOOKUP_DIR = RAW_DIR / "lookup"

# Generated files (gitignored)
DATA_DIR = ROOT / "data"
TMP_DIR = DATA_DIR / "tmp"
ARTIFACTS_DIR = ML_DIR / "artifacts"
for d in (DATA_DIR, TMP_DIR, ARTIFACTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RESULTS_PARQUET = DATA_DIR / "results.parquet"
ITEMS_PARQUET = DATA_DIR / "items.parquet"
TRAINING_PARQUET = DATA_DIR / "training.parquet"

# MOT sections (item_group.csv, class 4) we predict, and their column names.
# Left out: 5800 Items Not Tested, 20365 Speedometer, 20422 Buses/coaches,
# 20431 Seat belt installation check.
SECTIONS = {
    20003: "brakes",
    20106: "steering",
    20147: "visibility",
    20158: "lamps_electrical",
    20218: "suspension",
    20310: "body_structure",
    20385: "noise_emissions_leaks",
    20448: "road_wheels",
    20449: "tyres",
    20366: "seat_belts",
    20000: "identification",
}


def p(path) -> str:
    """Path as a forward-slash string, which DuckDB is happiest with on Windows."""
    return Path(path).as_posix()


def connect():
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'")  # leaves room for Windows on 16GB
    con.execute(f"SET temp_directory = '{p(TMP_DIR)}'")  # spill to disk if needed
    con.execute("SET preserve_insertion_order = false")  # less memory on big writes
    return con