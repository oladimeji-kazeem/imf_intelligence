from pathlib import Path
import sys
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "outputs/staging/modelling_datasets_candidate/"
      "europe_historical_observed_candidate.csv"
)
OUTPUT = ROOT / "outputs/staging/country_profiles_candidate"

EXPECTED_PAIRS = 220
EXPECTED_COUNTRIES = 20
EXPECTED_INDICATORS = 11

REQUIRED = [
    "ISO", "country", "indicator", "WEO Subject Code",
    "year", "value", "unit", "scale",
    "iso", "weo_code", "latest_actual_year",
    "historical_data_source", "country_update_date",
    "period_status",
]

METADATA = [
    "latest_actual_year",
    "historical_data_source",
    "country_update_date",
]

expected_input_hash = (
    "39CA76A7066064D2571A8E818FA710BB87296E8FCD2FCA5A9A658F9BBEC0E2AF"
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def fail(message):
    sys.exit(f"\nVALIDATION FAILED: {message}")


# --------------------------------------------------
# 1. Protect inputs and output destination
# --------------------------------------------------

if not INPUT.exists():
    fail(f"Candidate input not found: {INPUT}")

if OUTPUT.exists():
    fail(f"Candidate output directory already exists: {OUTPUT}")

if sha(INPUT) != expected_input_hash:
    fail("Candidate input SHA256 does not match the validated source.")

df = pd.read_csv(INPUT)

missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    fail(f"Missing required input columns: {missing}")

if df.empty:
    fail("Candidate input is empty.")

# --------------------------------------------------
# 2. Validate identifiers and source metadata
# --------------------------------------------------

for left, right in [
    ("ISO", "iso"),
    ("WEO Subject Code", "weo_code"),
]:
    if not df[left].astype("string").equals(
        df[right].astype("string")
    ):
        fail(f"Identifier alias mismatch: {left} vs {right}")

df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["value"] = pd.to_numeric(df["value"], errors="coerce")
df["latest_actual_year"] = pd.to_numeric(
    df["latest_actual_year"], errors="coerce"
)

if df[["year", "value", "latest_actual_year"]].isna().any().any():
    fail("Missing or non-numeric year, value or source cutoff.")

if df[METADATA].isna().any().any():
    fail("Missing source metadata.")

for column in [
    "iso", "country", "indicator", "weo_code", "unit", "scale",
    "historical_data_source", "country_update_date",
]:
    if df[column].astype("string").str.strip().eq("").any():
        fail(f"Blank or whitespace-only values in {column}.")

if not (df["year"] % 1 == 0).all():
    fail("Observation years must be whole calendar years.")

if not (df["latest_actual_year"] % 1 == 0).all():
    fail("Source cutoffs must be whole calendar years.")

if df["period_status"].ne("at_or_before_latest_actual").any():
    fail("Input contains observations outside the historical observed partition.")

keys = ["iso", "weo_code"]

if df.duplicated(keys + ["year"]).any():
    fail("Duplicate country-indicator-year keys.")

pair_metadata = (
    df.groupby(keys, dropna=False)[METADATA]
    .nunique(dropna=False)
)

if pair_metadata.gt(1).any().any():
    fail("Source metadata is inconsistent within a country-indicator pair.")

if df.groupby(keys)["country"].nunique().gt(1).any():
    fail("Country name is inconsistent within a country-indicator pair.")

if df.groupby(keys)["indicator"].nunique().gt(1).any():
    fail("Indicator name is inconsistent within a country-indicator pair.")

if df.groupby(keys)["unit"].nunique().gt(1).any():
    fail("Unit is inconsistent within a country-indicator pair.")

if df.groupby(keys)["scale"].nunique().gt(1).any():
    fail("Scale is inconsistent within a country-indicator pair.")

# --------------------------------------------------
# 3. Validate source cutoff and dataset universe
# --------------------------------------------------

pair_summary = (
    df.groupby(keys, dropna=False)
    .agg(
        latest_observation_year=("year", "max"),
        latest_actual_year=("latest_actual_year", "first"),
        observations=("year", "size"),
        distinct_years=("year", "nunique"),
    )
)

if not pair_summary["latest_observation_year"].equals(
    pair_summary["latest_actual_year"]
):
    fail("Latest historical observation does not match source cutoff.")

if len(pair_summary) != EXPECTED_PAIRS:
    fail(f"Expected {EXPECTED_PAIRS} pairs; found {len(pair_summary)}.")

if df["iso"].nunique() != EXPECTED_COUNTRIES:
    fail("Unexpected country universe.")

if df["weo_code"].nunique() != EXPECTED_INDICATORS:
    fail("Unexpected indicator universe.")

if df[keys].drop_duplicates().shape[0] != EXPECTED_PAIRS:
    fail("Country-indicator pair universe reconciliation failed.")

# --------------------------------------------------
# 4. Prepare pair-level source metadata
# --------------------------------------------------

metadata = (
    df.groupby(keys, as_index=False, dropna=False)[METADATA]
    .first()
)

# --------------------------------------------------
# 5. Historical country-indicator profiles
# --------------------------------------------------

profiles = (
    df.groupby(
        [
            "iso", "country", "indicator", "weo_code",
            "unit", "scale",
        ],
        dropna=False,
    )
    .agg(
        observations=("value", "count"),
        first_observation_year=("year", "min"),
        latest_observation_year=("year", "max"),
        mean=("value", "mean"),
        median=("value", "median"),
        standard_deviation=("value", "std"),
        minimum=("value", "min"),
        maximum=("value", "max"),
    )
    .reset_index()
)

profiles = profiles.merge(
    metadata,
    on=keys,
    how="left",
    validate="one_to_one",
)

numeric_columns = [
    "mean", "median", "standard_deviation",
    "minimum", "maximum",
]

profiles[numeric_columns] = profiles[numeric_columns].round(4)

profiles = profiles[
    [
        "iso", "country", "indicator", "weo_code",
        "unit", "scale", "observations",
        "first_observation_year", "latest_observation_year",
        "mean", "median", "standard_deviation",
        "minimum", "maximum",
        "latest_actual_year", "historical_data_source",
        "country_update_date",
    ]
]

# --------------------------------------------------
# 6. Latest historical economic snapshot
# --------------------------------------------------

latest = (
    df.sort_values("year")
    .groupby(keys, as_index=False)
    .tail(1)
    .copy()
)

latest = latest.rename(
    columns={
        "year": "latest_observation_year",
        "value": "latest_value",
    }
)

latest = latest[
    [
        "iso", "country", "indicator", "weo_code",
        "latest_observation_year", "latest_value",
        "unit", "scale", *METADATA,
    ]
].sort_values(["iso", "indicator"])

# --------------------------------------------------
# 7. Historical coverage diagnostics
# --------------------------------------------------

coverage = (
    df.groupby(["iso", "country", "indicator"])
    .agg(
        available_observations=("value", "count"),
        first_year=("year", "min"),
        latest_year=("year", "max"),
    )
    .reset_index()
)

# --------------------------------------------------
# 8. Validate candidate outputs before writing
# --------------------------------------------------

if len(profiles) != EXPECTED_PAIRS:
    fail("Profile output row count does not match expected pair count.")

if len(latest) != EXPECTED_PAIRS:
    fail("Snapshot output row count does not match expected pair count.")

if len(coverage) != EXPECTED_PAIRS:
    fail("Coverage output row count does not match expected pair count.")

if profiles.duplicated(keys).any():
    fail("Duplicate country-indicator profile records.")

if latest.duplicated(keys).any():
    fail("Duplicate latest snapshot records.")

if coverage.duplicated(["iso", "indicator"]).any():
    fail("Duplicate coverage records.")

if profiles[METADATA].isna().any().any():
    fail("Profile metadata contains missing values.")

if latest[METADATA].isna().any().any():
    fail("Snapshot metadata contains missing values.")

if not (
    latest["latest_observation_year"]
    == latest["latest_actual_year"]
).all():
    fail("Snapshot observation year does not match source cutoff.")

# Reconcile counts and year ranges across all outputs.
reconciliation = profiles.merge(
    coverage,
    on=["iso", "country", "indicator"],
    how="outer",
    validate="one_to_one",
    indicator=True,
)

if not reconciliation["_merge"].eq("both").all():
    fail("Profile and coverage pair universes differ.")

if not (
    reconciliation["observations"]
    == reconciliation["available_observations"]
).all():
    fail("Profile and coverage observation counts differ.")

if not (
    reconciliation["first_observation_year"]
    == reconciliation["first_year"]
).all():
    fail("Profile and coverage first years differ.")

if not (
    reconciliation["latest_observation_year"]
    == reconciliation["latest_year"]
).all():
    fail("Profile and coverage latest years differ.")

# --------------------------------------------------
# 9. Write candidate outputs only
# --------------------------------------------------

OUTPUT.mkdir(parents=True, exist_ok=False)

profiles.to_csv(
    OUTPUT / "europe_country_indicator_profiles_candidate.csv",
    index=False,
)

latest.to_csv(
    OUTPUT / "europe_latest_economic_snapshot_candidate.csv",
    index=False,
)

coverage.to_csv(
    OUTPUT / "europe_historical_coverage_candidate.csv",
    index=False,
)

# --------------------------------------------------
# 10. Read-back validation
# --------------------------------------------------

for filename, expected in [
    ("europe_country_indicator_profiles_candidate.csv", profiles),
    ("europe_latest_economic_snapshot_candidate.csv", latest),
    ("europe_historical_coverage_candidate.csv", coverage),
]:
    written = pd.read_csv(
        OUTPUT / filename,
        float_precision="round_trip",
    )

    if list(written.columns) != list(expected.columns):
        fail(f"Written column mismatch: {filename}")

    try:
        pd.testing.assert_frame_equal(
            written.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as exc:
        fail(f"Written file content mismatch: {filename}: {exc}")

print("\nCOUNTRY PROFILE CANDIDATE BUILD")
print("=" * 60)
print("Input rows:", len(df))
print("Countries:", df["iso"].nunique())
print("Indicators:", df["weo_code"].nunique())
print("Country-indicator pairs:", len(pair_summary))
print("Profile records:", len(profiles))
print("Snapshot records:", len(latest))
print("Coverage records:", len(coverage))
print("Latest observations matching source cutoffs:", len(latest))
print("\nSource metadata retained:", ", ".join(METADATA))
print("\nOutput directory:", OUTPUT)
print("\nProduction files modified: NO")
print("COUNTRY PROFILE CANDIDATE BUILD COMPLETED.")
