from pathlib import Path
import hashlib
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "outputs/staging/weo_classification_candidate/"
    "europe_weo_classified_candidate.csv"
)
OUTPUT = ROOT / "outputs/staging/modelling_datasets_candidate"

EXPECTED_ROWS = 11440
EXPECTED_COUNTRIES = 20
EXPECTED_INDICATORS = 11
EXPECTED_PAIRS = 220
EXPECTED_HISTORICAL = 10114
EXPECTED_OBSERVED = 9540
EXPECTED_AFTER = 1326
EXPECTED_MISSING = 574

KEY = ["iso", "weo_code", "year"]

REQUIRED = [
    "iso",
    "country",
    "weo_code",
    "indicator",
    "year",
    "value",
    "value_raw",
    "period_status",
    "latest_actual_annual_data",
    "latest_actual_year",
    "historical_data_source",
    "country_update_date",
    "classification_basis",
]

HISTORICAL_STATUS = "at_or_before_latest_actual"
AFTER_STATUS = "after_latest_actual"


def fail(message):
    sys.exit(f"VALIDATION FAILED: {message}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if not INPUT.is_file():
    fail(f"Validated staging input not found: {INPUT}")

if OUTPUT.exists():
    fail(
        f"Candidate output directory already exists: {OUTPUT}. "
        "No files have been overwritten."
    )

input_hash = sha256(INPUT)

# Preserve blank values explicitly so genuine missing values can be
# distinguished from malformed nonblank numeric content.
df = pd.read_csv(
    INPUT,
    dtype={"value": "string", "value_raw": "string"},
    keep_default_na=False,
)

missing_columns = [column for column in REQUIRED if column not in df.columns]
if missing_columns:
    fail(f"Missing required columns: {missing_columns}")

if len(df) != EXPECTED_ROWS:
    fail(f"Expected {EXPECTED_ROWS} rows; found {len(df)}.")

# Validate identifiers and source metadata.
for column in [
    "iso",
    "country",
    "weo_code",
    "indicator",
    "historical_data_source",
    "country_update_date",
    "classification_basis",
]:
    if df[column].str.strip().eq("").any():
        fail(f"Blank values found in required metadata column: {column}")

# Validate years and cutoff fields before integer conversion.
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["latest_actual_year"] = pd.to_numeric(
    df["latest_actual_year"], errors="coerce"
)
df["latest_actual_annual_data"] = pd.to_numeric(
    df["latest_actual_annual_data"], errors="coerce"
)

if df["year"].isna().any() or (df["year"] % 1 != 0).any():
    fail("Year contains missing or non-integer values.")

if (
    df["latest_actual_year"].isna().any()
    or (df["latest_actual_year"] % 1 != 0).any()
):
    fail("Latest actual year contains missing or non-integer values.")

if (
    df["latest_actual_annual_data"].isna().any()
    or (df["latest_actual_annual_data"] % 1 != 0).any()
):
    fail("Source latest-actual metadata contains invalid values.")

df["year"] = df["year"].astype("int64")
df["latest_actual_year"] = df["latest_actual_year"].astype("int64")
df["latest_actual_annual_data"] = (
    df["latest_actual_annual_data"].astype("int64")
)

if not df["latest_actual_year"].equals(
    df["latest_actual_annual_data"]
):
    fail("Derived cutoff year disagrees with source latest-actual metadata.")

# Parse numeric values while rejecting malformed nonblank values.
raw_value = df["value"].fillna("").str.strip()
parsed_value = pd.to_numeric(raw_value.replace("", pd.NA), errors="coerce")

malformed_value = raw_value.ne("") & parsed_value.isna()
if malformed_value.any():
    fail(
        f"{int(malformed_value.sum())} nonblank values cannot be "
        "parsed as numeric."
    )

raw_value_raw = df["value_raw"].fillna("").str.strip()
parsed_value_raw = pd.to_numeric(
    raw_value_raw.replace("", pd.NA), errors="coerce"
)

malformed_value_raw = raw_value_raw.ne("") & parsed_value_raw.isna()
if malformed_value_raw.any():
    fail(
        f"{int(malformed_value_raw.sum())} nonblank raw values cannot "
        "be parsed as numeric."
    )

if not parsed_value.equals(parsed_value_raw):
    fail("Parsed value and value_raw columns do not reconcile.")

df["value"] = parsed_value

if df[KEY].isna().any().any():
    fail("Missing observation key components.")

if df.duplicated(KEY).any():
    fail("Duplicate country-indicator-year observation keys.")

# Verify the expected universe.
if df["iso"].nunique() != EXPECTED_COUNTRIES:
    fail("Unexpected number of countries.")

if df["weo_code"].nunique() != EXPECTED_INDICATORS:
    fail("Unexpected number of indicators.")

if df[["iso", "weo_code"]].drop_duplicates().shape[0] != EXPECTED_PAIRS:
    fail("Unexpected number of country-indicator pairs.")

if df.groupby(["iso", "weo_code"]).size().ne(52).any():
    fail("One or more country-indicator pairs do not have 52 annual records.")

if df["year"].min() != 1980 or df["year"].max() != 2031:
    fail("Unexpected year range.")

# Validate the complete annual sequence for every country-indicator pair.
expected_years = set(range(1980, 2032))
complete_sequences = (
    df.groupby(["iso", "weo_code"])["year"]
    .agg(lambda years: set(years) == expected_years)
)
if not complete_sequences.all():
    fail("One or more country-indicator pairs have incomplete annual sequences.")

# Validate metadata consistency at its proper source level.
for column in [
    "latest_actual_year",
    "latest_actual_annual_data",
    "historical_data_source",
]:
    inconsistent = (
        df.groupby(["iso", "weo_code"])[column]
        .nunique(dropna=False)
        .gt(1)
    )
    if inconsistent.any():
        fail(f"Inconsistent {column} within country-indicator pairs.")

country_update_counts = (
    df.groupby("iso")["country_update_date"]
    .nunique(dropna=False)
)
if country_update_counts.gt(1).any():
    fail("Country update date is inconsistent within one or more countries.")

# Independently derive the two permitted statuses from source cutoffs.
expected_status = pd.Series(
    HISTORICAL_STATUS,
    index=df.index,
    dtype="string",
)
expected_status.loc[
    df["year"] > df["latest_actual_year"]
] = AFTER_STATUS

if not df["period_status"].astype("string").equals(expected_status):
    fail("Supplied period_status does not match source-derived classification.")

if set(df["period_status"].unique()) != {
    HISTORICAL_STATUS,
    AFTER_STATUS,
}:
    fail("Unexpected classification categories.")

if df["classification_basis"].str.strip().eq("").any():
    fail("Missing classification basis.")

# Construct mutually exclusive partitions.
historical = df.loc[
    df["period_status"] == HISTORICAL_STATUS
].copy()

observed = historical.loc[historical["value"].notna()].copy()

after = df.loc[
    df["period_status"] == AFTER_STATUS
].copy()

# Reconcile row counts and missingness.
if len(historical) != EXPECTED_HISTORICAL:
    fail(f"Historical panel count is {len(historical)}.")

if len(observed) != EXPECTED_OBSERVED:
    fail(f"Historical observed count is {len(observed)}.")

if len(after) != EXPECTED_AFTER:
    fail(f"After-cutoff count is {len(after)}.")

if int(historical["value"].isna().sum()) != EXPECTED_MISSING:
    fail("Historical missing-value count is not 574.")

if after["value"].isna().any():
    fail("Missing numeric values found after the latest-actual cutoff.")

if len(historical) + len(after) != len(df):
    fail("Historical and after-cutoff partitions do not reconcile.")

if len(observed) + int(historical["value"].isna().sum()) != len(historical):
    fail("Observed and missing historical partitions do not reconcile.")

# Verify cutoff-year observations are present and populated.
cutoff_rows = df.loc[df["year"] == df["latest_actual_year"]]

if len(cutoff_rows) != EXPECTED_PAIRS:
    fail("Expected exactly one cutoff-year observation per pair.")

if cutoff_rows["value"].isna().any():
    fail("One or more cutoff-year observations are missing.")

# Generate missingness diagnostics from the historical panel.
def missingness_summary(data, group_column):
    result = (
        data.assign(is_missing=data["value"].isna())
        .groupby(group_column, dropna=False)
        .agg(
            total_records=("value", "size"),
            available_values=("value", "count"),
            missing_values=("is_missing", "sum"),
        )
    )
    result["missing_percentage"] = (
        result["missing_values"] / result["total_records"] * 100
    ).round(2)
    return result.reset_index()


missing_by_indicator = missingness_summary(historical, "weo_code")
missing_by_country = missingness_summary(historical, "iso")

if int(missing_by_indicator["missing_values"].sum()) != EXPECTED_MISSING:
    fail("Indicator missingness report does not reconcile.")

if int(missing_by_country["missing_values"].sum()) != EXPECTED_MISSING:
    fail("Country missingness report does not reconcile.")

# Only create the destination after all data validations pass.
OUTPUT.mkdir(parents=True, exist_ok=False)

outputs = {
    "europe_historical_panel_candidate.csv": historical,
    "europe_historical_observed_candidate.csv": observed,
    "europe_after_latest_actual_candidate.csv": after,
    "historical_missingness_by_indicator_candidate.csv": missing_by_indicator,
    "historical_missingness_by_country_candidate.csv": missing_by_country,
}

for filename, data in outputs.items():
    data.to_csv(OUTPUT / filename, index=False)

# Re-read written datasets and verify their row counts.
written_counts = {}
for filename, expected_count in [
    ("europe_historical_panel_candidate.csv", EXPECTED_HISTORICAL),
    ("europe_historical_observed_candidate.csv", EXPECTED_OBSERVED),
    ("europe_after_latest_actual_candidate.csv", EXPECTED_AFTER),
]:
    written = pd.read_csv(
        OUTPUT / filename,
        float_precision="round_trip",
    )
    if len(written) != expected_count:
        fail(f"Written file row-count mismatch: {filename}")
    written_counts[filename] = len(written)

# Verify complete content and column order for every written CSV.
for filename, expected_data in outputs.items():
    written = pd.read_csv(
        OUTPUT / filename,
        dtype={"value_raw": "string"},
        keep_default_na=False,
        na_values={"value": [""]},
        float_precision="round_trip",
    )
    try:
        pd.testing.assert_frame_equal(
            written.reset_index(drop=True),
            expected_data.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
            check_names=True,
        )
    except AssertionError as exc:
        fail(f"Written file content mismatch: {filename}: {exc}")

report_lines = [
    "MODELLING DATASET CANDIDATE VALIDATION",
    "======================================",
    f"Input: {INPUT.relative_to(ROOT)}",
    f"Input SHA256: {input_hash}",
    f"Input rows: {len(df)}",
    f"Countries: {df['iso'].nunique()}",
    f"Indicators: {df['weo_code'].nunique()}",
    f"Country-indicator pairs: {df[['iso', 'weo_code']].drop_duplicates().shape[0]}",
    f"Historical panel rows: {len(historical)}",
    f"Historical observed rows: {len(observed)}",
    f"Historical missing values: {int(historical['value'].isna().sum())}",
    f"After latest actual rows: {len(after)}",
    f"After latest actual missing values: {int(after['value'].isna().sum())}",
    "Classification: source country-indicator latest-actual cutoff",
    "No estimates/projections subdivision has been applied.",
    "Pre-cutoff status does not independently verify each observation.",
    "Source category is institutional metadata, not observation-level provenance.",
    "Country update date is country-level metadata, not an observation-level revision date.",
    "",
    "Written dataset counts:",
]

for filename, count in written_counts.items():
    report_lines.append(f"{filename}: {count}")

report_lines.extend([
    "",
    "PRODUCTION DATASETS AND REPORTS WERE NOT MODIFIED.",
])

(OUTPUT / "modelling_dataset_candidate_validation.txt").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

print("\n".join(report_lines))
print("\nMODELLING DATASET CANDIDATE COMPLETED.")
