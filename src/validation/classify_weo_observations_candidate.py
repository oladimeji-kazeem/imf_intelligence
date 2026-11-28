from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
INPUT_FILE = ROOT / "data" / "processed" / "europe_weo_long.csv"
STAGING_DIR = ROOT / "outputs" / "staging" / "weo_classification_candidate"

EXPECTED_ISOS = {
    "AUT", "BEL", "CHE", "CZE", "DEU",
    "DNK", "ESP", "FIN", "FRA", "GBR",
    "GRC", "HUN", "IRL", "ITA", "NLD",
    "NOR", "POL", "PRT", "ROU", "SWE",
}

EXPECTED_CODES = {
    "NGDP_RPCH", "NGDP", "NGDPD", "PCPIPCH",
    "GGXWDG_NGDP", "GGXCNL_NGDP", "GGXONLB_NGDP",
    "LUR", "BCA_NGDPD", "TX_RPCH", "TM_RPCH",
}

EXPECTED_ROWS = 11440
EXPECTED_PAIRS = 220
EXPECTED_BEFORE = 10114
EXPECTED_AFTER = 1326
EXPECTED_MISSING = 574

CLASSIFICATION_BASIS = (
    "Classified solely by calendar year relative to the IMF "
    "LATEST_ACTUAL_ANNUAL_DATA cutoff for this country-indicator pair. "
    "At-or-before-cutoff status does not independently verify each "
    "observation. After-cutoff observations are not subdivided into "
    "estimates and projections because the reviewed source metadata "
    "does not establish that distinction."
)


def fail(message):
    sys.exit(f"VALIDATION FAILED: {message}")


def normalise_text(series):
    return series.astype("string").str.strip()


# --------------------------------------------------
# 1. Locate and validate source files
# --------------------------------------------------

workbooks = list(RAW_DIR.glob("*.xlsx"))

if len(workbooks) != 1:
    fail(
        f"Expected exactly one workbook in {RAW_DIR}; "
        f"found {len(workbooks)}."
    )

workbook = workbooks[0]

if not INPUT_FILE.exists():
    fail(f"Extracted dataset not found: {INPUT_FILE}")

if STAGING_DIR.exists():
    fail(
        f"Staging directory already exists: {STAGING_DIR}. "
        "Do not overwrite an earlier candidate run."
    )

print("Loading source workbook and extracted observations...")

weo = pd.read_excel(workbook, sheet_name="Countries")
europe = pd.read_csv(INPUT_FILE)

weo.columns = weo.columns.astype(str).str.strip()
europe.columns = europe.columns.astype(str).str.strip()

# --------------------------------------------------
# 2. Validate extracted dataset schema and universe
# --------------------------------------------------

source_columns = [
    "ISO",
    "country",
    "indicator",
    "WEO Subject Code",
    "indicator_description",
    "year",
    "value",
    "value_raw",
    "unit",
    "scale",
    "source",
    "source_vintage",
]

missing_columns = [
    column for column in source_columns
    if column not in europe.columns
]

if missing_columns:
    fail(f"Missing extracted columns: {missing_columns}")

europe["ISO"] = normalise_text(europe["ISO"]).str.upper()
europe["WEO Subject Code"] = normalise_text(
    europe["WEO Subject Code"]
)

europe["year"] = pd.to_numeric(europe["year"], errors="coerce")

if europe["year"].isna().any():
    fail("Extracted observations contain invalid years.")

if not (europe["year"] % 1 == 0).all():
    fail("Extracted observations contain non-integer years.")

europe["year"] = europe["year"].astype(int)

if len(europe) != EXPECTED_ROWS:
    fail(
        f"Expected {EXPECTED_ROWS} extracted rows; "
        f"found {len(europe)}."
    )

actual_isos = set(europe["ISO"].dropna().unique())
actual_codes = set(europe["WEO Subject Code"].dropna().unique())

if actual_isos != EXPECTED_ISOS:
    fail(
        f"Country universe mismatch. "
        f"Missing={sorted(EXPECTED_ISOS - actual_isos)}; "
        f"unexpected={sorted(actual_isos - EXPECTED_ISOS)}"
    )

if actual_codes != EXPECTED_CODES:
    fail(
        f"Indicator universe mismatch. "
        f"Missing={sorted(EXPECTED_CODES - actual_codes)}; "
        f"unexpected={sorted(actual_codes - EXPECTED_CODES)}"
    )

europe["iso"] = europe["ISO"]
europe["weo_code"] = europe["WEO Subject Code"]

expected_pairs = {
    (iso, code)
    for iso in EXPECTED_ISOS
    for code in EXPECTED_CODES
}

actual_pairs = set(
    zip(europe["iso"], europe["weo_code"])
)

if actual_pairs != expected_pairs:
    fail(
        "Extracted country-indicator pairs do not equal "
        "the expected 220-pair universe."
    )

if europe.duplicated(
    subset=["iso", "weo_code", "year"]
).any():
    fail("Duplicate extracted country-indicator-year keys detected.")

if not set(europe["year"].unique()) == set(range(1980, 2032)):
    fail("Extracted year coverage is not exactly 1980–2031.")

pair_year_counts = europe.groupby(
    ["iso", "weo_code"]
)["year"].nunique()

if len(pair_year_counts) != EXPECTED_PAIRS:
    fail("Unexpected number of country-indicator pairs.")

if not (pair_year_counts == 52).all():
    fail("Not every country-indicator pair has 52 annual records.")

# --------------------------------------------------
# 3. Build explicit source metadata registry
# --------------------------------------------------

required_metadata = [
    "COUNTRY.ID",
    "INDICATOR.ID",
    "LATEST_ACTUAL_ANNUAL_DATA",
    "HISTORICAL_DATA_SOURCE",
    "COUNTRY_UPDATE_DATE",
]

missing_metadata = [
    column for column in required_metadata
    if column not in weo.columns
]

if missing_metadata:
    fail(f"Missing workbook metadata columns: {missing_metadata}")

registry = weo[required_metadata].copy()

registry = registry.rename(
    columns={
        "COUNTRY.ID": "iso",
        "INDICATOR.ID": "weo_code",
        "LATEST_ACTUAL_ANNUAL_DATA": "latest_actual_annual_data",
        "HISTORICAL_DATA_SOURCE": "historical_data_source",
        "COUNTRY_UPDATE_DATE": "country_update_date",
    }
)

registry["iso"] = normalise_text(registry["iso"]).str.upper()
registry["weo_code"] = normalise_text(registry["weo_code"])

registry = registry[
    registry["iso"].isin(EXPECTED_ISOS)
    & registry["weo_code"].isin(EXPECTED_CODES)
].copy()

registry_pairs = set(zip(registry["iso"], registry["weo_code"]))

if registry.duplicated(["iso", "weo_code"]).any():
    fail("Duplicate source metadata country-indicator pairs detected.")

if registry_pairs != expected_pairs:
    fail(
        "Workbook metadata does not reconcile to the exact "
        "220 expected country-indicator pairs."
    )

registry["threshold_type"] = "NUMERIC_YEAR"

cutoffs = pd.to_numeric(
    registry["latest_actual_annual_data"],
    errors="coerce",
)

if cutoffs.isna().any():
    fail("Missing or non-numeric latest-actual cutoffs detected.")

if not (cutoffs % 1 == 0).all():
    fail("Non-integer latest-actual cutoffs detected.")

registry["latest_actual_year"] = cutoffs.astype(int)

if not registry["latest_actual_year"].between(1900, 2100).all():
    fail("Latest-actual cutoff outside plausible calendar-year range.")

if registry["historical_data_source"].isna().any():
    fail("Missing HISTORICAL_DATA_SOURCE metadata detected.")

registry["historical_data_source"] = normalise_text(
    registry["historical_data_source"]
)

if registry["historical_data_source"].eq("").any():
    fail("Blank HISTORICAL_DATA_SOURCE metadata detected.")

registry["country_update_date"] = pd.to_datetime(
    registry["country_update_date"],
    errors="coerce",
)

if registry["country_update_date"].isna().any():
    fail("Missing or invalid COUNTRY_UPDATE_DATE metadata detected.")

# --------------------------------------------------
# 4. Join metadata to observations
# --------------------------------------------------

data = europe.merge(
    registry,
    on=["iso", "weo_code"],
    how="left",
    validate="many_to_one",
    indicator=True,
)

if not data["_merge"].eq("both").all():
    fail("Some observations did not match source metadata.")

data = data.drop(columns="_merge")

if len(data) != EXPECTED_ROWS:
    fail("Metadata join changed the observation row count.")

# --------------------------------------------------
# 5. Apply the two-category classification
# --------------------------------------------------

data["period_status"] = "after_latest_actual"

before_mask = (
    data["year"] <= data["latest_actual_year"]
)

data.loc[
    before_mask,
    "period_status"
] = "at_or_before_latest_actual"

data["classification_basis"] = CLASSIFICATION_BASIS

# --------------------------------------------------
# 6. Validate classification and missingness
# --------------------------------------------------

status_counts = data["period_status"].value_counts().to_dict()

if status_counts.get("at_or_before_latest_actual", 0) != EXPECTED_BEFORE:
    fail(
        "At-or-before-cutoff count mismatch: "
        f"{status_counts.get('at_or_before_latest_actual', 0)}"
    )

if status_counts.get("after_latest_actual", 0) != EXPECTED_AFTER:
    fail(
        "After-cutoff count mismatch: "
        f"{status_counts.get('after_latest_actual', 0)}"
    )

if set(data["period_status"].unique()) != {
    "at_or_before_latest_actual",
    "after_latest_actual",
}:
    fail("Unexpected period_status category detected.")

missing_value = data["value"].isna()
missing_raw = data["value_raw"].isna()

if int(missing_value.sum()) != EXPECTED_MISSING:
    fail(
        f"Expected {EXPECTED_MISSING} missing numeric values; "
        f"found {int(missing_value.sum())}."
    )

if not missing_value.equals(missing_raw):
    fail("Missingness differs between value and value_raw.")

if missing_value[
    data["period_status"] == "after_latest_actual"
].any():
    fail("Missing numeric values found after latest-actual cutoffs.")

pre_cutoff_missing = missing_value[
    data["period_status"] == "at_or_before_latest_actual"
]

if int(pre_cutoff_missing.sum()) != EXPECTED_MISSING:
    fail(
        f"Expected {EXPECTED_MISSING} missing values at or before cutoff; "
        f"found {int(pre_cutoff_missing.sum())}."
    )

cutoff_rows = data[
    data["year"] == data["latest_actual_year"]
]

if len(cutoff_rows) != EXPECTED_PAIRS:
    fail(
        f"Expected {EXPECTED_PAIRS} cutoff-year observations; "
        f"found {len(cutoff_rows)}."
    )

if cutoff_rows["value"].isna().any():
    fail("Missing value found at a country-indicator cutoff year.")

if not (
    data["period_status"] == "at_or_before_latest_actual"
).equals(before_mask):
    fail("Period status does not reconcile to cutoff-year logic.")

# --------------------------------------------------
# 7. Prepare the 21-column output schema
# --------------------------------------------------

data["country_update_date"] = (
    data["country_update_date"].dt.strftime("%Y-%m-%d")
)

output_columns = source_columns + [
    "iso",
    "weo_code",
    "latest_actual_annual_data",
    "threshold_type",
    "latest_actual_year",
    "historical_data_source",
    "country_update_date",
    "period_status",
    "classification_basis",
]

if len(output_columns) != 21:
    fail("Unexpected output schema definition.")

data = data[output_columns]

if len(data.columns) != 21:
    fail("Output dataset does not contain exactly 21 columns.")

# --------------------------------------------------
# 8. Build reports in memory
# --------------------------------------------------

status_summary = (
    data.groupby(
        ["weo_code", "period_status"],
        dropna=False,
    )
    .size()
    .reset_index(name="records")
)

cutoff_registry = registry[
    [
        "iso",
        "weo_code",
        "latest_actual_annual_data",
        "threshold_type",
        "latest_actual_year",
        "historical_data_source",
        "country_update_date",
    ]
].copy()

cutoff_registry["country_update_date"] = (
    cutoff_registry["country_update_date"].dt.strftime("%Y-%m-%d")
)

validation_lines = [
    "WEO PERIOD CLASSIFICATION VALIDATION",
    "====================================",
    f"Workbook: {workbook.name}",
    f"Input observations: {len(europe)}",
    f"Output observations: {len(data)}",
    f"Countries: {data['iso'].nunique()}",
    f"Indicators: {data['weo_code'].nunique()}",
    f"Country-indicator pairs: {len(cutoff_registry)}",
    f"Output columns: {len(data.columns)}",
    f"At or before latest actual: {status_counts['at_or_before_latest_actual']}",
    f"After latest actual: {status_counts['after_latest_actual']}",
    f"Missing numeric values: {int(missing_value.sum())}",
    f"Cutoff-year observations: {len(cutoff_rows)}",
    "",
    "All structural, metadata, classification and missingness checks passed.",
    "Pre-cutoff status is not independent verification of observations.",
    "Post-cutoff observations are not divided into estimates and projections.",
    "HISTORICAL_DATA_SOURCE is an institutional source category, not observation-level provenance.",
    "COUNTRY_UPDATE_DATE is country-level metadata, not an observation-level revision date.",
]

# --------------------------------------------------
# 9. Write to a new staging directory only
# --------------------------------------------------

STAGING_DIR.mkdir(parents=True, exist_ok=False)

data.to_csv(
    STAGING_DIR / "europe_weo_classified_candidate.csv",
    index=False,
)

status_summary.to_csv(
    STAGING_DIR / "europe_period_status_summary.csv",
    index=False,
)

cutoff_registry.to_csv(
    STAGING_DIR / "europe_period_status_cutoff_registry.csv",
    index=False,
)

(STAGING_DIR / "europe_period_status_validation.txt").write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)

print("\nCANDIDATE CLASSIFICATION VALIDATION")
print("-----------------------------------")
print("\n".join(validation_lines))
print("\nStaged files:")
for path in sorted(STAGING_DIR.iterdir()):
    print(path)

print("\nSTAGING COMPLETED. PRODUCTION FILES WERE NOT MODIFIED.")
