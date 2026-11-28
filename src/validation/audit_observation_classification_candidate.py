from pathlib import Path
import hashlib
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

WORKBOOK = ROOT / "data/raw/WEOOct2026all.xlsx"
INPUT = ROOT / "outputs/staging/weo_classification_candidate/europe_weo_classified_candidate.csv"
REGISTRY = ROOT / "outputs/staging/weo_classification_candidate/europe_period_status_cutoff_registry.csv"
OUTPUT_DIR = ROOT / "outputs/staging/weo_classification_audit_candidate"

COUNTRIES = [
    "AUT", "BEL", "CHE", "CZE", "DEU", "DNK", "ESP", "FIN", "FRA",
    "GBR", "GRC", "HUN", "IRL", "ITA", "NLD", "NOR", "POL", "PRT",
    "ROU", "SWE"
]

INDICATORS = [
    "NGDP_RPCH", "NGDP", "NGDPD", "PCPIPCH", "GGXWDG_NGDP",
    "GGXCNL_NGDP", "GGXONLB_NGDP", "LUR", "BCA_NGDPD",
    "TX_RPCH", "TM_RPCH"
]

EXPECTED_ROWS = 11440
EXPECTED_PAIRS = 220
EXPECTED_MISSING = 574
EXPECTED_START_YEAR = 1980
EXPECTED_END_YEAR = 2031

STATUS_BEFORE = "at_or_before_latest_actual"
STATUS_AFTER = "after_latest_actual"

KEYS = ["iso", "weo_code"]
OBSERVATION_KEYS = ["iso", "weo_code", "year"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message):
    raise SystemExit(f"VALIDATION FAILURE: {message}")


def require_columns(frame, required, label):
    missing = set(required) - set(frame.columns)
    if missing:
        fail(f"{label} missing columns: {sorted(missing)}")


def main():
    for path in [WORKBOOK, INPUT, REGISTRY]:
        if not path.is_file():
            fail(f"Required input not found: {path}")

    if OUTPUT_DIR.exists():
        fail(
            f"Audit staging directory already exists: {OUTPUT_DIR}. "
            "Inspect it; do not overwrite it."
        )

    input_hashes = {
        "workbook": sha256(WORKBOOK),
        "classified_candidate": sha256(INPUT),
        "staged_registry": sha256(REGISTRY),
    }

    print("Loading original workbook and staged candidate inputs...")

    # Preserve raw observation strings so malformed values cannot be
    # silently converted into missing values during CSV import.
    df = pd.read_csv(
        INPUT,
        dtype={"value": "string", "value_raw": "string"},
        keep_default_na=False,
        na_filter=False
    )

    registry = pd.read_csv(
        REGISTRY,
        keep_default_na=False,
        na_filter=False
    )

    source = pd.read_excel(WORKBOOK, sheet_name="Countries")

    require_columns(df, [
        "iso", "weo_code", "year", "value", "value_raw",
        "latest_actual_annual_data", "threshold_type",
        "latest_actual_year", "historical_data_source",
        "country_update_date", "period_status",
        "classification_basis"
    ], "Classified candidate")

    require_columns(registry, [
        "iso", "weo_code", "latest_actual_annual_data",
        "threshold_type", "latest_actual_year",
        "historical_data_source", "country_update_date"
    ], "Staged registry")

    require_columns(source, [
        "COUNTRY.ID", "INDICATOR.ID",
        "LATEST_ACTUAL_ANNUAL_DATA",
        "HISTORICAL_DATA_SOURCE", "COUNTRY_UPDATE_DATE"
    ], "Original workbook Countries sheet")

    # 1. Exact target universe and source-derived registry
    source = source[
        source["COUNTRY.ID"].isin(COUNTRIES)
        & source["INDICATOR.ID"].isin(INDICATORS)
    ].copy()

    source = source.rename(columns={
        "COUNTRY.ID": "iso",
        "INDICATOR.ID": "weo_code",
        "LATEST_ACTUAL_ANNUAL_DATA": "source_latest_actual",
        "HISTORICAL_DATA_SOURCE": "source_historical_data_source",
        "COUNTRY_UPDATE_DATE": "source_country_update_date"
    })

    source["source_latest_actual"] = pd.to_numeric(
        source["source_latest_actual"], errors="coerce"
    )
    source["source_country_update_date"] = pd.to_datetime(
        source["source_country_update_date"], errors="coerce"
    )

    if source.duplicated(KEYS).any():
        fail("Original workbook has duplicate target country-indicator pairs.")

    if len(source) != EXPECTED_PAIRS:
        fail(f"Expected {EXPECTED_PAIRS} source pairs; found {len(source)}.")

    if set(source["iso"]) != set(COUNTRIES):
        fail("Original workbook country membership differs from target universe.")

    if set(source["weo_code"]) != set(INDICATORS):
        fail("Original workbook indicator membership differs from target universe.")

    if source["source_latest_actual"].isna().any():
        fail("Original workbook contains missing or non-numeric target cutoffs.")

    if not source["source_latest_actual"].mod(1).eq(0).all():
        fail("Original workbook contains non-integer target cutoffs.")

    source_categories = source["source_historical_data_source"].astype("string")
    if source_categories.isna().any() or source_categories.str.strip().eq("").any():
        fail("Original workbook contains missing or blank target source-category metadata.")

    if source["source_country_update_date"].isna().any():
        fail("Original workbook contains missing target country update dates.")

    source["source_latest_actual"] = source["source_latest_actual"].astype(int)

    # 2. Independently compare staged registry with original workbook
    registry_check = registry.copy()
    registry_check["latest_actual_annual_data"] = pd.to_numeric(
        registry_check["latest_actual_annual_data"], errors="coerce"
    )
    registry_check["latest_actual_year"] = pd.to_numeric(
        registry_check["latest_actual_year"], errors="coerce"
    )
    registry_check["country_update_date"] = pd.to_datetime(
        registry_check["country_update_date"], errors="coerce"
    )

    if registry_check.duplicated(KEYS).any():
        fail("Staged registry contains duplicate country-indicator pairs.")

    if len(registry_check) != EXPECTED_PAIRS:
        fail("Staged registry does not contain exactly 220 pairs.")

    registry_reconciliation = source.merge(
        registry_check,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not registry_reconciliation["_merge"].eq("both").all():
        fail("Staged registry pair coverage differs from original workbook.")

    registry_fields = {
        "latest_actual_annual_data": (
            registry_reconciliation["source_latest_actual"].eq(
                registry_reconciliation["latest_actual_annual_data"]
            )
        ),
        "latest_actual_year": (
            registry_reconciliation["source_latest_actual"].eq(
                registry_reconciliation["latest_actual_year"]
            )
        ),
        "historical_data_source": (
            registry_reconciliation["source_historical_data_source"].eq(
                registry_reconciliation["historical_data_source"]
            )
        ),
        "country_update_date": (
            registry_reconciliation["source_country_update_date"].eq(
                registry_reconciliation["country_update_date"]
            )
        ),
        "threshold_type": (
            registry_reconciliation["threshold_type"].eq("NUMERIC_YEAR")
        )
    }

    for field, matches in registry_fields.items():
        if not matches.all():
            fail(
                f"Staged registry does not match original workbook: "
                f"{field} ({int(matches.sum())}/{len(matches)})."
            )

    # Source-derived registry, not the staged registry, drives row checks.
    source_registry = source[
        KEYS + [
            "source_latest_actual",
            "source_historical_data_source",
            "source_country_update_date"
        ]
    ].rename(columns={
        "source_latest_actual": "source_cutoff_year",
        "source_historical_data_source": "source_data_source",
        "source_country_update_date": "source_update_date"
    })

    # 3. Observation structure and exact universe
    if len(df) != EXPECTED_ROWS:
        fail(f"Expected {EXPECTED_ROWS} observations; found {len(df)}.")

    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    if df["year"].isna().any():
        fail("Observation year contains missing or non-numeric values.")

    if not df["year"].mod(1).eq(0).all():
        fail("Observation year contains non-integer values.")

    df["year"] = df["year"].astype(int)

    if df.duplicated(OBSERVATION_KEYS).any():
        fail("Duplicate country-indicator-year observations detected.")

    if set(df["iso"]) != set(COUNTRIES):
        fail("Classified dataset country membership differs from target universe.")

    if set(df["weo_code"]) != set(INDICATORS):
        fail("Classified dataset indicator membership differs from target universe.")

    if df[KEYS].drop_duplicates().shape[0] != EXPECTED_PAIRS:
        fail("Classified dataset does not contain exactly 220 country-indicator pairs.")

    if df["year"].min() != EXPECTED_START_YEAR:
        fail("Unexpected minimum observation year.")

    if df["year"].max() != EXPECTED_END_YEAR:
        fail("Unexpected maximum observation year.")

    expected_years = set(range(EXPECTED_START_YEAR, EXPECTED_END_YEAR + 1))

    for pair, group in df.groupby(KEYS, sort=False):
        actual_years = set(group["year"])
        if actual_years != expected_years:
            missing_years = sorted(expected_years - actual_years)
            extra_years = sorted(actual_years - expected_years)
            fail(
                f"Incomplete annual sequence for {pair}: "
                f"missing={missing_years}, extra={extra_years}."
            )

    # 4. Reconcile every observation's metadata directly to workbook
    checked = df.merge(
        source_registry,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if not checked["_merge"].eq("both").all():
        fail("Some observations have no matching original workbook registry pair.")

    checked["latest_actual_annual_data_num"] = pd.to_numeric(
        checked["latest_actual_annual_data"], errors="coerce"
    )
    checked["latest_actual_year_num"] = pd.to_numeric(
        checked["latest_actual_year"], errors="coerce"
    )
    checked["country_update_date_norm"] = pd.to_datetime(
        checked["country_update_date"], errors="coerce"
    )

    metadata_checks = {
        "latest_actual_annual_data": checked[
            "latest_actual_annual_data_num"
        ].eq(checked["source_cutoff_year"]),
        "latest_actual_year": checked[
            "latest_actual_year_num"
        ].eq(checked["source_cutoff_year"]),
        "historical_data_source": checked[
            "historical_data_source"
        ].eq(checked["source_data_source"]),
        "country_update_date": checked[
            "country_update_date_norm"
        ].eq(checked["source_update_date"]),
        "threshold_type": checked["threshold_type"].eq("NUMERIC_YEAR")
    }

    for field, matches in metadata_checks.items():
        if not matches.all():
            fail(
                f"Observation metadata differs from original workbook: "
                f"{field} ({int(matches.sum())}/{len(matches)})."
            )

    # 5. Independently reconstruct row-level classification
    checked["expected_status"] = checked["year"].le(
        checked["source_cutoff_year"]
    ).map({
        True: STATUS_BEFORE,
        False: STATUS_AFTER
    })

    mismatches = checked.loc[
        checked["period_status"] != checked["expected_status"],
        OBSERVATION_KEYS + [
            "source_cutoff_year", "period_status", "expected_status"
        ]
    ].copy()

    if not mismatches.empty:
        fail(f"{len(mismatches)} row-level classification mismatches found.")

    if set(checked["period_status"].unique()) != {
        STATUS_BEFORE, STATUS_AFTER
    }:
        fail("Unexpected or missing classification categories.")

    if checked["classification_basis"].astype(str).str.strip().eq("").any():
        fail("Missing classification basis.")

    status_counts = checked["period_status"].value_counts().to_dict()

    if status_counts.get(STATUS_BEFORE, 0) != 10114:
        fail("Unexpected at-or-before-cutoff record count.")

    if status_counts.get(STATUS_AFTER, 0) != 1326:
        fail("Unexpected after-cutoff record count.")

    # 6. Distinguish genuine blanks from malformed numeric values
    value_text = checked["value"].astype("string").str.strip()
    raw_text = checked["value_raw"].astype("string").str.strip()

    value_blank = value_text.isna() | value_text.eq("")
    raw_blank = raw_text.isna() | raw_text.eq("")

    numeric_value = pd.to_numeric(value_text.mask(value_blank), errors="coerce")
    numeric_raw = pd.to_numeric(raw_text.mask(raw_blank), errors="coerce")

    malformed_value = (~value_blank) & numeric_value.isna()
    malformed_raw = (~raw_blank) & numeric_raw.isna()

    if malformed_value.any():
        fail(f"Found {int(malformed_value.sum())} malformed nonblank value fields.")

    if malformed_raw.any():
        fail(f"Found {int(malformed_raw.sum())} malformed nonblank raw value fields.")

    if not value_blank.eq(raw_blank).all():
        fail("Numeric and raw value blank indicators do not agree.")

    both_present = ~value_blank
    if not numeric_value[both_present].eq(numeric_raw[both_present]).all():
        fail("Parsed numeric values do not match parsed raw source values.")

    missing_numeric = int(value_blank.sum())
    missing_raw = int(raw_blank.sum())

    if missing_numeric != EXPECTED_MISSING or missing_raw != EXPECTED_MISSING:
        fail(
            f"Expected {EXPECTED_MISSING} genuine blanks in each value field; "
            f"found value={missing_numeric}, raw={missing_raw}."
        )

    checked["numeric_value"] = numeric_value
    after_missing = int(
        checked.loc[checked["period_status"] == STATUS_AFTER, "numeric_value"].isna().sum()
    )
    before_missing = int(
        checked.loc[checked["period_status"] == STATUS_BEFORE, "numeric_value"].isna().sum()
    )

    if after_missing != 0:
        fail(f"Found {after_missing} missing values after cutoff.")

    if before_missing != EXPECTED_MISSING:
        fail("Missing values at or before cutoff do not reconcile.")

    cutoff_rows = checked[
        checked["year"] == checked["source_cutoff_year"]
    ]

    if len(cutoff_rows) != EXPECTED_PAIRS:
        fail("Expected exactly one cutoff-year observation per registry pair.")

    if cutoff_rows["numeric_value"].isna().any():
        fail("Missing numeric value at a cutoff-year observation.")

    # 7. Prepare audit reports
    availability = (
        checked.groupby("period_status")
        .agg(
            total_records=("numeric_value", "size"),
            available_values=("numeric_value", "count"),
            missing_values=("numeric_value", lambda x: int(x.isna().sum()))
        )
    )

    availability["missing_percentage"] = (
        availability["missing_values"] / availability["total_records"] * 100
    ).round(2)

    missing_by_indicator = (
        checked.assign(is_missing=checked["numeric_value"].isna())
        .groupby(["weo_code", "period_status"])["is_missing"]
        .sum()
        .unstack(fill_value=0)
    )

    source_registry_report = source_registry.sort_values(KEYS).copy()
    source_registry_report["source_cutoff_year"] = (
        source_registry_report["source_cutoff_year"].astype(int)
    )
    source_registry_report["source_update_date"] = (
        source_registry_report["source_update_date"].dt.strftime("%Y-%m-%d")
    )

    validation_lines = [
        "INDEPENDENT WEO PERIOD CLASSIFICATION AUDIT",
        "=" * 52,
        "",
        "INPUT SHA-256",
        f"Original WEO workbook: {input_hashes['workbook']}",
        f"Classified candidate: {input_hashes['classified_candidate']}",
        f"Staged registry: {input_hashes['staged_registry']}",
        "",
        "SOURCE REGISTRY RECONCILIATION",
        f"Original workbook target pairs: {len(source)}",
        f"Staged registry pairs: {len(registry)}",
        "Pair reconciliation: 220/220 matched",
        "Latest actual year: 220/220 matched",
        "Derived cutoff year: 220/220 matched",
        "Historical data source: 220/220 matched",
        "Country update date: 220/220 matched",
        "",
        "OBSERVATION AUDIT",
        f"Input observations: {len(checked)}",
        f"Countries: {checked['iso'].nunique()}",
        f"Indicators: {checked['weo_code'].nunique()}",
        f"Country-indicator pairs: {len(source)}",
        f"Complete annual sequences: {len(source)}/220",
        f"Observation year range: {int(checked['year'].min())}-{int(checked['year'].max())}",
        f"At or before latest actual: {status_counts[STATUS_BEFORE]}",
        f"After latest actual: {status_counts[STATUS_AFTER]}",
        f"Genuine blank numeric values: {missing_numeric}",
        f"Genuine blank raw values: {missing_raw}",
        "Malformed nonblank numeric values: 0",
        "Numeric/raw parsed value mismatches: 0",
        f"Missing values after cutoff: {after_missing}",
        f"Cutoff-year observations: {len(cutoff_rows)}",
        f"Row-level classification mismatches: {len(mismatches)}",
        "",
        "All structural, source-registry, metadata, classification, sequence and missingness checks passed.",
        "Pre-cutoff status is not independent verification of observations.",
        "HISTORICAL_DATA_SOURCE is an institutional source category, not observation-level provenance.",
        "COUNTRY_UPDATE_DATE is country-level metadata, not an observation-level revision date.",
        "Post-cutoff observations are not divided into estimates and projections."
    ]

    # 8. Write only after every validation check passes
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    source_registry_report.to_csv(
        OUTPUT_DIR / "europe_period_status_source_registry.csv",
        index=False
    )

    availability.to_csv(
        OUTPUT_DIR / "europe_period_status_availability.csv"
    )

    missing_by_indicator.to_csv(
        OUTPUT_DIR / "europe_period_status_missing_by_indicator.csv"
    )

    mismatches.to_csv(
        OUTPUT_DIR / "europe_period_status_mismatches.csv",
        index=False
    )

    (OUTPUT_DIR / "europe_period_status_audit_validation.txt").write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8"
    )

    print("\n".join(validation_lines))
    print("\nAUDIT REPORTS CREATED:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"{path.name} | {path.stat().st_size} bytes | {sha256(path)}")

    print(
        "\nAUDIT STAGING COMPLETED. "
        "ORIGINAL AUDIT AND PRODUCTION REPORTS WERE NOT MODIFIED."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nAUDIT ERROR: {exc}", file=sys.stderr)
        raise
