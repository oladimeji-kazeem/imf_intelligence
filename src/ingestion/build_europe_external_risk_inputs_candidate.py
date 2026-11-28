from pathlib import Path
import hashlib
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "outputs/staging/modelling_datasets_candidate/"
    "europe_historical_panel_candidate.csv"
)
OUTPUT = ROOT / "outputs/staging/external_risk_inputs_candidate"

EXPECTED_INPUT_SHA256 = (
    "7a9cf085e2ef867557e4906542a51039"
    "fa517e4fa5240d7a8d6b2976ac41a038"
)

EXPECTED_COUNTRIES = [
    "AUT", "BEL", "CHE", "CZE", "DEU",
    "DNK", "ESP", "FIN", "FRA", "GBR",
    "GRC", "HUN", "IRL", "ITA", "NLD",
    "NOR", "POL", "PRT", "ROU", "SWE",
]

INDICATORS = {
    "BCA_NGDPD": "current_account_balance_pct_gdp",
    "TX_RPCH": "exports_volume_growth_pct",
    "TM_RPCH": "imports_volume_growth_pct",
}

EXPECTED_ROWS_PER_INDICATOR = 919
EXPECTED_TOTAL_ROWS = 2757
EXPECTED_MISSING = 85
EXPECTED_COMMON_ROWS_PER_INDICATOR = 100

COMMON_START = 2020
COMMON_END = 2024

REQUIRED_COLUMNS = [
    "iso",
    "country",
    "year",
    "value",
    "value_raw",
    "weo_code",
    "indicator_description",
    "unit",
    "scale",
    "source",
    "source_vintage",
    "latest_actual_year",
    "historical_data_source",
    "country_update_date",
    "period_status",
    "classification_basis",
    "threshold_type",
]


def fail(message):
    raise SystemExit(f"VALIDATION FAILED: {message}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        fail(message)


def missingness_summary(data):
    result = (
        data.assign(is_missing=data["value"].isna())
        .groupby(
            ["indicator_code", "indicator_name"],
            dropna=False,
        )
        .agg(
            total_records=("value", "size"),
            available_values=("value", "count"),
            missing_values=("is_missing", "sum"),
        )
        .reset_index()
    )
    result["missing_percentage"] = (
        result["missing_values"] / result["total_records"] * 100
    ).round(2)
    return result


def country_coverage_summary(data):
    result = (
        data.groupby(
            ["iso", "country", "indicator_code", "indicator_name"],
            dropna=False,
        )
        .agg(
            first_year=("year", "min"),
            last_year=("year", "max"),
            total_records=("year", "size"),
            available_values=("value", "count"),
            missing_values=("value", lambda x: x.isna().sum()),
            latest_actual_year=("latest_actual_year", "first"),
            historical_data_source=("historical_data_source", "first"),
            country_update_date=("country_update_date", "first"),
        )
        .reset_index()
    )
    result["missing_percentage"] = (
        result["missing_values"] / result["total_records"] * 100
    ).round(2)
    return result


def common_period_summary(data):
    common = data.loc[
        data["year"].between(COMMON_START, COMMON_END)
    ].copy()

    result = (
        common.groupby(
            ["indicator_code", "indicator_name"],
            dropna=False,
        )
        .agg(
            total_records=("year", "size"),
            countries=("iso", "nunique"),
            available_values=("value", "count"),
            missing_values=("value", lambda x: x.isna().sum()),
            distinct_years=("year", "nunique"),
        )
        .reset_index()
    )

    # Calculate duplicate keys explicitly for each indicator.
    duplicate_counts = (
        common.assign(
            _duplicate=common.duplicated(
                ["indicator_code", "iso", "year"]
            )
        )
        .groupby("indicator_code")["_duplicate"]
        .sum()
    )

    result["duplicate_country_year_keys"] = (
        result["indicator_code"].map(duplicate_counts).fillna(0).astype(int)
    )

    result["common_start_year"] = COMMON_START
    result["common_end_year"] = COMMON_END
    result["expected_records"] = EXPECTED_COMMON_ROWS_PER_INDICATOR
    result["balanced_numeric"] = (
        (result["total_records"] == EXPECTED_COMMON_ROWS_PER_INDICATOR)
        & (result["countries"] == len(EXPECTED_COUNTRIES))
        & (result["available_values"] == EXPECTED_COMMON_ROWS_PER_INDICATOR)
        & (result["missing_values"] == 0)
        & (result["distinct_years"] == COMMON_END - COMMON_START + 1)
        & (result["duplicate_country_year_keys"] == 0)
    )
    return result


def main():
    require(INPUT.is_file(), f"Input file not found: {INPUT}")
    require(not OUTPUT.exists(), f"Output directory already exists: {OUTPUT}")

    input_hash = sha256_file(INPUT)
    require(
        input_hash == EXPECTED_INPUT_SHA256,
        f"Input SHA256 mismatch: {input_hash}",
    )

    # Read identifiers and raw values as strings to avoid silent coercion.
    df = pd.read_csv(
        INPUT,
        dtype="string",
        keep_default_na=False,
    )

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    require(not missing_columns, f"Missing required columns: {missing_columns}")

    require(len(df) == 10114, f"Unexpected source row count: {len(df)}")

    # Use canonical lowercase identifiers. The source also contains
    # uppercase ISO and descriptive indicator fields.
    require(df["iso"].ne("").all(), "Blank ISO identifiers found.")
    require(df["weo_code"].ne("").all(), "Blank WEO codes found.")

    targets = df.loc[df["weo_code"].isin(INDICATORS)].copy()

    require(
        len(targets) == EXPECTED_TOTAL_ROWS,
        f"Unexpected target row count: {len(targets)}",
    )

    require(
        set(targets["iso"].unique()) == set(EXPECTED_COUNTRIES),
        "Target country universe does not match the expected 20 countries.",
    )

    require(
        set(targets["weo_code"].unique()) == set(INDICATORS),
        "Target indicator universe is incomplete.",
    )

    counts = targets.groupby("weo_code").size().to_dict()
    for code in INDICATORS:
        require(
            counts.get(code) == EXPECTED_ROWS_PER_INDICATOR,
            f"Unexpected row count for {code}: {counts.get(code)}",
        )

    # Parse numeric fields strictly. Blank strings remain missing.
    for column in ["value", "value_raw"]:
        raw = targets[column].astype("string").str.strip()
        nonblank = raw.ne("")
        parsed = pd.to_numeric(raw.where(nonblank), errors="coerce")

        malformed = nonblank & parsed.isna()
        require(
            not malformed.any(),
            f"Malformed nonblank numeric values in {column}.",
        )
        targets[column] = parsed

    # Source numeric and raw values must agree, including missingness.
    try:
        pd.testing.assert_series_equal(
            targets["value"].reset_index(drop=True),
            targets["value_raw"].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
            check_names=False,
        )
    except AssertionError as exc:
        fail(f"Source value/value_raw mismatch: {exc}")

    targets["year"] = pd.to_numeric(
        targets["year"], errors="coerce"
    )
    targets["latest_actual_year"] = pd.to_numeric(
        targets["latest_actual_year"], errors="coerce"
    )

    require(
        targets[["year", "latest_actual_year"]].notna().all().all(),
        "Missing or non-numeric year/cutoff values.",
    )

    require(
        (targets["year"] % 1 == 0).all()
        and (targets["latest_actual_year"] % 1 == 0).all(),
        "Non-integer year or cutoff values found.",
    )

    targets["year"] = targets["year"].astype(int)
    targets["latest_actual_year"] = (
        targets["latest_actual_year"].astype(int)
    )

    metadata_columns = [
        "country",
        "latest_actual_year",
        "historical_data_source",
        "country_update_date",
        "unit",
        "scale",
        "source",
        "source_vintage",
        "threshold_type",
        "classification_basis",
        "indicator_description",
    ]

    for column in metadata_columns:
        require(
            targets[column].ne("").all(),
            f"Blank metadata found in {column}.",
        )

    # Each country-indicator pair must have consistent metadata.
    pair_metadata = (
        targets.groupby(["iso", "weo_code"])[metadata_columns]
        .nunique(dropna=False)
    )
    require(
        (pair_metadata == 1).all().all(),
        "Inconsistent metadata within one or more country-indicator pairs.",
    )

    # Country-level metadata must not vary across indicators.
    country_metadata = (
        targets.groupby("iso")[
            ["country", "country_update_date"]
        ].nunique(dropna=False)
    )
    require(
        (country_metadata == 1).all().all(),
        "Country name or update date varies within a country.",
    )

    require(
        targets["period_status"].eq(
            "at_or_before_latest_actual"
        ).all(),
        "Unexpected period_status in historical panel target rows.",
    )

    require(
        (targets["year"] <= targets["latest_actual_year"]).all(),
        "Observation found beyond its country-indicator cutoff.",
    )

    require(
        (targets["year"] >= 1980).all(),
        "Unexpected year earlier than 1980.",
    )

    # Exactly 60 country-indicator series must exist and be unique.
    pair_keys = targets[["iso", "weo_code"]].drop_duplicates()
    require(len(pair_keys) == 60, "Expected 60 country-indicator pairs.")

    require(
        not targets.duplicated(["iso", "year", "weo_code"]).any(),
        "Duplicate country-year-indicator keys found.",
    )

    # Every series must be continuous from 1980 to its own cutoff.
    for (iso, code), group in targets.groupby(["iso", "weo_code"]):
        group = group.sort_values("year")
        cutoff_values = group["latest_actual_year"].unique()

        require(
            len(cutoff_values) == 1,
            f"Multiple cutoffs for {iso}/{code}.",
        )

        cutoff = int(cutoff_values[0])
        expected_years = list(range(1980, cutoff + 1))
        actual_years = group["year"].tolist()

        require(
            actual_years == expected_years,
            f"Non-contiguous or incomplete annual series: {iso}/{code}.",
        )

    # Build the downstream-compatible panel schema.
    panel = targets.copy()
    panel["indicator_code"] = panel["weo_code"]
    panel["indicator_name"] = panel["indicator_code"].map(INDICATORS)
    panel["source_subject_descriptor"] = panel["indicator_description"]

    panel = panel[
        [
            "iso",
            "country",
            "year",
            "indicator_code",
            "value",
            "unit",
            "scale",
            "source_subject_descriptor",
            "indicator_name",
            "latest_actual_year",
            "historical_data_source",
            "country_update_date",
            "period_status",
            "classification_basis",
            "source",
            "source_vintage",
            "threshold_type",
        ]
    ].sort_values(
        ["iso", "indicator_code", "year"]
    ).reset_index(drop=True)

    require(
        len(panel) == EXPECTED_TOTAL_ROWS,
        "Final panel row count mismatch.",
    )

    require(
        int(panel["value"].isna().sum()) == EXPECTED_MISSING,
        "Final panel missing-value count is not 85.",
    )

    require(
        int(panel["value"].count()) == 2672,
        "Final panel numeric observation count is not 2,672.",
    )

    missing_by_indicator = missingness_summary(panel)
    coverage = country_coverage_summary(panel)
    common_period = common_period_summary(panel)

    require(
        len(coverage) == 60,
        "Country coverage output should contain 60 series.",
    )

    require(
        int(missing_by_indicator["missing_values"].sum())
        == EXPECTED_MISSING,
        "Indicator missingness does not reconcile to 85.",
    )

    require(
        int(coverage["missing_values"].sum()) == EXPECTED_MISSING,
        "Country coverage missingness does not reconcile to 85.",
    )

    require(
        len(common_period) == 3
        and common_period["balanced_numeric"].all(),
        "2020-2024 common-period validation failed.",
    )

    require(
        int(common_period["total_records"].sum()) == 300,
        "Common-period record count is not 300.",
    )

    require(
        int(common_period["available_values"].sum()) == 300,
        "Common-period numeric observation count is not 300.",
    )

    # Create staging output only after all source/data checks pass.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    outputs = {
        "europe_external_risk_input_panel_candidate.csv": panel,
        "europe_external_risk_country_coverage_candidate.csv": coverage,
        "europe_external_risk_missingness_candidate.csv": missing_by_indicator,
        "europe_external_risk_common_period_coverage_candidate.csv": common_period,
    }

    written_counts = {}

    for filename, expected_data in outputs.items():
        path = OUTPUT / filename
        expected_data.to_csv(path, index=False)

        # Read back and compare complete content and column order.
        written = pd.read_csv(
            path,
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

        written_counts[filename] = len(written)

    report_lines = [
        "EUROPE EXTERNAL RISK INPUT CANDIDATE VALIDATION",
        "===============================================",
        f"Input: {INPUT.relative_to(ROOT)}",
        f"Input SHA256: {input_hash}",
        f"Input rows: 10114",
        f"Target panel rows: {len(panel)}",
        f"Countries: {panel['iso'].nunique()}",
        f"Indicators: {panel['indicator_code'].nunique()}",
        f"Country-indicator pairs: {len(pair_keys)}",
        f"Numeric observations: {int(panel['value'].count())}",
        f"Missing observations: {int(panel['value'].isna().sum())}",
        "",
        "INDICATOR COUNTS:",
    ]

    for _, row in missing_by_indicator.iterrows():
        report_lines.append(
            f"{row['indicator_code']}: "
            f"{int(row['total_records'])} records; "
            f"{int(row['available_values'])} numeric; "
            f"{int(row['missing_values'])} missing"
        )

    report_lines.extend([
        "",
        "COMMON PERIOD:",
        f"Period: {COMMON_START}-{COMMON_END}",
        f"Records: {int(common_period['total_records'].sum())}",
        f"Numeric observations: {int(common_period['available_values'].sum())}",
        "Balanced numeric coverage: PASS",
        "",
        "CLASSIFICATION AND PROVENANCE QUALIFICATIONS:",
        "Rows are classified at_or_before_latest_actual using the",
        "country-indicator latest-actual cutoff.",
        "This cutoff classification does not independently verify",
        "that every observation is an actual.",
        "Historical source category is institutional metadata, not",
        "observation-level provenance.",
        "Country update date is country-level metadata, not an",
        "observation-level revision date.",
        "Current account balance is not a complete measure of",
        "external financing vulnerability.",
        "Exports/imports volume growth are not trade values or levels.",
        "No imputation has been applied to missing observations.",
        "",
        "WRITTEN OUTPUTS:",
    ])

    for filename, count in written_counts.items():
        report_lines.append(f"{filename}: {count} rows")

    report_lines.extend([
        "",
        "All candidate CSV outputs passed full readback comparison.",
        "PRODUCTION DATASETS, SCRIPTS AND REPORTS WERE NOT MODIFIED.",
    ])

    report_path = OUTPUT / "external_risk_input_candidate_validation.txt"
    report_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(report_lines))
    print("\nEXTERNAL RISK INPUT CANDIDATE COMPLETED.")


if __name__ == "__main__":
    main()
