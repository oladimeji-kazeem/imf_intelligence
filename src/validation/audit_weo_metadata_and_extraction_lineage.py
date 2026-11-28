
from pathlib import Path
import hashlib
import math
import re

import pandas as pd
import yaml


# ============================================================
# PATHS AND EXPECTED SOURCE IDENTITY
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORKBOOK = ROOT / "data/raw/WEOOct2026all.xlsx"
MAPPING_FILE = ROOT / "config/weo_indicator_mapping.yaml"
COUNTRIES_FILE = ROOT / "config/countries.yaml"
PROCESSED_FILE = ROOT / "data/processed/europe_weo_long.csv"

REPORT_FILE = (
    ROOT / "outputs/reports/"
    "weo_metadata_and_extraction_lineage_audit.txt"
)

EXPECTED_SHA256 = (
    "2aa4f70a05931197b41ed7e0202dc56"
    "eee8d816858ac14521e4f8f5dbc38696c"
)

EXPECTED_COUNTRIES = {
    "AUT", "BEL", "CHE", "CZE", "DEU",
    "DNK", "ESP", "FIN", "FRA", "GBR",
    "GRC", "HUN", "IRL", "ITA", "NLD",
    "NOR", "POL", "PRT", "ROU", "SWE"
}

EXPECTED_CODES = {
    "NGDP_RPCH", "NGDP", "NGDPD", "PCPIPCH",
    "GGXWDG_NGDP", "GGXCNL_NGDP", "GGXONLB_NGDP",
    "LUR", "BCA_NGDPD", "TX_RPCH", "TM_RPCH"
}

EXPECTED_YEARS = set(range(1980, 2032))

KEYS = ["ISO", "WEO Subject Code", "year"]

report = []
checks = []
warnings = []
failures = []


# ============================================================
# HELPERS
# ============================================================

def log(message=""):
    report.append(str(message))


def check(name, passed, detail):
    status = "PASS" if passed else "FAIL"
    checks.append((name, status, str(detail)))

    if not passed:
        failures.append(name)

    log(f"[{status}] {name}: {detail}")


def warn(name, detail):
    warnings.append((name, str(detail)))
    log(f"[WARNING] {name}: {detail}")


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def is_missing(value):
    if pd.isna(value):
        return True

    return isinstance(value, str) and value.strip() == ""


def to_numeric(value):
    if is_missing(value):
        return None

    result = pd.to_numeric(value, errors="coerce")

    if pd.isna(result):
        return None

    return float(result)


def numeric_match(source_value, output_value):
    source_number = to_numeric(source_value)
    output_number = to_numeric(output_value)

    if source_number is None:
        return output_number is None

    if output_number is None:
        return False

    return math.isclose(
        source_number,
        output_number,
        rel_tol=1e-12,
        abs_tol=1e-12
    )


def raw_equivalence(source_value, output_value):
    """
    Numeric source cells are compared numerically because CSV
    serialization may change their textual representation.

    Non-numeric source strings must match exactly after trimming.
    """

    if is_missing(source_value):
        return is_missing(output_value)

    if is_missing(output_value):
        return False

    source_number = to_numeric(source_value)

    if source_number is not None:
        return numeric_match(source_value, output_value)

    return str(source_value).strip() == str(output_value).strip()


def metadata_values(series):
    return sorted({
        str(value).strip()
        for value in series
        if not is_missing(value)
    })


# ============================================================
# 1. INPUTS
# ============================================================

for path in [
    WORKBOOK,
    MAPPING_FILE,
    COUNTRIES_FILE,
    PROCESSED_FILE
]:
    if not path.exists():
        raise FileNotFoundError(f"Required input missing: {path}")

if REPORT_FILE.exists():
    raise FileExistsError(
        f"Report already exists; refusing to overwrite: {REPORT_FILE}"
    )

with open(MAPPING_FILE, encoding="utf-8") as file:
    mapping = yaml.safe_load(file)

with open(COUNTRIES_FILE, encoding="utf-8") as file:
    country_config = yaml.safe_load(file)

indicators = mapping["indicators"]
source_config = mapping["source"]
country_codes = country_config["regions"]["europe"]["countries"]

workbook_hash = sha256_file(WORKBOOK)

log("=" * 76)
log("IMF ECONOMIC INTELLIGENCE LAB")
log("WEO METADATA AND EXTRACTION LINEAGE AUDIT")
log("=" * 76)


# ============================================================
# 2. SOURCE IDENTITY AND CONFIGURATION
# ============================================================

log("\n1. SOURCE IDENTITY")

log(f"Workbook: {WORKBOOK.name}")
log(f"SHA-256: {workbook_hash}")
log(f"Vintage: {source_config.get('vintage')}")
log(f"Worksheet: {source_config.get('worksheet')}")

check(
    "Workbook SHA-256",
    workbook_hash == EXPECTED_SHA256,
    f"Expected {EXPECTED_SHA256}; observed {workbook_hash}"
)

check(
    "Configured workbook",
    source_config.get("workbook") == WORKBOOK.name,
    source_config.get("workbook")
)

check(
    "Configured vintage",
    source_config.get("vintage") == "October 2026",
    source_config.get("vintage")
)

check(
    "Configured worksheet",
    source_config.get("worksheet") == "Countries",
    source_config.get("worksheet")
)

check(
    "Country universe",
    len(country_codes) == 20
    and set(country_codes) == EXPECTED_COUNTRIES,
    f"{len(country_codes)} countries; "
    f"exact membership={set(country_codes) == EXPECTED_COUNTRIES}"
)

configured_codes = {
    details["weo_code"]
    for details in indicators.values()
}

check(
    "Indicator universe",
    len(indicators) == 11
    and configured_codes == EXPECTED_CODES,
    f"{len(indicators)} indicators; "
    f"exact membership={configured_codes == EXPECTED_CODES}"
)

check(
    "Unique configured WEO codes",
    len(configured_codes) == len(indicators),
    f"{len(configured_codes)} unique codes"
)

invalid_transformations = {
    name: details.get("transformation")
    for name, details in indicators.items()
    if str(details.get("transformation", "")).strip().lower()
    != "none"
}

check(
    "Configured transformations",
    not invalid_transformations,
    invalid_transformations or "All are None"
)


# ============================================================
# 3. SOURCE WORKBOOK
# ============================================================

df = pd.read_excel(
    WORKBOOK,
    sheet_name=source_config["worksheet"],
    engine="openpyxl"
)

df.columns = [str(col).strip() for col in df.columns]

column_mapping = {
    "INDICATOR.ID": "WEO Subject Code",
    "INDICATOR": "Subject Descriptor",
    "UNIT": "Units",
    "SCALE": "Scale",
    "COUNTRY.ID": "ISO"
}

for modern_col, legacy_col in column_mapping.items():
    if modern_col in df.columns and legacy_col not in df.columns:
        df[legacy_col] = df[modern_col]

country_column = next(
    (col for col in ["COUNTRY", "Country"] if col in df.columns),
    None
)

required_columns = [
    "ISO",
    "WEO Subject Code",
    "Subject Descriptor",
    "Units",
    "Scale"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if country_column is None or missing_columns:
    raise ValueError(
        f"Source schema invalid: country={country_column}; "
        f"missing={missing_columns}"
    )

df["ISO"] = df["ISO"].astype(str).str.strip()
df["WEO Subject Code"] = (
    df["WEO Subject Code"].astype(str).str.strip()
)

year_columns = sorted(
    [
        col for col in df.columns
        if re.fullmatch(r"\d{4}", str(col).strip())
    ],
    key=lambda col: int(str(col).strip())
)

if not year_columns:
    raise ValueError("No annual year columns found.")

source_years = {
    int(str(col).strip()) for col in year_columns
}

log("\n2. SOURCE WORKBOOK STRUCTURE")
log(f"Rows: {len(df):,}")
log(f"Columns: {len(df.columns)}")
log(f"Annual columns: {len(year_columns)}")
log(f"Year range: {min(source_years)}–{max(source_years)}")

check(
    "Source year coverage",
    source_years == EXPECTED_YEARS,
    f"{len(source_years)} years; "
    f"expected {min(EXPECTED_YEARS)}–{max(EXPECTED_YEARS)}"
)

filtered = df[
    df["ISO"].isin(country_codes)
    & df["WEO Subject Code"].isin(configured_codes)
].copy()

source_duplicates = filtered.duplicated(
    subset=["ISO", "WEO Subject Code"],
    keep=False
).sum()

source_pairs = filtered[
    ["ISO", "WEO Subject Code"]
].drop_duplicates().shape[0]

check(
    "Source country-indicator uniqueness",
    source_duplicates == 0,
    f"{source_duplicates} duplicate source rows"
)

check(
    "Source country-indicator coverage",
    len(filtered) == 220 and source_pairs == 220,
    f"{len(filtered)} rows; {source_pairs} unique pairs"
)


# ============================================================
# 4. SOURCE METADATA
# ============================================================

log("\n3. SOURCE METADATA AND PROVENANCE")

for internal_name, details in indicators.items():

    code = details["weo_code"]

    subset = filtered[
        filtered["WEO Subject Code"] == code
    ]

    descriptors = metadata_values(subset["Subject Descriptor"])
    units = metadata_values(subset["Units"])
    scales = metadata_values(subset["Scale"])

    descriptor_blanks = subset["Subject Descriptor"].apply(
        is_missing
    ).sum()

    unit_blanks = subset["Units"].apply(is_missing).sum()
    scale_blanks = subset["Scale"].apply(is_missing).sum()

    log(f"\n{internal_name} ({code})")
    log(f"  Source descriptor: {descriptors}")
    log(f"  Config description: {details['description']}")
    log(f"  Source units: {units}")
    log(f"  Config unit: {details['unit']}")
    log(f"  Source scales: {scales}")
    log(f"  Config scale: {details['scale']}")

    if len(descriptors) > 1:
        warn(f"Descriptor inconsistency: {code}", descriptors)

    if len(units) > 1:
        warn(f"Unit inconsistency: {code}", units)

    if len(scales) > 1:
        warn(f"Scale inconsistency: {code}", scales)

    if descriptor_blanks:
        warn(f"Blank source descriptors: {code}", descriptor_blanks)

    if unit_blanks:
        warn(f"Blank source units: {code}", unit_blanks)

    if scale_blanks:
        warn(f"Blank source scales: {code}", scale_blanks)

    if descriptors and details["description"] not in descriptors:
        warn(
            f"Configured description differs from source: {code}",
            "Configured description is an analyst mapping; "
            f"source descriptor={descriptors}"
        )

    if code == "LUR":
        warn(
            "LUR unit provenance",
            "Source Units is blank; configured Percent is "
            "an analyst-supplied interpretation."
        )

    if code in {
        "GGXWDG_NGDP",
        "GGXCNL_NGDP",
        "GGXONLB_NGDP",
        "BCA_NGDPD"
    }:
        warn(
            f"Ratio unit interpretation: {code}",
            "Configured Percent of GDP is an interpretation; "
            "it is not the literal source Units field."
        )

    if code == "NGDPD":
        warn(
            "NGDPD unit wording",
            "Source says US dollar; configuration says US dollars."
        )


# ============================================================
# 5. PROCESSED DATASET
# ============================================================

processed = pd.read_csv(
    PROCESSED_FILE,
    keep_default_na=False,
    dtype={
        "value_raw": "string",
        "value": "string"
    }
)

required_output_columns = [
    "ISO", "country", "indicator", "WEO Subject Code",
    "indicator_description", "year", "value", "value_raw",
    "unit", "scale", "source", "source_vintage"
]

missing_output_columns = [
    col for col in required_output_columns
    if col not in processed.columns
]

if missing_output_columns:
    raise ValueError(
        f"Processed dataset missing columns: {missing_output_columns}"
    )

processed["ISO"] = processed["ISO"].astype(str).str.strip()
processed["WEO Subject Code"] = (
    processed["WEO Subject Code"].astype(str).str.strip()
)

processed["year"] = pd.to_numeric(
    processed["year"], errors="coerce"
)

if processed["year"].isna().any():
    raise ValueError("Invalid processed year values.")

processed["year"] = processed["year"].astype(int)

processed["value_numeric"] = pd.to_numeric(
    processed["value"], errors="coerce"
)

log("\n4. PROCESSED DATASET STRUCTURE")
log(f"Rows: {len(processed):,}")
log(f"Countries: {processed['ISO'].nunique()}")
log(f"Indicators: {processed['indicator'].nunique()}")
log(
    f"Years: {processed['year'].min()}–"
    f"{processed['year'].max()}"
)

output_duplicates = processed.duplicated(
    subset=KEYS,
    keep=False
).sum()

expected_rows = (
    len(EXPECTED_COUNTRIES)
    * len(EXPECTED_CODES)
    * len(source_years)
)

check(
    "Processed key uniqueness",
    output_duplicates == 0,
    f"{output_duplicates} duplicate keys"
)

check(
    "Processed row count",
    len(processed) == expected_rows,
    f"Expected {expected_rows:,}; observed {len(processed):,}"
)

check(
    "Processed country universe",
    set(processed["ISO"]) == EXPECTED_COUNTRIES,
    f"{processed['ISO'].nunique()} countries"
)

check(
    "Processed indicator universe",
    set(processed["WEO Subject Code"]) == EXPECTED_CODES,
    f"{processed['WEO Subject Code'].nunique()} codes"
)

check(
    "Processed year universe",
    set(processed["year"]) == source_years,
    f"{processed['year'].nunique()} years"
)


# ============================================================
# 6. PROCESSED METADATA AGAINST YAML
# ============================================================

log("\n5. PROCESSED METADATA AGAINST YAML")

metadata_mismatches = []

for internal_name, details in indicators.items():

    subset = processed[
        processed["indicator"] == internal_name
    ]

    expected = {
        "WEO Subject Code": details["weo_code"],
        "indicator_description": details["description"],
        "unit": details["unit"],
        "scale": details["scale"],
        "source": "IMF World Economic Outlook",
        "source_vintage": source_config["vintage"]
    }

    for column, expected_value in expected.items():

        observed = metadata_values(subset[column])

        if observed != [str(expected_value)]:
            metadata_mismatches.append(
                (internal_name, column, expected_value, observed)
            )
            log(
                f"  MISMATCH {internal_name}/{column}: "
                f"expected={expected_value}; observed={observed}"
            )

check(
    "Processed metadata matches YAML",
    len(metadata_mismatches) == 0,
    f"{len(metadata_mismatches)} mismatches"
)


# ============================================================
# 7. CELL-BY-CELL RECONCILIATION
# ============================================================

log("\n6. SOURCE-TO-PROCESSED RECONCILIATION")

reconciliation_possible = (
    source_duplicates == 0
    and output_duplicates == 0
    and len(filtered) == 220
)

if not reconciliation_possible:

    warn(
        "Cell reconciliation skipped",
        "Source or processed keys are not uniquely attributable."
    )

else:

    source_long = filtered.melt(
        id_vars=[
            "ISO",
            country_column,
            "WEO Subject Code"
        ],
        value_vars=year_columns,
        var_name="year",
        value_name="source_raw"
    )

    source_long["year"] = source_long["year"].astype(int)

    source_long["indicator"] = source_long[
        "WEO Subject Code"
    ].map({
        details["weo_code"]: name
        for name, details in indicators.items()
    })

    merged = source_long.merge(
        processed,
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    missing_output_keys = int(
        (merged["_merge"] == "left_only").sum()
    )

    extra_output_keys = int(
        (merged["_merge"] == "right_only").sum()
    )

    matched = merged[
        merged["_merge"] == "both"
    ]

    raw_matches = 0
    raw_mismatches = 0
    numeric_matches = 0
    numeric_mismatches = 0

    source_blanks = 0
    source_nonnumeric = 0
    source_numeric = 0
    coercion_anomalies = 0

    mismatch_examples = []

    for _, row in matched.iterrows():

        source_raw = row["source_raw"]
        output_raw = row["value_raw"]
        output_numeric = row["value_numeric"]

        source_missing = is_missing(source_raw)
        source_numeric_value = to_numeric(source_raw)

        if source_missing:
            source_blanks += 1
        elif source_numeric_value is None:
            source_nonnumeric += 1
        else:
            source_numeric += 1

        raw_ok = raw_equivalence(source_raw, output_raw)
        numeric_ok = numeric_match(source_raw, output_numeric)

        if raw_ok:
            raw_matches += 1
        else:
            raw_mismatches += 1

        if numeric_ok:
            numeric_matches += 1
        else:
            numeric_mismatches += 1

        if (
            not source_missing
            and source_numeric_value is None
            and not is_missing(output_numeric)
        ):
            coercion_anomalies += 1

        if (
            not raw_ok or not numeric_ok
        ) and len(mismatch_examples) < 10:
            mismatch_examples.append({
                "ISO": row["ISO"],
                "WEO code": row["WEO Subject Code"],
                "year": row["year"],
                "source raw": repr(source_raw),
                "output raw": repr(output_raw),
                "output numeric": repr(output_numeric)
            })

    log(f"Expected source cells: {len(source_long):,}")
    log(f"Matched keys: {len(matched):,}")
    log(f"Missing output keys: {missing_output_keys}")
    log(f"Extra output keys: {extra_output_keys}")
    log(f"Raw-equivalence matches: {raw_matches:,}")
    log(f"Raw-equivalence mismatches: {raw_mismatches}")
    log(f"Numeric matches: {numeric_matches:,}")
    log(f"Numeric mismatches: {numeric_mismatches}")
    log(f"Blank source cells: {source_blanks:,}")
    log(f"Non-numeric source cells: {source_nonnumeric:,}")
    log(f"Numeric source cells: {source_numeric:,}")
    log(f"Unexpected coercion anomalies: {coercion_anomalies}")

    check(
        "Source/output key reconciliation",
        missing_output_keys == 0 and extra_output_keys == 0,
        f"Missing={missing_output_keys}; extra={extra_output_keys}"
    )

    check(
        "Raw source value equivalence",
        raw_mismatches == 0,
        f"{raw_matches:,} matches; {raw_mismatches} mismatches"
    )

    check(
        "Numeric value reconciliation",
        numeric_mismatches == 0,
        f"{numeric_matches:,} matches; "
        f"{numeric_mismatches} mismatches"
    )

    check(
        "Non-numeric coercion behaviour",
        coercion_anomalies == 0,
        f"{coercion_anomalies} unexpected anomalies"
    )

    if mismatch_examples:
        log("\nFirst reconciliation mismatches:")

        for example in mismatch_examples:
            log(f"  {example}")


# ============================================================
# 8. MISSINGNESS PROFILE
# ============================================================

log("\n7. MISSINGNESS PROFILE")

missing_total = int(
    processed["value_numeric"].isna().sum()
)

row_total = len(processed)

log(
    f"Missing numeric values: {missing_total:,} / "
    f"{row_total:,}"
)

log(
    f"Missing percentage: "
    f"{missing_total / row_total * 100:.4f}%"
)

missing_by_indicator = (
    processed.assign(
        missing=processed["value_numeric"].isna()
    )
    .groupby("indicator")["missing"]
    .sum()
)

log("\nMissing by indicator:")

for name, count in missing_by_indicator.items():
    log(f"  {name}: {int(count):,}")

missing_by_country = (
    processed.assign(
        missing=processed["value_numeric"].isna()
    )
    .groupby("ISO")["missing"]
    .sum()
)

log("\nMissing by country:")

for iso, count in missing_by_country.items():
    log(f"  {iso}: {int(count):,}")

missing_by_year = (
    processed.assign(
        missing=processed["value_numeric"].isna()
    )
    .groupby("year")["missing"]
    .sum()
)

log("\nMissing by year:")

for year, count in missing_by_year.items():
    if count:
        log(f"  {year}: {int(count):,}")

log(
    "\nMissingness is descriptive. This audit does not establish "
    "whether missing observations are random, structural, "
    "or economically insignificant."
)


# ============================================================
# 9. FINAL DISPOSITION
# ============================================================

log("\n8. FINAL AUDIT SUMMARY")
log("-" * 76)

for name, status, detail in checks:
    log(f"{status}: {name} — {detail}")

log(f"\nChecks: {len(checks)}")
log(f"Failures: {len(failures)}")
log(f"Warnings: {len(warnings)}")

if failures:
    disposition = "FAIL - INVESTIGATION REQUIRED"
elif warnings:
    disposition = "PASS WITH QUALIFICATIONS"
else:
    disposition = "PASS"

log(f"\nFINAL DISPOSITION: {disposition}")

log("\nSCOPE LIMITATIONS")
log("-" * 76)
log("1. Does not establish the economic accuracy of IMF observations.")
log("2. Does not explain why source observations are missing.")
log("3. Does not validate actual, estimate or projection labels.")
log("4. Does not validate downstream models or causal interpretations.")
log("5. Does not treat analyst-supplied metadata as IMF source metadata.")
log("6. Does not modify source data, configuration or existing reports.")

# Refuse to overwrite an existing report, including one created
# between the initial check and report writing.
if REPORT_FILE.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing report: {REPORT_FILE}"
    )

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "x", encoding="utf-8") as file:
    file.write("\n".join(report))
    file.write("\n")

print("\n".join(report))
print(f"\nReport saved: {REPORT_FILE}")
