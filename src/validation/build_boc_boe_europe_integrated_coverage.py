from pathlib import Path
from datetime import datetime, timezone
import hashlib
import pandas as pd

BASE = Path(".")
PROCESSED = BASE / "data/processed"
REPORTS = BASE / "outputs/reports"
VALIDATION = BASE / "src/validation"

INPUTS = {
    "reliability": PROCESSED / "boc_boe_europe_peer_reliability.csv",
    "peers": PROCESSED / "boc_boe_europe_peer_coverage.csv",
    "series": PROCESSED / "boc_boe_full_series_country_coverage.csv",
    "components": PROCESSED / "boc_boe_component_missingness_by_country.csv",
    "summary": PROCESSED / "boc_boe_europe_positive_default_country_summary.csv",
}

BUILDER = VALIDATION / "build_boc_boe_europe_integrated_coverage.py"
COUNTRY_OUT = PROCESSED / "boc_boe_europe_integrated_country_coverage.csv"
COMPONENT_OUT = PROCESSED / "boc_boe_europe_integrated_component_detail.csv"
REPORT_OUT = REPORTS / "boc_boe_europe_integrated_coverage.txt"

TARGETS = [BUILDER, COUNTRY_OUT, COMPONENT_OUT, REPORT_OUT]

# Refuse to overwrite any existing target.
existing = [str(p) for p in TARGETS if p.exists()]
if existing:
    raise FileExistsError(
        "Build aborted. Existing targets must be reviewed first: "
        + ", ".join(existing)
    )

# Require all source inputs.
missing_inputs = [str(p) for p in INPUTS.values() if not p.is_file()]
if missing_inputs:
    raise FileNotFoundError("Missing input files: " + ", ".join(missing_inputs))

# Read inputs.
reliability = pd.read_csv(INPUTS["reliability"])
peers = pd.read_csv(INPUTS["peers"])
series = pd.read_csv(INPUTS["series"])
components = pd.read_csv(INPUTS["components"])
summary = pd.read_csv(INPUTS["summary"])

# Expected source dimensions and keys.
assert len(peers) == 20
assert peers["iso3"].is_unique
assert reliability["iso3"].is_unique
assert len(reliability) == 7
assert not components.duplicated(["country", "component"]).any()
assert len(components) == 84
assert components["component"].nunique() == 12
assert set(components["component_group"]) == {"CREDITOR", "INSTRUMENT"}

EXPECTED_CREDITOR = {
    "DEBT_IMF_2025",
    "DEBT_IBRD_2025",
    "DEBT_IDA_2025",
    "DEBT_IADB_2025",
    "DEBT_PARIS_CLUB_2025",
    "DEBT_CHINA_2025",
    "DEBT_OTHER_OFFICIAL_CREDITORS_2025",
    "DEBT_PRIVATE_CREDITORS_2025",
}
EXPECTED_INSTRUMENT = {
    "DEBT_FC_BANK_LOANS_2025",
    "DEBT_FC_BONDS_2025",
    "DEBT_LC_DEBT_2025",
    "DEBT_FISCAL_ARREARS_2025",
}
assert set(components.loc[
    components["component_group"] == "CREDITOR", "component"
]) == EXPECTED_CREDITOR
assert set(components.loc[
    components["component_group"] == "INSTRUMENT", "component"
]) == EXPECTED_INSTRUMENT

# Country identity and match-status validation.
assert set(reliability["iso3"]).issubset(set(peers["iso3"]))
direct = peers.loc[peers["coverage_status"] == "DIRECT_MATCH"]
unmatched = peers.loc[peers["coverage_status"] == "NO_DIRECT_MATCH"]
assert len(direct) == 7
assert len(unmatched) == 13
assert set(direct["iso3"]) == set(reliability["iso3"])
assert set(direct["country"]) == set(reliability["country"])

# Preserve only the total-debt series, avoiding multiplication across 48 series.
total = series.loc[series["series_id"] == "DEBT_TOTAL_2025"].copy()
assert len(total) == 7
assert total["country"].is_unique
assert set(total["country"]) == set(direct["country"])

# Country summary validation.
assert len(summary) == 7
assert summary["country"].is_unique
assert set(summary["country"]) == set(direct["country"])

# Explicitly rename fields before joins.
peer_fields = peers.rename(columns={
    "observation_rows": "peer_observation_rows",
    "first_year": "peer_first_year",
    "last_year": "peer_last_year",
    "missing_total_rows": "peer_missing_total_rows",
    "zero_total_rows": "peer_zero_total_rows",
    "positive_total_rows": "peer_positive_total_rows",
})

total_fields = total[[
    "country", "observations", "available", "missing",
    "availability_pct", "positive", "zero", "negative",
    "first_available_year", "last_available_year"
]].rename(columns={
    "observations": "total_observations",
    "available": "total_available",
    "missing": "total_missing",
    "availability_pct": "total_availability_pct",
    "positive": "total_positive_years",
    "zero": "total_zero_years",
    "negative": "total_negative_years",
    "first_available_year": "total_first_available_year",
    "last_available_year": "total_last_available_year",
})

summary_fields = summary[[
    "country", "annual_observation_rows", "valid_total_rows",
    "missing_total_rows", "positive_years", "zero_years",
    "first_positive_year", "last_positive_year",
    "maximum_annual_debt_in_default"
]].rename(columns={
    "annual_observation_rows": "summary_annual_observation_rows",
    "valid_total_rows": "summary_valid_total_rows",
    "missing_total_rows": "summary_missing_total_rows",
    "positive_years": "summary_positive_years",
    "zero_years": "summary_zero_years",
})

# One-to-one / one-to-many-safe joins.
country = peer_fields.merge(
    reliability,
    on=["iso3", "country"],
    how="left",
    validate="one_to_one",
    indicator="_reliability_join"
)
country = country.merge(
    total_fields,
    on="country",
    how="left",
    validate="one_to_one",
    indicator="_total_join"
)
country = country.merge(
    summary_fields,
    on="country",
    how="left",
    validate="one_to_one",
    indicator="_summary_join"
)

# Join presence must agree with the direct-match classification.
for _, r in country.iterrows():
    is_direct = r["coverage_status"] == "DIRECT_MATCH"
    assert (r["_reliability_join"] == "both") == is_direct
    assert (r["_total_join"] == "both") == is_direct
    assert (r["_summary_join"] == "both") == is_direct

# Independent arithmetic reconciliation for every direct match.
for _, r in country.loc[
    country["coverage_status"] == "DIRECT_MATCH"
].iterrows():
    assert r["peer_observation_rows"] == r["total_observations"]
    assert r["peer_positive_total_rows"] == r["total_positive_years"]
    assert r["peer_zero_total_rows"] == r["total_zero_years"]
    assert r["peer_missing_total_rows"] == r["summary_missing_total_rows"]
    assert r["summary_positive_years"] == r["total_positive_years"]
    assert r["summary_valid_total_rows"] == r["total_available"]
    assert r["summary_missing_total_rows"] == r["total_missing"]
    assert r["summary_annual_observation_rows"] == r["total_observations"]
    assert r["total_available"] + r["total_missing"] == r["total_observations"]
    assert (
        r["total_positive_years"] + r["total_zero_years"]
        + r["total_negative_years"]
    ) == r["total_available"]

# Component denominators and arithmetic.
positive_by_country = summary.set_index("country")["positive_years"]

for _, r in components.iterrows():
    expected = positive_by_country[r["country"]]
    assert r["observations"] == expected
    assert (
        r["positive"] + r["zero"] + r["missing"] + r["negative"]
    ) == r["observations"]

    expected_pct = round(
        (r["positive"] + r["zero"] + r["negative"])
        / r["observations"] * 100, 2
    )
    assert abs(r["availability_pct"] - expected_pct) < 0.011

# Descriptive group summaries. These are not reliability scores.
group_stats = components.groupby(
    ["country", "component_group"], as_index=False
).agg(
    component_count=("component", "nunique"),
    components_with_any_availability=(
        "availability_pct", lambda x: int((x > 0).sum())
    ),
    components_fully_available=(
        "availability_pct", lambda x: int((x == 100).sum())
    ),
    mean_component_availability_pct=("availability_pct", "mean"),
)

wide = group_stats.pivot(
    index="country",
    columns="component_group",
    values=[
        "component_count",
        "components_with_any_availability",
        "components_fully_available",
        "mean_component_availability_pct",
    ]
)
wide.columns = [
    f"{metric.lower()}_{group.lower()}"
    for metric, group in wide.columns
]
wide = wide.reset_index()

country = country.merge(
    wide, on="country", how="left", validate="one_to_one"
)

# Positive-year share is descriptive, not default incidence or probability.
country["positive_year_share_of_observations"] = (
    country["summary_positive_years"]
    / country["summary_annual_observation_rows"] * 100
)

# Explicitly retain nulls for unmatched countries.
country["component_observation_denominator"] = (
    country["summary_positive_years"]
)
country["assessment_scope_note"] = country["coverage_interpretation"].map(
    lambda x: (
        "Direct country-label match; official score is a subjective "
        "country-level ordinal assessment, not component completeness."
        if x == "DIRECT_COUNTRY_LABEL_MATCH"
        else (
            "Historical predecessor label only; attribution to the modern "
            "country is unresolved."
            if x == "HISTORICAL_PREDECESSOR_ONLY_ATTRIBUTION_UNRESOLVED"
            else
            "No direct BoC-BoE country match in this dataset; this is not "
            "evidence of no historical sovereign default."
        )
    )
)

# Remove internal merge diagnostics.
country = country.drop(columns=[
    "_reliability_join", "_total_join", "_summary_join"
])

# Add ISO3 and coverage status to the component detail.
component_detail = components.merge(
    peers[["country", "iso3", "coverage_status", "coverage_interpretation"]],
    on="country",
    how="left",
    validate="many_to_one",
)
assert len(component_detail) == 84
assert component_detail["iso3"].notna().all()

# Stable ordering.
country = country.sort_values("iso3").reset_index(drop=True)
component_detail = component_detail.sort_values(
    ["iso3", "component_group", "component"]
).reset_index(drop=True)

# Final structural and missingness assertions.
assert len(country) == 20
assert country["iso3"].is_unique
assert country["coverage_status"].value_counts().to_dict() == {
    "NO_DIRECT_MATCH": 13, "DIRECT_MATCH": 7
}
assert len(component_detail) == 84
assert not component_detail.duplicated(["country", "component"]).any()

unmatched_country = country["coverage_status"] == "NO_DIRECT_MATCH"
for col in [
    "official_reliability_score", "total_observations",
    "total_available", "total_missing", "total_availability_pct",
    "summary_positive_years", "component_observation_denominator",
    "mean_component_availability_pct_creditor",
    "mean_component_availability_pct_instrument",
]:
    assert country.loc[unmatched_country, col].isna().all(), col

# Build provenance and report.
timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
input_hashes = {
    name: hashlib.sha256(path.read_bytes()).hexdigest()
    for name, path in INPUTS.items()
}

report = []
report.append("BOC-BOE EUROPE INTEGRATED COVERAGE BUILD")
report.append("=" * 72)
report.append(f"Build timestamp UTC: {timestamp}")
report.append("")
report.append("INPUT FILE SHA256")
for name, digest in input_hashes.items():
    report.append(f"{name}: {digest}")

report += [
    "",
    "OUTPUTS",
    f"Country coverage rows: {len(country)}",
    f"Component detail rows: {len(component_detail)}",
    "",
    "COVERAGE",
    f"Direct matches: {len(direct)}",
    f"No direct match: {len(unmatched)}",
    "The 13 unmatched countries retain null BoC-BoE-specific measures.",
    "Czech Republic is flagged as historical-predecessor attribution unresolved.",
    "",
    "VALIDATION",
    "All seven direct-country total-series reconciliations passed.",
    "All 84 component denominator and arithmetic checks passed.",
    "All 20 country keys are unique.",
    "All 84 country-component keys are unique.",
    "All 12 expected component names were present.",
    "",
    "INTERPRETATION",
    "The official reliability score is a subjective country-level ordinal assessment.",
    "It is not a probability, annual score, or component-specific completeness measure.",
    "Total-series availability is measured over calendar-year observations.",
    "Component availability is conditional on positive total-debt observations.",
    "Ireland and Portugal each have only one positive observation; their component",
    "availability percentages therefore have a denominator of one.",
    "Missing component values are not interpreted as zero.",
    "Component availability does not establish economic completeness, additivity,",
    "exclusivity, or reconciliation to total debt-in-default.",
    "Annual positive observations are not necessarily independent default events.",
    "Debt-in-default stocks are exposures, not realised creditor losses.",
    "No composite reliability score or country ranking is calculated.",
    "No direct match is not evidence of no historical sovereign default.",
    "",
    "BUILD STATUS: PASS",
]

# Write outputs only after all validations have passed.
for folder in [VALIDATION, PROCESSED, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

country.to_csv(COUNTRY_OUT, index=False)
component_detail.to_csv(COMPONENT_OUT, index=False)
REPORT_OUT.write_text("\n".join(report) + "\n", encoding="utf-8")

# Save this exact builder source using the command wrapper's source below.
# The wrapper creates the script separately after this run.

print("\nBUILD COMPLETE")
print("Country output:", COUNTRY_OUT, country.shape)
print("Component output:", COMPONENT_OUT, component_detail.shape)
print("Report:", REPORT_OUT)
print("Direct matches:", len(direct))
print("Unmatched countries:", len(unmatched))
print("All assertions passed.")
