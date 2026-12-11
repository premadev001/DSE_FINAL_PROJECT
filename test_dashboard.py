
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter

import json
import traceback

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import app as dashboard
import charts as ch
import insights as ins
import prediction as pred


# ==========================================
# 1. TEST CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS = []
WARNINGS = []
PERFORMANCE = []

client = dashboard.server.test_client()

DATA = ch.load_data()

COUNTY = DATA["county"]
MONTHLY = DATA["monthly"]


# ==========================================
# 2. TEST REPORTING
# ==========================================

def run_test(name, function):

    start = perf_counter()

    try:

        function()

        status = "PASS"
        error_message = ""

    except Exception as error:

        status = "FAIL"
        error_message = str(error)

        traceback.print_exc()

    duration = perf_counter() - start

    RESULTS.append({
        "test": name,
        "status": status,
        "duration_seconds": round(duration, 3),
        "error": error_message
    })

    print(
        f"{status} | {name} "
        f"| {duration:.3f}s",
        flush=True
    )


def warn(message):

    WARNINGS.append(message)

    print(
        "WARNING |", message,
        flush=True
    )


# ==========================================
# 3. CHECK REQUIRED PROJECT FILES
# ==========================================

def test_project_files():

    required = [

        "app.py",
        "charts.py",
        "prediction.py",
        "insights.py",
        "analysis.py",
        "statistical_analysis.py",
        "prepare_data.py",
        "train_model.py",
        "fetch_bls_data.py",
        "fetch_additional_data.py",
        "requirements.txt",
        "requirements-lock.txt",
        "assets/style.css",

        "data/processed/county.csv",
        "data/processed/national.csv",
        "data/processed/monthly.csv",
        "data/processed/model_data.csv",
        "data/processed/counties.geojson",
        "data/processed/audit.json",
        "data/processed/wage_summary.csv",
        "data/processed/metro_tests.csv",
        "data/processed/period_summary.csv",
        "data/processed/regression.csv",
        "data/processed/regression_metrics.csv",
        "data/processed/bls_validation.csv",

        "models/wage_model.joblib",
        "models/model_metadata.json",
        "models/county_splits.csv",
        "models/metrics.csv",
        "models/test_predictions.csv",
        "models/importance.csv",
        "models/joint_importance.csv"

    ]

    missing = [

        name

        for name in required

        if not (BASE_DIR / name).is_file()

        or (BASE_DIR / name).stat().st_size == 0

    ]

    assert not missing, (
        f"Missing or empty files: {missing}"
    )


# ==========================================
# 4. CHECK WEBSITE ROUTES
# ==========================================

def test_website_routes():

    routes = [

        "/",

        "/_dash-layout",

        "/_dash-dependencies",

        "/assets/style.css"

    ]

    for route in routes:

        response = client.get(route)

        assert response.status_code == 200, (

            f"{route}: HTTP "

            f"{response.status_code}"

        )

        assert len(response.data) > 0


# ==========================================
# 5. CHECK COMPONENT IDS
# ==========================================

def collect_ids(component):

    found = []

    if isinstance(component, (list, tuple)):

        for child in component:

            found.extend(
                collect_ids(child)
            )

        return found

    component_id = getattr(
        component, "id", None
    )

    if isinstance(component_id, str):

        found.append(component_id)

    children = getattr(
        component, "children", None
    )

    if children is not None:

        found.extend(
            collect_ids(children)
        )

    return found


def test_dashboard_structure():

    ids = collect_ids(
        dashboard.app.layout
    )

    assert len(dashboard.TAB_BUILDERS) == 6

    for builder in dashboard.TAB_BUILDERS.values():

        ids.extend(
            collect_ids(builder())
        )

    duplicates = [

        name

        for name, count in Counter(ids).items()

        if count > 1

    ]

    assert not duplicates, (

        f"Duplicate component IDs: {duplicates}"

    )

    for number in range(1, 16):

        assert f"chart-{number:02d}" in ids

        assert f"insight-{number:02d}" in ids


# ==========================================
# 6. TEST ACTUAL DASH CALLBACK REQUESTS
# ==========================================

def call_callback(
    component_id,
    property_name,
    values,
    changed=None
):

    target = (
        f"{component_id}.{property_name}"
    )

    matches = []

    for key, spec in (
        dashboard.app.callback_map.items()
    ):

        outputs = spec["output"]

        if not isinstance(outputs, (list, tuple)):

            outputs = [outputs]

        if any(
            str(output) == target
            for output in outputs
        ):

            matches.append((key, spec))

    assert len(matches) == 1, (

        f"Expected one callback for {target}"

    )

    key, spec = matches[0]

    raw_outputs = spec["output"]

    is_multi = isinstance(
        raw_outputs, (list, tuple)
    )

    outputs = (

        list(raw_outputs)

        if is_multi

        else [raw_outputs]

    )

    output_data = [

        {
            "id": output.component_id,
            "property": output.component_property
        }

        for output in outputs

    ]

    inputs = []

    for item in spec["inputs"]:

        name = (
            f"{item['id']}.{item['property']}"
        )

        assert name in values, (
            f"Missing test input: {name}"
        )

        inputs.append({

            "id": item["id"],

            "property": item["property"],

            "value": values[name]

        })

    if changed is None:

        changed = [

            f"{inputs[0]['id']}."

            f"{inputs[0]['property']}"

        ]

    payload = {

        "output": key,

        "outputs": (

            output_data

            if is_multi

            else output_data[0]

        ),

        "inputs": inputs,

        "state": [],

        "changedPropIds": changed

    }

    start = perf_counter()

    response = client.post(

        "/_dash-update-component",

        json=payload

    )

    elapsed = perf_counter() - start

    assert response.status_code == 200, (

        f"Callback {target} returned HTTP "

        f"{response.status_code}: "

        f"{response.get_data(as_text=True)[:300]}"

    )

    PERFORMANCE.append({

        "callback": target,

        "seconds": round(elapsed, 3),

        "response_kb": round(
            len(response.data) / 1024, 2
        )

    })

    body = response.get_json()

    assert body is not None

    result = body["response"]

    for output in outputs:

        assert output.component_id in result

        assert output.component_property in (

            result[output.component_id]

        )

    return result


# ==========================================
# 7. TEST ALL SIX TAB NAVIGATION REQUESTS
# ==========================================

def test_tab(tab_name):

    result = call_callback(

        "tab-content",

        "children",

        {

            "research-tabs.value": tab_name

        }

    )

    assert result["tab-content"]["children"]


# ==========================================
# 8. TEST CHARTS AND INSIGHTS TOGETHER
# ==========================================

def test_chart_group(numbers, values):

    first = numbers[0]

    figures = call_callback(

        f"chart-{first:02d}",

        "figure",

        values

    )

    explanations = call_callback(

        f"insight-{first:02d}",

        "children",

        values

    )

    for number in numbers:

        figure = figures[

            f"chart-{number:02d}"

        ]["figure"]

        assert len(figure["data"]) > 0, (

            f"Chart {number} contains no traces"

        )

        explanation = explanations[

            f"insight-{number:02d}"

        ]["children"]

        text = json.dumps(explanation)

        assert "RESEARCH INSIGHT" in text

        assert ins.NO_DATA not in text


# ==========================================
# 9. NORMAL AND ALTERNATIVE FILTER TESTS
# ==========================================

SCENARIOS = [

    (
        "RQ1 national geography",
        [1, 2, 3],
        {
            "geo-industry.value": "Information",
            "geo-state.value": "All",
            "geo-metro.value": "All",
            "geo-measure.value":
                "unweighted_median_wage"
        }
    ),

    (
        "RQ1 Michigan manufacturing",
        [1, 2, 3],
        {
            "geo-industry.value": "Manufacturing",
            "geo-state.value": "26",
            "geo-metro.value": "All",
            "geo-measure.value":
                "weighted_avg_wage"
        }
    ),

    (
        "RQ2 information concentration",
        [4, 5, 6],
        {
            "con-industry.value": "Information",
            "con-state.value": "All",
            "con-metro.value": "All"
        }
    ),

    (
        "RQ2 finance metropolitan",
        [4, 5, 6],
        {
            "con-industry.value": "Finance",
            "con-state.value": "All",
            "con-metro.value": "Metropolitan"
        }
    ),

    (
        "RQ3 all test observations",
        [7, 8],
        {
            "ml-industry.value": "All",
            "ml-metro.value": "All",
            "ml-bins.value": 35
        }
    ),

    (
        "RQ3 manufacturing test observations",
        [7, 8],
        {
            "ml-industry.value": "Manufacturing",
            "ml-metro.value": "All",
            "ml-bins.value": 50
        }
    ),

    (
        "RQ3 individual feature importance",
        [9],
        {
            "ml-importance.value": "Individual"
        }
    ),

    (
        "RQ3 grouped feature importance",
        [9],
        {
            "ml-importance.value": "Grouped"
        }
    ),

    (
        "RQ4 full economic period",
        [10, 11, 12],
        {
            "power-years.value": [2015, 2025]
        }
    ),

    (
        "RQ4 pandemic and recovery",
        [10, 11, 12],
        {
            "power-years.value": [2020, 2022]
        }
    ),

    (
        "RQ5 Pearson correlations",
        [13, 14],
        {
            "labor-years.value": [2015, 2025],
            "labor-correlation.value": "pearson"
        }
    ),

    (
        "RQ5 Spearman correlations",
        [13, 14],
        {
            "labor-years.value": [2020, 2025],
            "labor-correlation.value": "spearman"
        }
    ),

    (
        "RQ5 extended regression",
        [15],
        {
            "labor-model.value":
                "real_growth_extended"
        }
    ),

    (
        "RQ5 primary regression",
        [15],
        {
            "labor-model.value":
                "real_growth_primary"
        }
    )

]


# ==========================================
# 10. TEST EMPTY DATA AND SHORT PERIODS
# ==========================================

def test_empty_filters():

    figure = ch.chart_01_map(

        industry="Information",

        state="99"

    )

    assert len(figure.data) == 0

    assert ins.insight_01(

        "Information", "99", "All"

    ) == ins.NO_DATA

    figure = ch.chart_04_dumbbell(

        state="99"

    )

    assert len(figure.data) == 0

    assert ins.insight_04(

        "99", "All"

    ) == ins.NO_DATA

    # A valid one-year selection must
    # either render or show a no-data message.
    figure = ch.chart_13_correlation(

        2025, 2025

    )

    figure.to_json()

    result = ins.insight_13(

        2025, 2025, "pearson"

    )

    assert isinstance(result, str)

    assert result.strip()


# ==========================================
# 11. TEST INTERACTIVE PREDICTION REQUEST
# ==========================================

def prediction_values():

    defaults = pred.get_default_inputs()

    return {

        "wage-predict-button.n_clicks": 1,

        "wage-industry.value":
            defaults["industry"],

        "wage-state.value":
            defaults["state_fips"],

        "wage-metro.value":
            defaults["metro_status"],

        "wage-employment.value":
            defaults["employment"],

        "wage-establishments.value":
            defaults["establishments"]

    }


def test_prediction_callback():

    values = prediction_values()

    result = call_callback(

        "wage-prediction-result",

        "children",

        values,

        changed=[
            "wage-predict-button.n_clicks"
        ]

    )

    text = json.dumps(result)

    assert "Predicted weekly wage" in text

    assert "Annualized average wage" in text


def test_workplace_size_callback():

    result = call_callback(

        "wage-workplace-size",

        "children",

        {

            "wage-employment.value": 5000,

            "wage-establishments.value": 100

        }

    )

    assert "50.00" in json.dumps(result)


def test_prediction_invalid_input():

    values = prediction_values()

    values["wage-establishments.value"] = 0

    result = call_callback(

        "wage-prediction-result",

        "children",

        values,

        changed=[
            "wage-predict-button.n_clicks"
        ]

    )

    assert "Invalid input" in json.dumps(result)


def test_prediction_reset():

    values = prediction_values()

    result = call_callback(

        "wage-prediction-result",

        "children",

        values,

        changed=[
            "wage-employment.value"
        ]

    )

    assert "Inputs updated" in json.dumps(result)


# ==========================================
# 12. CHECK RECOMMENDATIONS
# ==========================================

def test_recommendations():

    panel = ins.recommendation_panel()

    assert panel is not None

    for number in range(1, 6):

        assert f"RQ{number}" in str(panel)


# ==========================================
# 13. ANALYTICAL ACCURACY: WEIGHTED WAGES
# ==========================================

def test_weighted_wages():

    summary = DATA["wages"]

    assert len(summary) == 4

    for _, row in summary.iterrows():

        group = COUNTY.loc[

            COUNTY["industry"].eq(
                row["industry"]
            )

        ]

        wage = group[
            "annual_avg_wkly_wage"
        ]

        employment = group[
            "annual_avg_emplvl"
        ]

        weighted = np.average(

            wage,

            weights=employment

        )

        median = wage.median()

        gap = (
            weighted / median - 1
        ) * 100

        reconstructed = (

            group["total_annual_wages"].sum()

            / (52 * employment.sum())

        )

        assert np.isclose(

            weighted,

            row["weighted_avg_wage"]

        )

        assert np.isclose(

            median,

            row["unweighted_median_wage"]

        )

        assert np.isclose(

            gap,

            row["weighted_median_gap_pct"]

        )

        assert np.isclose(

            reconstructed,

            row["reconstructed_weighted_wage"]

        )

        shares = employment / employment.sum()

        hhi = shares.pow(2).sum()

        assert np.isclose(

            hhi,

            row["hhi"]

        )

        assert np.isclose(

            shares.sum(), 1

        )


# ==========================================
# 14. ANALYTICAL ACCURACY: ECONOMIC DATA
# ==========================================

def test_economic_calculations():

    monthly = MONTHLY.sort_values("date")

    assert len(monthly) == 132

    expected_dates = pd.date_range(

        "2015-01-01",

        "2025-12-01",

        freq="MS"

    )

    assert np.array_equal(

        monthly["date"].to_numpy(),

        expected_dates.to_numpy()

    )

    base = monthly.iloc[0]

    expected_real = (

        monthly["hourly_earnings"]

        * base["cpi"]

        / monthly["cpi"]

    )

    assert np.allclose(

        expected_real,

        monthly["real_hourly_earnings"],

        equal_nan=True

    )

    expected_tightness = (

        monthly["job_openings"]

        / monthly["unemployed"]

    )

    assert np.allclose(

        expected_tightness,

        monthly["labor_market_tightness"],

        equal_nan=True

    )

    expected_growth = (

        monthly["real_hourly_earnings"]

        .pct_change(

            periods=12,

            fill_method=None

        ) * 100

    )

    # Compare 2016 onwards because 2015
    # growth was calculated using 2014 data.
    assert np.allclose(

        expected_growth.iloc[12:],

        monthly[
            "real_wage_growth_yoy"
        ].iloc[12:],

        equal_nan=True

    )


# ==========================================
# 15. ANALYTICAL ACCURACY: MODEL METRICS
# ==========================================

def test_model_metrics():

    predictions = DATA["predictions"]

    selected = DATA["metrics"].loc[

        DATA["metrics"]["selected"]

        .astype(str)

        .str.lower()

        .eq("true")

    ]

    assert len(selected) == 1

    row = selected.iloc[0]

    actual = predictions["actual_wage"]

    estimated = predictions["predicted_wage"]

    assert np.isclose(

        mean_absolute_error(
            actual, estimated
        ),

        row["test_mae"]

    )

    assert np.isclose(

        np.sqrt(
            mean_squared_error(
                actual, estimated
            )
        ),

        row["test_rmse"]

    )

    assert np.isclose(

        r2_score(actual, estimated),

        row["test_r2"]

    )

    assert np.isclose(

        row["cv_mae"],

        DATA["metrics"]["cv_mae"].min()

    )


# ==========================================
# 16. TEST SAVED MODEL CONSISTENCY
# ==========================================

def test_saved_model():

    resources = pred.load_prediction_resources()

    metadata = resources["metadata"]

    model = resources["model"]

    test = DATA["predictions"]

    reproduced = model.predict(

        test[metadata["input_features"]]

    )

    assert np.allclose(

        reproduced,

        test["predicted_wage"]

    )

    splits = pd.read_csv(

        MODEL_DIR / "county_splits.csv",

        dtype={"area_fips": str}

    )

    train = set(

        splits.loc[

            splits["split"].eq("train"),

            "area_fips"

        ]

    )

    held_out = set(

        splits.loc[

            splits["split"].eq("test"),

            "area_fips"

        ]

    )

    assert not train.intersection(held_out)

    assert set(test["area_fips"]) == held_out


# ==========================================
# 17. DATA QUALITY AND RESEARCH WARNINGS
# ==========================================

def review_data_quality():

    validation = pd.read_csv(

        DATA_DIR / "bls_validation.csv"

    )

    for _, row in validation.iterrows():

        coverage = row[
            "employment_coverage_pct"
        ]

        if coverage > 100.1:

            warn(

                f"{row['industry']}: employment "

                f"coverage exceeds 100% "

                f"({coverage:.2f}%). Review scope."

            )

        if coverage < 90:

            warn(

                f"{row['industry']}: county "

                f"employment coverage is "

                f"{coverage:.2f}%. Report this "

                f"coverage limitation."

            )

    missing = MONTHLY[

        [

            "hourly_earnings",

            "cpi",

            "job_openings",

            "unemployed"

        ]

    ].isna().sum()

    for variable, count in missing.items():

        if count > 0:

            warn(

                f"{variable}: {count} missing "

                f"monthly observations."

            )

    unknown = COUNTY["metro_status"].eq(

        "Unknown"

    ).sum()

    if unknown:

        warn(

            f"{unknown} county-industry records "

            "have unknown metropolitan status."

        )

    selected = dashboard.SELECTED

    if selected["improvement_vs_baseline_pct"] <= 0:

        warn(

            "Selected model does not outperform "

            "the median baseline on test MAE."

        )

    if selected["test_r2"] <= 0:

        warn(

            "Selected model has nonpositive "

            "test R-squared."

        )

    predictions = DATA["predictions"]

    if predictions["predicted_wage"].le(0).any():

        warn(

            "The held-out test set contains "

            "nonpositive wage predictions."

        )


# ==========================================
# 18. GENERATE TEST REPORTS
# ==========================================

def save_reports():

    results = pd.DataFrame(RESULTS)

    performance = pd.DataFrame(PERFORMANCE)

    results.to_csv(

        REPORT_DIR / "test_results.csv",

        index=False

    )

    performance.to_csv(

        REPORT_DIR / "callback_performance.csv",

        index=False

    )

    passed = int(
        results["status"].eq("PASS").sum()
    )

    failed = int(
        results["status"].eq("FAIL").sum()
    )

    summary = {

        "project":
            "The American Wage Landscape",

        "tested_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "total_tests": len(results),

        "passed": passed,

        "failed": failed,

        "warnings": WARNINGS,

        "callback_requests_tested":
            len(performance)

    }

    with open(

        REPORT_DIR / "test_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary, file, indent=4
        )

    print("\n" + "=" * 70)

    print("FINAL APPLICATION TEST REPORT")

    print("=" * 70)

    print(f"Total tests: {len(results)}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Warnings: {len(WARNINGS)}")

    if not performance.empty:

        print("\nSlowest callback requests:")

        print(

            performance.nlargest(
                5, "seconds"
            ).to_string(index=False)

        )

    print("\nReports saved in:", REPORT_DIR)

    if failed:

        print("\nAPPLICATION TESTS FAILED")

        raise SystemExit(1)

    print("\nALL AUTOMATED TESTS PASSED")

    print(
        "Complete manual browser testing "
        "before deployment."
    )


# ==========================================
# 19. MAIN EXECUTION
# ==========================================

def main():

    print("=" * 70)

    print("THE AMERICAN WAGE LANDSCAPE")

    print("PHASE 11: APPLICATION TESTING")

    print("=" * 70)

    run_test(
        "Required project files",
        test_project_files
    )

    run_test(
        "Website routes",
        test_website_routes
    )

    run_test(
        "Dashboard structure and component IDs",
        test_dashboard_structure
    )

    for tab_name in dashboard.TAB_BUILDERS:

        run_test(

            f"Tab navigation: {tab_name}",

            lambda name=tab_name:
                test_tab(name)

        )

    for name, numbers, values in SCENARIOS:

        run_test(

            name,

            lambda n=numbers, v=values:
                test_chart_group(n, v)

        )

    run_test(
        "Empty filters and short date ranges",
        test_empty_filters
    )

    run_test(
        "Interactive wage prediction",
        test_prediction_callback
    )

    run_test(
        "Automatic workplace size calculation",
        test_workplace_size_callback
    )

    run_test(
        "Invalid prediction input",
        test_prediction_invalid_input
    )

    run_test(
        "Clearing outdated predictions",
        test_prediction_reset
    )

    run_test(
        "Five research recommendations",
        test_recommendations
    )

    run_test(
        "Weighted wage and HHI calculations",
        test_weighted_wages
    )

    run_test(
        "Economic feature calculations",
        test_economic_calculations
    )

    run_test(
        "Machine learning evaluation metrics",
        test_model_metrics
    )

    run_test(
        "Saved model and county split consistency",
        test_saved_model
    )

    run_test(
        "Data quality review",
        review_data_quality
    )

    save_reports()


if __name__ == "__main__":
    main()
