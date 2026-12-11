
from pathlib import Path

import os
import json

import numpy as np
import pandas as pd

import joblib
import sklearn

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    GridSearchCV
)

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import Ridge

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

N_JOBS = max(
    1,
    int(os.environ.get("MODEL_JOBS", "2"))
)

TARGET = "annual_avg_wkly_wage"

CATEGORICAL_FEATURES = [
    "industry",
    "state_fips",
    "metro_status"
]

NUMERICAL_FEATURES = [
    "annual_avg_emplvl",
    "annual_avg_estabs",
    "workers_per_estab"
]

FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERICAL_FEATURES
)

FEATURE_LABELS = {
    "industry": "Industry",
    "state_fips": "Geographic location",
    "metro_status": "Metropolitan status",
    "annual_avg_emplvl": "Employment level",
    "annual_avg_estabs": "Establishments",
    "workers_per_estab": "Average workplace size"
}


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def heading(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_csv(df, filename):

    path = MODEL_DIR / filename

    df.to_csv(
        path,
        index=False
    )

    print(
        f"Saved: {filename} | Shape: {df.shape}"
    )


def calculate_metrics(actual, predicted):

    return {
        "mae": mean_absolute_error(
            actual,
            predicted
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),

        "r2": r2_score(
            actual,
            predicted
        ) if len(actual) >= 2 else np.nan
    }


# ==========================================
# 3. LOAD THE MODELING DATASET
# ==========================================

def load_model_data():

    heading("LOADING MODEL-READY DATA")

    df = pd.read_csv(

        DATA_DIR / "model_data.csv",

        dtype={
            "area_fips": str,
            "state_fips": str
        }

    )

    required = FEATURES + [
        TARGET,
        "area_fips",
        "county_name",
        "state_name"
    ]

    missing_columns = [

        column for column in required

        if column not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    for column in NUMERICAL_FEATURES + [TARGET]:

        df[column] = pd.to_numeric(

            df[column],

            errors="coerce"

        )

    if df[required].isna().any().any():

        raise ValueError(
            "Missing values in model-ready data. "
            "Review Phase 3."
        )

    if not np.isfinite(

        df[NUMERICAL_FEATURES + [TARGET]]
        .to_numpy(dtype=float)

    ).all():

        raise ValueError(
            "Infinite numerical values found."
        )

    if df[NUMERICAL_FEATURES + [TARGET]].le(0).any().any():

        raise ValueError(
            "Nonpositive numerical values found."
        )

    if df.duplicated(
        ["area_fips", "industry"]
    ).any():

        raise ValueError(
            "Duplicate county-industry records."
        )

    if not df["area_fips"].str.fullmatch(
        r"[0-9]{5}"
    ).all():

        raise ValueError(
            "Invalid county FIPS identifiers."
        )

    if not df["state_fips"].eq(
        df["area_fips"].str[:2]
    ).all():

        raise ValueError(
            "State and county FIPS do not match."
        )

    expected_industries = {
        "Information",
        "Finance",
        "Mining",
        "Manufacturing"
    }

    if set(df["industry"]) != expected_industries:

        raise ValueError(
            "One or more industries are missing."
        )

    if set(df["metro_status"]) != {
        "Metropolitan",
        "Nonmetropolitan"
    }:

        raise ValueError(
            "Invalid metropolitan classifications."
        )

    expected_workplace_size = (

        df["annual_avg_emplvl"]

        / df["annual_avg_estabs"]

    )

    if not np.allclose(

        df["workers_per_estab"],

        expected_workplace_size

    ):

        raise ValueError(
            "Incorrect workplace size calculation."
        )

    if df["area_fips"].nunique() < 10:

        raise ValueError(
            "Too few counties for grouped validation."
        )

    df = df.reset_index(drop=True)

    print("Dataset shape:", df.shape)

    print(
        "Unique counties:",
        df["area_fips"].nunique()
    )

    print("\nIndustry distribution:")

    print(df["industry"].value_counts())

    print("\nMetropolitan distribution:")

    print(df["metro_status"].value_counts())

    return df


# ==========================================
# 4. GROUPED TRAINING AND TESTING SPLIT
# ==========================================

def split_data(df):

    heading("GROUPED TRAINING AND TESTING SPLIT")

    splitter = GroupShuffleSplit(

        n_splits=1,

        test_size=0.20,

        random_state=RANDOM_STATE

    )

    train_idx, test_idx = next(

        splitter.split(

            df[FEATURES],

            df[TARGET],

            groups=df["area_fips"]

        )

    )

    train = df.iloc[
        train_idx
    ].reset_index(drop=True)

    test = df.iloc[
        test_idx
    ].reset_index(drop=True)

    train_counties = set(train["area_fips"])

    test_counties = set(test["area_fips"])

    overlap = train_counties & test_counties

    if overlap:

        raise ValueError(
            "County leakage between train and test."
        )

    if len(train_counties) < 5:

        raise ValueError(
            "Too few training counties."
        )

    print(f"Training records: {len(train):,}")

    print(f"Testing records: {len(test):,}")

    print(
        f"Training counties: "
        f"{len(train_counties):,}"
    )

    print(
        f"Testing counties: "
        f"{len(test_counties):,}"
    )

    print(
        f"Overlapping counties: {len(overlap)}"
    )

    # Save county split assignments.
    split_records = pd.concat([

        train[["area_fips"]]
        .drop_duplicates()
        .assign(split="train"),

        test[["area_fips"]]
        .drop_duplicates()
        .assign(split="test")

    ], ignore_index=True)

    save_csv(
        split_records,
        "county_splits.csv"
    )

    return train, test


# ==========================================
# 5. CREATE GROUPED CROSS-VALIDATION FOLDS
# ==========================================

def create_cv_folds(train):

    heading("CREATING CROSS-VALIDATION FOLDS")

    splitter = GroupKFold(
        n_splits=5
    )

    folds = list(

        splitter.split(

            train[FEATURES],

            train[TARGET],

            groups=train["area_fips"]

        )

    )

    records = []

    for fold_number, (fit_idx, val_idx) in enumerate(
        folds,
        start=1
    ):

        fit_groups = set(

            train.iloc[fit_idx]["area_fips"]

        )

        val_groups = set(

            train.iloc[val_idx]["area_fips"]

        )

        if fit_groups & val_groups:

            raise ValueError(
                "County leakage within CV fold."
            )

        print(

            f"Fold {fold_number}: "

            f"{len(fit_idx):,} training rows, "

            f"{len(val_idx):,} validation rows"

        )

        records.append({

            "fold": fold_number,

            "training_rows": len(fit_idx),

            "validation_rows": len(val_idx),

            "training_counties": len(fit_groups),

            "validation_counties": len(val_groups),

            "overlap_counties":
                len(fit_groups & val_groups)

        })

    save_csv(

        pd.DataFrame(records),

        "cv_folds.csv"

    )

    return folds


# ==========================================
# 6. PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(feature_set):

    categorical_pipeline = Pipeline([

        (
            "onehot",

            OneHotEncoder(

                handle_unknown="ignore",

                sparse_output=False

            )
        )

    ])

    transformers = [

        (
            "categorical",

            categorical_pipeline,

            CATEGORICAL_FEATURES

        )

    ]

    if feature_set == "Full":

        numerical_pipeline = Pipeline([

            (
                "log",

                FunctionTransformer(

                    np.log1p,

                    validate=False

                )
            ),

            (
                "scale",

                StandardScaler()

            )

        ])

        transformers.append(

            (
                "numerical",

                numerical_pipeline,

                NUMERICAL_FEATURES

            )

        )

    return ColumnTransformer(

        transformers=transformers,

        remainder="drop"

    )


# ==========================================
# 7. MODEL CONFIGURATIONS
# ==========================================

def get_model_configurations():

    return {

        "Median Baseline": {

            "model": DummyRegressor(

                strategy="median"

            ),

            "parameters": {},

            "feature_sets": ["Core"]

        },

        "Ridge Regression": {

            "model": Ridge(),

            "parameters": {

                "model__alpha": [

                    0.1, 1.0, 10.0, 100.0

                ]

            },

            "feature_sets": [
                "Core",
                "Full"
            ]

        },

        "Random Forest": {

            "model": RandomForestRegressor(

                n_estimators=150,

                random_state=RANDOM_STATE,

                n_jobs=1

            ),

            "parameters": {

                "model__max_depth": [
                    12,
                    None
                ],

                "model__min_samples_leaf": [
                    2,
                    8
                ],

                "model__max_features": [
                    0.8
                ]

            },

            "feature_sets": [
                "Core",
                "Full"
            ]

        },

        "Gradient Boosting": {

            "model": GradientBoostingRegressor(

                random_state=RANDOM_STATE,

                min_samples_leaf=5,

                loss="absolute_error"

            ),

            "parameters": {

                "model__n_estimators": [
                    100,
                    200
                ],

                "model__learning_rate": [
                    0.05,
                    0.10
                ],

                "model__max_depth": [
                    2,
                    3
                ]

            },

            "feature_sets": [
                "Core",
                "Full"
            ]

        }

    }


# ==========================================
# 8. TRAIN AND TUNE ALL MODELS
# ==========================================

def train_models(train, folds):

    heading("MODEL TRAINING AND HYPERPARAMETER TUNING")

    X_train = train[FEATURES]

    y_train = train[TARGET]

    configurations = get_model_configurations()

    candidates = {}

    search_records = []

    for model_name, config in configurations.items():

        best_candidate = None

        for feature_set in config["feature_sets"]:

            print("\n" + "-" * 60)

            print(f"Training: {model_name}")

            print(f"Feature set: {feature_set}")

            pipeline = Pipeline([

                (
                    "preprocess",

                    create_preprocessor(
                        feature_set
                    )

                ),

                (
                    "model",

                    config["model"]

                )

            ])

            search = GridSearchCV(

                estimator=pipeline,

                param_grid=config["parameters"],

                scoring="neg_mean_absolute_error",

                cv=folds,

                n_jobs=N_JOBS,

                refit=True,

                return_train_score=False,

                error_score="raise",

                verbose=1

            )

            search.fit(
                X_train,
                y_train
            )

            cv_mae = -search.best_score_

            cv_std = search.cv_results_[

                "std_test_score"

            ][search.best_index_]

            print(

                f"Best CV MAE: "

                f"${cv_mae:,.2f}"

            )

            print(

                "Best parameters:",

                search.best_params_

            )

            candidate = {

                "model_name": model_name,

                "feature_set": feature_set,

                "estimator": search.best_estimator_,

                "cv_mae": float(cv_mae),

                "cv_mae_std": float(cv_std),

                "best_parameters":
                    search.best_params_

            }

            # Save all tested parameter combinations.
            for index, parameters in enumerate(

                search.cv_results_["params"]

            ):

                search_records.append({

                    "model": model_name,

                    "feature_set": feature_set,

                    "parameters": json.dumps(
                        parameters
                    ),

                    "cv_mae": -float(

                        search.cv_results_[

                            "mean_test_score"

                        ][index]

                    ),

                    "cv_mae_std": float(

                        search.cv_results_[

                            "std_test_score"

                        ][index]

                    ),

                    "best_in_feature_set":

                        index == search.best_index_

                })

            # Select the best feature set for
            # this algorithm using CV MAE.
            if (

                best_candidate is None

                or

                candidate["cv_mae"]
                < best_candidate["cv_mae"]

            ):

                best_candidate = candidate

        candidates[model_name] = best_candidate

    search_df = pd.DataFrame(search_records)

    search_df = search_df.sort_values(
        "cv_mae"
    )

    save_csv(

        search_df,

        "hyperparameter_results.csv"

    )

    return candidates


# ==========================================
# 9. SELECT BEST MODEL USING CV ONLY
# ==========================================

def select_best_model(candidates):

    heading("SELECTING BEST MODEL")

    winner = min(

        candidates.values(),

        key=lambda candidate:
            candidate["cv_mae"]

    )

    print(
        "Selected model:",
        winner["model_name"]
    )

    print(
        "Selected feature set:",
        winner["feature_set"]
    )

    print(

        f"Cross-validation MAE: "

        f"${winner['cv_mae']:,.2f}"

    )

    print(

        "Best parameters:",

        winner["best_parameters"]

    )

    if winner["model_name"] == "Median Baseline":

        print(

            "WARNING: None of the candidate "
            "models improved upon the baseline "
            "in cross-validation."

        )

    return winner


# ==========================================
# 10. EVALUATE MODELS ON UNSEEN COUNTIES
# ==========================================

def evaluate_models(candidates, winner, train, test):

    heading("FINAL HELD-OUT TEST EVALUATION")

    X_train = train[FEATURES]

    y_train = train[TARGET]

    X_test = test[FEATURES]

    y_test = test[TARGET]

    records = []

    selected_predictions = None

    for model_name, candidate in candidates.items():

        model = candidate["estimator"]

        train_pred = model.predict(
            X_train
        )

        test_pred = model.predict(
            X_test
        )

        train_metrics = calculate_metrics(

            y_train,

            train_pred

        )

        test_metrics = calculate_metrics(

            y_test,

            test_pred

        )

        selected = (

            model_name == winner["model_name"]

        )

        records.append({

            "model": model_name,

            "feature_set":
                candidate["feature_set"],

            "cv_mae":
                candidate["cv_mae"],

            "cv_mae_std":
                candidate["cv_mae_std"],

            "train_mae":
                train_metrics["mae"],

            "test_mae":
                test_metrics["mae"],

            "test_rmse":
                test_metrics["rmse"],

            "test_r2":
                test_metrics["r2"],

            "best_parameters": json.dumps(

                candidate["best_parameters"]

            ),

            "selected": selected

        })

        if selected:

            selected_predictions = test_pred

    metrics = pd.DataFrame(records)

    baseline_mae = metrics.loc[

        metrics["model"].eq(
            "Median Baseline"
        ),

        "test_mae"

    ].iloc[0]

    metrics["improvement_vs_baseline_pct"] = (

        (baseline_mae - metrics["test_mae"])

        / baseline_mae

        * 100

        if baseline_mae > 0

        else np.nan

    )

    metrics = metrics.sort_values(

        "cv_mae"

    ).reset_index(drop=True)

    save_csv(
        metrics,
        "metrics.csv"
    )

    columns = [

        "model",

        "feature_set",

        "cv_mae",

        "train_mae",

        "test_mae",

        "test_rmse",

        "test_r2",

        "selected"

    ]

    print("\nMODEL COMPARISON")

    print(

        metrics[columns]

        .round(3)

        .to_string(index=False)

    )

    return metrics, selected_predictions


# ==========================================
# 11. SAVE TEST PREDICTIONS
# ==========================================

def save_predictions(test, predictions):

    heading("SAVING HELD-OUT TEST PREDICTIONS")

    result = test[

        [
            "area_fips",
            "county_name",
            "state_name",
            "state_fips"
        ] + [

            feature for feature in FEATURES

            if feature != "state_fips"

        ]

    ].copy()

    result["actual_wage"] = (

        test[TARGET].to_numpy()

    )

    result["predicted_wage"] = predictions

    # Positive residual means underprediction.
    result["residual"] = (

        result["actual_wage"]

        - result["predicted_wage"]

    )

    result["absolute_error"] = (

        result["residual"].abs()

    )

    result["absolute_percentage_error"] = (

        result["absolute_error"]

        / result["actual_wage"]

        * 100

    )

    save_csv(

        result,

        "test_predictions.csv"

    )

    return result


# ==========================================
# 12. SUBGROUP MODEL PERFORMANCE
# ==========================================

def evaluate_subgroups(predictions):

    heading("SUBGROUP MODEL PERFORMANCE")

    records = []

    for group_column in [
        "industry",
        "metro_status"
    ]:

        for group_name, group in predictions.groupby(
            group_column
        ):

            scores = calculate_metrics(

                group["actual_wage"],

                group["predicted_wage"]

            )

            records.append({

                "group_type": group_column,

                "group_name": group_name,

                "observations": len(group),

                "mae": scores["mae"],

                "rmse": scores["rmse"],

                "r2": scores["r2"],

                "mean_residual":

                    group["residual"].mean()

            })

    result = pd.DataFrame(records)

    save_csv(

        result,

        "subgroup_metrics.csv"

    )

    print(

        result.round(3).to_string(index=False)

    )

    return result


# ==========================================
# 13. PERMUTATION FEATURE IMPORTANCE
# ==========================================

def calculate_importance(winner, test):

    heading("PERMUTATION FEATURE IMPORTANCE")

    model = winner["estimator"]

    X_test = test[FEATURES]

    y_test = test[TARGET]

    importance = permutation_importance(

        estimator=model,

        X=X_test,

        y=y_test,

        scoring="neg_mean_absolute_error",

        n_repeats=10,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS

    )

    result = pd.DataFrame({

        "feature": FEATURES,

        "feature_label": [

            FEATURE_LABELS[feature]

            for feature in FEATURES

        ],

        "importance_mean":
            importance.importances_mean,

        "importance_std":
            importance.importances_std

    })

    result = result.sort_values(

        "importance_mean",

        ascending=False

    )

    save_csv(

        result,

        "importance.csv"

    )

    print(

        result.round(3).to_string(index=False)

    )

    return result


# ==========================================
# 14. JOINT FEATURE IMPORTANCE
# ==========================================

def calculate_joint_importance(winner, test):

    heading("JOINT PERMUTATION IMPORTANCE")

    model = winner["estimator"]

    X_test = test[FEATURES].copy()

    y_test = test[TARGET]

    original_mae = mean_absolute_error(

        y_test,

        model.predict(X_test)

    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    groups = {

        "Industry": [
            "industry"
        ],

        "Geographic location": [
            "state_fips"
        ],

        "Metropolitan status": [
            "metro_status"
        ],

        "Workplace characteristics":
            NUMERICAL_FEATURES

    }

    records = []

    for label, columns in groups.items():

        changes = []

        for _ in range(10):

            shuffled = X_test.copy()

            order = rng.permutation(
                len(X_test)
            )

            # Shuffle related numerical features
            # together to preserve their relationship.
            shuffled[columns] = (

                X_test.iloc[order][columns]

                .to_numpy()

            )

            shuffled_mae = mean_absolute_error(

                y_test,

                model.predict(shuffled)

            )

            changes.append(

                shuffled_mae - original_mae

            )

        records.append({

            "feature_group": label,

            "importance_mean": np.mean(changes),

            "importance_std": np.std(changes)

        })

    result = pd.DataFrame(records)

    result = result.sort_values(

        "importance_mean",

        ascending=False

    )

    save_csv(

        result,

        "joint_importance.csv"

    )

    print(result.round(3).to_string(index=False))

    return result


# ==========================================
# 15. SAVE MODEL AND METADATA
# ==========================================

def save_model(winner, train, test, metrics):

    heading("SAVING SELECTED MODEL")

    model = winner["estimator"]

    model_path = MODEL_DIR / "wage_model.joblib"

    joblib.dump(

        model,

        model_path,

        compress=3

    )

    selected_features = (

        FEATURES

        if winner["feature_set"] == "Full"

        else CATEGORICAL_FEATURES

    )

    if winner["model_name"] == "Median Baseline":

        selected_features = []

    metadata = {

        "project_name":
            "The American Wage Landscape",

        "selected_model":
            winner["model_name"],

        "feature_set":
            winner["feature_set"],

        "input_features":
            FEATURES,

        "selected_features":
            selected_features,

        "target":
            TARGET,

        "target_unit":
            "Dollars per week",

        "data_year": 2024,

        "random_state":
            RANDOM_STATE,

        "sklearn_version":
            sklearn.__version__,

        "best_parameters":
            winner["best_parameters"],

        "training_rows":
            len(train),

        "testing_rows":
            len(test),

        "training_counties":
            int(train["area_fips"].nunique()),

        "testing_counties":
            int(test["area_fips"].nunique()),

        "category_values": {

            column: sorted(

                train[column]

                .dropna()

                .unique()

                .tolist()

            )

            for column in CATEGORICAL_FEATURES

        },

        "numerical_ranges": {

            column: {

                "minimum":
                    float(train[column].min()),

                "maximum":
                    float(train[column].max()),

                "median":
                    float(train[column].median()),

                "p01":
                    float(train[column].quantile(0.01)),

                "p99":
                    float(train[column].quantile(0.99))

            }

            for column in NUMERICAL_FEATURES

        }

    }

    with open(

        MODEL_DIR / "model_metadata.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4

        )

    print(f"Model saved: {model_path}")

    print(

        f"Model size: "

        f"{model_path.stat().st_size / 1024**2:.2f} MB"

    )

    return metadata


# ==========================================
# 16. GENERATE MODEL RESEARCH INSIGHTS
# ==========================================

def generate_insights(
    winner,
    metrics,
    predictions,
    importance,
    joint_importance
):

    heading("GENERATING MACHINE LEARNING FINDINGS")

    selected = metrics.loc[

        metrics["selected"]

    ].iloc[0]

    baseline = metrics.loc[

        metrics["model"].eq(
            "Median Baseline"
        )

    ].iloc[0]

    top_feature = importance.iloc[0]

    top_group = joint_importance.iloc[0]

    lines = [

        "THE AMERICAN WAGE LANDSCAPE",

        "RQ3: MACHINE LEARNING FINDINGS",

        "",

        f"Selected model: "
        f"{winner['model_name']}",

        f"Selected feature set: "
        f"{winner['feature_set']}",

        f"Cross-validation MAE: "
        f"${selected['cv_mae']:,.2f}",

        f"Cross-validation MAE standard deviation: "
        f"${selected['cv_mae_std']:,.2f}",

        f"Test MAE: "
        f"${selected['test_mae']:,.2f}",

        f"Test RMSE: "
        f"${selected['test_rmse']:,.2f}",

        f"Test R-squared: "
        f"{selected['test_r2']:.4f}",

        f"Median baseline test MAE: "
        f"${baseline['test_mae']:,.2f}",

        f"Improvement over baseline: "
        f"{selected['improvement_vs_baseline_pct']:+.2f}%",

        f"Mean residual (actual minus predicted): "
        f"${predictions['residual'].mean():,.2f}",

        "",

        "Model selection was based on grouped "
        "cross-validation, not test performance.",

        "",

        "FEATURE IMPORTANCE"

    ]

    if top_feature["importance_mean"] > 0:

        lines.append(

            f"Largest individual permutation importance: "

            f"{top_feature['feature_label']}, "

            f"increase in MAE = "

            f"${top_feature['importance_mean']:,.2f}."

        )

    else:

        lines.append(

            "No individual feature produced a "

            "positive mean increase in test MAE "

            "when permuted."

        )

    if top_group["importance_mean"] > 0:

        lines.append(

            f"Largest grouped permutation importance: "

            f"{top_group['feature_group']}, "

            f"increase in MAE = "

            f"${top_group['importance_mean']:,.2f}."

        )

    else:

        lines.append(

            "No feature group produced a positive "

            "mean increase in test MAE."

        )

    lines.extend([

        "",

        "LIMITATIONS",

        "Predictions represent county-industry "

        "average weekly wages, not individual salaries.",

        "The model uses disclosed 2024 records only.",

        "The model is not a future wage forecast.",

        "Feature importance does not establish causation.",

        "Correlated features can affect individual "

        "permutation importance estimates.",

        "Predictions outside the training data range "

        "may be unreliable.",

        "County grouping does not remove all "

        "geographic dependence between nearby counties."

    ])

    text = "\n".join(lines)

    path = MODEL_DIR / "model_insights.txt"

    path.write_text(
        text,
        encoding="utf-8"
    )

    print(text)


# ==========================================
# 17. MAIN EXECUTION
# ==========================================

def main():

    heading(

        "THE AMERICAN WAGE LANDSCAPE"

        " - MACHINE LEARNING"

    )

    # Load modeling data.
    df = load_model_data()

    # Split by county.
    train, test = split_data(df)

    # Create grouped validation folds.
    folds = create_cv_folds(train)

    # Train and tune candidate models.
    candidates = train_models(
        train,
        folds
    )

    # Select best model before test evaluation.
    winner = select_best_model(
        candidates
    )

    # Evaluate all models.
    metrics, test_predictions = evaluate_models(

        candidates,

        winner,

        train,

        test

    )

    # Save predictions for dashboard charts.
    predictions = save_predictions(

        test,

        test_predictions

    )

    # Evaluate performance by industry
    # and metropolitan classification.
    evaluate_subgroups(
        predictions
    )

    # Interpret selected model.
    importance = calculate_importance(

        winner,

        test

    )

    joint_importance = calculate_joint_importance(

        winner,

        test

    )

    # Save the complete trained pipeline.
    save_model(

        winner,

        train,

        test,

        metrics

    )

    # Generate written research findings.
    generate_insights(

        winner,

        metrics,

        predictions,

        importance,

        joint_importance

    )

    heading(

        "PHASE 6 MACHINE LEARNING COMPLETED"

    )

    print(

        "All model outputs saved in:",

        MODEL_DIR

    )


if __name__ == "__main__":

    main()
