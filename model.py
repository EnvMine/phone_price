"""Smartphone price prediction: cleaning, validation, training and prediction.

Models: median price predictor, Linear Regression, Ridge Regression.
Importing this file trains nothing. See `python model.py --help`.
The original CSV is only ever read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Fixed settings (constants, never changed while the program runs)
# ---------------------------------------------------------------------------
TARGET = "price"
NUMERIC_FEATURES = (
    "ram_gb", "storage_gb", "processor_clock_ghz", "display_ppi_approx",
    "display_size_in", "rear_camera_mp", "front_camera_mp", "battery_mah",
)
CATEGORICAL_FEATURES = ("brand", "processor_brand")
BINARY_FEATURES = ("has_5g", "has_nfc", "fast_charging_mentioned")
BASELINE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
# Held-back features, only used when an experiment asks for them
EXTRA_FEATURES = ("charging_w", "refresh_rate_hz", "display_design")

RAW_TEXT_COLUMNS = ("sim", "processor", "memory", "baterry", "display", "camara", "version")
REQUIRED_COLUMNS = (
    ("name", TARGET, "processor_brand", "resolution_width", "resolution_height")
    + RAW_TEXT_COLUMNS + NUMERIC_FEATURES + BINARY_FEATURES + EXTRA_FEATURES
)

EXPECTED_SMARTPHONES = 886
SPLIT_SEED = 42
FOLD_SEEDS = (42, 43, 44)          # 3 repeats
N_FOLDS = 5
ALPHA_GRID = np.logspace(-3, 3, 13)
MODEL_NAMES = ("median", "linear", "ridge")
IMPUTATION_STRATEGIES = ("overall", "brand", "overall_brand_clock")   # A, B, C
MIN_KNOWN_PER_BRAND = 5
DEFAULT_DATA = Path("phone_data_engineered.csv")
DEFAULT_OUTPUT = Path("outputs")
DEFAULT_MODEL_PATH = DEFAULT_OUTPUT / "price_model.joblib"


@dataclass(frozen=True)
class ExperimentConfig:
    """One preprocessing setup. The default is the agreed baseline."""
    imputation: str = "overall"
    log_price: bool = False
    min_brand_count: int = 10
    clock_indicator: bool = False
    extra_features: tuple = ()
    drop_features: tuple = ()

    def __post_init__(self):
        if self.imputation not in IMPUTATION_STRATEGIES:
            raise ValueError(f"imputation must be one of {IMPUTATION_STRATEGIES}")
        if set(self.extra_features) - set(EXTRA_FEATURES):
            raise ValueError(f"extra_features must come from {EXTRA_FEATURES}")
        if set(self.drop_features) - set(BASELINE_FEATURES):
            raise ValueError("drop_features must be baseline features")

    @property
    def input_features(self) -> list:
        return list(BASELINE_FEATURES + tuple(self.extra_features))

    @property
    def name(self) -> str:
        parts = [self.imputation, "log" if self.log_price else "raw", f"rare{self.min_brand_count}"]
        if self.clock_indicator:
            parts.append("clockflag")
        parts += [f"plus-{f}" for f in self.extra_features]
        parts += [f"minus-{f}" for f in self.drop_features]
        return "_".join(parts)


# ---------------------------------------------------------------------------
# 1. Loading and validation
# ---------------------------------------------------------------------------
def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(path=DEFAULT_DATA) -> pd.DataFrame:
    """Read the original CSV and check its columns and basic values."""
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if df["name"].isna().any():
        raise ValueError("Every row needs a name")
    if df[TARGET].isna().any() or (df[TARGET] <= 0).any():
        raise ValueError("price must be present and positive")
    for column in BINARY_FEATURES:
        if not df[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 and 1")
    return df


def row_text(df: pd.DataFrame) -> pd.Series:
    """All raw text of a row. '?' is used as a separator in this file."""
    joined = df[list(RAW_TEXT_COLUMNS)].fillna("").agg(" | ".join, axis=1)
    return joined.str.replace("?", " ", regex=False)


def select_smartphones(df: pd.DataFrame) -> pd.DataFrame:
    """Agreed smartphone rule. It uses specifications only, never price."""
    text = row_text(df)
    ram = text.str.extract(r"([\d.]+)\s*(GB|MB) RAM")
    ram_gb = ram[0].astype(float) / ram[1].map({"GB": 1, "MB": 1024}).astype(float)
    storage_gb = text.str.extract(r"([\d.]+)\s*GB inbuilt")[0].astype(float)
    inches = text.str.extract(r"([\d.]+) inches")[0].astype(float)
    evidence = (
        (ram_gb >= 0.5) | (storage_gb >= 4)
        | text.str.contains(r"Android|\biOS\b")
        | df["name"].str.startswith("Apple iPhone")
    )
    return df[evidence & ~(inches < 3.5)].copy()


# ---------------------------------------------------------------------------
# 2. Row-wise cleaning (each row uses only its own text; nothing is learned)
# ---------------------------------------------------------------------------
def _parse_row(cells: list) -> dict:
    """Read values from a row's text cells, even if they are in the wrong column."""
    text = " | ".join(cells)
    found = {}

    match = re.search(r"([\d.]+)\s*(GB|MB) RAM", text)
    if match:
        found["ram_gb"] = float(match[1]) / {"GB": 1, "MB": 1024}[match[2]]
    match = re.search(r"([\d.]+)\s*(TB|GB|MB) inbuilt", text)   # 'upto 1TB' cards do not match
    if match:
        found["storage_gb"] = float(match[1]) * {"TB": 1024, "GB": 1, "MB": 1 / 1024}[match[2]]
    match = re.search(r"([\d.]+)\s*GHz Processor", text)
    if match:
        found["processor_clock_ghz"] = float(match[1])
    match = re.search(r"(\d+)\s*mAh", text)
    if match:
        found["battery_mah"] = float(match[1])
    # Held-back features (used only in experiments)
    match = re.search(r"([\d.]+)\s*W Fast Charging", text)
    if match:
        found["charging_w"] = float(match[1])
    match = re.search(r"(\d+)\s*Hz Display", text)
    if match:
        found["refresh_rate_hz"] = float(match[1])
    match = re.search(r"Display with (Large Notch|Small Notch|Water Drop Notch|Punch Hole)", text)
    if match:
        found["display_design"] = match[1]
    match = re.search(r"([\d.]+) inches", text)
    if match:
        found["display_size_in"] = float(match[1])
    resolution = re.search(r"(\d+)\s*x\s*(\d+)\s*px", text)
    if resolution and "display_size_in" in found:
        diagonal = np.hypot(float(resolution[1]), float(resolution[2]))
        found["display_ppi_approx"] = diagonal / found["display_size_in"]

    for cell in cells:
        if "MP" not in cell:
            continue
        rear, has_rear, after_rear = cell.partition("Rear")
        first_mp = r"([\d.]+)\s*MP"      # the first value is the main camera
        if has_rear and re.search(first_mp, rear):
            found["rear_camera_mp"] = float(re.search(first_mp, rear)[1])
        front_text = after_rear if has_rear else cell
        if "Front" in front_text and re.search(first_mp, front_text):
            found["front_camera_mp"] = float(re.search(first_mp, front_text)[1])
    return found


def _fix_processor_brand(name: str, cells: list, current: str) -> str:
    """Only the agreed label corrections."""
    text = " | ".join(cells)
    if name.startswith("itel Vision 1") and current == "Apple" and "Unisoc" in text:
        return "Unisoc"
    if current != "Other/Unknown":
        return current
    if re.search(r"\bTiger\b|\bSC\d{4}|\bSprd\b|Spreadtrum|Unisoc", text, re.IGNORECASE):
        return "Unisoc"
    if re.search(r"Google\s+Tensor", text):
        return "Google Tensor"
    if re.search(r"\bHelio\b", text):            # chipset text shifted to another column
        return "MediaTek Helio"
    return current


def clean_brand(value: str) -> str:
    """First word of a phone name (or a brand name), in lower case."""
    words = str(value).split()
    if not words:
        raise ValueError("brand cannot be empty")
    return words[0].lower()


def make_group_key(name: str) -> str:
    """Same key for RAM/storage variants and 4G/5G versions of one model."""
    key = re.sub(r"\(.*?\)", " ", name.lower())
    key = re.sub(r"\b[45]g\b", " ", key)
    return " ".join(key.split())


def clean_rows(smartphones: pd.DataFrame):
    """Fill blanks from the row's own text. Returns (clean data, repair log)."""
    clean = smartphones.copy()
    clean["row_id"] = clean.index
    log = []

    def change(index, column, value, reason):
        log.append({"row_id": index, "name": clean.at[index, "name"], "column": column,
                    "old": clean.at[index, column], "new": value, "reason": reason})
        clean.at[index, column] = value

    for column in NUMERIC_FEATURES + ("charging_w", "refresh_rate_hz"):
        clean[column] = clean[column].astype(float)

    for index, row in smartphones.iterrows():
        cells = [str(row[c]).replace("?", " ") if pd.notna(row[c]) else "" for c in RAW_TEXT_COLUMNS]

        for column, value in _parse_row(cells).items():
            blank = pd.isna(clean.at[index, column]) or clean.at[index, column] == "Not specified"
            if blank:                                     # never overwrite a value
                change(index, column, value, "recovered from row text")

        brand = _fix_processor_brand(row["name"], cells, row["processor_brand"])
        if brand != row["processor_brand"]:
            change(index, "processor_brand", brand, "agreed label correction")
        if row["name"] == "Tecno Pova Neo 5G" and row["has_5g"] == 0:
            change(index, "has_5g", 1, "name and chipset say 5G")
        if row["fast_charging_mentioned"] == 0 and "Fast Charging" in " | ".join(cells):
            change(index, "fast_charging_mentioned", 1, "row text mentions fast charging")

    clean["brand"] = clean["name"].map(clean_brand)
    clean["group"] = clean["name"].map(make_group_key)
    return clean, pd.DataFrame(log)


def prepare_data(path=DEFAULT_DATA):
    """Load, filter and clean. Unresolved values stay blank."""
    smartphones = select_smartphones(load_data(path))
    if len(smartphones) != EXPECTED_SMARTPHONES:
        raise ValueError(f"Expected {EXPECTED_SMARTPHONES} smartphones, found {len(smartphones)}. "
                         "The CSV differs from the validated one.")
    return clean_rows(smartphones)


# ---------------------------------------------------------------------------
# 3. Locked grouped split and saved folds
# ---------------------------------------------------------------------------
def split_data(clean: pd.DataFrame, data_path, output_dir=DEFAULT_OUTPUT):
    """Grouped 80/20 split. The first run saves it; later runs must match it."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SPLIT_SEED)
    train_index, test_index = next(splitter.split(clean, groups=clean["group"]))
    train, test = clean.iloc[train_index].copy(), clean.iloc[test_index].copy()
    check_no_overlap(train, test)

    membership = clean[["row_id", "group"]].copy()
    membership["set"] = np.where(membership["row_id"].isin(test["row_id"]), "test", "train")
    membership["csv_sha256"] = file_hash(data_path)

    path = Path(output_dir) / "split_ids.csv"
    if path.exists():
        saved = pd.read_csv(path)
        same = (len(saved) == len(membership)
                and all((saved[c].values == membership[c].values).all()
                        for c in ("row_id", "set", "csv_sha256")))
        if not same:
            raise RuntimeError(f"Split or CSV differs from the locked split in {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        membership.to_csv(path, index=False)
    return train, test


def load_training_data(data_path=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT) -> pd.DataFrame:
    """The only loader used for model selection. Test rows are not returned."""
    clean, _ = prepare_data(data_path)
    train, _ = split_data(clean, data_path, output_dir)
    return train.reset_index(drop=True)


def make_folds(train: pd.DataFrame, output_dir=DEFAULT_OUTPUT) -> pd.DataFrame:
    """Create the 15 folds once; every model and setup reads the same file."""
    path = Path(output_dir) / "folds.csv"
    if path.exists():
        folds = pd.read_csv(path)
    else:
        rows = []
        for repeat, seed in enumerate(FOLD_SEEDS):
            splitter = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for fold, (_, valid) in enumerate(splitter.split(train, groups=train["group"])):
                rows += [{"repeat": repeat, "fold": fold, "row_id": i}
                         for i in train["row_id"].iloc[valid]]
        folds = pd.DataFrame(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(path, index=False)

    # Leakage checks: folds contain training rows only, and groups stay together
    for _, repeat_rows in folds.groupby("repeat"):
        if sorted(repeat_rows["row_id"]) != sorted(train["row_id"]):
            raise RuntimeError("Saved folds do not match the training rows")
        fold_of_row = repeat_rows.set_index("row_id")["fold"]
        if train["row_id"].map(fold_of_row).groupby(train["group"]).nunique().max() > 1:
            raise RuntimeError("A model group is split between folds")
    return folds


def check_no_overlap(first: pd.DataFrame, second: pd.DataFrame) -> None:
    if set(first["group"]) & set(second["group"]):
        raise RuntimeError("Leakage: a model group appears on both sides")
    if set(first["row_id"]) & set(second["row_id"]):
        raise RuntimeError("Leakage: a row appears on both sides")


# ---------------------------------------------------------------------------
# 4. Learned preprocessing steps (fitted on training data only)
# ---------------------------------------------------------------------------
class NumericImputer(BaseEstimator, TransformerMixin):
    """Median imputation: 'overall', 'brand' or 'overall_brand_clock'.

    Also adds the optional missing-value flags and turns refresh rate into a label.
    """

    def __init__(self, columns=NUMERIC_FEATURES, strategy="overall",
                 min_known=MIN_KNOWN_PER_BRAND, clock_indicator=False):
        self.columns = columns
        self.strategy = strategy
        self.min_known = min_known
        self.clock_indicator = clock_indicator

    def fit(self, X, y=None):
        self.overall_medians_ = {c: float(X[c].median()) for c in self.columns}
        self.brand_medians_ = {}
        for column in self.columns:
            stats = X.groupby("brand")[column].agg(["count", "median"])
            self.brand_medians_[column] = stats.loc[stats["count"] >= self.min_known, "median"].to_dict()
        return self

    def _uses_brand(self, column):
        return (self.strategy == "brand"
                or (self.strategy == "overall_brand_clock" and column == "processor_clock_ghz"))

    def fill_value(self, column, brand):
        """Return (value, source) used for a blank cell."""
        if self._uses_brand(column) and brand in self.brand_medians_[column]:
            return self.brand_medians_[column][brand], "brand median"
        return self.overall_medians_[column], "overall median"

    def transform(self, X):
        X = X.copy()
        if self.clock_indicator:
            X["clock_was_imputed"] = X["processor_clock_ghz"].isna().astype(int)
        if "charging_w" in self.columns:
            X["wattage_unknown"] = X["charging_w"].isna().astype(int)
        if "refresh_rate_hz" in X and "refresh_rate_hz" not in self.columns:
            X["refresh_rate_hz"] = [("Not stated" if pd.isna(v) else f"{float(v):g}")
                                    for v in X["refresh_rate_hz"]]
        for column in self.columns:
            X[column] = X[column].astype(float)
            for index in X.index[X[column].isna()]:
                X.loc[index, column] = self.fill_value(column, X.loc[index, "brand"])[0]
        return X

    def imputation_log(self, X) -> list:
        """Record which cells of X are estimates, so they are not mistaken for specs."""
        return [{"row_id": index, "column": column, "value": value, "source": source}
                for column in self.columns
                for index in X.index[X[column].isna()]
                for value, source in [self.fill_value(column, X.loc[index, "brand"])]]


class RareBrandGrouper(BaseEstimator, TransformerMixin):
    """Brands with too few training rows, and unseen brands, become 'other'."""

    def __init__(self, min_count=10):
        self.min_count = min_count

    def fit(self, X, y=None):
        counts = X["brand"].value_counts()
        self.common_brands_ = sorted(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        X = X.copy()
        X["brand"] = X["brand"].where(X["brand"].isin(self.common_brands_), "other")
        return X


def build_model(model_name: str, config: ExperimentConfig):
    """An unfitted model with all of its preprocessing."""
    if set(config.input_features) & {TARGET, "price_category"}:
        raise RuntimeError("Leakage: the target is among the features")
    if model_name == "median":
        return DummyRegressor(strategy="median")        # ignores the features
    if model_name not in ("linear", "ridge"):
        raise ValueError(f"model must be one of {MODEL_NAMES}")

    impute_columns = list(NUMERIC_FEATURES)
    if "charging_w" in config.extra_features:
        impute_columns.append("charging_w")

    def kept(columns):
        return [c for c in columns if c not in config.drop_features]

    numeric = kept(impute_columns)
    categorical = kept(CATEGORICAL_FEATURES) + [
        c for c in ("refresh_rate_hz", "display_design") if c in config.extra_features]
    flags = kept(BINARY_FEATURES)
    if config.clock_indicator:
        flags.append("clock_was_imputed")
    if "charging_w" in config.extra_features:
        flags.append("wattage_unknown")

    encode = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("flags", "passthrough", flags),
    ])
    pipeline = Pipeline([
        ("impute", NumericImputer(impute_columns, config.imputation,
                                  clock_indicator=config.clock_indicator)),
        ("rare_brands", RareBrandGrouper(config.min_brand_count)),
        ("encode", encode),
        ("model", LinearRegression() if model_name == "linear" else Ridge()),
    ])
    if config.log_price:     # predict() returns rupees again
        return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)
    return pipeline


def inner_pipeline(estimator) -> Pipeline:
    """The fitted preprocessing + model, with or without the log wrapper."""
    return estimator.regressor_ if isinstance(estimator, TransformedTargetRegressor) else estimator


def fit_model(model_name: str, config: ExperimentConfig, train: pd.DataFrame):
    """Fit on the given rows. Ridge picks alpha by grouped CV inside these rows.

    Returns (fitted estimator, alpha or None).
    """
    X, y = train[config.input_features], train[TARGET]
    estimator = build_model(model_name, config)
    if model_name != "ridge":
        return estimator.fit(X, y), None

    prefix = "regressor__" if config.log_price else ""
    search = GridSearchCV(
        estimator,
        {prefix + "model__alpha": ALPHA_GRID},
        scoring="neg_mean_absolute_error",           # measured in rupees
        cv=GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED),
        error_score="raise",
    )
    search.fit(X, y, groups=train["group"])
    return search.best_estimator_, float(search.best_params_[prefix + "model__alpha"])


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
def metrics(actual, predicted) -> dict:
    """All inputs and outputs are in rupees."""
    return {"mae": mean_absolute_error(actual, predicted),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": r2_score(actual, predicted),
            "negative_predictions": int((np.asarray(predicted) < 0).sum())}


def check_fitted_on(estimator, fit_rows: pd.DataFrame) -> None:
    """Confirm the learned medians and brands come from the fitting rows alone."""
    steps = inner_pipeline(estimator).named_steps
    for column, median in steps["impute"].overall_medians_.items():
        if not np.isclose(median, fit_rows[column].median()):
            raise RuntimeError(f"Leakage check failed: median of {column}")
    counts = fit_rows["brand"].value_counts()
    minimum = steps["rare_brands"].min_count
    if steps["rare_brands"].common_brands_ != sorted(counts[counts >= minimum].index):
        raise RuntimeError("Leakage check failed: brand list")


def cross_validate_models(config: ExperimentConfig, data_path=DEFAULT_DATA,
                          output_dir=DEFAULT_OUTPUT):
    """Compare the three models on the same 15 outer folds of the training set."""
    train = load_training_data(data_path, output_dir)
    folds = make_folds(train, output_dir)
    scores, predictions, imputations = [], [], []

    for (repeat, fold), members in folds.groupby(["repeat", "fold"]):
        is_valid = train["row_id"].isin(members["row_id"])
        fit_rows, valid = train[~is_valid], train[is_valid]
        check_no_overlap(fit_rows, valid)

        for model_name in MODEL_NAMES:
            estimator, alpha = fit_model(model_name, config, fit_rows)
            predicted = estimator.predict(valid[config.input_features])
            key = {"repeat": repeat, "fold": fold, "model": model_name}
            scores.append({**key, "alpha": alpha, **metrics(valid[TARGET], predicted)})

            frame = valid[["row_id", "name", "brand", TARGET]].copy()
            frame["predicted"] = predicted
            frame["clock_imputed"] = valid["processor_clock_ghz"].isna()
            frame["is_a16"] = valid["processor"].str.contains("A16", na=False)
            predictions.append(frame.assign(**key))

            if model_name != "median":
                check_fitted_on(estimator, fit_rows)
                imputer = inner_pipeline(estimator).named_steps["impute"]
                imputations += [{**key, **item}
                                for item in imputer.imputation_log(valid.set_index("row_id"))]

    scores = pd.DataFrame(scores)
    predictions = pd.concat(predictions, ignore_index=True)
    output_dir = Path(output_dir)
    scores.to_csv(output_dir / f"cv_{config.name}_scores.csv", index=False)
    predictions.to_csv(output_dir / f"cv_{config.name}_predictions.csv", index=False)
    pd.DataFrame(imputations).to_csv(output_dir / f"cv_{config.name}_imputations.csv", index=False)
    print_report(scores, predictions)
    return scores, predictions


def print_report(scores: pd.DataFrame, predictions: pd.DataFrame) -> None:
    print("\nMean and spread over 15 folds (rupees for MAE and RMSE)")
    print(scores.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"]).round(3).to_string())
    print("\nNegative predictions:", scores.groupby("model")["negative_predictions"].sum().to_dict())

    mae = scores.pivot(index=["repeat", "fold"], columns="model", values="mae")
    print(f"Ridge has lower MAE than Linear in {(mae['ridge'] < mae['linear']).sum()} of {len(mae)} folds")
    alphas = scores.loc[scores["model"] == "ridge", "alpha"]
    at_edge = np.isclose(alphas, ALPHA_GRID[0]) | np.isclose(alphas, ALPHA_GRID[-1])
    print(f"Ridge alpha: median {alphas.median():g}, at a grid edge in {at_edge.sum()} folds")

    errors = predictions.assign(
        error=(predictions["predicted"] - predictions[TARGET]).abs(),
        price_range=pd.cut(predictions[TARGET], [0, 10000, 20000, 40000, np.inf], right=False,
                           labels=["<10k", "10k-20k", "20k-40k", "40k+"]))
    for column in ("price_range", "brand", "clock_imputed", "is_a16"):
        print(f"\nMAE by {column}")
        print(errors.pivot_table(index=column, columns="model", values="error",
                                 aggfunc="mean", observed=True).round(0).to_string())


def compare_setups(reference: str, candidate: str, output_dir=DEFAULT_OUTPUT) -> bool:
    """Agreed rule for preprocessing changes. `reference` is the simpler setup."""
    def load(name):
        table = pd.read_csv(Path(output_dir) / f"cv_{name}_scores.csv")
        return table.pivot(index=["repeat", "fold"], columns="model", values="mae")

    old, new = load(reference), load(candidate)
    gain = 1 - new.mean() / old.mean()
    wins = int((new["linear"] < old["linear"]).sum())
    adopt = bool(gain["linear"] >= 0.01 and wins >= 12 and gain["ridge"] > -0.01)
    print(f"Linear MAE improvement {gain['linear']:.2%}, fold wins {wins}/15")
    print(f"Ridge MAE improvement {gain['ridge']:.2%} (must be above -1%)")
    print("Adopt candidate" if adopt else "Keep reference")
    return adopt


# ---------------------------------------------------------------------------
# 6. Final model, one-time test and prediction
# ---------------------------------------------------------------------------
def fit_final(model_name: str, config: ExperimentConfig, data_path=DEFAULT_DATA,
              output_dir=DEFAULT_OUTPUT, model_path=None) -> Path:
    """Refit the chosen setup on ALL training rows (never test rows) and save it."""
    train = load_training_data(data_path, output_dir)
    estimator, alpha = fit_model(model_name, config, train)
    bundle = {
        "estimator": estimator,
        "model_name": model_name,
        "alpha": alpha,
        "config": asdict(config),
        "input_features": config.input_features,
        "processor_brands": sorted(train["processor_brand"].unique()),
        "ranges": {c: (float(train[c].min()), float(train[c].max()))
                   for c in NUMERIC_FEATURES if c in config.input_features},
        "sklearn_version": sklearn.__version__,
        "csv_sha256": file_hash(data_path),
    }
    model_path = Path(model_path or Path(output_dir) / DEFAULT_MODEL_PATH.name)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    print(f"Saved {model_name} model (alpha={alpha}) to {model_path}")
    return model_path


def evaluate_test(chosen_model: str, config: ExperimentConfig, data_path=DEFAULT_DATA,
                  output_dir=DEFAULT_OUTPUT) -> pd.DataFrame:
    """Open the test set ONCE, after the choice is made. Reports all three models."""
    report_path = Path(output_dir) / "test_report.csv"
    if report_path.exists():
        raise RuntimeError(f"The test set was already used; see {report_path}")
    clean, _ = prepare_data(data_path)
    train, test = split_data(clean, data_path, output_dir)

    rows = []
    for model_name in MODEL_NAMES:
        estimator, alpha = fit_model(model_name, config, train)
        predicted = estimator.predict(test[config.input_features])
        rows.append({"model": model_name, "chosen_beforehand": model_name == chosen_model,
                     "config": config.name, "alpha": alpha, **metrics(test[TARGET], predicted)})
    report = pd.DataFrame(rows)
    report.to_csv(report_path, index=False)
    print(report.to_string(index=False))
    return report


def load_model(model_path=DEFAULT_MODEL_PATH) -> dict:
    """Load a saved model. Only load joblib files you created or trust."""
    bundle = joblib.load(model_path)
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model saved with scikit-learn {bundle['sklearn_version']}, "
                      f"running {sklearn.__version__}")
    return bundle


def predict_price(features: dict, model=DEFAULT_MODEL_PATH) -> float:
    """Predict one phone's price in rupees.

    `features` must have every input feature as a key. A numeric value may be
    None (it is then imputed); brand, processor_brand and flags are required.
    `model` is a path or a bundle returned by load_model().
    """
    bundle = model if isinstance(model, dict) else load_model(model)
    expected = bundle["input_features"]
    missing = sorted(set(expected) - set(features))
    unknown = sorted(set(features) - set(expected))
    if missing or unknown:
        raise ValueError(f"Missing features: {missing}; unexpected features: {unknown}")
    row = dict(features)

    for column in [c for c in (*NUMERIC_FEATURES, "charging_w", "refresh_rate_hz") if c in expected]:
        if row[column] is None or pd.isna(row[column]):
            row[column] = np.nan
            warnings.warn(f"{column} is blank and will be treated as missing")
            continue
        row[column] = float(row[column])
        if not np.isfinite(row[column]) or row[column] <= 0:
            raise ValueError(f"{column} must be a positive number")
        low, high = bundle["ranges"].get(column, (-np.inf, np.inf))
        if not low <= row[column] <= high:
            warnings.warn(f"{column}={row[column]:g} is outside the training range {low:g}-{high:g}")

    for column in BINARY_FEATURES:
        if column in expected:
            if row[column] not in (0, 1):
                raise ValueError(f"{column} must be 0 or 1")
            row[column] = int(row[column])

    row["brand"] = clean_brand(row["brand"])
    known = {b.lower(): b for b in bundle["processor_brands"]}
    chipset = str(row["processor_brand"]).strip()
    if chipset.lower() not in known:
        warnings.warn(f"Unknown processor_brand '{chipset}'. Known: {list(known.values())}")
    row["processor_brand"] = known.get(chipset.lower(), chipset)
    if "display_design" in expected:
        row["display_design"] = str(row["display_design"])

    price = float(bundle["estimator"].predict(pd.DataFrame([row], columns=expected))[0])
    if price < 0:
        warnings.warn("The linear model predicted a negative price; do not use this result")
    return price


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", default=DEFAULT_DATA)
    shared.add_argument("--output-dir", default=DEFAULT_OUTPUT)

    setup = argparse.ArgumentParser(add_help=False)
    setup.add_argument("--imputation", choices=IMPUTATION_STRATEGIES, default="overall")
    setup.add_argument("--log-price", action="store_true")
    setup.add_argument("--min-brand-count", type=int, default=10)
    setup.add_argument("--clock-indicator", action="store_true")
    setup.add_argument("--add", nargs="+", choices=EXTRA_FEATURES, default=[])
    setup.add_argument("--drop", nargs="+", choices=BASELINE_FEATURES, default=[])

    parser = argparse.ArgumentParser(description="Smartphone price model")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("prepare", parents=[shared], help="clean, split and check (no training)")
    commands.add_parser("cv", parents=[shared, setup], help="cross-validate three models")
    compare = commands.add_parser("compare", parents=[shared], help="apply the decision rule")
    compare.add_argument("reference")
    compare.add_argument("candidate")
    fit = commands.add_parser("fit", parents=[shared, setup], help="refit on training rows and save")
    fit.add_argument("--model", choices=MODEL_NAMES, required=True)
    test = commands.add_parser("test", parents=[shared, setup], help="one-time test evaluation")
    test.add_argument("--chosen", choices=MODEL_NAMES, required=True)
    test.add_argument("--confirm", action="store_true", help="I have finished model selection")
    predict = commands.add_parser("predict", help="price one phone from a JSON file")
    predict.add_argument("json_file")
    predict.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    config = None
    if hasattr(args, "imputation"):
        config = ExperimentConfig(args.imputation, args.log_price, args.min_brand_count,
                                  args.clock_indicator, tuple(args.add), tuple(args.drop))

    if args.command == "prepare":
        clean, log = prepare_data(args.data)
        train, test_rows = split_data(clean, args.data, args.output_dir)
        make_folds(train.reset_index(drop=True), args.output_dir)
        log.to_csv(Path(args.output_dir) / "repair_log.csv", index=False)
        print(f"Smartphones {len(clean)} | train {len(train)} | test {len(test_rows)} (locked)")
        print("\nRepairs:\n", log["column"].value_counts().to_string())
        print("\nBlanks left:\n", clean[list(BASELINE_FEATURES)].isna().sum().to_string())
    elif args.command == "cv":
        print("Setup:", config.name)
        cross_validate_models(config, args.data, args.output_dir)
    elif args.command == "compare":
        compare_setups(args.reference, args.candidate, args.output_dir)
    elif args.command == "fit":
        fit_final(args.model, config, args.data, args.output_dir)
    elif args.command == "test":
        if not args.confirm:
            parser.error("add --confirm once model selection is finished")
        evaluate_test(args.chosen, config, args.data, args.output_dir)
    elif args.command == "predict":
        features = json.loads(Path(args.json_file).read_text())
        print(f"Predicted price: ₹{predict_price(features, args.model_path):,.0f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    # Import under the name "model" so the saved file can be loaded from app.py
    from model import main as run
    run()