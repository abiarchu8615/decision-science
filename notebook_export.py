# Exported from Hybrid_AI_MLOPS_with_Decision_Science_WITH_TRANSPORT_INVENTORY_FORMULATIONS(3).ipynb
# Note: Notebook shell commands like !pip install were removed.


# ===== Notebook cell 1 =====
# ============================================================
# END-TO-END ML PIPELINE
# Automatic Risk Score Calculation + Feature Extraction
# Preprocessing + Model Training + Evaluation + MLOps
# ============================================================

# ============================================================
# 1. INSTALL PACKAGES
# ============================================================

# !pip install tensorflow shap xgboost lightgbm joblib openpyxl


# ============================================================
# 2. IMPORTS
# ============================================================

import os
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import SGDRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

print("Libraries loaded successfully.")


# ============================================================
# 3. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.25
VALIDATION_SPLIT = 0.20

OUTPUT_DIR = Path("mlops_outputs")
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
EXPLAINABILITY_DIR = OUTPUT_DIR / "explainability"

for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR, PREDICTION_DIR, EXPLAINABILITY_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

print("Run ID:", RUN_ID)


# ============================================================
# 4. DATA PREPARATION FUNCTIONS
# ============================================================

def validate_input_dataframe(df):
    required_columns = [
        "task_id",
        "job_id",
        "processing_time",
        "operation_id",
        "machine_id",
        "start",
        "end",
        "waiting_time",
        "machine_total_load",
        "machine_operation_count",
        "job_total_processing_time"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    return True


def clean_data(df):
    work = df.copy()

    work = work.drop_duplicates()

    numeric_cols = work.select_dtypes(include=[np.number]).columns
    work[numeric_cols] = work[numeric_cols].replace([np.inf, -np.inf], np.nan)
    work[numeric_cols] = work[numeric_cols].fillna(0.0)

    object_cols = work.select_dtypes(include=["object"]).columns
    work[object_cols] = work[object_cols].fillna("UNKNOWN")

    return work


# ============================================================
# 5. RISK ASSESSMENT MODULE FUNCTIONS
# ============================================================

RISK_WEIGHTS = {
    "delay_risk": 0.30,
    "overload_risk": 0.25,
    "bottleneck_risk": 0.20,
    "conflict_risk": 0.15,
    "instability_risk": 0.10
}


def normalize_column(series):
    min_val = series.min()
    max_val = series.max()

    if max_val - min_val == 0:
        return pd.Series(0.0, index=series.index)

    return (series - min_val) / (max_val - min_val)


def route_decision(score):
    if score <= 0.35:
        return "AUTO_PROCESS"
    elif score <= 0.65:
        return "ASSIGN_TO_STAFF"
    else:
        return "ESCALATE_TO_EXPERT"


def calculate_dynamic_risk_score(df):
    work = df.copy()

    work["delay_risk"] = normalize_column(work["waiting_time"])
    work["overload_risk"] = normalize_column(work["machine_total_load"])
    work["bottleneck_risk"] = normalize_column(work["machine_operation_count"])
    work["conflict_risk"] = normalize_column(abs(work["end"] - work["start"]))
    work["instability_risk"] = normalize_column(work["job_total_processing_time"])

    work["risk_score_rule_based"] = (
        RISK_WEIGHTS["delay_risk"] * work["delay_risk"] +
        RISK_WEIGHTS["overload_risk"] * work["overload_risk"] +
        RISK_WEIGHTS["bottleneck_risk"] * work["bottleneck_risk"] +
        RISK_WEIGHTS["conflict_risk"] * work["conflict_risk"] +
        RISK_WEIGHTS["instability_risk"] * work["instability_risk"]
    ).clip(0, 1)

    work["decision_rule_based"] = work["risk_score_rule_based"].apply(route_decision)

    return work


# ============================================================
# 6. LOAD AND CONVERT JOB-SHOP EXCEL DATASET
# ============================================================

raw = pd.read_excel(
    "Dataset.xlsx",
    sheet_name="10_4Jopshop",
    header=None
)

data = raw.iloc[3:].reset_index(drop=True)

records = []

for _, row in data.iterrows():
    if pd.isna(row.iloc[0]):
        continue

    job_id = int(row.iloc[0])
    operation_id = 1

    for col in range(1, len(row), 2):
        machine_id = row.iloc[col]
        processing_time = row.iloc[col + 1] if col + 1 < len(row) else np.nan

        if pd.isna(machine_id) or pd.isna(processing_time):
            continue

        records.append({
            "task_id": f"J{job_id}_O{operation_id}",
            "job_id": job_id,
            "operation_id": operation_id,
            "machine_id": int(machine_id),
            "processing_time": float(processing_time)
        })

        operation_id += 1

df = pd.DataFrame(records)

df["start"] = df.groupby("job_id")["processing_time"].cumsum() - df["processing_time"]
df["end"] = df["start"] + df["processing_time"]
df["waiting_time"] = df["start"]

df["machine_total_load"] = (
    df.groupby("machine_id")["processing_time"]
    .transform("sum")
)

df["machine_operation_count"] = (
    df.groupby("machine_id")["task_id"]
    .transform("count")
)

df["job_total_processing_time"] = (
    df.groupby("job_id")["processing_time"]
    .transform("sum")
)

print("Converted job-shop dataset successfully.")
display(df.head())


# ============================================================
# 7. RUN DATA PREPARATION + AUTOMATIC RISK ASSESSMENT
# ============================================================

validate_input_dataframe(df)

df_clean = clean_data(df)

df_rule = calculate_dynamic_risk_score(df_clean)

print("Data preparation and automatic risk calculation completed.")

display(df_rule[[
    "task_id",
    "delay_risk",
    "overload_risk",
    "bottleneck_risk",
    "conflict_risk",
    "instability_risk",
    "risk_score_rule_based",
    "decision_rule_based"
]].head(10))


# ============================================================
# 8. FEATURE EXTRACTION AND PREPROCESSING
# ============================================================

ADVANCED_FEATURES = [
    "processing_time",
    "operation_id",
    "machine_id",
    "start",
    "end",
    "waiting_time",
    "machine_total_load",
    "machine_operation_count",
    "job_total_processing_time",
    "delay_risk",
    "overload_risk",
    "bottleneck_risk",
    "conflict_risk",
    "instability_risk"
]


def prepare_ml_features(df):
    work = df.copy()

    missing = [col for col in ADVANCED_FEATURES if col not in work.columns]
    if missing:
        raise ValueError("Missing ML feature columns: " + ", ".join(missing))

    X = work[ADVANCED_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    y_risk = work["risk_score_rule_based"].astype(float)

    decision_encoder = LabelEncoder()
    y_decision = decision_encoder.fit_transform(
        work["decision_rule_based"].astype(str)
    )

    return X, y_risk, y_decision, decision_encoder


X, y_risk, y_decision, decision_encoder = prepare_ml_features(df_rule)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_risk,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print("Feature extraction and preprocessing completed.")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# 9. DEFINE MODEL ARCHITECTURE
# ============================================================

def get_model_candidates():
    candidates = {}

    candidates["RandomForest"] = {
        "model": RandomForestRegressor(random_state=RANDOM_STATE),
        "params": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [6, 10, None],
            "model__min_samples_split": [2, 5]
        }
    }

    candidates["GradientBoosting"] = {
        "model": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "params": {
            "model__n_estimators": [100, 150],
            "model__learning_rate": [0.05, 0.10],
            "model__max_depth": [3, 5]
        }
    }

    if XGBOOST_AVAILABLE:
        candidates["XGBoost"] = {
            "model": XGBRegressor(
                random_state=RANDOM_STATE,
                objective="reg:squarederror"
            ),
            "params": {
                "model__n_estimators": [100, 150],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.10]
            }
        }

    if LIGHTGBM_AVAILABLE:
        candidates["LightGBM"] = {
            "model": LGBMRegressor(
                random_state=RANDOM_STATE,
                verbose=-1
            ),
            "params": {
                "model__n_estimators": [100, 150],
                "model__learning_rate": [0.05, 0.10],
                "model__num_leaves": [15, 31]
            }
        }

    return candidates


def initialize_pipeline(model):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])


print("Model architectures defined.")


# ============================================================
# 10. TRAINING LOOP + AUTOML TUNING
# ============================================================

def train_automl_model(X_train, X_test, y_train, y_test):
    candidates = get_model_candidates()

    results = []
    best_model = None
    best_name = None
    best_mae = float("inf")

    for name, config in candidates.items():
        print(f"Training candidate: {name}")

        pipeline = initialize_pipeline(config["model"])

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            scoring="neg_mean_absolute_error",
            cv=3,
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        predictions = grid.predict(X_test).clip(0, 1)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "best_params": grid.best_params_
        })

        if mae < best_mae:
            best_mae = mae
            best_model = grid.best_estimator_
            best_name = name

    results_df = pd.DataFrame(results).sort_values("mae")

    return best_model, best_name, results_df


automl_best_model, automl_best_name, automl_results = train_automl_model(
    X_train,
    X_test,
    y_train,
    y_test
)

display(automl_results)

print("Best AutoML model:", automl_best_name)


# ============================================================
# 11. EVALUATION
# ============================================================

def evaluate_regression_model(model, X_test, y_test):
    predictions = model.predict(X_test).clip(0, 1)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions))
    }

    return predictions, metrics


automl_test_predictions, automl_metrics = evaluate_regression_model(
    automl_best_model,
    X_test,
    y_test
)

print("AutoML Evaluation Metrics:")
print(json.dumps(automl_metrics, indent=2))


# ============================================================
# 12. FULL DATASET PREDICTIONS
# ============================================================

df_model_output = df_rule.copy()

df_model_output["risk_score_automl"] = automl_best_model.predict(X).clip(0, 1)

df_model_output["decision_automl"] = df_model_output["risk_score_automl"].apply(
    route_decision
)

display(df_model_output[[
    "task_id",
    "risk_score_rule_based",
    "risk_score_automl",
    "decision_rule_based",
    "decision_automl"
]].head(20))


# ============================================================
# 13. SHAP EXPLAINABILITY
# ============================================================

def run_shap_explainability(model, X_sample):
    if not SHAP_AVAILABLE:
        print("SHAP is not installed. Skipping explainability.")
        return None

    print("Running SHAP explainability...")

    try:
        if hasattr(model, "named_steps"):
            scaler = model.named_steps["scaler"]
            estimator = model.named_steps["model"]

            X_transformed = scaler.transform(X_sample)
            X_for_shap = pd.DataFrame(X_transformed, columns=X_sample.columns)
        else:
            estimator = model
            X_for_shap = X_sample.copy()

        explainer = shap.Explainer(estimator, X_for_shap)
        shap_values = explainer(X_for_shap)

        plt.figure()
        shap.summary_plot(shap_values, X_for_shap, show=False)

        shap_plot_path = EXPLAINABILITY_DIR / f"shap_summary_{RUN_ID}.png"
        plt.savefig(shap_plot_path, bbox_inches="tight")
        plt.show()

        print("SHAP plot saved to:", shap_plot_path)

        return shap_values

    except Exception as e:
        print("SHAP failed:", e)
        return None


X_shap_sample = X.sample(min(150, len(X)), random_state=RANDOM_STATE)
shap_values = run_shap_explainability(automl_best_model, X_shap_sample)


# ============================================================
# 14. LSTM SEQUENTIAL MODEL
# ============================================================

def create_lstm_sequences(df, feature_cols, target_col, sequence_length=5):
    X_seq = []
    y_seq = []

    for _, group in df.sort_values(["job_id", "operation_id"]).groupby("job_id"):
        group = group.copy()

        values = group[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        targets = group[target_col].values

        if len(group) < sequence_length:
            continue

        for i in range(sequence_length - 1, len(group)):
            start_idx = i - sequence_length + 1
            X_seq.append(values[start_idx:i + 1])
            y_seq.append(targets[i])

    return np.array(X_seq), np.array(y_seq)


def train_lstm_model(df, sequence_length=5, epochs=30):
    if not TENSORFLOW_AVAILABLE:
        print("TensorFlow is not installed. LSTM skipped.")
        return None, None, None

    work = df.copy()

    lstm_scaler = StandardScaler()
    work[ADVANCED_FEATURES] = lstm_scaler.fit_transform(
        work[ADVANCED_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )

    X_seq, y_seq = create_lstm_sequences(
        work,
        ADVANCED_FEATURES,
        "risk_score_rule_based",
        sequence_length=sequence_length
    )

    if len(X_seq) < 10:
        print("Not enough sequential data for LSTM.")
        return None, None, None

    X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(
        X_seq,
        y_seq,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    lstm_model = Sequential([
        LSTM(
            64,
            input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]),
            return_sequences=False
        ),
        Dropout(0.20),
        Dense(32, activation="relu"),
        Dropout(0.10),
        Dense(1, activation="sigmoid")
    ])

    lstm_model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    checkpoint_path = MODEL_DIR / f"lstm_best_model_{RUN_ID}.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = lstm_model.fit(
        X_train_seq,
        y_train_seq,
        validation_split=VALIDATION_SPLIT,
        epochs=epochs,
        batch_size=16,
        callbacks=callbacks,
        verbose=1
    )

    predictions = lstm_model.predict(X_test_seq).flatten().clip(0, 1)

    metrics = {
        "mae": float(mean_absolute_error(y_test_seq, predictions)),
        "mse": float(mean_squared_error(y_test_seq, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test_seq, predictions))),
        "sequence_length": sequence_length
    }

    print("LSTM metrics:")
    print(json.dumps(metrics, indent=2))

    return lstm_model, lstm_scaler, metrics


lstm_model, lstm_scaler, lstm_metrics = train_lstm_model(
    df_rule,
    sequence_length=5,
    epochs=30
)


def predict_lstm_for_dataframe(df, lstm_model, lstm_scaler, sequence_length=5):
    out = df.copy()
    out["risk_score_lstm"] = np.nan

    if lstm_model is None or lstm_scaler is None:
        print("No LSTM model available.")
        return out

    scaled = out.copy()
    scaled[ADVANCED_FEATURES] = lstm_scaler.transform(
        scaled[ADVANCED_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )

    for _, group in scaled.sort_values(["job_id", "operation_id"]).groupby("job_id"):
        idxs = group.index.tolist()
        values = group[ADVANCED_FEATURES].values

        if len(group) < sequence_length:
            continue

        for i in range(sequence_length - 1, len(group)):
            start_idx = i - sequence_length + 1
            seq = values[start_idx:i + 1].reshape(
                1,
                sequence_length,
                len(ADVANCED_FEATURES)
            )

            pred = float(lstm_model.predict(seq, verbose=0).flatten()[0])
            original_index = idxs[i]
            out.loc[original_index, "risk_score_lstm"] = pred

    return out


df_model_output = predict_lstm_for_dataframe(
    df_model_output,
    lstm_model,
    lstm_scaler,
    sequence_length=5
)


# ============================================================
# 15. ONLINE LEARNING MODEL
# ============================================================

def train_online_learning_model(X, y):
    online_scaler = StandardScaler()
    X_scaled = online_scaler.fit_transform(X)

    online_model = SGDRegressor(
        random_state=RANDOM_STATE,
        max_iter=1000,
        tol=1e-3,
        learning_rate="adaptive",
        eta0=0.01
    )

    online_model.fit(X_scaled, y)

    predictions = online_model.predict(X_scaled).clip(0, 1)

    metrics = {
        "mae": float(mean_absolute_error(y, predictions)),
        "mse": float(mean_squared_error(y, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y, predictions)))
    }

    return online_model, online_scaler, metrics


online_model, online_scaler, online_metrics = train_online_learning_model(
    X,
    y_risk
)

print("Online learning metrics:")
print(json.dumps(online_metrics, indent=2))


def predict_online_risk(df):
    X_input = df[ADVANCED_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_scaled = online_scaler.transform(X_input)

    predictions = online_model.predict(X_scaled).clip(0, 1)

    return predictions


df_model_output["risk_score_online"] = predict_online_risk(df_model_output)


# ============================================================
# 16. ADVANCED ENSEMBLE OUTPUT
# ============================================================

def combine_predictions(df):
    out = df.copy()

    prediction_columns = []

    if "risk_score_automl" in out.columns:
        prediction_columns.append("risk_score_automl")

    if "risk_score_lstm" in out.columns:
        prediction_columns.append("risk_score_lstm")

    if "risk_score_online" in out.columns:
        prediction_columns.append("risk_score_online")

    out["risk_score_advanced_ensemble"] = (
        out[prediction_columns]
        .mean(axis=1, skipna=True)
        .clip(0, 1)
    )

    out["decision_advanced_ensemble"] = out["risk_score_advanced_ensemble"].apply(
        route_decision
    )

    return out


advanced_model_df = combine_predictions(df_model_output)

display(advanced_model_df[[
    "task_id",
    "risk_score_rule_based",
    "risk_score_automl",
    "risk_score_lstm",
    "risk_score_online",
    "risk_score_advanced_ensemble",
    "decision_advanced_ensemble"
]].head(30))

# ============================================================
# 17. PRESCRIPTIVE ANALYTICS MODULE
# ============================================================
# This module recommends what action management should take.
# It converts prediction + risk + workload into prescriptive decisions.
# ============================================================

def calculate_expected_improvement(row):
    """
    Estimates expected improvement if the recommended action is applied.
    Higher-risk tasks receive higher expected improvement.
    """
    risk = row["risk_score_advanced_ensemble"]

    if risk >= 0.75:
        return 0.25
    elif risk >= 0.65:
        return 0.18
    elif risk >= 0.50:
        return 0.10
    else:
        return 0.03


def generate_prescriptive_action(row, df_reference):
    """
    Generates recommended management action based on risk, waiting time,
    workload, bottleneck, and decision output.
    """

    avg_waiting = df_reference["waiting_time"].mean()
    avg_load = df_reference["machine_total_load"].mean()
    avg_bottleneck = df_reference["machine_operation_count"].mean()

    if row["risk_score_advanced_ensemble"] >= 0.75:
        return "ESCALATE IMMEDIATELY AND REALLOCATE TASK"

    elif row["decision_advanced_ensemble"] == "ESCALATE_TO_EXPERT":
        return "ASSIGN SENIOR STAFF OR EXPERT REVIEW"

    elif row["waiting_time"] > avg_waiting:
        return "PRIORITIZE TASK TO REDUCE QUEUE DELAY"

    elif row["machine_total_load"] > avg_load:
        return "REDISTRIBUTE WORKLOAD TO LESS LOADED MACHINE"

    elif row["machine_operation_count"] > avg_bottleneck:
        return "CHECK MACHINE BOTTLENECK AND BALANCE OPERATIONS"

    elif row["decision_advanced_ensemble"] == "ASSIGN_TO_STAFF":
        return "ASSIGN TO AVAILABLE STAFF FOR MANUAL HANDLING"

    else:
        return "NORMAL OPERATION - AUTO PROCESS"


def assign_recommended_priority(row):
    """
    Assigns management priority level.
    """

    if row["risk_score_advanced_ensemble"] >= 0.75:
        return "CRITICAL"

    elif row["risk_score_advanced_ensemble"] >= 0.65:
        return "HIGH"

    elif row["risk_score_advanced_ensemble"] >= 0.35:
        return "MEDIUM"

    else:
        return "LOW"


def recommend_best_machine(row, df_reference):
    """
    Recommends the least loaded machine as an alternative.
    """

    machine_load_table = (
        df_reference.groupby("machine_id")["machine_total_load"]
        .mean()
        .reset_index()
        .sort_values("machine_total_load")
    )

    best_machine = machine_load_table.iloc[0]["machine_id"]

    current_machine = row["machine_id"]

    if row["machine_total_load"] > df_reference["machine_total_load"].mean():
        return best_machine

    return current_machine


def calculate_prescriptive_confidence(row):
    """
    Gives confidence level for the recommended action.
    """

    risk = row["risk_score_advanced_ensemble"]

    if risk >= 0.75:
        return 0.90
    elif risk >= 0.65:
        return 0.80
    elif risk >= 0.35:
        return 0.70
    else:
        return 0.60


def apply_prescriptive_analytics(df):
    """
    Applies prescriptive analytics to the model output.
    """

    out = df.copy()

    out["recommended_priority"] = out.apply(
        assign_recommended_priority,
        axis=1
    )

    out["prescriptive_action"] = out.apply(
        lambda row: generate_prescriptive_action(row, out),
        axis=1
    )

    out["recommended_machine_id"] = out.apply(
        lambda row: recommend_best_machine(row, out),
        axis=1
    )

    out["expected_risk_reduction"] = out.apply(
        calculate_expected_improvement,
        axis=1
    )

    out["expected_risk_after_action"] = (
        out["risk_score_advanced_ensemble"]
        - out["expected_risk_reduction"]
    ).clip(0, 1)

    out["prescriptive_confidence"] = out.apply(
        calculate_prescriptive_confidence,
        axis=1
    )

    return out


advanced_model_df = apply_prescriptive_analytics(advanced_model_df)

print("Prescriptive Analytics Module completed.")
print("Recommended actions generated for each task.")

display(advanced_model_df[[
    "task_id",
    "job_id",
    "machine_id",
    "risk_score_advanced_ensemble",
    "decision_advanced_ensemble",
    "recommended_priority",
    "prescriptive_action",
    "recommended_machine_id",
    "expected_risk_reduction",
    "expected_risk_after_action",
    "prescriptive_confidence"
]].head(20))


# ============================================================
# 18. REINFORCEMENT LEARNING MODULE
# ============================================================
# Q-learning agent learns the best operational action based on
# risk, waiting time, workload, and bottleneck conditions.
# ============================================================

import random

RL_ACTIONS = {
    0: "AUTO_PROCESS",
    1: "ASSIGN_TO_STAFF",
    2: "ESCALATE_TO_EXPERT",
    3: "REALLOCATE_MACHINE",
    4: "PRIORITIZE_TASK"
}

NUM_RL_ACTIONS = len(RL_ACTIONS)

ALPHA = 0.10       # learning rate
GAMMA = 0.90       # future reward discount
EPSILON = 0.20     # exploration rate

q_table = {}


def get_rl_state(row):
    waiting_bin = int(row["waiting_time"] // 5)
    load_bin = int(row["machine_total_load"] // 20)
    risk_bin = int(row["risk_score_advanced_ensemble"] * 10)
    bottleneck_bin = int(row["machine_operation_count"] // 5)

    return (
        waiting_bin,
        load_bin,
        risk_bin,
        bottleneck_bin
    )


def calculate_rl_reward(row, action):
    reward = 0

    risk = row["risk_score_advanced_ensemble"]
    waiting = row["waiting_time"]
    load = row["machine_total_load"]

    reward += (1 - risk) * 10
    reward -= waiting * 0.10
    reward -= load * 0.05

    if action == 0 and risk < 0.35:
        reward += 5

    if action == 1 and 0.35 <= risk < 0.65:
        reward += 5

    if action == 2 and risk >= 0.65:
        reward += 8

    if action == 3 and load > advanced_model_df["machine_total_load"].mean():
        reward += 6

    if action == 4 and waiting > advanced_model_df["waiting_time"].mean():
        reward += 6

    if action == 0 and risk >= 0.65:
        reward -= 8

    if action == 2 and risk < 0.35:
        reward -= 5

    return reward


def choose_rl_action(state):
    if random.uniform(0, 1) < EPSILON:
        return random.randint(0, NUM_RL_ACTIONS - 1)

    if state not in q_table:
        q_table[state] = np.zeros(NUM_RL_ACTIONS)

    return int(np.argmax(q_table[state]))


def update_q_table(state, action, reward, next_state):
    if state not in q_table:
        q_table[state] = np.zeros(NUM_RL_ACTIONS)

    if next_state not in q_table:
        q_table[next_state] = np.zeros(NUM_RL_ACTIONS)

    old_value = q_table[state][action]
    future_reward = np.max(q_table[next_state])

    new_value = old_value + ALPHA * (
        reward + GAMMA * future_reward - old_value
    )

    q_table[state][action] = new_value


def apply_reinforcement_learning(df):
    out = df.copy().reset_index(drop=True)

    rl_actions = []
    rl_rewards = []

    for idx in range(len(out)):

        current_row = out.iloc[idx]

        if idx < len(out) - 1:
            next_row = out.iloc[idx + 1]
        else:
            next_row = current_row

        state = get_rl_state(current_row)
        next_state = get_rl_state(next_row)

        action = choose_rl_action(state)
        reward = calculate_rl_reward(current_row, action)

        update_q_table(
            state,
            action,
            reward,
            next_state
        )

        rl_actions.append(RL_ACTIONS[action])
        rl_rewards.append(reward)

    out["rl_recommended_action"] = rl_actions
    out["rl_reward"] = rl_rewards

    out["rl_policy_confidence"] = out["rl_reward"].apply(
        lambda r: 0.90 if r >= 8 else
                  0.80 if r >= 5 else
                  0.70 if r >= 2 else
                  0.60
    )

    return out


advanced_model_df = apply_reinforcement_learning(advanced_model_df)

print("Reinforcement Learning Module completed.")
print("RL recommended actions generated.")

display(advanced_model_df[[
    "task_id",
    "job_id",
    "machine_id",
    "risk_score_advanced_ensemble",
    "prescriptive_action",
    "rl_recommended_action",
    "rl_reward",
    "rl_policy_confidence"
]].head(20))

# ============================================================
# 19. MODEL COMPARISON VISUALIZATION
# ============================================================

def plot_model_comparison(df):
    compare_cols = [
        "risk_score_rule_based",
        "risk_score_automl",
        "risk_score_online",
        "risk_score_advanced_ensemble"
    ]

    if "risk_score_lstm" in df.columns:
        compare_cols.append("risk_score_lstm")

    sample = df[compare_cols].head(100).reset_index()

    plt.figure(figsize=(12, 5))

    for col in compare_cols:
        plt.plot(sample["index"], sample[col], label=col)

    plt.title("Risk Score Model Comparison")
    plt.xlabel("Task Index")
    plt.ylabel("Risk Score")
    plt.legend()
    plt.tight_layout()

    plot_path = REPORT_DIR / f"model_comparison_{RUN_ID}.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.show()

    print("Model comparison plot saved to:", plot_path)


plot_model_comparison(advanced_model_df)


# ============================================================
# 20. MLOPS: SAVE MODELS, METRICS, PREDICTIONS, CONFIG
# ============================================================

def save_mlops_artifacts():
    automl_model_path = MODEL_DIR / f"automl_best_model_{RUN_ID}.joblib"
    online_model_path = MODEL_DIR / f"online_model_{RUN_ID}.joblib"
    online_scaler_path = MODEL_DIR / f"online_scaler_{RUN_ID}.joblib"
    decision_encoder_path = MODEL_DIR / f"decision_encoder_{RUN_ID}.joblib"

    joblib.dump(automl_best_model, automl_model_path)
    joblib.dump(online_model, online_model_path)
    joblib.dump(online_scaler, online_scaler_path)
    joblib.dump(decision_encoder, decision_encoder_path)

    if lstm_model is not None:
        lstm_model_path = MODEL_DIR / f"lstm_model_{RUN_ID}.keras"
        lstm_scaler_path = MODEL_DIR / f"lstm_scaler_{RUN_ID}.joblib"

        lstm_model.save(lstm_model_path)
        joblib.dump(lstm_scaler, lstm_scaler_path)

    predictions_path = PREDICTION_DIR / f"advanced_ml_predictions_{RUN_ID}.csv"
    automl_results_path = REPORT_DIR / f"automl_model_comparison_{RUN_ID}.csv"
    metrics_path = REPORT_DIR / f"ml_metrics_{RUN_ID}.json"
    config_path = REPORT_DIR / f"pipeline_config_{RUN_ID}.json"

    advanced_model_df.to_csv(predictions_path, index=False)
    automl_results.to_csv(automl_results_path, index=False)

    metrics = {
        "run_id": RUN_ID,
        "automl_best_model": automl_best_name,
        "automl_metrics": automl_metrics,
        "online_metrics": online_metrics,
        "lstm_metrics": lstm_metrics,
        "risk_weights": RISK_WEIGHTS,
        "features": ADVANCED_FEATURES,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    config = {
        "pipeline_name": "End-to-End Scheduling Risk ML Pipeline",
        "risk_assessment_description": (
            "The Risk Assessment Module calculates risk scores automatically "
            "inside the system using normalized state variables and a weighted "
            "linear objective function."
        ),
        "steps": [
            "Data Preparation",
            "Automatic Risk Score Calculation",
            "Feature Extraction",
            "Preprocessing",
            "Model Architecture Definition",
            "Model Compilation and Initialization",
            "Training Loop",
            "Regularization",
            "Evaluation and Tuning",
            "Explainability",
            "Online Learning",
            "Prescriptive Analytics Recommendation Engine",
            "Reinforcement Learning Optimization Agent",
            "MLOps Artifact Saving"
        ],
        "created_at": datetime.now().isoformat()
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("MLOps artifacts saved.")
    print("Predictions:", predictions_path)
    print("Metrics:", metrics_path)
    print("AutoML model:", automl_model_path)


save_mlops_artifacts()


# ============================================================
# 21. DEPLOYMENT-READY PREDICTION FUNCTION
# ============================================================

def predict_new_tasks(new_df):
    work = clean_data(new_df)

    validate_input_dataframe(work)

    work = calculate_dynamic_risk_score(work)

    X_new = work[ADVANCED_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    work["risk_score_automl"] = automl_best_model.predict(X_new).clip(0, 1)
    work["risk_score_online"] = predict_online_risk(work)

    prediction_columns = ["risk_score_automl", "risk_score_online"]

    work["risk_score_advanced_ensemble"] = (
        work[prediction_columns]
        .mean(axis=1)
        .clip(0, 1)
    )

    work["decision_advanced_ensemble"] = work["risk_score_advanced_ensemble"].apply(
        route_decision
    )

    return work


print("End-to-end ML pipeline completed successfully.")

# ===== Notebook cell 2 =====

# ============================================================
# 22. DECISION SCIENCE EXTENSIONS
# AHP + TOPSIS + QUEUE SIMULATION + GENETIC ALGORITHM
# + MONTE CARLO WHAT-IF SIMULATION
# ============================================================
#
# Purpose:
# This section extends the existing AI/MLOps project so it also satisfies
# Modelling and Decision Making requirements:
# - MCDM: AHP and TOPSIS
# - Operations Research: queueing model
# - Optimization: Genetic Algorithm
# - Simulation: Monte Carlo and queue simulation
#
# Run this cell after the previous pipeline has generated advanced_model_df.
# ============================================================

import os
import json
import math
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import simpy
except ImportError:
    import sys
    !{sys.executable} -m pip install simpy
    import simpy

# Create output folders for decision science results
DECISION_SCIENCE_DIR = Path("mlops_outputs/decision_science")
DECISION_SCIENCE_DIR.mkdir(parents=True, exist_ok=True)

# Use existing model output if available
if "advanced_model_df" not in globals():
    raise NameError(
        "advanced_model_df was not found. Please run the main ML pipeline first."
    )

decision_df = advanced_model_df.copy()

# Ensure required columns exist. If a column is missing, create a safe fallback.
fallback_columns = {
    "risk_score_advanced_ensemble": "risk_score_rule_based",
    "waiting_time": None,
    "processing_time": None,
    "machine_total_load": None,
    "machine_operation_count": None,
    "job_total_processing_time": None
}

for col, fallback in fallback_columns.items():
    if col not in decision_df.columns:
        if fallback and fallback in decision_df.columns:
            decision_df[col] = decision_df[fallback]
        else:
            decision_df[col] = 0.0

numeric_cols = [
    "risk_score_advanced_ensemble",
    "waiting_time",
    "processing_time",
    "machine_total_load",
    "machine_operation_count",
    "job_total_processing_time"
]

for col in numeric_cols:
    decision_df[col] = pd.to_numeric(decision_df[col], errors="coerce").fillna(0.0)

if "task_id" not in decision_df.columns:
    decision_df["task_id"] = np.arange(1, len(decision_df) + 1)

print("Decision science input data ready:", decision_df.shape)
display(decision_df.head())


# ============================================================
# 22.1 MULTI-CRITERIA DECISION MAKING: AHP
# ============================================================
#
# AHP is used to convert expert judgement into priority weights.
# The criteria below are suitable for an AI risk-routing system:
# - Risk: predicted risk score from the ML ensemble
# - Waiting Time: operational delay
# - Processing Time: expected service effort
# - Workload: machine/staff load
# - Bottleneck: congestion indicator
# ============================================================

ahp_criteria = [
    "Risk",
    "Waiting Time",
    "Processing Time",
    "Workload",
    "Bottleneck"
]

# Pairwise comparison matrix using Saaty's 1-9 scale.
# Larger value means row criterion is more important than column criterion.
# You can adjust this matrix based on lecturer/domain-expert preference.
ahp_matrix = np.array([
    [1,   3,   4,   5,   5],
    [1/3, 1,   2,   3,   3],
    [1/4, 1/2, 1,   2,   2],
    [1/5, 1/3, 1/2, 1,   2],
    [1/5, 1/3, 1/2, 1/2, 1]
], dtype=float)


def calculate_ahp_weights(pairwise_matrix, criteria):
    """Calculate AHP weights and consistency ratio."""
    col_sum = pairwise_matrix.sum(axis=0)
    normalized_matrix = pairwise_matrix / col_sum
    weights = normalized_matrix.mean(axis=1)

    weighted_sum = pairwise_matrix @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = consistency_vector.mean()

    n = pairwise_matrix.shape[0]
    ci = (lambda_max - n) / (n - 1)

    # Random Index values for n = 1 to 10
    random_index = {
        1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
        6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49
    }

    ri = random_index.get(n, 1.49)
    cr = 0.0 if ri == 0 else ci / ri

    result = pd.DataFrame({
        "criterion": criteria,
        "ahp_weight": weights
    }).sort_values("ahp_weight", ascending=False)

    return result, ci, cr


ahp_weights_df, ahp_ci, ahp_cr = calculate_ahp_weights(ahp_matrix, ahp_criteria)

print("AHP Criteria Weights")
display(ahp_weights_df)
print(f"AHP Consistency Index: {ahp_ci:.4f}")
print(f"AHP Consistency Ratio: {ahp_cr:.4f}")
print("Interpretation: CR <= 0.10 is usually considered consistent.")


# ============================================================
# 22.2 MULTI-CRITERIA DECISION MAKING: TOPSIS RANKING
# ============================================================
#
# TOPSIS ranks tasks by closeness to the ideal decision.
# In this project, it prioritizes cases/tasks for management action.
# ============================================================

def min_max_normalize(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_val = series.min()
    max_val = series.max()
    if max_val - min_val == 0:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)


# TOPSIS criteria mapped from project variables.
# All are treated as benefit criteria because a higher score means
# higher urgency/priority for intervention.
topsis_df = decision_df.copy()
topsis_df["criteria_risk"] = min_max_normalize(topsis_df["risk_score_advanced_ensemble"])
topsis_df["criteria_waiting_time"] = min_max_normalize(topsis_df["waiting_time"])
topsis_df["criteria_processing_time"] = min_max_normalize(topsis_df["processing_time"])
topsis_df["criteria_workload"] = min_max_normalize(topsis_df["machine_total_load"])
topsis_df["criteria_bottleneck"] = min_max_normalize(topsis_df["machine_operation_count"])

topsis_columns = [
    "criteria_risk",
    "criteria_waiting_time",
    "criteria_processing_time",
    "criteria_workload",
    "criteria_bottleneck"
]

# Use AHP weights inside TOPSIS for a hybrid AHP-TOPSIS method.
ahp_weight_vector = ahp_weights_df.set_index("criterion").loc[
    ["Risk", "Waiting Time", "Processing Time", "Workload", "Bottleneck"],
    "ahp_weight"
].values


def topsis_rank(data, criteria_columns, weights):
    """Return TOPSIS closeness score and rank."""
    matrix = data[criteria_columns].astype(float).values

    # Vector normalization
    denominator = np.sqrt((matrix ** 2).sum(axis=0))
    denominator[denominator == 0] = 1
    normalized = matrix / denominator

    weighted = normalized * weights

    ideal_best = weighted.max(axis=0)
    ideal_worst = weighted.min(axis=0)

    distance_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    distance_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

    closeness = distance_worst / (distance_best + distance_worst + 1e-12)
    rank = pd.Series(closeness).rank(ascending=False, method="dense").astype(int)

    return closeness, rank


topsis_df["topsis_priority_score"], topsis_df["topsis_rank"] = topsis_rank(
    topsis_df,
    topsis_columns,
    ahp_weight_vector
)

def priority_label(score):
    if score >= 0.75:
        return "CRITICAL_PRIORITY"
    elif score >= 0.50:
        return "HIGH_PRIORITY"
    elif score >= 0.25:
        return "MEDIUM_PRIORITY"
    return "LOW_PRIORITY"

topsis_df["topsis_priority_label"] = topsis_df["topsis_priority_score"].apply(priority_label)

priority_output_cols = [
    "task_id",
    "risk_score_advanced_ensemble",
    "waiting_time",
    "processing_time",
    "machine_total_load",
    "machine_operation_count",
    "topsis_priority_score",
    "topsis_rank",
    "topsis_priority_label"
]

topsis_results = topsis_df[priority_output_cols].sort_values("topsis_rank")

print("Hybrid AHP-TOPSIS Task Prioritization")
display(topsis_results.head(20))

topsis_path = DECISION_SCIENCE_DIR / f"ahp_topsis_prioritization_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.csv"
topsis_results.to_csv(topsis_path, index=False)
print("Saved TOPSIS results:", topsis_path)


# ============================================================
# 22.3 OPERATIONS RESEARCH: QUEUE SIMULATION WITH SIMPY
# ============================================================
#
# This simulates incoming tasks/cases entering a service system.
# It estimates:
# - average waiting time
# - average system time
# - staff utilization
# - SLA violation rate
#
# This directly supports queueing and waiting-line modelling.
# ============================================================

def run_queue_simulation(
    num_cases=200,
    num_staff=3,
    mean_interarrival_time=2.0,
    mean_service_time=6.0,
    sla_limit=12.0,
    random_seed=42
):
    random.seed(random_seed)
    np.random.seed(random_seed)

    env = simpy.Environment()
    staff = simpy.Resource(env, capacity=num_staff)

    records = []

    def handle_case(env, case_id):
        arrival_time = env.now

        with staff.request() as request:
            yield request

            service_start = env.now
            wait_time = service_start - arrival_time

            service_time = max(0.1, np.random.exponential(mean_service_time))
            yield env.timeout(service_time)

            completion_time = env.now
            system_time = completion_time - arrival_time

            records.append({
                "case_id": case_id,
                "arrival_time": arrival_time,
                "service_start": service_start,
                "completion_time": completion_time,
                "wait_time": wait_time,
                "service_time": service_time,
                "system_time": system_time,
                "sla_violation": int(system_time > sla_limit)
            })

    def case_generator(env):
        for case_id in range(1, num_cases + 1):
            env.process(handle_case(env, case_id))
            interarrival = max(0.1, np.random.exponential(mean_interarrival_time))
            yield env.timeout(interarrival)

    env.process(case_generator(env))
    env.run()

    sim_df = pd.DataFrame(records)

    total_service_time = sim_df["service_time"].sum()
    total_time = sim_df["completion_time"].max()
    utilization = total_service_time / (num_staff * total_time)

    summary = {
        "num_cases": num_cases,
        "num_staff": num_staff,
        "mean_interarrival_time": mean_interarrival_time,
        "mean_service_time": mean_service_time,
        "sla_limit": sla_limit,
        "average_wait_time": sim_df["wait_time"].mean(),
        "average_system_time": sim_df["system_time"].mean(),
        "max_wait_time": sim_df["wait_time"].max(),
        "sla_violation_rate": sim_df["sla_violation"].mean(),
        "staff_utilization": utilization
    }

    return sim_df, summary


queue_results = []
queue_scenarios = [
    {"scenario": "Current Capacity", "num_staff": 3, "mean_interarrival_time": 2.0},
    {"scenario": "Add 1 Staff", "num_staff": 4, "mean_interarrival_time": 2.0},
    {"scenario": "High Demand", "num_staff": 3, "mean_interarrival_time": 1.4},
    {"scenario": "High Demand + Add 2 Staff", "num_staff": 5, "mean_interarrival_time": 1.4}
]

for scenario in queue_scenarios:
    sim_df, summary = run_queue_simulation(
        num_cases=250,
        num_staff=scenario["num_staff"],
        mean_interarrival_time=scenario["mean_interarrival_time"],
        mean_service_time=max(1.0, decision_df["processing_time"].mean()),
        sla_limit=12.0,
        random_seed=42
    )
    summary["scenario"] = scenario["scenario"]
    queue_results.append(summary)

queue_summary_df = pd.DataFrame(queue_results)[[
    "scenario",
    "num_cases",
    "num_staff",
    "mean_interarrival_time",
    "mean_service_time",
    "average_wait_time",
    "average_system_time",
    "max_wait_time",
    "sla_violation_rate",
    "staff_utilization"
]]

print("Queue Simulation Scenario Comparison")
display(queue_summary_df)

queue_path = DECISION_SCIENCE_DIR / f"queue_simulation_summary_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.csv"
queue_summary_df.to_csv(queue_path, index=False)
print("Saved queue simulation summary:", queue_path)


# ============================================================
# 22.4 METAHEURISTIC OPTIMIZATION: GENETIC ALGORITHM
# ============================================================
#
# Objective:
# Find the best risk thresholds for routing tasks into:
# - AUTO_PROCESS
# - ASSIGN_TO_STAFF
# - ESCALATE_TO_EXPERT
#
# The GA minimizes a weighted cost function:
# total cost = operational cost + risk penalty + overload penalty.
# ============================================================

def evaluate_thresholds(thresholds, data):
    low_threshold, high_threshold = sorted(thresholds)

    # Keep thresholds in valid range
    low_threshold = np.clip(low_threshold, 0.05, 0.90)
    high_threshold = np.clip(high_threshold, low_threshold + 0.05, 0.95)

    risks = data["risk_score_advanced_ensemble"].values

    auto_mask = risks <= low_threshold
    staff_mask = (risks > low_threshold) & (risks <= high_threshold)
    expert_mask = risks > high_threshold

    # Cost assumptions can be customized for the project report.
    auto_cost = 1.0
    staff_cost = 4.0
    expert_cost = 8.0

    # Penalty: high-risk cases should not be auto-processed.
    unsafe_auto_penalty = np.sum(risks[auto_mask] ** 2) * 25

    # Penalty: too many cases assigned to staff causes overload.
    staff_ratio = staff_mask.mean()
    overload_penalty = max(0, staff_ratio - 0.55) * 100

    operational_cost = (
        auto_mask.sum() * auto_cost +
        staff_mask.sum() * staff_cost +
        expert_mask.sum() * expert_cost
    )

    total_cost = operational_cost + unsafe_auto_penalty + overload_penalty

    return total_cost


def genetic_algorithm_optimize_thresholds(
    data,
    population_size=40,
    generations=60,
    mutation_rate=0.15,
    random_seed=42
):
    np.random.seed(random_seed)
    random.seed(random_seed)

    population = np.random.uniform(0.10, 0.90, size=(population_size, 2))

    history = []

    for generation in range(generations):
        fitness = np.array([evaluate_thresholds(individual, data) for individual in population])

        best_idx = fitness.argmin()
        best_solution = population[best_idx].copy()
        best_cost = fitness[best_idx]

        history.append({
            "generation": generation + 1,
            "best_cost": best_cost,
            "low_threshold": sorted(best_solution)[0],
            "high_threshold": sorted(best_solution)[1]
        })

        # Select top 50%
        selected_idx = fitness.argsort()[:population_size // 2]
        selected = population[selected_idx]

        children = []
        while len(children) < population_size:
            parent_1 = selected[np.random.randint(len(selected))]
            parent_2 = selected[np.random.randint(len(selected))]

            alpha = np.random.rand()
            child = alpha * parent_1 + (1 - alpha) * parent_2

            if np.random.rand() < mutation_rate:
                child += np.random.normal(0, 0.05, size=2)

            child = np.clip(child, 0.05, 0.95)
            children.append(child)

        population = np.array(children)

    history_df = pd.DataFrame(history)
    best_row = history_df.sort_values("best_cost").iloc[0].to_dict()

    return best_row, history_df


best_ga_solution, ga_history_df = genetic_algorithm_optimize_thresholds(decision_df)

optimized_low = best_ga_solution["low_threshold"]
optimized_high = best_ga_solution["high_threshold"]

def optimized_route_decision(score):
    if score <= optimized_low:
        return "AUTO_PROCESS"
    elif score <= optimized_high:
        return "ASSIGN_TO_STAFF"
    return "ESCALATE_TO_EXPERT"

decision_df["ga_optimized_decision"] = decision_df["risk_score_advanced_ensemble"].apply(
    optimized_route_decision
)

print("Genetic Algorithm Optimized Routing Thresholds")
print(f"Optimized AUTO_PROCESS threshold: <= {optimized_low:.3f}")
print(f"Optimized ASSIGN_TO_STAFF threshold: <= {optimized_high:.3f}")
print(f"Best objective cost: {best_ga_solution['best_cost']:.3f}")

display(decision_df[[
    "task_id",
    "risk_score_advanced_ensemble",
    "ga_optimized_decision"
]].head(20))

ga_history_path = DECISION_SCIENCE_DIR / f"genetic_algorithm_history_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.csv"
ga_decision_path = DECISION_SCIENCE_DIR / f"genetic_algorithm_optimized_decisions_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.csv"

ga_history_df.to_csv(ga_history_path, index=False)
decision_df[["task_id", "risk_score_advanced_ensemble", "ga_optimized_decision"]].to_csv(
    ga_decision_path,
    index=False
)

print("Saved GA history:", ga_history_path)
print("Saved GA optimized decisions:", ga_decision_path)


# ============================================================
# 22.5 MONTE CARLO WHAT-IF SIMULATION
# ============================================================
#
# This estimates operational impact under uncertain future demand.
# It answers questions such as:
# "What happens if incoming workload increases by 20%, 40%, or 60%?"
# ============================================================

def monte_carlo_workload_simulation(
    data,
    demand_growth=0.20,
    iterations=1000,
    random_seed=42
):
    np.random.seed(random_seed)

    base_cases = len(data)
    base_risk_mean = data["risk_score_advanced_ensemble"].mean()
    base_processing_mean = max(1.0, data["processing_time"].mean())
    base_processing_std = max(0.1, data["processing_time"].std())

    results = []

    for i in range(iterations):
        simulated_case_count = max(
            1,
            int(np.random.poisson(base_cases * (1 + demand_growth)))
        )

        simulated_risks = np.random.beta(
            a=max(0.5, base_risk_mean * 10),
            b=max(0.5, (1 - base_risk_mean) * 10),
            size=simulated_case_count
        )

        simulated_processing = np.random.normal(
            loc=base_processing_mean,
            scale=base_processing_std,
            size=simulated_case_count
        )
        simulated_processing = np.maximum(simulated_processing, 0.1)

        high_risk_count = np.sum(simulated_risks >= optimized_high)
        expected_total_processing = simulated_processing.sum()
        expected_expert_load = high_risk_count * simulated_processing.mean()

        results.append({
            "iteration": i + 1,
            "demand_growth": demand_growth,
            "simulated_case_count": simulated_case_count,
            "average_risk": simulated_risks.mean(),
            "high_risk_count": high_risk_count,
            "expected_total_processing_time": expected_total_processing,
            "expected_expert_load": expected_expert_load
        })

    return pd.DataFrame(results)


monte_carlo_summaries = []

for growth in [0.00, 0.20, 0.40, 0.60]:
    mc_df = monte_carlo_workload_simulation(
        decision_df,
        demand_growth=growth,
        iterations=1000,
        random_seed=42
    )

    monte_carlo_summaries.append({
        "scenario": f"{int(growth * 100)}% Demand Growth",
        "mean_case_count": mc_df["simulated_case_count"].mean(),
        "p95_case_count": mc_df["simulated_case_count"].quantile(0.95),
        "mean_high_risk_count": mc_df["high_risk_count"].mean(),
        "p95_high_risk_count": mc_df["high_risk_count"].quantile(0.95),
        "mean_total_processing_time": mc_df["expected_total_processing_time"].mean(),
        "p95_total_processing_time": mc_df["expected_total_processing_time"].quantile(0.95),
        "mean_expert_load": mc_df["expected_expert_load"].mean()
    })

monte_carlo_summary_df = pd.DataFrame(monte_carlo_summaries)

print("Monte Carlo What-If Simulation Summary")
display(monte_carlo_summary_df)

mc_path = DECISION_SCIENCE_DIR / f"monte_carlo_what_if_summary_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.csv"
monte_carlo_summary_df.to_csv(mc_path, index=False)
print("Saved Monte Carlo summary:", mc_path)


# ============================================================
# 22.6 DECISION SCIENCE REPORT
# ============================================================

decision_science_report = {
    "run_id": RUN_ID if "RUN_ID" in globals() else "manual",
    "created_at": datetime.now().isoformat(),
    "modules_added": {
        "MCDM": [
            "AHP criteria weighting",
            "Hybrid AHP-TOPSIS task prioritization"
        ],
        "Operations Research": [
            "Queue simulation using SimPy",
            "Scenario comparison for capacity planning"
        ],
        "Metaheuristic Optimization": [
            "Genetic Algorithm threshold optimization"
        ],
        "Simulation Modelling": [
            "Monte Carlo demand growth what-if simulation"
        ]
    },
    "ahp_consistency_ratio": float(ahp_cr),
    "ga_optimized_thresholds": {
        "auto_process_threshold": float(optimized_low),
        "assign_to_staff_threshold": float(optimized_high)
    },
    "output_files": {
        "ahp_topsis": str(topsis_path),
        "queue_simulation": str(queue_path),
        "ga_history": str(ga_history_path),
        "ga_decisions": str(ga_decision_path),
        "monte_carlo": str(mc_path)
    }
}

report_path = DECISION_SCIENCE_DIR / f"decision_science_report_{RUN_ID if 'RUN_ID' in globals() else 'manual'}.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(decision_science_report, f, indent=2)

print("Decision science extension completed successfully.")
print("Saved decision science report:", report_path)

# ===== Notebook cell 3 =====

# ============================================================
# 23. DECISION SCIENCE VISUALIZATIONS
# ============================================================

# AHP weight chart
plt.figure(figsize=(8, 5))
plt.bar(ahp_weights_df["criterion"], ahp_weights_df["ahp_weight"])
plt.title("AHP Criteria Weights")
plt.xlabel("Criteria")
plt.ylabel("Weight")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# TOPSIS top priority tasks
top_n = min(15, len(topsis_results))
plt.figure(figsize=(10, 5))
plt.bar(
    topsis_results.head(top_n)["task_id"].astype(str),
    topsis_results.head(top_n)["topsis_priority_score"]
)
plt.title("Top Priority Tasks by Hybrid AHP-TOPSIS")
plt.xlabel("Task ID")
plt.ylabel("TOPSIS Priority Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Queue scenario comparison
plt.figure(figsize=(10, 5))
plt.bar(queue_summary_df["scenario"], queue_summary_df["average_wait_time"])
plt.title("Queue Simulation: Average Waiting Time by Scenario")
plt.xlabel("Scenario")
plt.ylabel("Average Waiting Time")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Genetic Algorithm convergence
plt.figure(figsize=(9, 5))
plt.plot(ga_history_df["generation"], ga_history_df["best_cost"])
plt.title("Genetic Algorithm Convergence")
plt.xlabel("Generation")
plt.ylabel("Best Objective Cost")
plt.tight_layout()
plt.show()

# Monte Carlo demand growth
plt.figure(figsize=(9, 5))
plt.plot(
    monte_carlo_summary_df["scenario"],
    monte_carlo_summary_df["p95_total_processing_time"],
    marker="o"
)
plt.title("Monte Carlo What-If: P95 Total Processing Time")
plt.xlabel("Demand Growth Scenario")
plt.ylabel("P95 Total Processing Time")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# ===== Notebook cell 4 =====
 #============================================================
# 25.2 TRANSPORTATION OPTIMIZATION MODEL
# AI workload/resource allocation using linear programming
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

DECISION_OUTPUT_DIR = Path("mlops_outputs/decision_science")
DECISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Try to use existing decision outputs where available; otherwise use a reproducible academic demo dataset.
rng = np.random.default_rng(42)

sources = ["GPU_Cluster_A", "GPU_Cluster_B", "Cloud_Region_C"]
destinations = ["Fraud_AI_Service", "Risk_Dashboard", "Batch_Prediction", "Realtime_API"]

# Supply = available compute capacity units
supply = np.array([120, 100, 80], dtype=float)

# Demand = required AI workload units
# Total demand must not exceed total supply for a feasible transportation model.
demand = np.array([70, 65, 85, 60], dtype=float)

# Cost matrix can represent latency, cost, energy, or weighted operational burden.
cost_matrix = np.array([
    [8,  6, 10, 9],
    [9,  7,  4, 6],
    [5,  8,  7, 4]
], dtype=float)

cost_df = pd.DataFrame(cost_matrix, index=sources, columns=destinations)
print("Transportation cost/latency matrix:")
display(cost_df)

# Solve using scipy.optimize.linprog.
try:
    from scipy.optimize import linprog

    m, n = cost_matrix.shape
    c = cost_matrix.flatten()

    # Supply constraints: sum_j x_ij <= supply_i
    A_ub = []
    b_ub = []
    for i in range(m):
        row = np.zeros(m * n)
        for j in range(n):
            row[i * n + j] = 1
        A_ub.append(row)
        b_ub.append(supply[i])

    # Demand constraints: sum_i x_ij = demand_j
    A_eq = []
    b_eq = []
    for j in range(n):
        row = np.zeros(m * n)
        for i in range(m):
            row[i * n + j] = 1
        A_eq.append(row)
        b_eq.append(demand[j])

    result = linprog(
        c=c,
        A_ub=np.array(A_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=[(0, None)] * (m * n),
        method="highs"
    )

    if not result.success:
        raise RuntimeError(result.message)

    allocation = result.x.reshape(m, n)
    transportation_status = "Optimal"
    total_transport_cost = float(result.fun)

except Exception as exc:
    print("scipy linprog was unavailable or failed; using greedy fallback:", exc)
    allocation = np.zeros_like(cost_matrix)
    remaining_supply = supply.copy()
    remaining_demand = demand.copy()

    # Greedy least-cost fallback for demonstration purposes.
    cells = [(cost_matrix[i, j], i, j) for i in range(len(sources)) for j in range(len(destinations))]
    for _, i, j in sorted(cells):
        qty = min(remaining_supply[i], remaining_demand[j])
        allocation[i, j] = qty
        remaining_supply[i] -= qty
        remaining_demand[j] -= qty

    transportation_status = "Greedy feasible fallback"
    total_transport_cost = float((allocation * cost_matrix).sum())

allocation_df = pd.DataFrame(allocation, index=sources, columns=destinations)
transportation_summary = pd.DataFrame({
    "source": sources,
    "supply": supply,
    "allocated": allocation.sum(axis=1),
    "unused_capacity": supply - allocation.sum(axis=1)
})

demand_summary = pd.DataFrame({
    "destination": destinations,
    "demand": demand,
    "received": allocation.sum(axis=0),
    "unmet_demand": demand - allocation.sum(axis=0)
})

print(f"Transportation model status: {transportation_status}")
print(f"Minimum total transportation cost / latency score: {total_transport_cost:.2f}")

print("\nOptimal AI workload allocation:")
display(allocation_df)

print("\nSource capacity summary:")
display(transportation_summary)

print("\nDestination demand summary:")
display(demand_summary)

# Save results
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
transport_file = DECISION_OUTPUT_DIR / f"transportation_ai_workload_allocation_{timestamp}.csv"
allocation_df.to_csv(transport_file)
print(f"Saved transportation allocation to: {transport_file}")

# Visualization
plt.figure(figsize=(10, 5))
plt.imshow(allocation_df.values, aspect="auto")
plt.colorbar(label="Allocated Workload Units")
plt.xticks(range(len(destinations)), destinations, rotation=30, ha="right")
plt.yticks(range(len(sources)), sources)
plt.title("Transportation Optimization: AI Workload Allocation")
plt.xlabel("Demand Destinations")
plt.ylabel("Supply Sources")
plt.tight_layout()
plt.show()

# ===== Notebook cell 5 =====

# ============================================================
# 25.3 INVENTORY OPTIMIZATION MODEL
# EOQ + safety stock + reorder point for AI/cloud/GPU resources
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

DECISION_OUTPUT_DIR = Path("mlops_outputs/decision_science")
DECISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Inventory scenario: AI compute/GPU capacity units.
# Replace these values with actual operational data if available.
inventory_items = pd.DataFrame({
    "item": ["GPU_Hours", "Cloud_CPU_Blocks", "Model_API_Capacity"],
    "annual_demand_D": [18000, 24000, 30000],
    "ordering_cost_S": [450, 300, 250],
    "holding_cost_H": [12, 8, 6],
    "mean_daily_demand": [50, 70, 85],
    "std_daily_demand": [10, 15, 20],
    "lead_time_days_L": [5, 4, 3],
    "service_level_z": [1.65, 1.65, 1.65]  # approximately 95% service level
})

# EOQ calculation
inventory_items["EOQ_Q_star"] = np.sqrt(
    (2 * inventory_items["annual_demand_D"] * inventory_items["ordering_cost_S"])
    / inventory_items["holding_cost_H"]
)

# Total annual cost at EOQ
inventory_items["annual_ordering_cost"] = (
    inventory_items["annual_demand_D"] / inventory_items["EOQ_Q_star"]
) * inventory_items["ordering_cost_S"]

inventory_items["annual_holding_cost"] = (
    inventory_items["EOQ_Q_star"] / 2
) * inventory_items["holding_cost_H"]

inventory_items["minimum_total_inventory_cost"] = (
    inventory_items["annual_ordering_cost"] + inventory_items["annual_holding_cost"]
)

# Safety stock and reorder point for uncertain demand
inventory_items["safety_stock"] = (
    inventory_items["service_level_z"]
    * inventory_items["std_daily_demand"]
    * np.sqrt(inventory_items["lead_time_days_L"])
)

inventory_items["reorder_point_ROP"] = (
    inventory_items["mean_daily_demand"] * inventory_items["lead_time_days_L"]
    + inventory_items["safety_stock"]
)

# Round for reporting
inventory_results = inventory_items.copy()
for col in ["EOQ_Q_star", "annual_ordering_cost", "annual_holding_cost", "minimum_total_inventory_cost", "safety_stock", "reorder_point_ROP"]:
    inventory_results[col] = inventory_results[col].round(2)

print("Inventory optimization results:")
display(inventory_results)

# Save results
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
inventory_file = DECISION_OUTPUT_DIR / f"inventory_optimization_eoq_rop_{timestamp}.csv"
inventory_results.to_csv(inventory_file, index=False)
print(f"Saved inventory optimization results to: {inventory_file}")

# Visualization: EOQ by item
plt.figure(figsize=(9, 5))
plt.bar(inventory_results["item"], inventory_results["EOQ_Q_star"])
plt.title("Inventory Optimization: Economic Order Quantity by AI Resource")
plt.xlabel("Resource Item")
plt.ylabel("Optimal Order Quantity / Provisioning Batch")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()

# Visualization: reorder point by item
plt.figure(figsize=(9, 5))
plt.bar(inventory_results["item"], inventory_results["reorder_point_ROP"])
plt.title("Inventory Optimization: Reorder Point with Safety Stock")
plt.xlabel("Resource Item")
plt.ylabel("Reorder Point")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()

# ===== Notebook cell 6 =====

# ============================================================
# AI-DRIVEN PRESCRIPTIVE + RL + DECISION SCIENCE DASHBOARD
# JUPYTER + VOILA DASHBOARD
# ============================================================

# Run once if needed:
# !pip install voila ipywidgets plotly pandas numpy

# ============================================================
# IMPORTS
# ============================================================

import json
import os
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

import ipywidgets as widgets
from IPython.display import display



# ============================================================
# LOAD OUTPUT DATA + MLOPS METRICS
# ============================================================

from pathlib import Path
import json
import pandas as pd

# Base directory (current Jupyter notebook folder)
BASE_DIR = Path.cwd()

# Auto-load latest prediction file
predictions_dir = BASE_DIR / "mlops_outputs" / "predictions"
latest_prediction = max(
    predictions_dir.glob("advanced_ml_predictions_*.csv"),
    key=lambda p: p.stat().st_mtime
)

# Auto-load latest metrics file
reports_dir = BASE_DIR / "mlops_outputs" / "reports"
latest_metrics = max(
    reports_dir.glob("ml_metrics_*.json"),
    key=lambda p: p.stat().st_mtime
)

print("Prediction file path:", latest_prediction)
print("Metrics file path:", latest_metrics)

print("Prediction exists:", latest_prediction.exists())
print("Metrics exists:", latest_metrics.exists())

# Load prediction dataset
df = pd.read_csv(latest_prediction)

# Load metrics JSON
with open(latest_metrics, "r", encoding="utf-8") as f:
    metrics_data = json.load(f)

print("Dashboard dataset loaded successfully.")

display(df.head())

print("\nMetrics Preview:")
print(metrics_data)

# ============================================================
# LOAD LATEST DECISION SCIENCE OUTPUTS
# Automatic latest-file loading for MLOps traceability
# ============================================================

import glob

DECISION_SCIENCE_DIR = Path("mlops_outputs") / "decision_science"


def get_latest_file(pattern):
    files = glob.glob(str(pattern))
    if not files:
        return None
    return max(files, key=os.path.getctime)


LATEST_MONTE_CARLO_SUMMARY_FILE = get_latest_file(
    DECISION_SCIENCE_DIR / "monte_carlo_what_if_summary_*.csv"
)

LATEST_MONTE_CARLO_FULL_FILE = get_latest_file(
    DECISION_SCIENCE_DIR / "monte_carlo_what_if_simulation_*.csv"
)

LATEST_GA_HISTORY_FILE = get_latest_file(
    DECISION_SCIENCE_DIR / "genetic_algorithm_history_*.csv"
)

LATEST_GA_OPTIMIZED_FILE = get_latest_file(
    DECISION_SCIENCE_DIR / "genetic_algorithm_optimized_decisions_*.csv"
)

LATEST_DECISION_SCIENCE_REPORT_FILE = get_latest_file(
    DECISION_SCIENCE_DIR / "decision_science_report_*.json"
)


latest_mc_summary_df = (
    pd.read_csv(LATEST_MONTE_CARLO_SUMMARY_FILE)
    if LATEST_MONTE_CARLO_SUMMARY_FILE
    else pd.DataFrame()
)

latest_mc_full_df = (
    pd.read_csv(LATEST_MONTE_CARLO_FULL_FILE)
    if LATEST_MONTE_CARLO_FULL_FILE
    else pd.DataFrame()
)

latest_ga_history_df = (
    pd.read_csv(LATEST_GA_HISTORY_FILE)
    if LATEST_GA_HISTORY_FILE
    else pd.DataFrame()
)

latest_ga_optimized_df = (
    pd.read_csv(LATEST_GA_OPTIMIZED_FILE)
    if LATEST_GA_OPTIMIZED_FILE
    else pd.DataFrame()
)

if LATEST_DECISION_SCIENCE_REPORT_FILE:
    with open(LATEST_DECISION_SCIENCE_REPORT_FILE, "r", encoding="utf-8") as f:
        latest_decision_science_report = json.load(f)
else:
    latest_decision_science_report = {}


print("Dashboard dataset loaded successfully.")
print("Prediction file:", latest_prediction)
print("Metrics file:", latest_metrics)

display(df.head())

display(df.head())


# ============================================================
# PRESCRIPTIVE ANALYTICS MODULE
# ============================================================

def calculate_expected_improvement(row):
    risk = row["risk_score_advanced_ensemble"]

    if risk >= 0.75:
        return 0.25
    elif risk >= 0.65:
        return 0.18
    elif risk >= 0.50:
        return 0.10
    else:
        return 0.03


def assign_recommended_priority(row):
    risk = row["risk_score_advanced_ensemble"]

    if risk >= 0.75:
        return "CRITICAL"
    elif risk >= 0.65:
        return "HIGH"
    elif risk >= 0.35:
        return "MEDIUM"
    else:
        return "LOW"


def generate_prescriptive_action(row, df_reference):
    avg_waiting = df_reference["waiting_time"].mean()
    avg_load = df_reference["machine_total_load"].mean()
    avg_bottleneck = df_reference["machine_operation_count"].mean()

    if row["risk_score_advanced_ensemble"] >= 0.75:
        return "ESCALATE IMMEDIATELY AND REALLOCATE TASK"

    elif row["decision_advanced_ensemble"] == "ESCALATE_TO_EXPERT":
        return "ASSIGN SENIOR STAFF OR EXPERT REVIEW"

    elif row["waiting_time"] > avg_waiting:
        return "PRIORITIZE TASK TO REDUCE QUEUE DELAY"

    elif row["machine_total_load"] > avg_load:
        return "REDISTRIBUTE WORKLOAD TO LESS LOADED MACHINE"

    elif row["machine_operation_count"] > avg_bottleneck:
        return "CHECK MACHINE BOTTLENECK AND BALANCE OPERATIONS"

    elif row["decision_advanced_ensemble"] == "ASSIGN_TO_STAFF":
        return "ASSIGN TO AVAILABLE STAFF FOR MANUAL HANDLING"

    else:
        return "NORMAL OPERATION - AUTO PROCESS"


def recommend_best_machine(row, df_reference):
    machine_load_table = (
        df_reference.groupby("machine_id")["machine_total_load"]
        .mean()
        .reset_index()
        .sort_values("machine_total_load")
    )

    best_machine = machine_load_table.iloc[0]["machine_id"]

    if row["machine_total_load"] > df_reference["machine_total_load"].mean():
        return best_machine

    return row["machine_id"]


def calculate_prescriptive_confidence(row):
    risk = row["risk_score_advanced_ensemble"]

    if risk >= 0.75:
        return 0.90
    elif risk >= 0.65:
        return 0.80
    elif risk >= 0.35:
        return 0.70
    else:
        return 0.60


df["recommended_priority"] = df.apply(assign_recommended_priority, axis=1)

df["prescriptive_action"] = df.apply(
    lambda row: generate_prescriptive_action(row, df),
    axis=1
)

df["recommended_machine_id"] = df.apply(
    lambda row: recommend_best_machine(row, df),
    axis=1
)

df["expected_risk_reduction"] = df.apply(
    calculate_expected_improvement,
    axis=1
)

df["expected_risk_after_action"] = (
    df["risk_score_advanced_ensemble"]
    - df["expected_risk_reduction"]
).clip(0, 1)

df["prescriptive_confidence"] = df.apply(
    calculate_prescriptive_confidence,
    axis=1
)

print("Prescriptive analytics completed.")


# ============================================================
# AHP + TOPSIS MULTI-CRITERIA DECISION MAKING MODULE
# ============================================================

AHP_CRITERIA = [
    "risk_score_advanced_ensemble",
    "waiting_time",
    "machine_total_load",
    "machine_operation_count",
    "expected_risk_reduction"
]

AHP_CRITERIA_LABELS = {
    "risk_score_advanced_ensemble": "Risk Score",
    "waiting_time": "Waiting Time",
    "machine_total_load": "Machine Load",
    "machine_operation_count": "Bottleneck Count",
    "expected_risk_reduction": "Expected Risk Reduction"
}

# Pairwise matrix: higher values mean row criterion is more important than column criterion.
# This is suitable for HOD decision prioritization.
ahp_pairwise_matrix = np.array([
    [1,   3,   4,   5,   2],
    [1/3, 1,   2,   3,   1/2],
    [1/4, 1/2, 1,   2,   1/3],
    [1/5, 1/3, 1/2, 1,   1/4],
    [1/2, 2,   3,   4,   1]
], dtype=float)


def calculate_ahp_weights(pairwise_matrix):
    column_sum = pairwise_matrix.sum(axis=0)
    normalized_matrix = pairwise_matrix / column_sum
    weights = normalized_matrix.mean(axis=1)

    weighted_sum = pairwise_matrix @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = consistency_vector.mean()

    n = pairwise_matrix.shape[0]
    consistency_index = (lambda_max - n) / (n - 1)

    random_index_table = {
        1: 0.00,
        2: 0.00,
        3: 0.58,
        4: 0.90,
        5: 1.12,
        6: 1.24,
        7: 1.32,
        8: 1.41,
        9: 1.45,
        10: 1.49
    }

    random_index = random_index_table.get(n, 1.49)
    consistency_ratio = consistency_index / random_index if random_index != 0 else 0

    return weights, consistency_ratio


ahp_weights, ahp_consistency_ratio = calculate_ahp_weights(ahp_pairwise_matrix)

ahp_weights_df = pd.DataFrame({
    "Criterion": [AHP_CRITERIA_LABELS[c] for c in AHP_CRITERIA],
    "Weight": ahp_weights
}).sort_values("Weight", ascending=False)


def minmax_normalize(series):
    min_val = series.min()
    max_val = series.max()

    if max_val == min_val:
        return pd.Series(np.ones(len(series)), index=series.index)

    return (series - min_val) / (max_val - min_val)


# AHP priority score
for col in AHP_CRITERIA:
    df[f"norm_{col}"] = minmax_normalize(df[col])

df["ahp_priority_score"] = 0

for col, weight in zip(AHP_CRITERIA, ahp_weights):
    df["ahp_priority_score"] += df[f"norm_{col}"] * weight

df["ahp_rank"] = df["ahp_priority_score"].rank(ascending=False, method="dense").astype(int)


# TOPSIS ranking
def calculate_topsis(data, criteria, weights, benefit_criteria):
    matrix = data[criteria].astype(float).values

    denominator = np.sqrt((matrix ** 2).sum(axis=0))
    denominator[denominator == 0] = 1

    normalized = matrix / denominator
    weighted = normalized * weights

    ideal_best = []
    ideal_worst = []

    for i, criterion in enumerate(criteria):
        if criterion in benefit_criteria:
            ideal_best.append(weighted[:, i].max())
            ideal_worst.append(weighted[:, i].min())
        else:
            ideal_best.append(weighted[:, i].min())
            ideal_worst.append(weighted[:, i].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    distance_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    distance_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

    score = distance_worst / (distance_best + distance_worst + 1e-9)
    return score


benefit_criteria = ["expected_risk_reduction"]

df["topsis_score"] = calculate_topsis(
    df,
    AHP_CRITERIA,
    ahp_weights,
    benefit_criteria
)

df["topsis_rank"] = df["topsis_score"].rank(ascending=False, method="dense").astype(int)

df["mcdm_final_score"] = (
    df["ahp_priority_score"] * 0.50
    + df["topsis_score"] * 0.50
)

df["mcdm_rank"] = df["mcdm_final_score"].rank(ascending=False, method="dense").astype(int)

df["mcdm_recommended_decision"] = np.where(
    df["mcdm_rank"] <= max(5, int(len(df) * 0.05)),
    "HOD IMMEDIATE REVIEW",
    np.where(
        df["mcdm_rank"] <= max(15, int(len(df) * 0.15)),
        "PRIORITIZE TODAY",
        np.where(
            df["mcdm_final_score"] >= df["mcdm_final_score"].quantile(0.60),
            "ASSIGN TO SENIOR STAFF",
            "NORMAL QUEUE"
        )
    )
)

print("AHP + TOPSIS MCDM completed.")
print("AHP consistency ratio:", round(ahp_consistency_ratio, 4))


# ============================================================
# QUEUE SIMULATION MODULE
# ============================================================

def run_queue_simulation(
    df_reference,
    number_of_staff=8,
    simulation_hours=8,
    arrival_rate_per_hour=None,
    service_time_mean=None,
    service_time_std=None,
    random_seed=42
):
    np.random.seed(random_seed)

    if arrival_rate_per_hour is None:
        arrival_rate_per_hour = max(1, len(df_reference) / simulation_hours)

    if service_time_mean is None:
        service_time_mean = max(1, df_reference["processing_time"].mean())

    if service_time_std is None:
        service_time_std = max(0.5, df_reference["processing_time"].std())

    expected_arrivals = int(arrival_rate_per_hour * simulation_hours)

    arrivals = np.cumsum(
        np.random.exponential(
            scale=1 / arrival_rate_per_hour,
            size=expected_arrivals
        )
    )

    arrivals = arrivals[arrivals <= simulation_hours]

    staff_available_time = np.zeros(number_of_staff)

    records = []

    for idx, arrival_time in enumerate(arrivals):
        service_time = max(
            0.05,
            np.random.normal(service_time_mean, service_time_std)
        )

        staff_id = int(np.argmin(staff_available_time))
        start_time = max(arrival_time, staff_available_time[staff_id])
        waiting_time = start_time - arrival_time
        end_time = start_time + service_time

        staff_available_time[staff_id] = end_time

        records.append({
            "sim_task_id": idx + 1,
            "arrival_time": arrival_time,
            "assigned_staff": f"Staff_{staff_id + 1}",
            "service_time": service_time,
            "start_time": start_time,
            "waiting_time": waiting_time,
            "end_time": end_time
        })

    simulation_df = pd.DataFrame(records)

    if simulation_df.empty:
        return simulation_df, {
            "simulated_tasks": 0,
            "average_waiting_time": 0,
            "average_service_time": 0,
            "max_waiting_time": 0,
            "estimated_staff_utilization": 0,
            "sla_breach_probability": 0
        }

    total_service_time = simulation_df["service_time"].sum()
    utilization = total_service_time / (number_of_staff * simulation_hours)

    summary = {
        "simulated_tasks": len(simulation_df),
        "average_waiting_time": simulation_df["waiting_time"].mean(),
        "average_service_time": simulation_df["service_time"].mean(),
        "max_waiting_time": simulation_df["waiting_time"].max(),
        "estimated_staff_utilization": min(utilization, 1.0),
        "sla_breach_probability": (simulation_df["waiting_time"] > 1).mean()
    }

    return simulation_df, summary


queue_simulation_df, queue_summary = run_queue_simulation(df)

queue_summary_df = pd.DataFrame({
    "Queue Simulation KPI": list(queue_summary.keys()),
    "Value": list(queue_summary.values())
})

print("Queue simulation completed.")


# ============================================================
# GENETIC ALGORITHM OPTIMIZATION MODULE
# ============================================================

def run_genetic_algorithm_staff_optimization(
    df_reference,
    staff_min=2,
    staff_max=30,
    population_size=30,
    generations=40,
    target_sla_risk=0.10,
    random_seed=42
):
    np.random.seed(random_seed)

    incoming_tasks = len(df_reference)
    avg_processing_time = max(1, df_reference["processing_time"].mean())

    # Assume 8 operation hours per day.
    def fitness(staff_count):
        daily_capacity = staff_count * (8 / avg_processing_time)
        backlog = max(0, incoming_tasks - daily_capacity)
        sla_risk = backlog / max(1, incoming_tasks)

        staff_cost = staff_count * 100
        sla_penalty = max(0, sla_risk - target_sla_risk) * 10000
        backlog_penalty = backlog * 20

        return staff_cost + sla_penalty + backlog_penalty

    population = np.random.randint(staff_min, staff_max + 1, size=population_size)

    history = []

    for generation in range(generations):
        scores = np.array([fitness(x) for x in population])

        best_index = scores.argmin()
        best_staff = int(population[best_index])
        best_score = float(scores[best_index])

        history.append({
            "generation": generation + 1,
            "best_staff_count": best_staff,
            "best_fitness_score": best_score,
            "average_fitness_score": float(scores.mean())
        })

        parent_count = max(4, population_size // 3)
        parents = population[scores.argsort()[:parent_count]]

        children = []

        while len(children) < population_size - len(parents):
            p1, p2 = np.random.choice(parents, 2)
            child = int(round((p1 + p2) / 2))

            if np.random.rand() < 0.30:
                child += np.random.choice([-2, -1, 1, 2])

            child = int(np.clip(child, staff_min, staff_max))
            children.append(child)

        population = np.concatenate([parents, np.array(children)])

    history_df = pd.DataFrame(history)
    best_row = history_df.sort_values("best_fitness_score").iloc[0]

    best_staff_count = int(best_row["best_staff_count"])

    optimized_df = df_reference.copy()
    optimized_df["ga_recommended_staff_count"] = best_staff_count
    optimized_df["ga_optimization_status"] = np.where(
        optimized_df["mcdm_rank"] <= max(10, int(len(optimized_df) * 0.10)),
        "PRIORITIZE WITH OPTIMIZED STAFFING",
        "NORMAL OPTIMIZED FLOW"
    )

    return history_df, optimized_df, best_staff_count


ga_history_df, ga_optimized_decisions_df, GA_RECOMMENDED_STAFF = run_genetic_algorithm_staff_optimization(df)

# Save outputs for MLOps tracking.
decision_science_dir = Path("mlops_outputs") / "decision_science"
decision_science_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

ga_history_path = decision_science_dir / f"genetic_algorithm_history_{timestamp}.csv"
ga_decisions_path = decision_science_dir / f"genetic_algorithm_optimized_decisions_{timestamp}.csv"

ga_history_df.to_csv(ga_history_path, index=False)
ga_optimized_decisions_df.to_csv(ga_decisions_path, index=False)

print("Genetic Algorithm optimization completed.")
print("Saved GA history:", ga_history_path)
print("Saved GA optimized decisions:", ga_decisions_path)


# ============================================================
# MONTE CARLO WHAT-IF SIMULATION MODULE
# ============================================================

def run_monte_carlo_simulation(
    df_reference,
    runs=1000,
    demand_growth_mean=0.20,
    demand_growth_std=0.10,
    staff_count=None,
    random_seed=42
):
    np.random.seed(random_seed)

    if staff_count is None:
        staff_count = GA_RECOMMENDED_STAFF

    base_tasks = len(df_reference)
    avg_processing_time = max(1, df_reference["processing_time"].mean())

    records = []

    for run in range(1, runs + 1):
        demand_growth = np.random.normal(demand_growth_mean, demand_growth_std)
        demand_growth = max(-0.30, demand_growth)

        simulated_tasks = int(base_tasks * (1 + demand_growth))
        daily_capacity = staff_count * (8 / avg_processing_time)

        backlog = max(0, simulated_tasks - daily_capacity)
        sla_breach_probability = backlog / max(1, simulated_tasks)

        average_risk = np.clip(
            np.random.normal(
                df_reference["risk_score_advanced_ensemble"].mean(),
                df_reference["risk_score_advanced_ensemble"].std()
            ),
            0,
            1
        )

        expected_processing_cost = (
            simulated_tasks * avg_processing_time
            + backlog * 2
            + sla_breach_probability * 100
        )

        records.append({
            "run": run,
            "demand_growth": demand_growth,
            "simulated_tasks": simulated_tasks,
            "staff_count": staff_count,
            "daily_capacity": daily_capacity,
            "backlog": backlog,
            "sla_breach_probability": sla_breach_probability,
            "average_risk": average_risk,
            "expected_processing_cost": expected_processing_cost
        })

    simulation_df = pd.DataFrame(records)

    summary = pd.DataFrame({
        "Metric": [
            "Average Simulated Tasks",
            "Average Backlog",
            "P95 Backlog",
            "Average SLA Breach Probability",
            "P95 SLA Breach Probability",
            "Average Risk",
            "Average Expected Processing Cost"
        ],
        "Value": [
            simulation_df["simulated_tasks"].mean(),
            simulation_df["backlog"].mean(),
            simulation_df["backlog"].quantile(0.95),
            simulation_df["sla_breach_probability"].mean(),
            simulation_df["sla_breach_probability"].quantile(0.95),
            simulation_df["average_risk"].mean(),
            simulation_df["expected_processing_cost"].mean()
        ]
    })

    return simulation_df, summary


monte_carlo_df, monte_carlo_summary_df = run_monte_carlo_simulation(df)

monte_carlo_path = decision_science_dir / f"monte_carlo_what_if_simulation_{timestamp}.csv"
monte_carlo_summary_path = decision_science_dir / f"monte_carlo_what_if_summary_{timestamp}.csv"

monte_carlo_df.to_csv(monte_carlo_path, index=False)
monte_carlo_summary_df.to_csv(monte_carlo_summary_path, index=False)

print("Monte Carlo What-If Simulation completed.")
print("Saved Monte Carlo simulation:", monte_carlo_path)
print("Saved Monte Carlo summary:", monte_carlo_summary_path)


# ============================================================
# SAVE DECISION SCIENCE JSON REPORT
# Consolidated report for AHP/TOPSIS, Queue Simulation,
# Genetic Algorithm, and Monte Carlo what-if simulation.
# ============================================================

decision_science_report_path = (
    decision_science_dir / f"decision_science_report_{timestamp}.json"
)

decision_science_report = {
    "run_timestamp": timestamp,
    "source_prediction_file": str(latest_prediction),
    "source_metrics_file": str(latest_metrics),
    "ahp_consistency_ratio": round(float(ahp_consistency_ratio), 4),
    "ahp_weights": ahp_weights_df.to_dict(orient="records"),
    "queue_simulation_summary": queue_summary,
    "ga_recommended_staff_count": int(GA_RECOMMENDED_STAFF),
    "monte_carlo_summary": monte_carlo_summary_df.to_dict(orient="records"),
    "output_files": {
        "ga_history_file": str(ga_history_path),
        "ga_optimized_decisions_file": str(ga_decisions_path),
        "monte_carlo_simulation_file": str(monte_carlo_path),
        "monte_carlo_summary_file": str(monte_carlo_summary_path),
        "decision_science_report_file": str(decision_science_report_path)
    }
}

with open(decision_science_report_path, "w", encoding="utf-8") as f:
    json.dump(decision_science_report, f, indent=4)

print("Decision science extension completed successfully.")
print("Saved decision science report:", decision_science_report_path)

display(monte_carlo_summary_df)


# ============================================================
# REINFORCEMENT LEARNING MODULE
# ============================================================

import random

RL_ACTIONS = {
    0: "AUTO_PROCESS",
    1: "ASSIGN_TO_STAFF",
    2: "ESCALATE_TO_EXPERT",
    3: "REALLOCATE_MACHINE",
    4: "PRIORITIZE_TASK"
}

NUM_RL_ACTIONS = len(RL_ACTIONS)

ALPHA = 0.10
GAMMA = 0.90
EPSILON = 0.20

q_table = {}


def get_rl_state(row):
    waiting_bin = int(row["waiting_time"] // 5)
    load_bin = int(row["machine_total_load"] // 20)
    risk_bin = int(row["risk_score_advanced_ensemble"] * 10)
    bottleneck_bin = int(row["machine_operation_count"] // 5)

    return (
        waiting_bin,
        load_bin,
        risk_bin,
        bottleneck_bin
    )


def calculate_rl_reward(row, action):
    reward = 0

    risk = row["risk_score_advanced_ensemble"]
    waiting = row["waiting_time"]
    load = row["machine_total_load"]

    reward += (1 - risk) * 10
    reward -= waiting * 0.10
    reward -= load * 0.05

    if action == 0 and risk < 0.35:
        reward += 5

    if action == 1 and 0.35 <= risk < 0.65:
        reward += 5

    if action == 2 and risk >= 0.65:
        reward += 8

    if action == 3 and load > df["machine_total_load"].mean():
        reward += 6

    if action == 4 and waiting > df["waiting_time"].mean():
        reward += 6

    if action == 0 and risk >= 0.65:
        reward -= 8

    if action == 2 and risk < 0.35:
        reward -= 5

    return reward


def choose_rl_action(state):
    if random.uniform(0, 1) < EPSILON:
        return random.randint(0, NUM_RL_ACTIONS - 1)

    if state not in q_table:
        q_table[state] = np.zeros(NUM_RL_ACTIONS)

    return int(np.argmax(q_table[state]))


def update_q_table(state, action, reward, next_state):
    if state not in q_table:
        q_table[state] = np.zeros(NUM_RL_ACTIONS)

    if next_state not in q_table:
        q_table[next_state] = np.zeros(NUM_RL_ACTIONS)

    old_value = q_table[state][action]
    future_reward = np.max(q_table[next_state])

    new_value = old_value + ALPHA * (
        reward + GAMMA * future_reward - old_value
    )

    q_table[state][action] = new_value


def apply_reinforcement_learning(df):
    out = df.copy().reset_index(drop=True)

    rl_actions = []
    rl_rewards = []

    for idx in range(len(out)):
        current_row = out.iloc[idx]

        if idx < len(out) - 1:
            next_row = out.iloc[idx + 1]
        else:
            next_row = current_row

        state = get_rl_state(current_row)
        next_state = get_rl_state(next_row)

        action = choose_rl_action(state)
        reward = calculate_rl_reward(current_row, action)

        update_q_table(
            state,
            action,
            reward,
            next_state
        )

        rl_actions.append(RL_ACTIONS[action])
        rl_rewards.append(reward)

    out["rl_recommended_action"] = rl_actions
    out["rl_reward"] = rl_rewards

    out["rl_policy_confidence"] = out["rl_reward"].apply(
        lambda r:
        0.90 if r >= 8 else
        0.80 if r >= 5 else
        0.70 if r >= 2 else
        0.60
    )

    return out


df = apply_reinforcement_learning(df)

print("Reinforcement Learning analytics completed.")


# ============================================================
# HUMAN-IN-THE-LOOP FEEDBACK MODULE
# ============================================================

human_feedback_log = []

feedback_task_dropdown = widgets.Dropdown(
    options=df["task_id"].astype(str).tolist(),
    description="Task ID:",
    layout=widgets.Layout(width="450px")
)

feedback_decision_dropdown = widgets.Dropdown(
    options=[
        "APPROVE_AI_RECOMMENDATION",
        "REASSIGN_TASK",
        "ESCALATE_TO_HOD",
        "ESCALATE_TO_EXPERT",
        "DOWNGRADE_PRIORITY",
        "REJECT_AI_RECOMMENDATION"
    ],
    description="HOD Decision:",
    layout=widgets.Layout(width="450px")
)

feedback_reason_text = widgets.Textarea(
    value="",
    placeholder="Example: Staff overloaded, urgent customer impact, AI recommendation incorrect...",
    description="Reason:",
    layout=widgets.Layout(width="700px", height="90px")
)

feedback_submit_button = widgets.Button(
    description="Submit Human Feedback",
    button_style="success"
)

feedback_output = widgets.Output()


def save_human_feedback(_):
    selected_task_id = feedback_task_dropdown.value
    selected_row = df[df["task_id"].astype(str) == str(selected_task_id)].iloc[0]

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "task_id": selected_task_id,
        "ai_decision": selected_row["decision_advanced_ensemble"],
        "prescriptive_action": selected_row["prescriptive_action"],
        "rl_recommended_action": selected_row["rl_recommended_action"],
        "hod_decision": feedback_decision_dropdown.value,
        "feedback_reason": feedback_reason_text.value
    }

    human_feedback_log.append(record)

    feedback_dir = Path("mlops_outputs") / "human_feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    feedback_path = feedback_dir / "hod_human_feedback_log.csv"

    pd.DataFrame(human_feedback_log).to_csv(feedback_path, index=False)

    with feedback_output:
        feedback_output.clear_output()
        print("Human feedback saved.")
        print("Saved feedback path:", feedback_path)
        display(pd.DataFrame(human_feedback_log).tail(10))


feedback_submit_button.on_click(save_human_feedback)


# ============================================================
# EXECUTIVE KPI CALCULATIONS
# ============================================================

TOTAL_TASKS = len(df)

AVG_RISK = round(
    df["risk_score_advanced_ensemble"].mean(),
    3
)

HIGH_RISK_TASKS = (
    df["risk_score_advanced_ensemble"] > 0.65
).sum()

AUTOMATION_RATE = round(
    (df["decision_advanced_ensemble"] == "AUTO_PROCESS").mean() * 100,
    2
)

ESCALATION_RATE = round(
    (df["decision_advanced_ensemble"] == "ESCALATE_TO_EXPERT").mean() * 100,
    2
)

AVG_WAITING_TIME = round(
    df["waiting_time"].mean(),
    2
)

AVG_PROCESSING_TIME = round(
    df["processing_time"].mean(),
    2
)

THROUGHPUT = round(
    TOTAL_TASKS / max(df["end"]),
    2
)

MODEL_MAE = round(
    metrics_data["automl_metrics"]["mae"],
    4
)

MODEL_RMSE = round(
    metrics_data["automl_metrics"]["rmse"],
    4
)

MODEL_R2 = round(
    metrics_data["automl_metrics"]["r2"],
    4
)

CRITICAL_ACTIONS = (
    df["recommended_priority"] == "CRITICAL"
).sum()

HIGH_PRIORITY_ACTIONS = (
    df["recommended_priority"].isin(["CRITICAL", "HIGH"])
).sum()

AVG_EXPECTED_RISK_REDUCTION = round(
    df["expected_risk_reduction"].mean(),
    3
)

AVG_RISK_AFTER_ACTION = round(
    df["expected_risk_after_action"].mean(),
    3
)

RL_AVG_REWARD = round(
    df["rl_reward"].mean(),
    2
)

RL_OPTIMIZATION_GAIN = round(
    df["expected_risk_reduction"].mean() * 100,
    2
)

RL_HIGH_CONFIDENCE_ACTIONS = (
    df["rl_policy_confidence"] >= 0.80
).sum()

RL_ESCALATION_ACTIONS = (
    df["rl_recommended_action"] == "ESCALATE_TO_EXPERT"
).sum()

MCDM_TOP_PRIORITY_TASKS = (
    df["mcdm_recommended_decision"].isin(["HOD IMMEDIATE REVIEW", "PRIORITIZE TODAY"])
).sum()

QUEUE_AVG_WAIT = round(queue_summary["average_waiting_time"], 2)

QUEUE_SLA_RISK = round(queue_summary["sla_breach_probability"] * 100, 2)

MC_AVG_BACKLOG = round(
    monte_carlo_summary_df.loc[
        monte_carlo_summary_df["Metric"] == "Average Backlog",
        "Value"
    ].iloc[0],
    2
)

MC_AVG_SLA_RISK = round(
    monte_carlo_summary_df.loc[
        monte_carlo_summary_df["Metric"] == "Average SLA Breach Probability",
        "Value"
    ].iloc[0] * 100,
    2
)


# ============================================================
# KPI CARD FUNCTION
# ============================================================

def create_kpi_card(title, value, color):
    return widgets.HTML(
        value=f"""
        <div style="
            background-color:{color};
            padding:20px;
            border-radius:15px;
            text-align:center;
            color:white;
            box-shadow:2px 2px 10px rgba(0,0,0,0.2);
            margin:10px;
            min-width:180px;
        ">
            <h3>{title}</h3>
            <h1>{value}</h1>
        </div>
        """
    )


# ============================================================
# KPI CARDS
# ============================================================

kpi1 = create_kpi_card("Total Tasks", TOTAL_TASKS, "#1f77b4")
kpi2 = create_kpi_card("Average Risk Score", AVG_RISK, "#ff7f0e")
kpi3 = create_kpi_card("High Risk Tasks", HIGH_RISK_TASKS, "#d62728")
kpi4 = create_kpi_card("Automation Rate %", AUTOMATION_RATE, "#2ca02c")

kpi5 = create_kpi_card("Escalation Rate %", ESCALATION_RATE, "#9467bd")
kpi6 = create_kpi_card("Average Waiting Time", AVG_WAITING_TIME, "#8c564b")
kpi7 = create_kpi_card("Average Processing Time", AVG_PROCESSING_TIME, "#17becf")
kpi8 = create_kpi_card("Throughput", THROUGHPUT, "#bcbd22")

kpi9 = create_kpi_card("Model MAE", MODEL_MAE, "#e377c2")
kpi10 = create_kpi_card("Model RMSE", MODEL_RMSE, "#7f7f7f")
kpi11 = create_kpi_card("Model R²", MODEL_R2, "#bcbd22")

kpi12 = create_kpi_card("Critical Actions", CRITICAL_ACTIONS, "#b22222")
kpi13 = create_kpi_card("High Priority Actions", HIGH_PRIORITY_ACTIONS, "#ff4500")
kpi14 = create_kpi_card("Avg Risk Reduction", AVG_EXPECTED_RISK_REDUCTION, "#228b22")
kpi15 = create_kpi_card("Risk After Action", AVG_RISK_AFTER_ACTION, "#4682b4")

kpi16 = create_kpi_card("RL Avg Reward", RL_AVG_REWARD, "#483d8b")
kpi17 = create_kpi_card("RL Optimization Gain %", RL_OPTIMIZATION_GAIN, "#006400")
kpi18 = create_kpi_card("RL High Confidence", RL_HIGH_CONFIDENCE_ACTIONS, "#8b0000")
kpi19 = create_kpi_card("RL Escalation Actions", RL_ESCALATION_ACTIONS, "#ff8c00")

kpi20 = create_kpi_card("MCDM Priority Tasks", MCDM_TOP_PRIORITY_TASKS, "#005f73")
kpi21 = create_kpi_card("Queue Avg Wait", QUEUE_AVG_WAIT, "#0a9396")
kpi22 = create_kpi_card("Queue SLA Risk %", QUEUE_SLA_RISK, "#ae2012")
kpi23 = create_kpi_card("GA Staff Need", GA_RECOMMENDED_STAFF, "#6a4c93")
kpi24 = create_kpi_card("MC Avg Backlog", MC_AVG_BACKLOG, "#ca6702")
kpi25 = create_kpi_card("MC SLA Risk %", MC_AVG_SLA_RISK, "#bb3e03")

kpi_row1 = widgets.HBox([kpi1, kpi2, kpi3, kpi4])
kpi_row2 = widgets.HBox([kpi5, kpi6, kpi7, kpi8])
kpi_row3 = widgets.HBox([kpi9, kpi10, kpi11])
kpi_row4 = widgets.HBox([kpi12, kpi13, kpi14, kpi15])
kpi_row5 = widgets.HBox([kpi16, kpi17, kpi18, kpi19])
kpi_row6 = widgets.HBox([kpi20, kpi21, kpi22, kpi23])
kpi_row7 = widgets.HBox([kpi24, kpi25])


# ============================================================
# KPI TABLE
# ============================================================

kpi_table = pd.DataFrame({
    "KPI": [
        "Total Tasks",
        "Average Risk Score",
        "High Risk Tasks",
        "Automation Rate %",
        "Escalation Rate %",
        "Average Waiting Time",
        "Average Processing Time",
        "Throughput",
        "Model MAE",
        "Model RMSE",
        "Model R²",
        "Critical Actions",
        "High Priority Actions",
        "Average Risk Reduction",
        "Risk After Action",
        "RL Average Reward",
        "RL Optimization Gain %",
        "RL High Confidence Actions",
        "RL Escalation Actions",
        "MCDM Priority Tasks",
        "AHP Consistency Ratio",
        "Queue Average Waiting Time",
        "Queue SLA Risk %",
        "GA Recommended Staff",
        "Monte Carlo Average Backlog",
        "Monte Carlo Average SLA Risk %"
    ],
    "Value": [
        TOTAL_TASKS,
        AVG_RISK,
        HIGH_RISK_TASKS,
        AUTOMATION_RATE,
        ESCALATION_RATE,
        AVG_WAITING_TIME,
        AVG_PROCESSING_TIME,
        THROUGHPUT,
        MODEL_MAE,
        MODEL_RMSE,
        MODEL_R2,
        CRITICAL_ACTIONS,
        HIGH_PRIORITY_ACTIONS,
        AVG_EXPECTED_RISK_REDUCTION,
        AVG_RISK_AFTER_ACTION,
        RL_AVG_REWARD,
        RL_OPTIMIZATION_GAIN,
        RL_HIGH_CONFIDENCE_ACTIONS,
        RL_ESCALATION_ACTIONS,
        MCDM_TOP_PRIORITY_TASKS,
        round(ahp_consistency_ratio, 4),
        QUEUE_AVG_WAIT,
        QUEUE_SLA_RISK,
        GA_RECOMMENDED_STAFF,
        MC_AVG_BACKLOG,
        MC_AVG_SLA_RISK
    ]
})

kpi_table_output = widgets.Output()

with kpi_table_output:
    display(kpi_table)


# ============================================================
# RISK DISTRIBUTION
# ============================================================

risk_dist = (
    df["decision_advanced_ensemble"]
    .value_counts()
    .reset_index()
)

risk_dist.columns = ["Decision", "Count"]

fig_risk_dist = px.pie(
    risk_dist,
    names="Decision",
    values="Count",
    title="Risk Decision Distribution"
)


# ============================================================
# PRESCRIPTIVE ACTION DISTRIBUTION
# ============================================================

prescriptive_action_dist = (
    df["prescriptive_action"]
    .value_counts()
    .reset_index()
)

prescriptive_action_dist.columns = [
    "Prescriptive Action",
    "Count"
]

fig_prescriptive_actions = px.bar(
    prescriptive_action_dist,
    x="Prescriptive Action",
    y="Count",
    title="Prescriptive Action Distribution"
)


# ============================================================
# MCDM CHARTS + TABLES
# ============================================================

fig_ahp_weights = px.bar(
    ahp_weights_df,
    x="Criterion",
    y="Weight",
    title="AHP Criteria Weights for HOD Prioritization"
)

top_mcdm_tasks = df.sort_values("mcdm_rank").head(20)

fig_mcdm_score = px.bar(
    top_mcdm_tasks,
    x="task_id",
    y="mcdm_final_score",
    color="mcdm_recommended_decision",
    title="Top MCDM Ranked Tasks using AHP + TOPSIS"
)

mcdm_output_table = widgets.Output()
with mcdm_output_table:
    display(
        top_mcdm_tasks[[
            "task_id",
            "job_id",
            "machine_id",
            "risk_score_advanced_ensemble",
            "waiting_time",
            "machine_total_load",
            "ahp_priority_score",
            "topsis_score",
            "mcdm_final_score",
            "mcdm_rank",
            "mcdm_recommended_decision"
        ]]
    )

ahp_weights_output = widgets.Output()
with ahp_weights_output:
    display(ahp_weights_df)
    print("AHP Consistency Ratio:", round(ahp_consistency_ratio, 4))


# ============================================================
# QUEUE SIMULATION CHARTS + TABLES
# ============================================================

fig_queue_wait = px.line(
    queue_simulation_df,
    x="sim_task_id",
    y="waiting_time",
    title="Queue Simulation: Waiting Time by Simulated Task"
)

fig_queue_staff = px.bar(
    queue_simulation_df.groupby("assigned_staff")["service_time"].sum().reset_index(),
    x="assigned_staff",
    y="service_time",
    title="Queue Simulation: Staff Utilization by Service Time"
)

queue_summary_output = widgets.Output()
with queue_summary_output:
    display(queue_summary_df)


# ============================================================
# GENETIC ALGORITHM CHARTS + TABLES
# ============================================================

fig_ga_history = px.line(
    ga_history_df,
    x="generation",
    y=["best_fitness_score", "average_fitness_score"],
    title="Genetic Algorithm Optimization History"
)

fig_ga_staff = px.line(
    ga_history_df,
    x="generation",
    y="best_staff_count",
    title="GA Recommended Staff Count Across Generations"
)

ga_output = widgets.Output()
with ga_output:
    print("GA Recommended Staff Count:", GA_RECOMMENDED_STAFF)
    print("Saved GA history:", ga_history_path)
    print("Saved GA optimized decisions:", ga_decisions_path)
    display(ga_history_df.tail(10))


# ============================================================
# MONTE CARLO CHARTS + TABLES
# ============================================================

fig_mc_backlog = px.histogram(
    monte_carlo_df,
    x="backlog",
    nbins=30,
    title="Monte Carlo Simulation: Backlog Distribution"
)

fig_mc_sla = px.histogram(
    monte_carlo_df,
    x="sla_breach_probability",
    nbins=30,
    title="Monte Carlo Simulation: SLA Breach Probability Distribution"
)

fig_mc_risk_cost = px.scatter(
    monte_carlo_df,
    x="average_risk",
    y="expected_processing_cost",
    color="sla_breach_probability",
    title="Monte Carlo What-If: Risk vs Expected Processing Cost"
)

mc_summary_output = widgets.Output()
with mc_summary_output:
    display(monte_carlo_summary_df)
    print("Saved Monte Carlo simulation:", monte_carlo_path)
    print("Saved Monte Carlo summary:", monte_carlo_summary_path)


# ============================================================
# REINFORCEMENT LEARNING CHARTS
# ============================================================

rl_action_dist = (
    df["rl_recommended_action"]
    .value_counts()
    .reset_index()
)

rl_action_dist.columns = [
    "RL Action",
    "Count"
]

fig_rl_actions = px.bar(
    rl_action_dist,
    x="RL Action",
    y="Count",
    title="Reinforcement Learning Action Distribution"
)

fig_rl_reward_trend = px.line(
    df.reset_index(),
    x="index",
    y="rl_reward",
    title="RL Reward Trend Across Tasks"
)

fig_rl_confidence = px.histogram(
    df,
    x="rl_policy_confidence",
    nbins=10,
    title="RL Policy Confidence Distribution"
)


# ============================================================
# MACHINE WORKLOAD
# ============================================================

machine_load = (
    df.groupby("machine_id")["machine_total_load"]
    .mean()
    .reset_index()
)

fig_machine_load = px.bar(
    machine_load,
    x="machine_id",
    y="machine_total_load",
    title="Machine Workload Distribution"
)


# ============================================================
# BOTTLENECK ANALYSIS
# ============================================================

bottleneck = (
    df.groupby("machine_id")["waiting_time"]
    .mean()
    .reset_index()
)

fig_bottleneck = px.bar(
    bottleneck,
    x="machine_id",
    y="waiting_time",
    title="Machine Bottleneck Analysis"
)


# ============================================================
# RISK TREND
# ============================================================

df["task_index"] = range(len(df))

fig_risk_trend = px.line(
    df,
    x="task_index",
    y="risk_score_advanced_ensemble",
    title="Risk Trend Across Tasks"
)


# ============================================================
# MODEL COMPARISON
# ============================================================

compare_cols = [
    "risk_score_rule_based",
    "risk_score_automl",
    "risk_score_online",
    "risk_score_advanced_ensemble"
]

if "risk_score_lstm" in df.columns:
    compare_cols.append("risk_score_lstm")

compare_df = df[compare_cols].head(100)

fig_model_compare = go.Figure()

for col in compare_df.columns:
    fig_model_compare.add_trace(
        go.Scatter(
            y=compare_df[col],
            mode="lines",
            name=col
        )
    )

fig_model_compare.update_layout(
    title="Risk Model Comparison"
)


# ============================================================
# TOP HIGH-RISK TASKS
# ============================================================

top_risk = df.sort_values(
    "risk_score_advanced_ensemble",
    ascending=False
).head(10)

top_risk_output = widgets.Output()

with top_risk_output:
    display(
        top_risk[[
            "task_id",
            "job_id",
            "machine_id",
            "risk_score_advanced_ensemble",
            "recommended_priority",
            "prescriptive_action"
        ]]
    )


# ============================================================
# PRESCRIPTIVE RECOMMENDATION TABLE
# ============================================================

# Copy GA optimization status back into main dataframe
df["ga_optimization_status"] = (
    ga_optimized_decisions_df["ga_optimization_status"].values
)

prescriptive_table = df.sort_values(
    "expected_risk_after_action",
    ascending=False
).head(15)

prescriptive_output = widgets.Output()

with prescriptive_output:
    display(
        prescriptive_table[[
            "task_id",
            "job_id",
            "machine_id",
            "risk_score_advanced_ensemble",
            "recommended_priority",
            "prescriptive_action",
            "recommended_machine_id",
            "expected_risk_reduction",
            "expected_risk_after_action",
            "prescriptive_confidence",
            "mcdm_rank",
            "mcdm_recommended_decision",
            "ga_optimization_status"
        ]]
    )

# ============================================================
# RL RECOMMENDATION TABLE
# ============================================================

rl_output_table = df[[
    "task_id",
    "job_id",
    "machine_id",
    "risk_score_advanced_ensemble",
    "prescriptive_action",
    "rl_recommended_action",
    "rl_reward",
    "rl_policy_confidence"
]].sort_values(
    "rl_reward",
    ascending=False
).head(20)

rl_table_output = widgets.Output()

with rl_table_output:
    display(rl_output_table)


# ============================================================
# WAITING TIME VS RISK
# ============================================================

fig_wait_vs_risk = px.scatter(
    df,
    x="waiting_time",
    y="risk_score_advanced_ensemble",
    color="recommended_priority",
    hover_data=[
        "task_id",
        "job_id",
        "machine_id"
    ],
    title="Waiting Time vs Risk Score"
)


# ============================================================
# MLOPS METRICS TABLE
# ============================================================

mlops_table = pd.DataFrame({
    "Metric": [
        "AutoML Best Model",
        "MAE",
        "RMSE",
        "R²",
        "Run ID",
        "RL Average Reward",
        "RL Action Distribution",
        "AHP Consistency Ratio",
        "GA Recommended Staff",
        "GA History File",
        "GA Optimized Decisions File",
        "Monte Carlo Simulation File",
        "Monte Carlo Summary File",
        "Decision Science Report File"
    ],
    "Value": [
        metrics_data.get("automl_best_model", "N/A"),
        MODEL_MAE,
        MODEL_RMSE,
        MODEL_R2,
        metrics_data.get("run_id", "N/A"),
        RL_AVG_REWARD,
        str(df["rl_recommended_action"].value_counts().to_dict()),
        round(ahp_consistency_ratio, 4),
        GA_RECOMMENDED_STAFF,
        str(ga_history_path),
        str(ga_decisions_path),
        str(monte_carlo_path),
        str(monte_carlo_summary_path),
        str(decision_science_report_path)
    ]
})

mlops_output = widgets.Output()

with mlops_output:
    display(mlops_table)


# ============================================================
# HUMAN FEEDBACK OUTPUT
# ============================================================

human_feedback_tab_output = widgets.Output()

with human_feedback_tab_output:
    display(widgets.VBox([
        widgets.HTML("<h3>Human-in-the-Loop Feedback for HOD / Reinforcement Learning</h3>"),
        widgets.HTML("""
        <p>
        HOD can review the AI recommendation, approve it, reassign the task,
        escalate it, or reject it. This creates feedback data that can be reused
        to improve the next decision policy.
        </p>
        """),
        feedback_task_dropdown,
        feedback_decision_dropdown,
        feedback_reason_text,
        feedback_submit_button,
        feedback_output
    ]))


# ============================================================
# OUTPUT WIDGETS
# ============================================================

risk_output = widgets.Output()
with risk_output:
    fig_risk_dist.show()

prescriptive_action_output = widgets.Output()
with prescriptive_action_output:
    fig_prescriptive_actions.show()

rl_action_output = widgets.Output()
with rl_action_output:
    fig_rl_actions.show()

rl_reward_output = widgets.Output()
with rl_reward_output:
    fig_rl_reward_trend.show()

rl_confidence_output = widgets.Output()
with rl_confidence_output:
    fig_rl_confidence.show()

machine_output = widgets.Output()
with machine_output:
    fig_machine_load.show()

bottleneck_output = widgets.Output()
with bottleneck_output:
    fig_bottleneck.show()

trend_output = widgets.Output()
with trend_output:
    fig_risk_trend.show()

model_output = widgets.Output()
with model_output:
    fig_model_compare.show()

wait_risk_output = widgets.Output()
with wait_risk_output:
    fig_wait_vs_risk.show()

ahp_weights_plot_output = widgets.Output()
with ahp_weights_plot_output:
    fig_ahp_weights.show()

mcdm_score_output = widgets.Output()
with mcdm_score_output:
    fig_mcdm_score.show()

queue_wait_output = widgets.Output()
with queue_wait_output:
    fig_queue_wait.show()

queue_staff_output = widgets.Output()
with queue_staff_output:
    fig_queue_staff.show()

ga_history_output = widgets.Output()
with ga_history_output:
    fig_ga_history.show()

ga_staff_output = widgets.Output()
with ga_staff_output:
    fig_ga_staff.show()

mc_backlog_output = widgets.Output()
with mc_backlog_output:
    fig_mc_backlog.show()

mc_sla_output = widgets.Output()
with mc_sla_output:
    fig_mc_sla.show()

mc_risk_cost_output = widgets.Output()
with mc_risk_cost_output:
    fig_mc_risk_cost.show()


# ============================================================
# DASHBOARD TITLE
# ============================================================

title = widgets.HTML(
    """
    <h1 style='color:#1f77b4'>
    AI-Driven Prescriptive + RL + Decision Science Dashboard
    </h1>
    """
)

subtitle = widgets.HTML(
    """
    <h3>
    Executive Monitoring, AHP/TOPSIS Prioritization, Queue Simulation,
    Genetic Algorithm Optimization, Monte Carlo What-If Analysis,
    and Human-in-the-Loop Decision Support
    </h3>
    """
)



# ============================================================
# LATEST MLOPS DECISION SCIENCE OUTPUTS
# Uses automatic latest-file loading from CSV and JSON artifacts
# ============================================================

latest_output_summary = pd.DataFrame({
    "Artifact": [
        "Latest Monte Carlo Summary CSV",
        "Latest Monte Carlo Full Simulation CSV",
        "Latest GA History CSV",
        "Latest GA Optimized Decisions CSV",
        "Latest Decision Science JSON Report"
    ],
    "Loaded Path": [
        LATEST_MONTE_CARLO_SUMMARY_FILE or "Not found",
        LATEST_MONTE_CARLO_FULL_FILE or "Not found",
        LATEST_GA_HISTORY_FILE or "Not found",
        LATEST_GA_OPTIMIZED_FILE or "Not found",
        LATEST_DECISION_SCIENCE_REPORT_FILE or "Not found"
    ]
})

latest_artifacts_output = widgets.Output()
with latest_artifacts_output:
    display(latest_output_summary)


decision_report_output = widgets.Output()
with decision_report_output:
    if latest_decision_science_report:
        simple_report_rows = []
        nested_report_rows = []

        for key, value in latest_decision_science_report.items():
            if isinstance(value, (str, int, float, bool)):
                simple_report_rows.append({"Metric": key, "Value": value})
            else:
                nested_report_rows.append({"Section": key, "Value Type": type(value).__name__})

        if simple_report_rows:
            display(pd.DataFrame(simple_report_rows))

        if nested_report_rows:
            print("Nested report sections available:")
            display(pd.DataFrame(nested_report_rows))

        if "ahp_weights" in latest_decision_science_report:
            print("AHP weights from latest JSON report:")
            display(pd.DataFrame(latest_decision_science_report["ahp_weights"]))

        if "monte_carlo_summary" in latest_decision_science_report:
            print("Monte Carlo summary from latest JSON report:")
            display(pd.DataFrame(latest_decision_science_report["monte_carlo_summary"]))
    else:
        print("No latest decision science JSON report found yet.")


latest_mc_summary_output = widgets.Output()
with latest_mc_summary_output:
    if not latest_mc_summary_df.empty:
        display(latest_mc_summary_df)
    else:
        print("No latest Monte Carlo summary CSV found.")


latest_mc_chart_output = widgets.Output()
with latest_mc_chart_output:
    if not latest_mc_full_df.empty and "backlog" in latest_mc_full_df.columns:
        fig_latest_mc_backlog = px.histogram(
            latest_mc_full_df,
            x="backlog",
            nbins=30,
            title="Latest Monte Carlo CSV: Backlog Distribution"
        )
        fig_latest_mc_backlog.show()

    if not latest_mc_full_df.empty and "sla_breach_probability" in latest_mc_full_df.columns:
        fig_latest_mc_sla = px.histogram(
            latest_mc_full_df,
            x="sla_breach_probability",
            nbins=30,
            title="Latest Monte Carlo CSV: SLA Breach Probability Distribution"
        )
        fig_latest_mc_sla.show()

    if latest_mc_full_df.empty:
        print("No latest Monte Carlo full simulation CSV found.")


latest_ga_history_output = widgets.Output()
with latest_ga_history_output:
    if not latest_ga_history_df.empty:
        display(latest_ga_history_df.tail(20))

        if "generation" in latest_ga_history_df.columns:
            numeric_cols = latest_ga_history_df.select_dtypes(include=np.number).columns.tolist()
            y_cols = [c for c in numeric_cols if c != "generation"]

            if y_cols:
                fig_latest_ga = px.line(
                    latest_ga_history_df,
                    x="generation",
                    y=y_cols,
                    title="Latest GA CSV: Optimization History"
                )
                fig_latest_ga.show()
    else:
        print("No latest GA history CSV found.")


latest_ga_optimized_output = widgets.Output()
with latest_ga_optimized_output:
    if not latest_ga_optimized_df.empty:
        display(latest_ga_optimized_df.head(30))
    else:
        print("No latest GA optimized decisions CSV found.")


# ============================================================
# DASHBOARD TABS
# ============================================================

tab = widgets.Tab()

tab.children = [

    widgets.VBox([
        kpi_row1,
        kpi_row2,
        kpi_row3,
        kpi_row4,
        kpi_row5,
        kpi_row6,
        kpi_row7,
        widgets.HTML("<h3>KPI Summary Table</h3>"),
        kpi_table_output
    ]),

    widgets.VBox([
        risk_output,
        trend_output,
        wait_risk_output,
        widgets.HTML("<h3>Top High-Risk Tasks</h3>"),
        top_risk_output
    ]),

    widgets.VBox([
        machine_output,
        bottleneck_output
    ]),

    widgets.VBox([
        model_output
    ]),

    widgets.VBox([
        prescriptive_action_output,
        widgets.HTML("<h3>Prescriptive Recommendations</h3>"),
        prescriptive_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>AHP + TOPSIS Multi-Criteria Decision Making</h3>"),
        ahp_weights_plot_output,
        widgets.HTML("<h3>AHP Weight Table</h3>"),
        ahp_weights_output,
        mcdm_score_output,
        widgets.HTML("<h3>Top MCDM Ranked Tasks</h3>"),
        mcdm_output_table
    ]),

    widgets.VBox([
        widgets.HTML("<h3>Queue Simulation</h3>"),
        widgets.HTML("""
        <p>
        This simulation estimates waiting time, service time, staff utilization,
        and SLA breach risk based on current workload.
        </p>
        """),
        queue_summary_output,
        queue_wait_output,
        queue_staff_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>Genetic Algorithm Staff Optimization</h3>"),
        ga_output,
        ga_history_output,
        ga_staff_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>Monte Carlo What-If Simulation</h3>"),
        mc_summary_output,
        mc_backlog_output,
        mc_sla_output,
        mc_risk_cost_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>Reinforcement Learning Optimization</h3>"),
        rl_action_output,
        rl_reward_output,
        rl_confidence_output,
        widgets.HTML("<h3>RL Recommendation Table</h3>"),
        rl_table_output
    ]),

    widgets.VBox([
        human_feedback_tab_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>MLOps Monitoring</h3>"),
        mlops_output
    ]),

    widgets.VBox([
        widgets.HTML("<h3>Latest Decision Science MLOps Outputs</h3>"),
        widgets.HTML("""
        <p>
        This tab reads the newest CSV and JSON files automatically from
        <code>mlops_outputs/decision_science</code>. It provides traceability,
        auditability, and reusable MLOps artifacts for the dashboard.
        </p>
        """),
        widgets.HTML("<h4>Loaded Artifact Paths</h4>"),
        latest_artifacts_output,
        widgets.HTML("<h4>Decision Science JSON Report</h4>"),
        decision_report_output,
        widgets.HTML("<h4>Monte Carlo Summary CSV</h4>"),
        latest_mc_summary_output,
        latest_mc_chart_output,
        widgets.HTML("<h4>Genetic Algorithm History CSV</h4>"),
        latest_ga_history_output,
        widgets.HTML("<h4>GA Optimized Decisions CSV</h4>"),
        latest_ga_optimized_output
    ])
]

tab.set_title(0, "Executive Overview")
tab.set_title(1, "Risk Analytics")
tab.set_title(2, "Scheduling Optimization")
tab.set_title(3, "AI Intelligence")
tab.set_title(4, "Prescriptive Analytics")
tab.set_title(5, "AHP + TOPSIS")
tab.set_title(6, "Queue Simulation")
tab.set_title(7, "Genetic Algorithm")
tab.set_title(8, "Monte Carlo")
tab.set_title(9, "RL Optimization")
tab.set_title(10, "Human Feedback")
tab.set_title(11, "MLOps Monitoring")
tab.set_title(12, "Latest Outputs")


# ============================================================
# DISPLAY DASHBOARD
# ============================================================

dashboard = widgets.VBox([
    title,
    subtitle,
    tab
])

display(dashboard)


# ============================================================
# RUN WITH VOILA
# ============================================================

print("""
============================================================
TO RUN DASHBOARD USING VOILA
============================================================

1. Save notebook as:

   dashboard_decision_science.ipynb

2. Open terminal in the same folder

3. Run:

   voila dashboard_decision_science.ipynb

4. Dashboard opens automatically in browser

============================================================
""")

# ===== Notebook cell 7 =====
# ============================================================
# Impressive AI Operations Decision Support Dashboard - Voila
# Corrected full version
# Improvements included:
# - Bigger filter boxes
# - Fixed widget label widths
# - Removed duplicate Choose machine_id dropdown inside Employee Intelligence
# - Uses only the top Machine ID filter
# - Fixed f-string CSS curly braces
#
# Run:
#   pip install pandas numpy plotly ipywidgets scipy voila openpyxl
#   voila impressive_ai_operations_dashboard_voila.ipynb
#
# Optional real data inputs:
#   mlops_outputs/decision_science/genetic_algorithm_optimized_decisions_*.csv
#   mlops_outputs/decision_science/genetic_algorithm_history_*.csv
#   mlops_outputs/decision_science/monte_carlo*.csv
# ============================================================

import pandas as pd
import numpy as np
import random
import glob
import os
import re
from pathlib import Path
from datetime import datetime, timedelta

import ipywidgets as widgets
from IPython.display import display, clear_output, HTML

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

if PLOTLY_AVAILABLE:
    try:
        import plotly.io as pio
        pio.renderers.default = "notebook_connected"
    except Exception:
        pass

try:
    from scipy.optimize import linprog
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# 1. GLOBAL CONFIG
# ============================================================

BASE_OUTPUT_DIR = Path("mlops_outputs") / "decision_science"
APP_TITLE = "AI Operations Command Center"
APP_SUBTITLE = "Decision science, MLOps optimization, SLA risk monitoring, staff performance, and HOD action intelligence"

BRAND_GRADIENT = "linear-gradient(135deg, #07111f 0%, #102a43 45%, #1b4965 100%)"


# ============================================================
# 2. BEAUTIFUL DASHBOARD STYLING
# ============================================================

display(HTML(f"""
<style>
:root {{
    --bg: #f4f7fb;
    --card: #ffffff;
    --muted: #6b7280;
    --text: #111827;
    --border: #e5e7eb;
    --shadow: 0 14px 35px rgba(15, 23, 42, 0.10);
    --blue: #2563eb;
    --green: #16a34a;
    --amber: #f59e0b;
    --red: #dc2626;
    --purple: #7c3aed;
}}

body {{
    background: var(--bg);
}}

.command-header {{
    background: {BRAND_GRADIENT};
    color: white;
    padding: 28px 34px;
    border-radius: 24px;
    margin: 10px 0 18px 0;
    box-shadow: var(--shadow);
}}

.command-title {{
    font-size: 36px;
    font-weight: 850;
    letter-spacing: -0.8px;
    margin-bottom: 6px;
}}

.command-subtitle {{
    color: rgba(255,255,255,0.78);
    font-size: 15px;
    max-width: 1100px;
}}

.status-pill {{
    display: inline-block;
    padding: 7px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    margin-top: 14px;
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.18);
}}

.section-title {{
    font-size: 23px;
    font-weight: 850;
    color: var(--text);
    margin: 20px 0 10px 0;
    letter-spacing: -0.3px;
}}

.section-subtitle {{
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 12px;
}}

.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(150px, 1fr));
    gap: 14px;
    margin: 14px 0 18px 0;
}}

.kpi-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 17px 18px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.055);
}}

.kpi-label {{
    color: var(--muted);
    font-size: 12px;
    font-weight: 750;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}}

.kpi-value {{
    margin-top: 8px;
    font-size: 27px;
    font-weight: 900;
    color: var(--text);
    letter-spacing: -0.6px;
}}

.kpi-footnote {{
    margin-top: 6px;
    color: var(--muted);
    font-size: 12px;
}}

.panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 18px;
    margin: 14px 0;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06);
}}

.filter-panel {{
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 18px;
    margin: 14px 0;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.055);
}}

.alert-risk {{
    border-left: 7px solid var(--red);
    background: #fff1f2;
    padding: 14px 16px;
    border-radius: 14px;
    margin: 10px 0;
}}

.alert-good {{
    border-left: 7px solid var(--green);
    background: #f0fdf4;
    padding: 14px 16px;
    border-radius: 14px;
    margin: 10px 0;
}}

.alert-info {{
    border-left: 7px solid var(--blue);
    background: #eff6ff;
    padding: 14px 16px;
    border-radius: 14px;
    margin: 10px 0;
}}

.alert-warning {{
    border-left: 7px solid var(--amber);
    background: #fffbeb;
    padding: 14px 16px;
    border-radius: 14px;
    margin: 10px 0;
}}

.dataframe {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}

.dataframe th {{
    background: #111827 !important;
    color: white !important;
    padding: 9px !important;
    text-align: left !important;
}}

.dataframe td {{
    padding: 8px !important;
    border-bottom: 1px solid #eef2f7 !important;
}}

.dataframe tr:hover {{
    background: #f8fafc !important;
}}

.widget-label {{
    min-width: 140px !important;
    font-weight: 800 !important;
    color: #111827 !important;
}}

.widget-select-multiple select {{
    font-size: 14px !important;
}}

.widget-dropdown select {{
    font-size: 14px !important;
}}

@media (max-width: 1200px) {{
    .kpi-grid {{
        grid-template-columns: repeat(3, minmax(160px, 1fr));
    }}
}}
</style>
"""))


# ============================================================
# 3. DECISION SCIENCE MODELS
# ============================================================

def run_transportation_optimization():
    if not SCIPY_AVAILABLE:
        return {"status": "SciPy not available", "optimal_cost": np.nan, "allocation_df": pd.DataFrame()}

    sources = ["Warehouse_A", "Warehouse_B"]
    destinations = ["Branch_1", "Branch_2", "Branch_3"]

    cost_matrix = np.array([[4, 6, 8], [5, 3, 7]])
    supply = np.array([100, 120])
    demand = np.array([80, 90, 50])

    c = cost_matrix.flatten()
    A_eq, b_eq = [], []

    for i in range(len(sources)):
        row = np.zeros(len(c))
        for j in range(len(destinations)):
            row[i * len(destinations) + j] = 1
        A_eq.append(row)
        b_eq.append(supply[i])

    for j in range(len(destinations)):
        row = np.zeros(len(c))
        for i in range(len(sources)):
            row[i * len(destinations) + j] = 1
        A_eq.append(row)
        b_eq.append(demand[j])

    result = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs")

    if result.success:
        allocation = result.x.reshape(len(sources), len(destinations))
        allocation_df = pd.DataFrame(allocation, index=sources, columns=destinations).reset_index()
        allocation_df = allocation_df.rename(columns={"index": "Source"})
        return {"status": "Optimal solution found", "optimal_cost": float(result.fun), "allocation_df": allocation_df}

    return {"status": "Optimization failed", "optimal_cost": np.nan, "allocation_df": pd.DataFrame()}


def run_inventory_optimization(data, transportation_cost_value=0):
    """
    Dynamic inventory optimization.
    Annual demand, daily demand, and demand variability are calculated
    automatically from the available operational data instead of being hardcoded.
    """

    # ============================================================
    # AUTO-DEMAND CALCULATION FROM AVAILABLE DATA
    # ============================================================

    if data is None or len(data) == 0:
        annual_demand = 1
        daily_demand = 1
        demand_std_dev = 1
    else:
        working_data = data.copy()

        if "created_at" in working_data.columns:
            working_data["created_at"] = pd.to_datetime(
                working_data["created_at"],
                errors="coerce"
            ).fillna(pd.Timestamp.now())

            daily_volume = working_data.groupby(
                working_data["created_at"].dt.date
            ).size()

            observed_days = max(1, daily_volume.shape[0])
            observed_total = max(1, len(working_data))

            daily_demand = max(1, observed_total / observed_days)
            annual_demand = max(1, daily_demand * 365)

            if len(daily_volume) > 1 and not pd.isna(daily_volume.std()):
                demand_std_dev = max(1, float(daily_volume.std()))
            else:
                demand_std_dev = max(1, float(daily_demand * 0.10))
        else:
            observed_total = max(1, len(working_data))
            daily_demand = max(1, observed_total / 365)
            annual_demand = observed_total
            demand_std_dev = max(1, daily_demand * 0.10)

    # ============================================================
    # INVENTORY PARAMETERS
    # ============================================================

    ordering_cost_per_order = 50
    holding_cost_per_unit = 2
    lead_time_days = 5
    service_factor_z = 1.65

    # ============================================================
    # EOQ, SAFETY STOCK, REORDER POINT
    # ============================================================

    eoq = np.sqrt(
        (2 * annual_demand * ordering_cost_per_order)
        / holding_cost_per_unit
    )

    safety_stock = (
        service_factor_z
        * demand_std_dev
        * np.sqrt(lead_time_days)
    )

    reorder_point = (
        daily_demand * lead_time_days
    ) + safety_stock

    # ============================================================
    # COST CALCULATIONS
    # ============================================================

    ordering_cost_total = (
        annual_demand / max(eoq, 1)
    ) * ordering_cost_per_order

    holding_cost_total = (
        holding_cost_per_unit
        * ((eoq / 2) + safety_stock)
    )

    transport_component = 0 if pd.isna(transportation_cost_value) else transportation_cost_value

    total_optimized_cost = (
        transport_component
        + ordering_cost_total
        + holding_cost_total
    )

    # ============================================================
    # RESULTS TABLE
    # ============================================================

    inventory_df = pd.DataFrame([{
        "Annual Demand": round(annual_demand, 2),
        "Daily Demand": round(daily_demand, 2),
        "Demand Std Dev": round(demand_std_dev, 2),
        "Ordering Cost Per Order": round(ordering_cost_per_order, 2),
        "Holding Cost Per Unit": round(holding_cost_per_unit, 2),
        "Lead Time Days": lead_time_days,
        "Service Factor Z": service_factor_z,
        "EOQ": round(eoq, 2),
        "Safety Stock": round(safety_stock, 2),
        "Reorder Point": round(reorder_point, 2),
        "Ordering Cost": round(ordering_cost_total, 2),
        "Holding Cost": round(holding_cost_total, 2),
        "Transportation Cost": round(transport_component, 2),
        "Total Optimized Cost": round(total_optimized_cost, 2)
    }])

    return {
        "annual_demand": float(annual_demand),
        "daily_demand": float(daily_demand),
        "demand_std_dev": float(demand_std_dev),
        "ordering_cost_per_order": float(ordering_cost_per_order),
        "holding_cost_per_unit": float(holding_cost_per_unit),
        "lead_time_days": float(lead_time_days),
        "service_factor_z": float(service_factor_z),
        "eoq": float(eoq),
        "safety_stock": float(safety_stock),
        "reorder_point": float(reorder_point),
        "ordering_cost_total": float(ordering_cost_total),
        "holding_cost_total": float(holding_cost_total),
        "total_optimized_cost": float(total_optimized_cost),
        "inventory_df": inventory_df
    }


transport_result = run_transportation_optimization()

transportation_cost = transport_result["optimal_cost"]
transport_allocation_df = transport_result["allocation_df"]

# Inventory optimization is executed after operational data is loaded,
# because annual demand and daily demand are now calculated automatically from df.


# ============================================================
# 4. DATA LOADING
# ============================================================

def get_latest_file(pattern):
    files = glob.glob(str(BASE_OUTPUT_DIR / pattern))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def machine_label(value):
    text = str(value).strip()
    lower = text.lower().replace("-", "_")

    if lower.startswith("machine_id"):
        return text

    match = re.search(r"(\d+)", text)
    if match:
        return f"machine_id {match.group(1)}"

    return f"machine_id {text}"


def standardize_columns(data):
    df = data.copy()

    rename_map = {
        "case_id": "task_id",
        "job_id": "task_id",
        "id": "task_id",
        "risk": "risk_score",
        "score": "risk_score",
        "decision": "ai_decision",
        "optimized_decision": "ai_decision",
        "staff": "assigned_to",
        "employee": "assigned_to",
        "assignee": "assigned_to",
        "assigned_staff": "assigned_to",
        "worker": "assigned_to",
        "worker_id": "assigned_to",
        "machine": "assigned_to",
        "machine_id": "assigned_to",
        "machine_name": "assigned_to",
        "resource": "assigned_to",
        "resource_id": "assigned_to",
        "operator": "assigned_to",
        "operator_id": "assigned_to",
        "duration": "processing_time_hours",
        "processing_time": "processing_time_hours",
        "time_hours": "processing_time_hours"
    }

    for old_col, new_col in rename_map.items():
        if old_col in df.columns and new_col not in df.columns:
            df = df.rename(columns={old_col: new_col})

    n = len(df)

    if "task_id" not in df.columns:
        df["task_id"] = [f"TASK-{1000+i}" for i in range(n)]

    if "department" not in df.columns:
        df["department"] = np.random.choice(["Claims", "Finance", "Operations", "Customer Service"], size=n)

    if "task_type" not in df.columns:
        df["task_type"] = np.random.choice(
            ["Low Complexity", "Medium Complexity", "High Complexity", "Urgent Case"],
            size=n,
            p=[0.30, 0.35, 0.25, 0.10]
        )

    if "risk_score" not in df.columns:
        df["risk_score"] = np.round(np.random.beta(2, 3, size=n), 2)

    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0.50).clip(0, 1)

    if "priority" not in df.columns:
        df["priority"] = np.where(
            df["risk_score"] >= 0.75, "Critical",
            np.where(df["risk_score"] >= 0.60, "High",
            np.where(df["risk_score"] >= 0.35, "Medium", "Low"))
        )

    if "ai_decision" not in df.columns:
        df["ai_decision"] = np.where(
            df["risk_score"] <= 0.35, "AUTO_PROCESS",
            np.where(df["risk_score"] <= 0.65, "ASSIGN_TO_STAFF", "ESCALATE_TO_HOD")
        )

    if "assigned_to" not in df.columns:
        possible_assignment_cols = [
            "worker_id", "worker", "machine_id", "machine", "machine_name",
            "resource_id", "resource", "operator_id", "operator",
            "staff_id", "employee_id", "assigned_machine", "assigned_worker"
        ]

        found_assignment_col = None
        for col in possible_assignment_cols:
            if col in df.columns:
                found_assignment_col = col
                break

        if found_assignment_col:
            df["assigned_to"] = df[found_assignment_col].astype(str)
        else:
            df["assigned_to"] = np.random.choice([f"Worker_{i}" for i in range(1, 101)], size=n)

    df["assigned_to"] = df["assigned_to"].astype(str).str.strip()
    df = df[df["assigned_to"].notna() & (df["assigned_to"] != "") & (df["assigned_to"].str.lower() != "nan")]
    df["assigned_to"] = df["assigned_to"].apply(machine_label)

    if "processing_time_hours" not in df.columns:
        df["processing_time_hours"] = np.maximum(1, np.random.normal(6 + df["risk_score"] * 10, 3, size=len(df)).astype(int))

    df["processing_time_hours"] = pd.to_numeric(df["processing_time_hours"], errors="coerce").fillna(6)

    if "sla_limit_hours" not in df.columns:
        df["sla_limit_hours"] = np.where(pd.Series(df["priority"]).isin(["High", "Critical"]), 12, 24)

    if "sla_status" not in df.columns:
        df["sla_status"] = np.where(df["processing_time_hours"] > df["sla_limit_hours"] * 0.75, "BREACH_RISK", "ON_TRACK")

    if "completed" not in df.columns:
        df["completed"] = np.random.choice([0, 1], size=len(df), p=[0.25, 0.75])

    if "rework" not in df.columns:
        df["rework"] = np.random.choice([0, 1], size=len(df), p=[0.88, 0.12])

    if "approved" not in df.columns:
        df["approved"] = np.random.choice([0, 1], size=len(df), p=[0.15, 0.85])

    if "created_at" not in df.columns:
        df["created_at"] = [datetime.now() - timedelta(hours=random.randint(1, 120)) for _ in range(len(df))]

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce").fillna(pd.Timestamp.now())
    return df


def generate_fallback_data(n_tasks=160, n_staff=10):
    np.random.seed(42)
    random.seed(42)

    staff_names = [f"machine_id {i}" for i in range(1, n_staff + 1)]
    departments = ["Claims", "Finance", "Operations", "Customer Service"]
    task_types = ["Low Complexity", "Medium Complexity", "High Complexity", "Urgent Case"]

    tasks = []
    for i in range(1, n_tasks + 1):
        risk_score = np.round(np.random.beta(2, 3), 2)
        priority = np.random.choice(["Low", "Medium", "High", "Critical"], p=[0.22, 0.40, 0.26, 0.12])
        ai_decision = "AUTO_PROCESS" if risk_score <= 0.35 else ("ASSIGN_TO_STAFF" if risk_score <= 0.65 else "ESCALATE_TO_HOD")
        processing_time = max(1, int(np.random.normal(6 + risk_score * 11, 3)))
        sla_limit = 12 if priority in ["High", "Critical"] else 24

        tasks.append({
            "task_id": f"TASK-{1000+i}",
            "department": np.random.choice(departments),
            "task_type": np.random.choice(task_types, p=[0.30, 0.35, 0.25, 0.10]),
            "risk_score": risk_score,
            "priority": priority,
            "ai_decision": ai_decision,
            "assigned_to": np.random.choice(staff_names),
            "processing_time_hours": processing_time,
            "sla_limit_hours": sla_limit,
            "sla_status": "BREACH_RISK" if processing_time > sla_limit * 0.75 else "ON_TRACK",
            "completed": np.random.choice([0, 1], p=[0.22, 0.78]),
            "rework": np.random.choice([0, 1], p=[0.87, 0.13]),
            "approved": np.random.choice([0, 1], p=[0.14, 0.86]),
            "created_at": datetime.now() - timedelta(hours=random.randint(1, 168))
        })

    return pd.DataFrame(tasks)


latest_ga_decisions_file = get_latest_file("genetic_algorithm_optimized_decisions_*.csv")
latest_ga_history_file = get_latest_file("genetic_algorithm_history_*.csv")
latest_monte_carlo_file = get_latest_file("monte_carlo*.csv") or get_latest_file("*monte*carlo*.csv") or get_latest_file("*simulation*.csv")

if latest_ga_decisions_file:
    raw_df = pd.read_csv(latest_ga_decisions_file)
    df = standardize_columns(raw_df)
    data_source_message = f"Live MLOps data loaded: {latest_ga_decisions_file}"
else:
    df = generate_fallback_data()
    data_source_message = "No GA optimized decisions CSV found. Running with executive demo sample data."

ga_history_df = pd.read_csv(latest_ga_history_file) if latest_ga_history_file else pd.DataFrame()
monte_carlo_df = pd.read_csv(latest_monte_carlo_file) if latest_monte_carlo_file else pd.DataFrame()

feedback_log = []

# ============================================================
# AUTO INVENTORY OPTIMIZATION FROM AVAILABLE DATA
# ============================================================

inventory_result = run_inventory_optimization(df, transportation_cost)

annual_demand = inventory_result["annual_demand"]
daily_demand = inventory_result["daily_demand"]
demand_std_dev = inventory_result["demand_std_dev"]

EOQ = inventory_result["eoq"]
safety_stock = inventory_result["safety_stock"]
reorder_point = inventory_result["reorder_point"]

ordering_cost_total = inventory_result["ordering_cost_total"]
holding_cost_total = inventory_result["holding_cost_total"]
total_optimized_cost = inventory_result["total_optimized_cost"]

inventory_summary_df = inventory_result["inventory_df"]


# ============================================================
# 5. UTILITY FUNCTIONS
# ============================================================

def format_pct(x):
    if pd.isna(x):
        return "0.0%"
    return f"{x:.1f}%"


def kpi_card(label, value, footnote=""):
    return f"""
    <div class='kpi-card'>
        <div class='kpi-label'>{label}</div>
        <div class='kpi-value'>{value}</div>
        <div class='kpi-footnote'>{footnote}</div>
    </div>
    """


def kpi_grid(cards):
    display(HTML("<div class='kpi-grid'>" + "".join(cards) + "</div>"))


def show_dataframe(dataframe, max_rows=30):
    if dataframe is None or len(dataframe) == 0:
        display(HTML("<div class='alert-info'>No records available.</div>"))
        return
    display(HTML(dataframe.head(max_rows).to_html(index=False, escape=False)))


EXPORT_DIR = Path("dashboard_exports")
EXPORT_DIR.mkdir(exist_ok=True)


def safe_sheet_name(name):
    return str(name).replace("/", "_").replace("\\", "_").replace(":", "_")[:31]


def export_tables_to_excel(filename, tables):
    filepath = EXPORT_DIR / filename
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        for sheet_name, table in tables.items():
            if table is None:
                continue
            out = table.copy()
            for col in out.columns:
                out[col] = out[col].astype(str).str.replace(r"<[^>]+>", "", regex=True)
            out.to_excel(writer, sheet_name=safe_sheet_name(sheet_name), index=False)
    return filepath


def make_export_button(label, filename, tables_func):
    button = widgets.Button(
        description=label,
        button_style="success",
        icon="download",
        layout=widgets.Layout(width="230px", height="38px")
    )
    output = widgets.Output()

    def _on_click(_):
        with output:
            clear_output()
            try:
                filepath = export_tables_to_excel(filename, tables_func())
                display(HTML(f"<div class='alert-good'><b>Excel exported:</b> {filepath}</div>"))
            except Exception as exc:
                display(HTML(f"<div class='alert-risk'><b>Export failed:</b> {exc}</div>"))

    button.on_click(_on_click)
    return widgets.VBox([button, output])


def risk_badge(value):
    color = "#dc2626" if value >= 0.75 else "#f59e0b" if value >= 0.55 else "#16a34a"
    return f"<span style='background:{color};color:white;padding:4px 9px;border-radius:999px;font-weight:800'>{value:.2f}</span>"


def status_badge(status):
    if str(status) == "BREACH_RISK":
        return "<span style='background:#fee2e2;color:#991b1b;padding:4px 9px;border-radius:999px;font-weight:800'>BREACH RISK</span>"
    return "<span style='background:#dcfce7;color:#166534;padding:4px 9px;border-radius:999px;font-weight:800'>ON TRACK</span>"


def decision_badge(status):
    color = {
        "AUTO_PROCESS": "#16a34a",
        "ASSIGN_TO_STAFF": "#2563eb",
        "ESCALATE_TO_HOD": "#dc2626"
    }.get(str(status), "#6b7280")
    return f"<span style='background:{color};color:white;padding:4px 9px;border-radius:999px;font-weight:800'>{status}</span>"


def styled_task_table(data, cols, max_rows=30):
    view = data[cols].copy()
    if "risk_score" in view.columns:
        view["risk_score"] = view["risk_score"].apply(risk_badge)
    if "sla_status" in view.columns:
        view["sla_status"] = view["sla_status"].apply(status_badge)
    if "ai_decision" in view.columns:
        view["ai_decision"] = view["ai_decision"].apply(decision_badge)
    show_dataframe(view, max_rows=max_rows)


def make_employee_kpi(data):
    if data is None or len(data) == 0:
        return pd.DataFrame()

    employee_kpi = data.groupby("assigned_to").agg(
        total_tasks=("task_id", "count"),
        completed_tasks=("completed", "sum"),
        avg_processing_time=("processing_time_hours", "mean"),
        sla_breach_risk=("sla_status", lambda x: (x == "BREACH_RISK").sum()),
        rework_rate=("rework", "mean"),
        approval_rate=("approved", "mean"),
        avg_risk_score=("risk_score", "mean")
    ).reset_index()

    employee_kpi["completion_rate"] = employee_kpi["completed_tasks"] / employee_kpi["total_tasks"]

    employee_kpi["efficiency_score"] = (
        employee_kpi["completion_rate"] * 0.30 +
        employee_kpi["approval_rate"] * 0.25 +
        (1 - employee_kpi["rework_rate"]) * 0.20 +
        (1 / (1 + employee_kpi["avg_processing_time"])) * 0.15 +
        (1 / (1 + employee_kpi["sla_breach_risk"])) * 0.10
    ) * 100

    def classify_employee(score):
        if score >= 75:
            return "High Performer"
        if score >= 60:
            return "Stable Performer"
        if score >= 45:
            return "Needs Support"
        return "Critical Review"

    employee_kpi["performance_category"] = employee_kpi["efficiency_score"].apply(classify_employee)
    return employee_kpi.sort_values("efficiency_score", ascending=False)


def plot_empty_warning():
    display(HTML("<div class='alert-info'>Plotly is not installed. Showing data tables instead.</div>"))


def get_filtered_data():
    data = df[
        (df["department"].astype(str).isin(department_filter.value)) &
        (df["ai_decision"].astype(str).isin(decision_filter.value)) &
        (df["priority"].astype(str).isin(priority_filter.value))
    ].copy()

    if machine_filter.value != "All Machines":
        data = data[data["assigned_to"].astype(str) == machine_filter.value].copy()

    return data


# ============================================================
# 6. FILTERS AND CONTROLS
# ============================================================

filter_style = {"description_width": "125px"}

department_filter = widgets.SelectMultiple(
    options=sorted(df["department"].astype(str).unique()),
    value=tuple(sorted(df["department"].astype(str).unique())),
    description="Department",
    style=filter_style,
    layout=widgets.Layout(width="390px", height="170px")
)

decision_filter = widgets.SelectMultiple(
    options=sorted(df["ai_decision"].astype(str).unique()),
    value=tuple(sorted(df["ai_decision"].astype(str).unique())),
    description="AI Decision",
    style=filter_style,
    layout=widgets.Layout(width="430px", height="170px")
)

priority_filter = widgets.SelectMultiple(
    options=sorted(df["priority"].astype(str).unique()),
    value=tuple(sorted(df["priority"].astype(str).unique())),
    description="Priority",
    style=filter_style,
    layout=widgets.Layout(width="310px", height="170px")
)

machine_filter = widgets.Dropdown(
    options=["All Machines"] + sorted(df["assigned_to"].astype(str).unique()),
    value="All Machines",
    description="Machine ID",
    style=filter_style,
    layout=widgets.Layout(width="440px", height="40px")
)

refresh_button = widgets.Button(
    description="Refresh",
    button_style="primary",
    icon="refresh",
    layout=widgets.Layout(width="170px", height="42px")
)

page_selector = widgets.ToggleButtons(
    options=[
        "Command Center",
        "SLA War Room",
        "Employee Intelligence",
        "Prescriptive Actions",
        "Decision Science",
        "Human Feedback",
        "Simulation"
    ],
    description="View",
    style={"description_width": "60px"},
    layout=widgets.Layout(width="100%")
)

filters_box = widgets.VBox([
    widgets.HTML("<div class='filter-panel'>"),
    widgets.HBox(
        [department_filter, decision_filter, priority_filter, refresh_button],
        layout=widgets.Layout(width="100%", gap="24px", align_items="flex-start")
    ),
    widgets.HBox(
        [machine_filter],
        layout=widgets.Layout(width="100%", margin="16px 0 0 0")
    ),
    widgets.HTML("</div>")
])

main_output = widgets.Output()
feedback_output = widgets.Output()


# ============================================================
# 7. PAGE RENDERERS
# ============================================================

def render_header():
    display(HTML(f"""
    <div class='command-header'>
        <div class='command-title'>{APP_TITLE}</div>
        <div class='command-subtitle'>{APP_SUBTITLE}</div>
        <div class='status-pill'>Data status: {data_source_message}</div>
    </div>
    """))


def render_command_center(data):
    total_tasks = len(data)
    auto_processed = int((data["ai_decision"] == "AUTO_PROCESS").sum())
    assigned_tasks = int((data["ai_decision"] == "ASSIGN_TO_STAFF").sum())
    escalated_tasks = int((data["ai_decision"] == "ESCALATE_TO_HOD").sum())
    avg_processing_time = data["processing_time_hours"].mean()
    completion_rate = data["completed"].mean() * 100
    sla_risk_rate = (data["sla_status"] == "BREACH_RISK").mean() * 100

    kpi_grid([
        kpi_card("Total Tasks", f"{total_tasks:,}", "Filtered operational volume"),
        kpi_card("Auto Processed", f"{auto_processed:,}", f"{auto_processed/max(total_tasks,1)*100:.1f}% automation"),
        kpi_card("Assigned to Staff", f"{assigned_tasks:,}", "Human execution queue"),
        kpi_card("Escalated to HOD", f"{escalated_tasks:,}", "Requires senior review"),
        kpi_card("SLA Risk", format_pct(sla_risk_rate), "Breach probability proxy"),
        kpi_card("Completion Rate", format_pct(completion_rate), f"Avg time {avg_processing_time:.1f}h")
    ])

    if sla_risk_rate > 25:
        display(HTML(f"<div class='alert-risk'><b>Executive alert:</b> SLA breach risk is elevated at {sla_risk_rate:.1f}%. Immediate workload balancing is recommended.</div>"))
    elif escalated_tasks > 0:
        display(HTML(f"<div class='alert-warning'><b>Attention:</b> {escalated_tasks} tasks require HOD review. Prioritize high-risk and critical cases first.</div>"))
    else:
        display(HTML("<div class='alert-good'><b>Stable operation:</b> Current filtered workload is within normal operating range.</div>"))

    if PLOTLY_AVAILABLE:
        left = data["ai_decision"].value_counts().reset_index()
        left.columns = ["Decision", "Count"]

        right = data["department"].value_counts().reset_index()
        right.columns = ["Department", "Count"]

        fig1 = px.pie(left, names="Decision", values="Count", hole=0.52, title="AI Decision Mix")
        fig1.update_traces(textposition="inside", textinfo="percent+label")
        fig1.update_layout(height=430, margin=dict(t=60, b=20, l=20, r=20))
        display(fig1)

        fig2 = px.bar(right, x="Department", y="Count", title="Workload by Department", text_auto=True)
        fig2.update_layout(height=390, margin=dict(t=60, b=30, l=20, r=20))
        display(fig2)

        trend = data.copy()
        trend["created_day"] = trend["created_at"].dt.date
        trend_df = trend.groupby("created_day").agg(
            tasks=("task_id", "count"),
            avg_risk=("risk_score", "mean"),
            sla_risk=("sla_status", lambda x: (x == "BREACH_RISK").mean() * 100)
        ).reset_index()

        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        fig3.add_trace(go.Bar(x=trend_df["created_day"], y=trend_df["tasks"], name="Tasks"), secondary_y=False)
        fig3.add_trace(go.Scatter(x=trend_df["created_day"], y=trend_df["sla_risk"], name="SLA Risk %", mode="lines+markers"), secondary_y=True)
        fig3.update_layout(title="Operational Volume vs SLA Risk Trend", height=410, hovermode="x unified")
        fig3.update_yaxes(title_text="Task Volume", secondary_y=False)
        fig3.update_yaxes(title_text="SLA Risk %", secondary_y=True)
        display(fig3)
    else:
        plot_empty_warning()

    display(HTML("<div class='section-title'>Priority Task Queue</div>"))
    queue = data.sort_values(["sla_status", "risk_score", "processing_time_hours"], ascending=[True, False, False])
    export_cols = ["task_id", "department", "task_type", "risk_score", "priority", "ai_decision", "assigned_to", "processing_time_hours", "sla_status"]
    display(make_export_button(
        "Export Command Tables",
        "command_center_tables.xlsx",
        lambda: {
            "Filtered Tasks": data,
            "Priority Queue": queue[export_cols],
            "AI Decision Summary": data["ai_decision"].value_counts().reset_index(name="count"),
            "Department Summary": data["department"].value_counts().reset_index(name="count")
        }
    ))
    styled_task_table(queue, export_cols, 25)


def render_sla_war_room(data):
    display(HTML("<div class='section-title'>SLA War Room</div>"))
    display(HTML("<div class='section-subtitle'>Designed for HOD review: what is at risk, where it is happening, and who needs support.</div>"))

    risk_df = data[data["sla_status"] == "BREACH_RISK"].copy()
    critical_df = data[data["priority"].isin(["High", "Critical"])].copy()

    kpi_grid([
        kpi_card("SLA Risk Tasks", f"{len(risk_df):,}", "Immediate attention"),
        kpi_card("High/Critical Tasks", f"{len(critical_df):,}", "Priority queue"),
        kpi_card("Max Risk Score", f"{data['risk_score'].max():.2f}", "Highest observed case"),
        kpi_card("Avg SLA Limit", f"{data['sla_limit_hours'].mean():.1f}h", "Across filtered records"),
        kpi_card("Avg Processing", f"{data['processing_time_hours'].mean():.1f}h", "Actual processing time"),
        kpi_card("Escalations", f"{(data['ai_decision'] == 'ESCALATE_TO_HOD').sum():,}", "HOD workload")
    ])

    if PLOTLY_AVAILABLE:
        heat = data.pivot_table(index="department", columns="priority", values="task_id", aggfunc="count", fill_value=0)
        fig = px.imshow(heat, text_auto=True, aspect="auto", title="Department x Priority Heatmap")
        fig.update_layout(height=410)
        display(fig)

        scatter = px.scatter(
            data,
            x="processing_time_hours",
            y="risk_score",
            size="sla_limit_hours",
            color="sla_status",
            hover_data=["task_id", "department", "priority", "assigned_to"],
            title="SLA Risk Map: Processing Time vs Risk Score"
        )
        scatter.update_layout(height=440)
        display(scatter)
    else:
        plot_empty_warning()

    display(HTML("<div class='section-title'>Tasks Most Likely to Breach SLA</div>"))
    sla_queue = data.sort_values(["sla_status", "risk_score", "processing_time_hours"], ascending=[True, False, False])
    sla_cols = ["task_id", "department", "task_type", "risk_score", "priority", "assigned_to", "processing_time_hours", "sla_limit_hours", "sla_status"]
    display(make_export_button(
        "Export SLA Tables",
        "sla_war_room_tables.xlsx",
        lambda: {
            "SLA Queue": sla_queue[sla_cols],
            "SLA Risk Tasks": risk_df,
            "High Critical Tasks": critical_df
        }
    ))
    styled_task_table(sla_queue, sla_cols, 35)


def render_employee_intelligence(data):
    display(HTML("<div class='section-title'>Employee Intelligence</div>"))
    display(HTML("<div class='section-subtitle'>Performance analytics and operational efficiency ranking for the selected machine filter.</div>"))

    employee_data = data.copy()
    employee_kpi = make_employee_kpi(employee_data)

    if employee_kpi.empty:
        display(HTML("<div class='alert-warning'>No machine performance data available for the selected filters.</div>"))
        return

    kpi_grid([
        kpi_card("Machines / Workers", f"{employee_kpi['assigned_to'].nunique():,}", "Active resources in filter"),
        kpi_card("Top Efficiency", f"{employee_kpi['efficiency_score'].max():.1f}", employee_kpi.iloc[0]["assigned_to"]),
        kpi_card("Avg Efficiency", f"{employee_kpi['efficiency_score'].mean():.1f}", "Composite score"),
        kpi_card("Avg Rework", format_pct(employee_kpi["rework_rate"].mean() * 100), "Quality signal"),
        kpi_card("Avg Approval", format_pct(employee_kpi["approval_rate"].mean() * 100), "Decision quality"),
        kpi_card("Support Needed", f"{(employee_kpi['performance_category'].isin(['Needs Support','Critical Review'])).sum():,}", "Coaching candidates")
    ])

    if PLOTLY_AVAILABLE:
        fig = px.bar(
            employee_kpi,
            x="assigned_to",
            y="efficiency_score",
            color="performance_category",
            text=employee_kpi["efficiency_score"].round(1),
            title="Machine / Worker Efficiency Scorecard"
        )
        fig.update_layout(height=450, xaxis_title="Machine / Worker", yaxis_title="Efficiency Score")
        display(fig)

        fig2 = px.scatter(
            employee_kpi,
            x="avg_processing_time",
            y="approval_rate",
            size="total_tasks",
            color="performance_category",
            hover_data=["assigned_to", "sla_breach_risk", "rework_rate", "avg_risk_score"],
            title="Performance Matrix: Speed vs Approval Quality"
        )
        fig2.update_layout(height=440)
        display(fig2)
    else:
        plot_empty_warning()

    show = employee_kpi.copy()
    for c in ["avg_processing_time", "rework_rate", "approval_rate", "avg_risk_score", "completion_rate", "efficiency_score"]:
        show[c] = show[c].round(3)

    display(HTML("<div class='section-title'>Performance Table</div>"))
    display(make_export_button(
        "Export Employee Tables",
        "employee_intelligence_tables.xlsx",
        lambda: {
            "Machine Performance": show,
            "Filtered Machine Tasks": employee_data,
            "All Filtered Tasks": data
        }
    ))
    show_dataframe(show, 100)


def render_prescriptive_actions(data):
    display(HTML("<div class='section-title'>Prescriptive Actions for Management</div>"))
    employee_kpi = make_employee_kpi(data)
    recommendations = []

    workload = data["assigned_to"].value_counts()
    avg_load = workload.mean() if len(workload) else 0

    for employee, count in workload.items():
        if count > avg_load * 1.3:
            recommendations.append({
                "Severity": "High",
                "Issue": "Employee overloaded",
                "Affected Area": employee,
                "Action": f"Reassign selected medium-risk tasks from {employee} to lower-utilization staff.",
                "Expected Benefit": "Reduce processing delay and SLA breach exposure."
            })

    high_sla = data[data["sla_status"] == "BREACH_RISK"]
    if len(high_sla) > 0:
        recommendations.append({
            "Severity": "Critical",
            "Issue": "SLA breach risk detected",
            "Affected Area": f"{len(high_sla)} tasks",
            "Action": "Prioritize breach-risk tasks for same-day HOD review and allocate backup staff.",
            "Expected Benefit": "Protect service reliability and reduce operational penalties."
        })

    if not employee_kpi.empty:
        high_rework_staff = employee_kpi[employee_kpi["rework_rate"] > 0.20]
        for _, row in high_rework_staff.iterrows():
            recommendations.append({
                "Severity": "Medium",
                "Issue": "High rework rate",
                "Affected Area": row["assigned_to"],
                "Action": f"Coach {row['assigned_to']} and temporarily reduce highly complex assignments.",
                "Expected Benefit": "Improve quality and reduce repeated work."
            })

        slow_staff = employee_kpi[employee_kpi["avg_processing_time"] > employee_kpi["avg_processing_time"].mean() * 1.25]
        for _, row in slow_staff.iterrows():
            recommendations.append({
                "Severity": "Medium",
                "Issue": "Slow processing time",
                "Affected Area": row["assigned_to"],
                "Action": f"Review task complexity and bottlenecks for {row['assigned_to']}.",
                "Expected Benefit": "Improve throughput and reduce queue ageing."
            })

    if not pd.isna(transportation_cost):
        recommendations.append({
            "Severity": "Strategic",
            "Issue": "Transportation allocation optimization",
            "Affected Area": "Transport / routing plan",
            "Action": f"Use optimized allocation table with minimum cost RM {transportation_cost:,.2f}.",
            "Expected Benefit": "Lower logistics cost and improve resource allocation."
        })

    recommendations.append({
        "Severity": "Strategic",
        "Issue": "Inventory replenishment decision",
        "Affected Area": "Inventory control",
        "Action": f"Order approximately {EOQ:,.0f} units when inventory reaches reorder point {reorder_point:,.0f}.",
        "Expected Benefit": "Balance ordering cost, holding cost, and stockout risk."
    })

    rec_df = pd.DataFrame(recommendations)
    if len(rec_df) == 0:
        display(HTML("<div class='alert-good'>No major action required under the selected filters.</div>"))
    else:
        display(HTML("<div class='alert-info'><b>Management narrative:</b> The recommendations below convert analytics into actions that HODs can approve immediately.</div>"))
        display(make_export_button(
            "Export Action Tables",
            "prescriptive_action_tables.xlsx",
            lambda: {
                "Recommendations": rec_df,
                "Employee KPI": employee_kpi,
                "Filtered Tasks": data
            }
        ))
        show_dataframe(rec_df, 40)


def render_decision_science(data):
    display(HTML("<div class='section-title'>Decision Science Models</div>"))

    kpi_grid([
        kpi_card("Optimal Transport Cost", "N/A" if pd.isna(transportation_cost) else f"RM {transportation_cost:,.2f}", transport_result["status"]),
        kpi_card("Auto Annual Demand", f"{annual_demand:,.0f}", "Calculated from available data"),
        kpi_card("EOQ", f"{EOQ:,.0f}", "Economic order quantity"),
        kpi_card("Safety Stock", f"{safety_stock:,.0f}", "Demand uncertainty buffer"),
        kpi_card("Reorder Point", f"{reorder_point:,.0f}", "Trigger for replenishment"),
        kpi_card("Total Optimized Cost", f"RM {total_optimized_cost:,.2f}", "Transport + ordering + holding")
    ])

    display(HTML("""
    <div class='alert-info'>
    <b>Executive explanation:</b> This view proves that the dashboard is not only descriptive.
    It uses optimization, inventory science, mathematical programming, and simulation to recommend decisions.
    </div>
    """))

    if not transport_allocation_df.empty:
        show_dataframe(transport_allocation_df, 10)
        if PLOTLY_AVAILABLE:
            long_transport_df = transport_allocation_df.melt(id_vars="Source", var_name="Destination", value_name="Allocated Units")
            fig = px.bar(long_transport_df, x="Destination", y="Allocated Units", color="Source", title="Optimized Transportation Allocation", text_auto=True)
            fig.update_layout(height=410)
            display(fig)

    display(make_export_button(
        "Export Decision Tables",
        "decision_science_tables.xlsx",
        lambda: {
            "Transport Allocation": transport_allocation_df,
            "Inventory Summary": inventory_summary_df,
            "Filtered Tasks": data
        }
    ))
    show_dataframe(inventory_summary_df, 5)

    display(HTML(f"""
    <div class='alert-good'>
    <b>Executed inventory recommendation:</b><br>
    Order approximately <b>{EOQ:,.0f} units</b> when available inventory reaches
    <b>{reorder_point:,.0f} units</b>.<br>
    Annual demand, daily demand, and demand variability are calculated automatically
    from the available operational records.
    </div>
    """))

    if PLOTLY_AVAILABLE:
        inv_plot_df = pd.DataFrame({
            "Metric": ["EOQ", "Safety Stock", "Reorder Point", "Ordering Cost", "Holding Cost"],
            "Value": [EOQ, safety_stock, reorder_point, ordering_cost_total, holding_cost_total]
        })
        fig = px.bar(inv_plot_df, x="Metric", y="Value", title="Inventory Decision Metrics", text_auto=True)
        fig.update_layout(height=380)
        display(fig)

   


# ============================================================
# Feedback widgets
# ============================================================

task_selector = widgets.Dropdown(options=df["task_id"].tolist(), description="Task ID", style=filter_style, layout=widgets.Layout(width="420px"))
hod_decision_widget = widgets.Dropdown(
    options=["Approve AI Decision", "Reassign Task", "Escalate to Expert", "Downgrade Priority", "Reject AI Recommendation"],
    description="HOD Decision",
    style=filter_style,
    layout=widgets.Layout(width="520px")
)
assignee_widget = widgets.Dropdown(options=sorted(df["assigned_to"].astype(str).unique()), description="New Assignee", style=filter_style, layout=widgets.Layout(width="420px"))
feedback_reason_widget = widgets.Textarea(
    placeholder="Example: Employee overloaded, case too complex, urgent customer impact...",
    description="Reason",
    style=filter_style,
    layout=widgets.Layout(width="820px", height="95px")
)
submit_feedback_button = widgets.Button(description="Submit HOD Feedback", button_style="success", icon="check", layout=widgets.Layout(width="230px", height="38px"))


def render_feedback_log():
    with feedback_output:
        clear_output()
        if len(feedback_log) == 0:
            display(HTML("<div class='alert-info'>No feedback submitted yet.</div>"))
        else:
            show_dataframe(pd.DataFrame(feedback_log), 50)


def submit_feedback(_):
    selected_task = task_selector.value
    if selected_task is None:
        return
    task_row = df[df["task_id"] == selected_task].iloc[0]

    feedback_log.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "task_id": selected_task,
        "ai_decision": task_row["ai_decision"],
        "original_assignee": task_row["assigned_to"],
        "hod_decision": hod_decision_widget.value,
        "new_assignee": assignee_widget.value if hod_decision_widget.value == "Reassign Task" else "",
        "feedback_reason": feedback_reason_widget.value
    })
    feedback_reason_widget.value = ""
    render_feedback_log()


submit_feedback_button.on_click(submit_feedback)


def render_human_feedback(data):
    display(HTML("<div class='section-title'>Human-in-the-Loop Feedback</div>"))
    display(HTML("""
    <div class='alert-info'>
    HOD feedback becomes labeled training data for future reinforcement or imitation learning.
    This closes the loop between AI recommendation, human judgment, and continuous model improvement.
    </div>
    """))

    task_selector.options = data["task_id"].tolist()

    if task_selector.value is not None and task_selector.value in set(data["task_id"]):
        task_row = data[data["task_id"] == task_selector.value].iloc[0]
        styled_task_table(pd.DataFrame([task_row]), ["task_id", "risk_score", "ai_decision", "assigned_to", "priority", "sla_status"], 1)

    display(widgets.VBox([task_selector, hod_decision_widget, assignee_widget, feedback_reason_widget, submit_feedback_button]))
    display(HTML("<div class='section-title'>Feedback Log</div>"))
    display(make_export_button(
        "Export Feedback Tables",
        "human_feedback_tables.xlsx",
        lambda: {
            "Feedback Log": pd.DataFrame(feedback_log),
            "Filtered Tasks": data
        }
    ))
    display(feedback_output)
    render_feedback_log()


# ============================================================
# Simulation Controls
# ============================================================

slider_style = {"description_width": "180px"}

incoming_tasks_widget = widgets.IntSlider(value=150, min=50, max=500, step=10, description="Incoming Tasks", style=slider_style, layout=widgets.Layout(width="900px"))
available_staff_widget = widgets.IntSlider(value=8, min=2, max=30, step=1, description="Available Staff", style=slider_style, layout=widgets.Layout(width="900px"))
avg_service_time_widget = widgets.IntSlider(value=6, min=1, max=20, step=1, description="Service Time (hrs)", style=slider_style, layout=widgets.Layout(width="900px"))
simulation_runs_widget = widgets.IntSlider(value=1000, min=100, max=5000, step=100, description="Monte Carlo Runs", style=slider_style, layout=widgets.Layout(width="900px"))
target_sla_risk_widget = widgets.IntSlider(value=10, min=1, max=50, step=1, description="Target SLA Risk %", style=slider_style, layout=widgets.Layout(width="900px"))


def render_simulation(data):
    display(HTML("<div class='section-title'>Simulation & What-If Planning</div>"))

    display(widgets.VBox([
        incoming_tasks_widget,
        available_staff_widget,
        avg_service_time_widget,
        simulation_runs_widget,
        target_sla_risk_widget
    ]))

    incoming_tasks = incoming_tasks_widget.value
    available_staff = available_staff_widget.value
    avg_service_time = avg_service_time_widget.value
    simulation_runs = simulation_runs_widget.value
    target_sla_risk = target_sla_risk_widget.value

    simulated_arrivals = np.random.poisson(incoming_tasks, simulation_runs)
    simulated_capacity = available_staff * (24 / avg_service_time)
    backlog = np.maximum(simulated_arrivals - simulated_capacity, 0)
    sla_risk_probability = np.mean(backlog > incoming_tasks * 0.20)

    kpi_grid([
        kpi_card("Estimated Daily Capacity", f"{simulated_capacity:.0f}", "Tasks per day"),
        kpi_card("Average Backlog", f"{backlog.mean():.1f}", "Expected queue"),
        kpi_card("SLA Breach Probability", format_pct(sla_risk_probability * 100), "Monte Carlo estimate"),
        kpi_card("Simulation Runs", f"{simulation_runs:,}", "Scenario samples"),
        kpi_card("Target SLA Risk", format_pct(target_sla_risk), "Management threshold"),
        kpi_card("Available Workers", f"{available_staff}", "Current assumption")
    ])

    simulation_summary_df = pd.DataFrame([{
        "Incoming Tasks": incoming_tasks,
        "Available Workers": available_staff,
        "Average Service Time": avg_service_time,
        "Simulation Runs": simulation_runs,
        "Target SLA Risk %": target_sla_risk,
        "Estimated Daily Capacity": simulated_capacity,
        "Average Backlog": backlog.mean(),
        "SLA Breach Probability %": sla_risk_probability * 100
    }])
    backlog_df = pd.DataFrame({"Backlog": backlog})

    display(make_export_button(
        "Export Simulation Tables",
        "simulation_tables.xlsx",
        lambda: {
            "Simulation Summary": simulation_summary_df,
            "Backlog Distribution": backlog_df,
            "Filtered Tasks": data
        }
    ))

    if PLOTLY_AVAILABLE:
        fig = px.histogram(pd.DataFrame({"Backlog": backlog}), x="Backlog", nbins=35, title="Monte Carlo Backlog Distribution")
        fig.update_layout(height=420)
        display(fig)

    def fitness(staff_count):
        capacity = staff_count * (24 / avg_service_time)
        estimated_backlog = max(incoming_tasks - capacity, 0)
        risk = estimated_backlog / incoming_tasks
        cost = staff_count * 100
        penalty = max(0, risk - target_sla_risk / 100) * 10000
        return cost + penalty

    population = np.random.randint(2, 31, size=20)
    history = []

    for generation in range(35):
        scores = np.array([fitness(x) for x in population])
        history.append(scores.min())
        best_indices = scores.argsort()[:8]
        parents = population[best_indices]

        children = []
        for _ in range(12):
            p1, p2 = np.random.choice(parents, 2)
            child = int((p1 + p2) / 2)
            if np.random.rand() < 0.30:
                child += np.random.choice([-1, 1])
            child = max(2, min(30, child))
            children.append(child)

        population = np.concatenate([parents, children])

    best_staff = int(population[np.argmin([fitness(x) for x in population])])

    display(HTML(f"""
    <div class='alert-good'>
    <b>Recommended minimum staff count:</b> {best_staff}<br>
    This staffing level balances cost with the target SLA risk threshold.
    </div>
    """))

    if PLOTLY_AVAILABLE:
        hist_df = pd.DataFrame({"Generation": list(range(1, len(history)+1)), "Best Fitness Cost": history})
        fig = px.line(hist_df, x="Generation", y="Best Fitness Cost", title="Genetic Algorithm Convergence")
        fig.update_layout(height=390)
        display(fig)


# ============================================================
# 8. MAIN RENDER LOOP
# ============================================================

def render_dashboard(_=None):
    data = get_filtered_data()
    main_output.clear_output(wait=True)

    with main_output:
        render_header()
        display(filters_box)
        display(page_selector)

        display(make_export_button(
            "Export All Dashboard Tables",
            "all_dashboard_tables.xlsx",
            lambda: {
                "Filtered Tasks": data,
                "Employee KPI": make_employee_kpi(data),
                "Transport Allocation": transport_allocation_df,
                "Inventory Summary": inventory_summary_df,
                "GA History": ga_history_df,
                "Monte Carlo": monte_carlo_df,
                "Feedback Log": pd.DataFrame(feedback_log)
            }
        ))

        display(HTML("<hr>"))

        if len(data) == 0:
            display(HTML("<div class='alert-warning'>No records match the selected filters.</div>"))
            return

        if page_selector.value == "Command Center":
            render_command_center(data)
        elif page_selector.value == "SLA War Room":
            render_sla_war_room(data)
        elif page_selector.value == "Employee Intelligence":
            render_employee_intelligence(data)
        elif page_selector.value == "Prescriptive Actions":
            render_prescriptive_actions(data)
        elif page_selector.value == "Decision Science":
            render_decision_science(data)
        elif page_selector.value == "Human Feedback":
            render_human_feedback(data)
        elif page_selector.value == "Simulation":
            render_simulation(data)


refresh_button.on_click(render_dashboard)
page_selector.observe(render_dashboard, names="value")
department_filter.observe(render_dashboard, names="value")
decision_filter.observe(render_dashboard, names="value")
priority_filter.observe(render_dashboard, names="value")
machine_filter.observe(render_dashboard, names="value")

incoming_tasks_widget.observe(render_dashboard, names="value")
available_staff_widget.observe(render_dashboard, names="value")
avg_service_time_widget.observe(render_dashboard, names="value")
simulation_runs_widget.observe(render_dashboard, names="value")
target_sla_risk_widget.observe(render_dashboard, names="value")

display(main_output)
render_dashboard()

# ===== Notebook cell 8 =====