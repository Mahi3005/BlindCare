#!/usr/bin/env python3
"""
Extreme high-recall training script for BlindCare (Stroke prediction)

Features:
- Robust preprocessing (numeric + categorical)
- OneHotEncoder compatibility across sklearn versions
- Handles extreme class imbalance using SMOTE + SMOTETomek (cleaning)
- Trains XGBoost and LightGBM (if available) with RandomizedSearchCV
- Uses recall of positive class (stroke=1) as primary tuning metric
- Performs probability threshold tuning on validation set to boost recall
- Saves:
    - model pipeline -> backend/model/stroke_model.pkl
    - metrics -> backend/model/metrics.json
    - chosen probability threshold -> backend/model/threshold.json

Usage:
    python train_model.py                      # automatic download
    python train_model.py --data-path ../data/healthcare-dataset-stroke-data.csv
    python train_model.py --n-iter 50
"""

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from pprint import pprint

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline as SKPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# imbalanced-learn
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline

# Models
from sklearn.ensemble import RandomForestClassifier

# Optional imports
try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb

    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

# Defaults
DEFAULT_RAW_URL = (
    "https://gist.githubusercontent.com/aishwarya8615/"
    "d2107f828d3f904839cbcb7eaa85bd04/raw/healthcare-dataset-stroke-data.csv"
)
MODEL_OUTPUT = Path(__file__).resolve().parent / "stroke_model.pkl"
METRICS_OUTPUT = Path(__file__).resolve().parent / "metrics.json"
THRESHOLD_OUTPUT = Path(__file__).resolve().parent / "threshold.json"
RANDOM_STATE = 42


def download_csv(url: str, dest_path: Path):
    print(f"Downloading dataset from: {url}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest_path)
    print(f"Saved dataset to: {dest_path}")


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path)
    return df


def build_preprocessor(X: pd.DataFrame):
    """Auto-detect numeric/categorical and build ColumnTransformer"""
    numeric_features = []
    categorical_features = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            numeric_features.append(c)
        else:
            categorical_features.append(c)

    numeric_transformer = SKPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # OneHotEncoder compatibility
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = SKPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_features, categorical_features


def get_candidate_models(random_state=RANDOM_STATE):
    """
    Return dict of candidate models and their param distributions for RandomizedSearchCV.
    We prioritize XGBoost then LightGBM then RandomForest as fallback.
    """
    candidates = {}

    # RandomForest fallback
    rf = RandomForestClassifier(n_jobs=-1, random_state=random_state)
    rf_params = {
        "classifier__n_estimators": [200, 400],
        "classifier__max_depth": [None, 8, 12],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }
    candidates["rf"] = (rf, rf_params)

    if XGB_AVAILABLE:
        xgb_clf = xgb.XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",  # faster for many datasets; falls back if not supported
            random_state=random_state,
            use_label_encoder=False,
            verbosity=0,
        )
        xgb_params = {
            "classifier__n_estimators": [200, 400, 800],
            "classifier__max_depth": [3, 5, 8],
            "classifier__learning_rate": [0.01, 0.03, 0.05],
            "classifier__subsample": [0.6, 0.8, 1.0],
            "classifier__colsample_bytree": [0.6, 0.8, 1.0],
        }
        candidates["xgb"] = (xgb_clf, xgb_params)

    if LGB_AVAILABLE:
        lgb_clf = lgb.LGBMClassifier(random_state=random_state, n_jobs=-1)
        lgb_params = {
            "classifier__n_estimators": [200, 400, 800],
            "classifier__max_depth": [-1, 6, 10],
            "classifier__learning_rate": [0.01, 0.03, 0.05],
            "classifier__subsample": [0.6, 0.8, 1.0],
            "classifier__colsample_bytree": [0.6, 0.8, 1.0],
        }
        candidates["lgb"] = (lgb_clf, lgb_params)

    return candidates


def randomized_search_pipeline(X, y, model_key, model, param_dist, n_iter=50, cv=5):
    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    # SMOTETomek (aggressive balancing + cleaning)
    smote_tomek = SMOTETomek(random_state=RANDOM_STATE)

    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("resampler", smote_tomek),
            ("classifier", model),
        ]
    )

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    rnd = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="recall",  # primary metric
        cv=cv_strategy,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False,
    )

    print(f"Running RandomizedSearchCV for {model_key} (n_iter={n_iter}) ...")
    rnd.fit(X, y)
    print(f"Best recall (cv) for {model_key}: {rnd.best_score_:.4f}")
    print("Best params:", rnd.best_params_)
    return rnd.best_estimator_, rnd.best_score_, rnd.best_params_


def threshold_tuning(pipeline, X_val, y_val, min_precision=0.10):
    """
    Tune probability threshold using precision-recall curve.
    Strategy:
      - compute precision, recall for many thresholds
      - choose threshold with recall as high as possible while precision >= min_precision
      - if none meet precision, choose threshold maximizing F1
    Returns chosen_threshold, tuning_metrics
    """
    # Get probabilities (use preprocessor->classifier if needed)
    try:
        proba = pipeline.predict_proba(X_val)[:, 1]
    except Exception:
        # fallback: transform and then classifier
        X_trans = pipeline.named_steps["preprocessor"].transform(X_val)
        proba = pipeline.named_steps["classifier"].predict_proba(X_trans)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_val, proba)

    # precision_recall_curve returns thresholds of length n-1, align them
    best_thresh = None
    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p >= min_precision:
            if best_thresh is None or r > best_thresh[1]:
                best_thresh = (t, r, p)

    if best_thresh is not None:
        chosen = float(best_thresh[0])
        reason = f"chosen recall {best_thresh[1]:.3f} at precision {best_thresh[2]:.3f} with min_precision={min_precision}"
    else:
        # choose threshold maximizing F1
        f1s = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
        idx = np.nanargmax(f1s)
        chosen = float(thresholds[idx])
        reason = f"no threshold met min_precision={min_precision}; chosen threshold maximizing F1={f1s[idx]:.3f}"

    # compute metrics at chosen threshold
    y_pred_thresh = (proba >= chosen).astype(int)
    recall_at_thresh = recall_score(y_val, y_pred_thresh, pos_label=1)
    f1_at_thresh = f1_score(y_val, y_pred_thresh, pos_label=1)
    precision_at_thresh = (y_pred_thresh.sum() and (y_val[y_pred_thresh == 1].sum() / y_pred_thresh.sum())) or 0.0

    tuning_metrics = {
        "chosen_threshold": chosen,
        "recall_at_threshold": float(recall_at_thresh),
        "precision_at_threshold": float(precision_at_thresh),
        "f1_at_threshold": float(f1_at_thresh),
    }
    return chosen, tuning_metrics


def evaluate_pipeline(pipeline, X_test, y_test, threshold=0.5):
    # Predict using threshold
    try:
        proba = pipeline.predict_proba(X_test)[:, 1]
    except Exception:
        X_trans = pipeline.named_steps["preprocessor"].transform(X_test)
        proba = pipeline.named_steps["classifier"].predict_proba(X_trans)[:, 1]

    y_pred = (proba >= threshold).astype(int)
    report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    recall_pos = recall_score(y_test, y_pred, pos_label=1)
    metrics = {"classification_report": report, "recall_pos": float(recall_pos)}
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_test, proba))
    except Exception:
        metrics["roc_auc"] = None
    return metrics, proba


def preprocess_and_select_features(df: pd.DataFrame):
    # drop id
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    if "stroke" not in df.columns:
        raise KeyError("Expected target 'stroke'")

    df = df.dropna(subset=["stroke"])

    candidate_features = [
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "avg_glucose_level",
        "bmi",
        "smoking_status",
    ]
    features = [c for c in candidate_features if c in df.columns]
    X = df[features].copy()
    y = df["stroke"].astype(int).copy()

    # cast numerics
    for c in X.columns:
        if c in ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")

    return X, y


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--data-url", type=str, default=None)
    parser.add_argument("--n-iter", type=int, default=50, help="n_iter for RandomizedSearchCV")
    parser.add_argument("--cv", type=int, default=5, help="CV folds")
    parser.add_argument(
        "--min-precision",
        type=float,
        default=0.10,
        help="Minimum precision required during threshold tuning (default 0.10)",
    )
    parser.add_argument(
        "--prefer",
        type=str,
        choices=["xgb", "lgb", "auto"],
        default="auto",
        help="Prefer a model to prioritize (auto = xgb > lgb > rf)",
    )
    parsed = parser.parse_args(argv)

    # obtain dataset
    if parsed.data_path:
        data_path = Path(parsed.data_path)
    else:
        tmp = Path(tempfile.gettempdir()) / "blindcare_data"
        tmp.mkdir(parents=True, exist_ok=True)
        data_path = tmp / "healthcare-dataset-stroke-data.csv"
        url = parsed.data_url if parsed.data_url else DEFAULT_RAW_URL
        try:
            download_csv(url, data_path)
        except Exception as e:
            print("Download failed:", e)
            print("Provide --data-path pointing to CSV.")
            sys.exit(1)

    df = load_dataset(data_path)
    X, y = preprocess_and_select_features(df)

    # initial train/validation/test split (train for search, val for threshold tuning)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.20, stratify=y_temp, random_state=RANDOM_STATE
    )

    candidates = get_candidate_models(random_state=RANDOM_STATE)

    # prioritize based on preference
    keys = []
    if parsed.prefer == "auto":
        # xgb -> lgb -> rf (only if available)
        if "xgb" in candidates:
            keys.append("xgb")
        if "lgb" in candidates:
            keys.append("lgb")
        keys.append("rf")
    else:
        # requested prefer
        if parsed.prefer in candidates:
            keys.append(parsed.prefer)
        # add remaining
        for k in candidates:
            if k not in keys:
                keys.append(k)

    best_pipeline = None
    best_meta = {"best_model": None, "cv_recall": -1, "params": None}

    for key in keys:
        model, param_dist = candidates[key]
        try:
            est, best_score, best_params = randomized_search_pipeline(
                X_train, y_train, key, model, param_dist, n_iter=parsed.n_iter, cv=parsed.cv
            )
        except Exception as e:
            print(f"Training/search failed for {key}: {e}")
            continue

        # evaluate on validation set using default 0.5 to choose top model
        metrics_val, proba_val = evaluate_pipeline(est, X_val, y_val, threshold=0.5)
        val_recall = metrics_val.get("recall_pos", 0.0)
        print(f"Validation recall (0.5 threshold) for {key}: {val_recall:.4f}")

        if val_recall > best_meta["cv_recall"]:
            best_meta.update({"best_model": key, "cv_recall": val_recall, "params": best_params})
            best_pipeline = est

    if best_pipeline is None:
        print("No model trained successfully. Exiting.")
        sys.exit(1)

    print(f"Selected best model (by validation recall): {best_meta['best_model']} with recall {best_meta['cv_recall']:.4f}")

    # threshold tuning on validation set
    chosen_threshold, tuning_info = threshold_tuning(best_pipeline, X_val, y_val, min_precision=parsed.min_precision)
    print("Threshold tuning result:", tuning_info)

    # final evaluate on hold-out test set with chosen threshold
    final_metrics, test_proba = evaluate_pipeline(best_pipeline, X_test, y_test, threshold=chosen_threshold)
    # attach tuning info
    final_metrics["threshold_tuning"] = tuning_info
    final_metrics["selected_model_meta"] = best_meta

    # save artifacts
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_OUTPUT)
    with open(METRICS_OUTPUT, "w") as f:
        json.dump(final_metrics, f, indent=2)
    with open(THRESHOLD_OUTPUT, "w") as f:
        json.dump({"threshold": chosen_threshold}, f, indent=2)

    print(f"Saved pipeline to: {MODEL_OUTPUT}")
    print(f"Saved metrics to: {METRICS_OUTPUT}")
    print(f"Saved threshold to: {THRESHOLD_OUTPUT}")
    print("=== FINAL METRICS SUMMARY ===")
    pprint(final_metrics)


if __name__ == "__main__":
    main(sys.argv[1:])
