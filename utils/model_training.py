import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score, average_precision_score)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE


def _save_run_artifacts(model, scaler, metrics, feature_names,
                        model_type, model_dir="models", timestamp=None):

    timestamp = timestamp or int(time.time())
    run_dir = os.path.join(model_dir, f"run_{model_type}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    model_path = os.path.join(run_dir, f"{model_type}_model.pkl")
    scaler_path = os.path.join(run_dir, f"{model_type}_scaler.pkl")
    features_path = os.path.join(run_dir, f"{model_type}_features.pkl")
    metrics_path = os.path.join(run_dir, f"{model_type}_metrics.pkl")
    meta_path = os.path.join(run_dir, f"{model_type}_meta.json")

    joblib.dump(model, model_path)
    if scaler is not None:
        joblib.dump(scaler, scaler_path)
    if feature_names is not None:
        joblib.dump(feature_names, features_path)
    joblib.dump(metrics, metrics_path)

    meta = {
        "saved_at": datetime.utcnow().isoformat(),
        "model_type": model_type,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return run_dir, model_path, scaler_path, features_path, metrics_path, meta_path


def train_model(X, y, model_type="RandomForest",
                scaler=None, use_smote=False, scale=False,
                cv_folds=5, test_size=0.2, verbose=True, shap_analysis=False):

    # ensure numpy arrays
    X = np.array(X)
    y = np.array(y)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    # scaling
    if scale:
        if scaler is None:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        else:
            X_train = scaler.transform(X_train)
            X_test = scaler.transform(X_test)

    # ssmote
    if use_smote:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    # our model selection logic
    if model_type == "LogisticRegression":
        model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", random_state=42)
    elif model_type == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1,
            class_weight="balanced_subsample", random_state=42
        )
    elif model_type == "XGBoost":
        model = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, eval_metric='logloss', n_jobs=-1, random_state=42
        )
    elif model_type == "Ensemble":
        rf = RandomForestClassifier(n_estimators=250, max_depth=None, n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=42)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", random_state=42)
        xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.9,
                            reg_lambda=1.0, eval_metric='logloss', n_jobs=-1, random_state=42)
        model = VotingClassifier(estimators=[('rf', rf), ('lr', lr), ('xgb', xgb)], voting='soft', n_jobs=-1)
    else:
        raise ValueError("Invalid model_type. Choose LogisticRegression, RandomForest, XGBoost, Ensemble.")

    # cross-validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc', n_jobs=-1)
        mean_cv_score = float(cv_scores.mean())
    except Exception as e:
        print(f"[WARN] Cross-validation failed: {e}")
        mean_cv_score = None

    # fit
    model.fit(X_train, y_train)

    # predict & probabilities
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())
    else:
        y_proba = y_pred

    # metrics
    metrics = {
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
        "classification_report_dict": classification_report(y_test, y_pred, output_dict=True),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "cv_roc_auc_mean": mean_cv_score,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "average_precision": float(average_precision_score(y_test, y_proba))
    }

    # SHAP (not implemented work in progress)
    if shap_analysis and model_type in ["RandomForest", "XGBoost"]:
        import shap
        explainer = shap.Explainer(model, X_train)
        shap_values = explainer(X_test)
        metrics["shap_values"] = shap_values.values.tolist()

    if verbose:
        print(f"[INFO] {model_type} trained successfully.")
        print(f"[INFO] Test ROC-AUC: {metrics['roc_auc']:.4f} | CV ROC-AUC: {mean_cv_score}")
        print(f"[INFO] Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

    return model, metrics

