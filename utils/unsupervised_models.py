import os
import joblib
import numpy as np
from typing import Tuple, Optional, Union
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def ensure_dir(path: str):
    """Ensure directory exists for saving models."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

#model training  logic
def train_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 100,
    max_samples: Union[str, int] = 'auto',
    random_state: int = 42,
    model_path: str = "models/IsolationForest_model.pkl",
    save: bool = True
) -> IsolationForest:

    X = np.array(X)
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=max_samples,
        random_state=random_state
    )
    iso.fit(X)

    if save:
        ensure_dir(model_path)
        joblib.dump(iso, model_path)
    return iso

def train_oneclass_svm(
    X: np.ndarray,
    nu: float = 0.05,
    kernel: str = "rbf",
    gamma: str = "scale",
    scale: bool = True,
    model_path: str = "models/OneClassSVM_model.pkl",
    save: bool = True
) -> Pipeline:

    X = np.array(X)
    steps = []
    if scale:
        scaler = StandardScaler()
        steps.append(('scaler', scaler))
    ocsvm = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
    steps.append(('ocsvm', ocsvm))

    pipeline = Pipeline(steps)
    pipeline.fit(X)

    if save:
        ensure_dir(model_path)
        joblib.dump(pipeline, model_path)

    return pipeline

#scoring functions logic
def iso_to_score(iso_model, X: np.ndarray) -> np.ndarray:

    try:
        raw = iso_model.decision_function(X)  # higher = more normal
    except Exception:
        raw = iso_model.score_samples(X)
    inv = -raw
    return (inv - inv.min()) / (inv.max() - inv.min()) if inv.max() != inv.min() else np.zeros(len(inv))

def ocsvm_to_score(ocsvm_model, X: np.ndarray, scaler=None) -> np.ndarray:

    try:
        X_in = X
        if scaler is not None:
            try:
                X_in = scaler.transform(np.asarray(X))
            except Exception:
                try:
                    # scaler may be a pipeline
                    X_in = scaler.transform(X)
                except Exception:
                    X_in = np.asarray(X)
        raw = ocsvm_model.decision_function(X_in)
    except Exception:
        # fallback to predict (-1 anomaly, 1 normal)
        preds = ocsvm_model.predict(np.asarray(X))
        return np.where(preds == -1, 1.0, 0.0)
    inv = -raw
    if inv.max() == inv.min():
        return np.zeros(len(inv))
    return (inv - inv.min()) / (inv.max() - inv.min())

#ensemble Scoring
def ensemble_score(
    iso_model, ocsvm_model, X: np.ndarray, weights: Tuple[float, float] = (0.5, 0.5), scaler=None
) -> np.ndarray:
    """Combine scores from IsolationForest and OneClassSVM."""
    weights = np.array(weights) / np.sum(weights)
    iso_s = iso_to_score(iso_model, X)
    oc_s = ocsvm_to_score(ocsvm_model, X, scaler=scaler)
    return weights[0]*iso_s + weights[1]*oc_s

# threshold & prediction
def predict_from_scores(
    scores: np.ndarray, method: str = 'percentile', param: float = 95
) -> Tuple[np.ndarray, float]:

    if method == 'percentile':
        threshold = np.percentile(scores, param)
    else:
        threshold = param
    return (scores >= threshold).astype(int), threshold


def evaluate_unsupervised(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float] = None,
    method: str = 'percentile',
    param: float = 95
) -> dict:

    if threshold is None:
        preds, threshold_used = predict_from_scores(scores, method=method, param=param)
    else:
        preds, threshold_used = (scores >= threshold).astype(int), threshold

    try:
        roc = float(roc_auc_score(y_true, scores))
    except Exception:
        roc = 0.0
    try:
        cm = confusion_matrix(y_true, preds)
        report = classification_report(y_true, preds, output_dict=True, zero_division=0)
    except Exception:
        cm, report = None, {}
    return {"roc_auc": roc, "confusion_matrix": cm, "classification_report": report, "threshold": threshold_used}
