"""Module 5: Baseline anomaly detection methods.

Isolation Forest, Local Outlier Factor, One-Class SVM,
plus direction-corrected variants.
"""

import warnings

import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .scoring import DIRECTIONS


def robust_scale(X: np.ndarray) -> np.ndarray:
    """Robust scaling: center by median, scale by IQR."""
    scaler = RobustScaler()
    return scaler.fit_transform(X)


def direction_correct(X: np.ndarray, directions: list[str] | None = None) -> np.ndarray:
    """Flip sign of lower-tail features so all anomalies are high-valued."""
    if directions is None:
        directions = DIRECTIONS
    X_corr = X.copy()
    for col, d in enumerate(directions):
        if d == "down":
            X_corr[:, col] = -X_corr[:, col]
    return X_corr


def run_isolation_forest(X: np.ndarray, seed: int = 42) -> np.ndarray:
    """Run Isolation Forest. Returns anomaly scores (higher = more anomalous)."""
    clf = IsolationForest(n_estimators=100, contamination="auto", random_state=seed)
    clf.fit(X)
    return -clf.decision_function(X)  # negate so higher = more anomalous


def run_lof(X: np.ndarray, k: int = 20) -> np.ndarray:
    """Run Local Outlier Factor. Returns anomaly scores (higher = more anomalous)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate values")
        clf = LocalOutlierFactor(n_neighbors=k, novelty=False)
        clf.fit_predict(X)
    return -clf.negative_outlier_factor_  # negate so higher = more anomalous


def run_ocsvm(X: np.ndarray) -> np.ndarray:
    """Run One-Class SVM with RBF kernel. Returns anomaly scores."""
    clf = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    clf.fit(X)
    return -clf.decision_function(X)


def run_all_baselines(X: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Run all 6 baseline variants on feature matrix X.

    Returns dict: method_name -> anomaly scores array.
    """
    X_scaled = robust_scale(X)
    X_dir = direction_correct(X_scaled)

    results = {}

    results["IF"] = run_isolation_forest(X_scaled, seed=seed)
    results["LOF"] = run_lof(X_scaled)
    results["OCSVM"] = run_ocsvm(X_scaled)

    results["IF_dir"] = run_isolation_forest(X_dir, seed=seed)
    results["LOF_dir"] = run_lof(X_dir)
    results["OCSVM_dir"] = run_ocsvm(X_dir)

    return results
