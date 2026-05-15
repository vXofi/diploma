"""Module 6b: Evaluation protocol.

Runs the full experiment matrix: levels x contamination rates x seeds x methods.
Computes AUPRC, F1@1%, and per-cohort FPR.
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from .scoring import compute_css
from .baselines import run_all_baselines
from .bots import generate_bots
from .features import extract_user_features, compute_population_histogram, FEATURE_NAMES


LEVELS = [1, 2, 3]
CONTAMINATION_RATES = [0.01, 0.05, 0.10]
N_SEEDS = 3
METHODS = ["CSS_add", "CSS_mult", "IF", "LOF", "OCSVM", "IF_dir", "LOF_dir", "OCSVM_dir"]


def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Compute AUPRC and F1@1% threshold.

    Args:
        scores: anomaly scores (higher = more suspicious)
        labels: binary labels (1 = bot, 0 = human)
    """
    auprc = average_precision_score(labels, scores)

    # F1 at 1% threshold (top 1% flagged as positive)
    threshold_idx = max(1, int(len(scores) * 0.01))
    threshold = np.sort(scores)[-threshold_idx]
    preds = (scores >= threshold).astype(int)
    f1 = f1_score(labels, preds, zero_division=0)

    return {"auprc": auprc, "f1_at_1pct": f1}


def compute_cohort_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    cohorts: dict[str, np.ndarray],
    threshold_pct: float = 0.01,
) -> dict[str, float]:
    """Compute false positive rate per cohort at given threshold.

    Args:
        cohorts: dict of cohort_name -> boolean mask over users
    """
    threshold_idx = max(1, int(len(scores) * threshold_pct))
    threshold = np.sort(scores)[-threshold_idx]
    flagged = scores >= threshold

    fpr = {}
    for name, mask in cohorts.items():
        cohort_human = mask & (labels == 0)
        if cohort_human.sum() > 0:
            fpr[name] = float(flagged[cohort_human].mean())
        else:
            fpr[name] = 0.0
    return fpr


def extract_bot_features(
    bot_events: pd.DataFrame,
    listens_with_sessions: pd.DataFrame,
    emb_dict: dict,
    artist_map: dict,
    h_pop: np.ndarray,
    tau: int = 1800,
) -> np.ndarray:
    """Extract features for synthetic bot users.

    Performs preprocessing (session segmentation, stop times) on bot events
    then uses the parallelized extract_all_features.
    """
    from .preprocess import segment_sessions, compute_stop_times, extract_rewind_events
    from .features import extract_all_features

    bot_listens = segment_sessions(bot_events, tau=tau)
    bot_listens = compute_stop_times(bot_listens)
    bot_rewinds = extract_rewind_events(bot_listens)

    X_bots, _ = extract_all_features(
        bot_listens, bot_events, bot_rewinds,
        emb_dict, artist_map, h_pop,
    )

    # Fill NaN with 0 for bots (conservative)
    X_bots = np.nan_to_num(X_bots, nan=0.0)
    return X_bots


def run_single_experiment(
    X_clean: np.ndarray,
    X_bots: np.ndarray,
    method: str,
    seed: int,
) -> dict:
    """Run a single method on clean + injected data."""
    X_full = np.vstack([X_clean, X_bots])
    labels = np.concatenate([np.zeros(len(X_clean)), np.ones(len(X_bots))])

    if method == "CSS_add":
        result = compute_css(X_full, X_ref=X_clean)
        scores = result["css_add"]
    elif method == "CSS_mult":
        result = compute_css(X_full, X_ref=X_clean)
        scores = result["css_mult"]
    else:
        baseline_results = run_all_baselines(X_full, seed=seed)
        scores = baseline_results[method]

    metrics = compute_metrics(scores, labels)
    return metrics


def full_evaluation(
    X_clean: np.ndarray,
    events: pd.DataFrame,
    artist_map: dict,
    emb_dict: dict,
    h_pop: np.ndarray,
    tau: int = 1800,
    levels: list[int] | None = None,
    contamination_rates: list[float] | None = None,
    n_seeds: int = N_SEEDS,
    methods: list[str] | None = None,
    cache_dir: str = "cache",
) -> pd.DataFrame:
    """Run full evaluation matrix with incremental caching.

    Each (level, contamination, seed) round is cached individually.
    Restart-safe: completed rounds are skipped on re-run.

    Returns DataFrame with columns:
        level, contamination, seed, method, auprc, f1_at_1pct, time_sec
    """
    import os

    if levels is None:
        levels = LEVELS
    if contamination_rates is None:
        contamination_rates = CONTAMINATION_RATES
    if methods is None:
        methods = METHODS

    os.makedirs(cache_dir, exist_ok=True)
    bot_feat_dir = os.path.join(cache_dir, "bot_features")
    os.makedirs(bot_feat_dir, exist_ok=True)
    round_dir = os.path.join(cache_dir, "eval_rounds")
    os.makedirs(round_dir, exist_ok=True)

    n_users = X_clean.shape[0]
    all_results = []

    # Build list of rounds
    rounds = [(l, c, 42 + s) for l in levels for c in contamination_rates for s in range(n_seeds)]
    done = 0

    for level, cont, seed in rounds:
        round_key = f"L{level}_C{cont:.2f}_S{seed}"
        round_file = os.path.join(round_dir, f"{round_key}.csv")

        # Skip if already computed
        if os.path.exists(round_file):
            round_df = pd.read_csv(round_file)
            all_results.append(round_df)
            done += 1
            continue

        n_bots = max(1, int(n_users * cont))
        print(f"  [{done+1}/{len(rounds)}] Level {level}, contamination {cont:.0%}, "
              f"seed {seed}, {n_bots} bots...")

        # Check for cached bot features
        bot_feat_file = os.path.join(bot_feat_dir, f"{round_key}.npy")
        if os.path.exists(bot_feat_file):
            X_bots = np.load(bot_feat_file)
        else:
            bot_events, bot_uids = generate_bots(
                level=level, n_bots=n_bots, events=events,
                artist_map=artist_map, seed=seed,
            )
            X_bots = extract_bot_features(
                bot_events, None, emb_dict, artist_map, h_pop, tau=tau,
            )
            np.save(bot_feat_file, X_bots)

        round_results = []
        for method in methods:
            t0 = time.time()
            metrics = run_single_experiment(X_clean, X_bots, method, seed)
            elapsed = time.time() - t0

            round_results.append({
                "level": level,
                "contamination": cont,
                "seed": seed,
                "method": method,
                "auprc": metrics["auprc"],
                "f1_at_1pct": metrics["f1_at_1pct"],
                "time_sec": elapsed,
            })

        round_df = pd.DataFrame(round_results)
        round_df.to_csv(round_file, index=False)
        all_results.append(round_df)
        done += 1

    return pd.concat(all_results, ignore_index=True)


def aggregate_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate over seeds: mean +/- std for each (level, contamination, method)."""
    agg = results_df.groupby(["level", "contamination", "method"]).agg(
        auprc_mean=("auprc", "mean"),
        auprc_std=("auprc", "std"),
        f1_mean=("f1_at_1pct", "mean"),
        f1_std=("f1_at_1pct", "std"),
        time_mean=("time_sec", "mean"),
    ).reset_index()
    return agg


def ablation_study(
    X_clean: np.ndarray,
    events: pd.DataFrame,
    artist_map: dict,
    emb_dict: dict,
    h_pop: np.ndarray,
    level: int = 2,
    contamination: float = 0.05,
    n_seeds: int = 3,
    tau: int = 1800,
) -> pd.DataFrame:
    """Ablation: remove one modality at a time and measure AUPRC.

    Modalities:
        0: Session topology (f1, f2)     → cols 0, 1
        1: Rewind behavior (f3-f5)       → cols 2, 3, 4
        2: Economic concentration (f6-f7) → cols 5, 6
        3: Event type entropy (f8)        → col 7
        4: Content graph (f9-f11)         → cols 8, 9, 10
    """
    modality_cols = {
        "Session topology": [0, 1],
        "Rewind behavior": [2, 3, 4],
        "Economic concentration": [5, 6],
        "Event type entropy": [7],
        "Content graph": [8, 9, 10],
    }

    n_users = X_clean.shape[0]
    n_bots = max(1, int(n_users * contamination))
    results = []

    for modality_name, cols_to_remove in modality_cols.items():
        for seed_idx in range(n_seeds):
            seed = 42 + seed_idx
            bot_events, _ = generate_bots(level, n_bots, events, artist_map, seed=seed)
            X_bots = extract_bot_features(bot_events, None, emb_dict, artist_map, h_pop, tau)

            # Zero out ablated columns
            X_clean_abl = X_clean.copy()
            X_bots_abl = X_bots.copy()
            for col in cols_to_remove:
                X_clean_abl[:, col] = 0
                X_bots_abl[:, col] = 0

            for method in ["CSS_add", "CSS_mult"]:
                metrics = run_single_experiment(X_clean_abl, X_bots_abl, method, seed)
                results.append({
                    "ablated_modality": modality_name,
                    "seed": seed,
                    "method": method,
                    "auprc": metrics["auprc"],
                })

    return pd.DataFrame(results)
