"""Module 2: Feature extraction.

Computes 11 behavioral features per user across 5 modalities.
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, entropy, ConstantInputWarning
from numpy.linalg import norm
from tqdm.auto import tqdm


# Stop-time histogram bins: 0 to 600 sec in 5-sec increments
HIST_BINS = np.arange(0, 605, 5)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _gini(x: np.ndarray) -> float:
    if len(x) <= 1 or x.sum() == 0:
        return 0.0
    x = np.sort(x).astype(np.float64)
    n = len(x)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * x) - (n + 1) * np.sum(x)) / (n * np.sum(x)))


def compute_population_histogram(listens: pd.DataFrame) -> np.ndarray:
    """Compute population-level stop time histogram for f6 reference."""
    stop_times = listens["stop_time"].dropna()
    stop_times = stop_times[stop_times <= 600]
    h_pop, _ = np.histogram(stop_times, bins=HIST_BINS, density=True)
    # Laplace smoothing
    h_pop = h_pop + 1e-10
    h_pop = h_pop / h_pop.sum()
    return h_pop


def extract_user_features(
    uid: int,
    user_listens: pd.DataFrame,
    user_all_events: pd.DataFrame,
    user_rewinds: pd.DataFrame,
    emb_dict: dict,
    artist_map: dict,
    h_pop: np.ndarray,
) -> np.ndarray:
    """Extract 11 features for a single user.

    Returns array of shape (11,). NaN for features that cannot be computed.
    """
    f = np.full(11, np.nan)
    N = len(user_listens)
    if N == 0:
        return f

    # --- Modality 1: Session topology ---
    sessions = user_listens.groupby("session_id")
    session_durations = sessions["timestamp"].apply(lambda t: t.max() - t.min()).values
    session_starts = sessions["timestamp"].min().sort_values().values

    # f1: Var(log(durations))
    pos_durations = session_durations[session_durations > 0]
    if len(pos_durations) >= 2:
        f[0] = np.var(np.log(pos_durations.astype(np.float64)))
    else:
        f[0] = 0.0

    # f2: Var(log(gaps))
    if len(session_starts) >= 2:
        gaps = np.diff(session_starts).astype(np.float64)
        pos_gaps = gaps[gaps > 0]
        if len(pos_gaps) >= 2:
            f[1] = np.var(np.log(pos_gaps))
        else:
            f[1] = 0.0
    else:
        f[1] = 0.0

    # --- Modality 2: Rewind behavior ---
    n_rewinds = len(user_rewinds)
    # f3: rewind frequency
    f[2] = n_rewinds / N

    # f4: Var(rewind pct)
    if n_rewinds >= 2:
        f[3] = np.var(user_rewinds["played_ratio_pct"].values.astype(np.float64))
    else:
        f[3] = 0.0

    # f5: Spearman(pct, cos(v_e, v_bar_u))
    # Pre-compute user centroid (reused for f10, f11)
    user_item_ids = user_listens["item_id"].values
    user_emb_mask = np.array([iid in emb_dict for iid in user_item_ids])
    user_embs_array = None
    v_bar = None
    if user_emb_mask.any():
        user_embs_array = np.array([emb_dict[iid] for iid in user_item_ids[user_emb_mask]])
        v_bar = user_embs_array.mean(axis=0)

    if n_rewinds >= 3 and v_bar is not None:
        rew_items = user_rewinds["item_id"].values
        rew_pcts = user_rewinds["played_ratio_pct"].values
        rew_has_emb = np.array([iid in emb_dict for iid in rew_items])
        if rew_has_emb.sum() >= 3:
            rew_embs = np.array([emb_dict[iid] for iid in rew_items[rew_has_emb]])
            v_bar_norm = norm(v_bar)
            if v_bar_norm > 0:
                sims = rew_embs @ v_bar / (np.linalg.norm(rew_embs, axis=1) * v_bar_norm + 1e-10)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConstantInputWarning)
                    corr, _ = spearmanr(rew_pcts[rew_has_emb], sims)
                f[4] = corr if not np.isnan(corr) else 0.0

    # --- Modality 3: Economic concentration ---
    # f6: KL divergence of stop time histogram
    stop_times = user_listens["stop_time"].dropna()
    stop_times = stop_times[stop_times <= 600]
    if len(stop_times) >= 10:
        h_u, _ = np.histogram(stop_times, bins=HIST_BINS, density=True)
        h_u = h_u + 1e-10
        h_u = h_u / h_u.sum()
        f[5] = float(entropy(h_u, h_pop))
    else:
        f[5] = 0.0

    # f7: CTI@3
    valid_st = user_listens.dropna(subset=["stop_time"])
    if len(valid_st) > 0:
        mapped_artists = valid_st["item_id"].map(artist_map)
        valid_mask = mapped_artists.notna()
        if valid_mask.any():
            artist_time_series = valid_st.loc[valid_mask].groupby(mapped_artists[valid_mask])["stop_time"].sum()
            total_time = artist_time_series.sum()
            if total_time > 0:
                top3 = artist_time_series.nlargest(3).sum()
                f[6] = float(top3 / total_time)
            else:
                f[6] = 0.0
        else:
            f[6] = 0.0
    else:
        f[6] = 0.0

    # --- Modality 4: Event type entropy ---
    # f8: Shannon entropy of event types
    event_counts = user_all_events["event_type"].value_counts()
    probs = event_counts.values / event_counts.values.sum()
    f[7] = float(entropy(probs, base=2))

    # --- Modality 5: Content graph ---
    # f9: Gini coefficient of artist play counts
    mapped = pd.Series(user_item_ids).map(artist_map)
    valid = mapped.dropna()
    if len(valid) > 0:
        counts = valid.value_counts().values.astype(np.float64)
        f[8] = _gini(counts)
    else:
        f[8] = 0.0

    # f10: breadth (mean cosine distance from centroid)
    if user_embs_array is not None and len(user_embs_array) >= 2 and v_bar is not None:
        v_bar_norm = norm(v_bar)
        if v_bar_norm > 0:
            norms = np.linalg.norm(user_embs_array, axis=1)
            valid_norms = norms > 0
            if valid_norms.any():
                sims = (user_embs_array[valid_norms] @ v_bar) / (norms[valid_norms] * v_bar_norm)
                f[9] = float(np.mean(1.0 - sims))

    # f11: session centroid drift
    if user_embs_array is not None and len(user_embs_array) >= 2:
        session_ids = user_listens.loc[user_listens.index[user_emb_mask], "session_id"].values
        unique_sids = np.unique(session_ids)
        if len(unique_sids) >= 2:
            centroids = []
            for sid in sorted(unique_sids):
                mask = session_ids == sid
                centroids.append(user_embs_array[mask].mean(axis=0))
            centroids = np.array(centroids)
            c_norms = np.linalg.norm(centroids, axis=1)
            drifts = []
            for j in range(len(centroids) - 1):
                if c_norms[j] > 0 and c_norms[j + 1] > 0:
                    sim = np.dot(centroids[j], centroids[j + 1]) / (c_norms[j] * c_norms[j + 1])
                    drifts.append(1.0 - sim)
            if drifts:
                f[10] = float(np.mean(drifts))

    return f


def _process_user_batch(
    uid_batch,
    listens_dict: dict,
    events_dict: dict,
    rewinds_dict: dict,
    emb_dict: dict,
    artist_map: dict,
    h_pop: np.ndarray,
    empty_df: pd.DataFrame,
) -> list[np.ndarray]:
    """Process a batch of users."""
    results = []
    for uid in uid_batch:
        results.append(extract_user_features(
            uid,
            listens_dict.get(uid, empty_df),
            events_dict.get(uid, empty_df),
            rewinds_dict.get(uid, empty_df),
            emb_dict, artist_map, h_pop,
        ))
    return results


def extract_all_features(
    listens: pd.DataFrame,
    all_events: pd.DataFrame,
    rewinds: pd.DataFrame,
    emb_dict: dict,
    artist_map: dict,
    h_pop: np.ndarray,
    n_jobs: int = -1,
    batch_size: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features for all users (parallelized).

    Args:
        n_jobs: number of parallel workers (-1 = 2x CPU cores). Set to 1 for serial.
        batch_size: users per batch (smaller = better load balancing).

    Returns:
        X: feature matrix (N_users, 11)
        uids: array of user IDs corresponding to rows
    """
    uids = np.sort(all_events["uid"].unique())

    # Pre-group into dicts of DataFrames (avoids repeated .get_group() under GIL)
    print("Pre-grouping data...")
    listens_dict = dict(iter(listens.groupby("uid")))
    events_dict = dict(iter(all_events.groupby("uid")))
    rewinds_dict = dict(iter(rewinds.groupby("uid")))
    empty_df = pd.DataFrame()

    # Split uids into batches
    uid_batches = [uids[i:i + batch_size] for i in range(0, len(uids), batch_size)]

    if n_jobs == 1:
        # Serial mode
        all_results = []
        for batch in tqdm(uid_batches, desc="Extracting features"):
            all_results.extend(_process_user_batch(
                batch, listens_dict, events_dict, rewinds_dict,
                emb_dict, artist_map, h_pop, empty_df,
            ))
    else:
        # Threads share memory — no serialization of emb_dict (~400MB).
        # Oversubscribe 2x: threads yield GIL during numpy ops,
        # so more threads = more work ready when GIL is free.
        cpu = os.cpu_count() or 4
        max_workers = cpu * 2 if n_jobs == -1 else n_jobs
        ordered_results = [None] * len(uid_batches)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for i, batch in enumerate(uid_batches):
                f = executor.submit(
                    _process_user_batch,
                    batch, listens_dict, events_dict, rewinds_dict,
                    emb_dict, artist_map, h_pop, empty_df,
                )
                futures[f] = i

            for f in tqdm(as_completed(futures), total=len(futures), desc="Extracting features"):
                ordered_results[futures[f]] = f.result()

        all_results = []
        for br in ordered_results:
            all_results.extend(br)

    X = np.array(all_results)

    # Fill NaN with column medians
    for col in range(11):
        col_data = X[:, col]
        mask = np.isnan(col_data)
        if mask.any():
            median_val = np.nanmedian(col_data)
            X[mask, col] = median_val

    return X, uids


FEATURE_NAMES = [
    "session_duration_var",     # f1
    "inter_session_gap_var",    # f2
    "rewind_frequency",         # f3
    "rewind_pct_var",           # f4
    "rewind_content_corr",      # f5
    "stop_time_divergence",     # f6
    "cti_at_3",                 # f7
    "event_type_entropy",       # f8
    "gini_artist",              # f9
    "taste_breadth",            # f10
    "centroid_drift",           # f11
]
