"""Module 1: Data loading and preprocessing.

Loads YAMBDA-50M data, segments sessions, extracts rewind events,
and computes stop times.
"""

import numpy as np
import pandas as pd
from datasets import load_dataset, DatasetDict
from tqdm.auto import tqdm


def _load_parquet(data_dir: str, file: str) -> pd.DataFrame:
    data = load_dataset("yandex/yambda", data_dir=data_dir, data_files=f"{file}.parquet")
    assert isinstance(data, DatasetDict)
    return data["train"].to_pandas()


def load_data():
    """Load all YAMBDA-50M tables.

    Returns (events, artists, albums, embeddings) DataFrames.
    """
    events = _load_parquet("flat/50m", "multi_event")
    artists = _load_parquet("", "artist_item_mapping")
    albums = _load_parquet("", "album_item_mapping")
    embeddings = _load_parquet("", "embeddings")
    return events, artists, albums, embeddings


def segment_sessions(events: pd.DataFrame, tau: int = 1800) -> pd.DataFrame:
    """Assign session IDs to events based on inactivity gap > tau seconds.

    Only listen events are used for session segmentation.
    Adds 'session_id' column to listen events.
    """
    listens = events[events["event_type"] == "listen"].copy()
    listens = listens.sort_values(["uid", "timestamp"])

    gaps = listens.groupby("uid")["timestamp"].diff()
    listens["new_session"] = (gaps > tau) | (gaps.isna())
    listens["session_id"] = listens.groupby("uid")["new_session"].cumsum()
    listens.drop(columns=["new_session"], inplace=True)

    return listens


def extract_rewind_events(listens: pd.DataFrame) -> pd.DataFrame:
    """Extract rewind events: played_ratio_pct > 100 and not exact multiples of 100."""
    mask = (listens["played_ratio_pct"] > 100) & (listens["played_ratio_pct"] % 100 != 0)
    return listens[mask].copy()


def compute_stop_times(listens: pd.DataFrame) -> pd.DataFrame:
    """Add stop_time column: played_ratio_pct / 100 * track_length_seconds."""
    listens = listens.copy()
    listens["stop_time"] = listens["played_ratio_pct"] / 100.0 * listens["track_length_seconds"]
    return listens


def build_embedding_dict(embeddings: pd.DataFrame, item_ids: set) -> dict:
    """Build item_id -> embedding vector dict, filtered to relevant items.

    Uses 'normalized_embed' column (pre-normalized for cosine similarity).
    """
    filtered = embeddings[embeddings["item_id"].isin(item_ids)].reset_index(drop=True)
    col = "normalized_embed" if "normalized_embed" in filtered.columns else "embed"
    ids = filtered["item_id"].values

    # Build in chunks to show progress and avoid peak memory spike
    chunk_size = 50_000
    n = len(filtered)
    dim = len(filtered[col].iloc[0])
    vectors = np.empty((n, dim), dtype=np.float32)
    for start in tqdm(range(0, n, chunk_size), desc="Building embeddings"):
        end = min(start + chunk_size, n)
        vectors[start:end] = np.array(filtered[col].iloc[start:end].tolist(), dtype=np.float32)

    return dict(zip(ids, vectors))


def build_artist_map(artists: pd.DataFrame) -> dict:
    """Build item_id -> primary artist_id mapping (first artist per item)."""
    primary = artists.drop_duplicates(subset="item_id", keep="first")
    return dict(zip(primary["item_id"], primary["artist_id"]))


def preprocess(tau: int = 1800):
    """Full preprocessing pipeline.

    Returns:
        listens: DataFrame with session_id and stop_time (listen events only)
        all_events: full events DataFrame (for event type entropy)
        rewinds: DataFrame of rewind events
        emb_dict: item_id -> embedding vector
        artist_map: item_id -> artist_id
    """
    print("[1/6] Loading data...")
    events, artists, albums, embeddings = load_data()

    print("[2/6] Segmenting sessions...")
    listens = segment_sessions(events, tau=tau)

    print("[3/6] Computing stop times...")
    listens = compute_stop_times(listens)

    print("[4/6] Extracting rewind events...")
    rewinds = extract_rewind_events(listens)

    print("[5/6] Building embedding dict...")
    item_ids = set(events["item_id"].unique())
    emb_dict = build_embedding_dict(embeddings, item_ids)

    print("[6/6] Building artist map...")
    artist_map = build_artist_map(artists)

    print(f"Done: {len(listens):,} listens, "
          f"{len(rewinds):,} rewinds, {len(emb_dict):,} embeddings")

    return listens, events, rewinds, emb_dict, artist_map
