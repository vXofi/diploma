"""Module 6a: Synthetic bot generation.

Generates synthetic bot events at 3 complexity tiers and injects
them into the dataset for evaluation.
"""

import numpy as np
import pandas as pd


def _sample_n_events(rng: np.random.Generator, real_counts: np.ndarray, n: int) -> np.ndarray:
    """Sample number of events per bot from real distribution."""
    return rng.choice(real_counts, size=n, replace=True)


def generate_tier1_bot(
    rng: np.random.Generator,
    n_events: int,
    target_artist_items: list[int],
    base_timestamp: int,
) -> pd.DataFrame:
    """Tier 1: Naive bot.

    - Fixed played_ratio_pct near monetization boundary (~100-105)
    - Single target artist
    - Regular intervals (low variance)
    - Only listen events, no engagement
    """
    item_ids = rng.choice(target_artist_items, size=n_events, replace=True)

    # Regular intervals with very low variance (bot-like)
    base_gap = 200  # ~3.3 min between events
    gaps = np.full(n_events, base_gap) + rng.integers(-5, 6, size=n_events)
    timestamps = base_timestamp + np.cumsum(gaps)

    # Fixed pct near 100
    played_ratio_pct = 100.0 + rng.uniform(-2, 5, size=n_events)
    played_ratio_pct = np.clip(played_ratio_pct, 0, 159)

    return pd.DataFrame({
        "timestamp": timestamps.astype(np.uint32),
        "item_id": item_ids.astype(np.uint32),
        "is_organic": np.zeros(n_events, dtype=np.uint8),
        "played_ratio_pct": played_ratio_pct,
        "track_length_seconds": rng.uniform(150, 250, size=n_events),
        "event_type": "listen",
    })


def generate_tier2_bot(
    rng: np.random.Generator,
    n_events: int,
    target_artist_items: list[int],
    other_items: list[int],
    base_timestamp: int,
) -> pd.DataFrame:
    """Tier 2: Masked bot.

    - played_ratio_pct from shifted distribution (mu~100, sigma~10)
    - 70% target artist + 30% random masking
    - Variable intervals with noise
    - Rare likes (1-2%)
    """
    n_target = int(n_events * 0.7)
    n_mask = n_events - n_target

    target_ids = rng.choice(target_artist_items, size=n_target, replace=True)
    mask_ids = rng.choice(other_items, size=n_mask, replace=True)
    item_ids = np.concatenate([target_ids, mask_ids])

    # Variable intervals
    gaps = rng.exponential(scale=300, size=n_events).astype(int) + 30
    timestamps = base_timestamp + np.cumsum(gaps)

    # Shuffle to interleave target and masking
    order = rng.permutation(n_events)
    item_ids = item_ids[order]
    timestamps = np.sort(timestamps)  # keep chronological

    # Shifted pct distribution
    played_ratio_pct = rng.normal(100, 10, size=n_events)
    played_ratio_pct = np.clip(played_ratio_pct, 0, 159)

    # Event types: mostly listen, rare likes
    event_types = np.full(n_events, "listen", dtype=object)
    n_likes = max(1, int(n_events * rng.uniform(0.01, 0.02)))
    like_indices = rng.choice(n_events, size=n_likes, replace=False)
    event_types[like_indices] = "like"

    return pd.DataFrame({
        "timestamp": timestamps.astype(np.uint32),
        "item_id": item_ids.astype(np.uint32),
        "is_organic": rng.choice([0, 1], size=n_events, p=[0.7, 0.3]).astype(np.uint8),
        "played_ratio_pct": played_ratio_pct,
        "track_length_seconds": rng.uniform(120, 300, size=n_events),
        "event_type": event_types,
    })


def generate_tier3_bot(
    rng: np.random.Generator,
    n_events: int,
    target_artist_items: list[int],
    other_items: list[int],
    pop_pct_distribution: np.ndarray,
    base_timestamp: int,
) -> pd.DataFrame:
    """Tier 3: Sophisticated bot with nursery phase.

    - Nursery phase (first 20%): wide artist distribution, population-like pct
    - Gradual shift to target artists
    - Rewinds with artificially low variance
    - Some engagement (likes, rare dislikes)
    """
    n_nursery = int(n_events * 0.2)
    n_targeting = n_events - n_nursery

    # Nursery phase: wide distribution
    nursery_items = rng.choice(other_items, size=n_nursery, replace=True)
    nursery_pct = rng.choice(pop_pct_distribution, size=n_nursery, replace=True)

    # Targeting phase: gradual shift
    # Linear interpolation: start 50% target, end 90% target
    target_fracs = np.linspace(0.5, 0.9, n_targeting)
    targeting_items = []
    for frac in target_fracs:
        if rng.random() < frac:
            targeting_items.append(rng.choice(target_artist_items))
        else:
            targeting_items.append(rng.choice(other_items))
    targeting_items = np.array(targeting_items)

    # Targeting pct: population-like but with low-variance rewinds
    targeting_pct = rng.choice(pop_pct_distribution, size=n_targeting, replace=True)
    # Add some rewinds with low variance
    n_rewinds = int(n_targeting * 0.02)
    if n_rewinds > 0:
        rewind_idx = rng.choice(n_targeting, size=n_rewinds, replace=False)
        targeting_pct[rewind_idx] = 110 + rng.uniform(-1, 1, size=n_rewinds)  # low var

    item_ids = np.concatenate([nursery_items, targeting_items])
    played_ratio_pct = np.concatenate([nursery_pct, targeting_pct])
    played_ratio_pct = np.clip(played_ratio_pct, 0, 159)

    # Variable but somewhat regular intervals
    gaps = rng.lognormal(mean=5.5, sigma=0.8, size=n_events).astype(int) + 10
    timestamps = base_timestamp + np.cumsum(gaps)

    # Event types with some engagement
    event_types = np.full(n_events, "listen", dtype=object)
    n_likes = max(1, int(n_events * rng.uniform(0.02, 0.04)))
    n_dislikes = max(0, int(n_events * rng.uniform(0.002, 0.005)))
    like_idx = rng.choice(n_events, size=n_likes, replace=False)
    event_types[like_idx] = "like"
    remaining = np.setdiff1d(np.arange(n_events), like_idx)
    if n_dislikes > 0 and len(remaining) > n_dislikes:
        dislike_idx = rng.choice(remaining, size=n_dislikes, replace=False)
        event_types[dislike_idx] = "dislike"

    return pd.DataFrame({
        "timestamp": timestamps.astype(np.uint32),
        "item_id": item_ids.astype(np.uint32),
        "is_organic": rng.choice([0, 1], size=n_events, p=[0.5, 0.5]).astype(np.uint8),
        "played_ratio_pct": played_ratio_pct,
        "track_length_seconds": rng.uniform(100, 350, size=n_events),
        "event_type": event_types,
    })


def generate_bots(
    level: int,
    n_bots: int,
    events: pd.DataFrame,
    artist_map: dict,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic bot events.

    Args:
        level: bot complexity tier (1, 2, or 3)
        n_bots: number of bots to generate
        events: real events for deriving distributions
        artist_map: item_id -> artist_id mapping
        seed: random seed

    Returns:
        bot_events: DataFrame of synthetic events with 'uid' column
        bot_uids: array of synthetic user IDs
    """
    rng = np.random.default_rng(seed)

    # Derive real distributions
    real_user_counts = events.groupby("uid").size().values
    listen_events = events[events["event_type"] == "listen"]
    pop_pct = listen_events["played_ratio_pct"].dropna().values

    # Select target artists (top 100 by play count)
    item_artists = pd.Series(events["item_id"].values).map(artist_map).dropna()
    top_artists = item_artists.value_counts().head(100).index.tolist()

    # Build item pools per artist
    inv_map = {}
    for iid, aid in artist_map.items():
        inv_map.setdefault(aid, []).append(iid)

    all_items = events["item_id"].unique().tolist()
    max_uid = events["uid"].max()
    base_timestamp = int(events["timestamp"].max()) + 1

    bot_frames = []
    bot_uids = []

    for b in range(n_bots):
        uid = max_uid + 1 + b
        bot_uids.append(uid)

        target_artist = rng.choice(top_artists)
        target_items = inv_map.get(target_artist, all_items[:100])
        n_events = int(_sample_n_events(rng, real_user_counts, 1)[0])
        n_events = max(50, n_events)  # at least 50 events

        if level == 1:
            df = generate_tier1_bot(rng, n_events, target_items, base_timestamp + b * 100000)
        elif level == 2:
            df = generate_tier2_bot(rng, n_events, target_items, all_items, base_timestamp + b * 100000)
        elif level == 3:
            df = generate_tier3_bot(rng, n_events, target_items, all_items, pop_pct, base_timestamp + b * 100000)
        else:
            raise ValueError(f"Unknown bot level: {level}")

        df["uid"] = np.uint32(uid)
        bot_frames.append(df)

    bot_events = pd.concat(bot_frames, ignore_index=True)
    return bot_events, np.array(bot_uids, dtype=np.uint32)
