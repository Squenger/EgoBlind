"""Generate reproducible debug_20.csv and eval_subset.csv from EgoBlind test CSV."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def build_debug_split(df: pd.DataFrame, n: int = 20, n_videos: int = 8, seed: int = 42) -> pd.DataFrame:
    """Sample `n` questions spread across `n_videos` distinct videos.

    Args:
        df: Full EgoBlind test DataFrame (must contain `video_name`).
        n: Total number of questions to select.
        n_videos: Target number of unique videos (constrained to [5, 10]).
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with `n` rows spanning `n_videos` unique videos.
    """
    rng = np.random.default_rng(seed)
    # Pick videos with >= 3 questions so `n_videos` easily covers `n` questions.
    counts = df["video_name"].value_counts()
    eligible = counts[counts >= 3].index.to_numpy()
    videos = rng.choice(eligible, size=n_videos, replace=False)
    pool = df[df["video_name"].isin(videos)]

    # Take 1 question per video first to guarantee all `n_videos` appear, then fill up to `n`.
    picked = [int(rng.choice(pool.index[pool["video_name"] == v])) for v in videos]
    rest = rng.choice(pool.index.difference(picked), size=n - len(picked), replace=False)
    out = df.loc[sorted(picked + rest.tolist())].copy()

    assert len(out) == n and 5 <= out["video_name"].nunique() <= 10
    return out


def build_eval_subset(df: pd.DataFrame, n_safety: int = 100, n_other: int = 50, seed: int = 42) -> pd.DataFrame:
    """Build evaluation subset: all navigation + `n_safety` safety + `n_other` stratified others.

    Args:
        df: Full EgoBlind test DataFrame (must contain `type`).
        n_safety: Number of `safety warnings` questions to sample.
        n_other: Approximate total number of questions stratified across remaining categories.
        seed: Random seed for reproducibility.

    Returns:
        Stratified evaluation DataFrame preserving original columns and row order.
    """
    # Normalize `type` the same way eval.py does (fixes 'Information reading' casing).
    cats = df["type"].astype(str).str.strip().str.lower().str.rstrip(".")

    nav_df = df[cats == "navigation"]
    safety_df = df[cats == "safety warnings"].sample(n=n_safety, random_state=seed)

    # Proportional sampling across all other categories (~n_other total).
    other_mask = ~cats.isin(["navigation", "safety warnings"])
    other_total = int(other_mask.sum())
    other_parts = []
    for cat, group in df[other_mask].groupby(cats[other_mask]):
        k = max(1, round(len(group) / other_total * n_other))
        other_parts.append(group.sample(n=min(k, len(group)), random_state=seed))

    return pd.concat([nav_df, safety_df, *other_parts]).sort_index().copy()


def main() -> None:
    """CLI entry point: read test CSV, write debug_20.csv and eval_subset.csv."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Create EgoBlind debug and eval splits.")
    parser.add_argument("--input_csv", type=Path, default=root / "test_half_release.csv")
    parser.add_argument("--output_dir", type=Path, default=root / "my_project/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    debug_df = build_debug_split(df, seed=args.seed)
    eval_df = build_eval_subset(df, seed=args.seed)

    debug_df.to_csv(args.output_dir / "debug_20.csv", index=False)
    eval_df.to_csv(args.output_dir / "eval_subset.csv", index=False)

    print(f"debug_20.csv: {len(debug_df)} rows, {debug_df['video_name'].nunique()} videos")
    print(f"eval_subset.csv: {len(eval_df)} rows, {eval_df['video_name'].nunique()} videos")


if __name__ == "__main__":
    main()
