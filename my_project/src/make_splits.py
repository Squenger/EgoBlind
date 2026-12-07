"""Generate reproducible debug and evaluation splits from the EgoBlind test CSV.

Outputs:
  - my_project/splits/debug_20.csv: 20 questions distributed across 5 to 10 videos (seed=42).
  - my_project/splits/eval_subset.csv: all 'navigation' questions + 100 'safety warnings'
    + 50 stratified questions across the remaining categories (seed=42).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_category(series: pd.Series) -> pd.Series:
    """Match the category normalization used in eval.py."""
    return series.astype(str).str.strip().str.lower().str.rstrip(".")


def detect_column(columns: list[str], candidates: list[str], label: str) -> str:
    lower_map = {col.lower(): col for col in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"Could not detect {label} column from {columns}")


def find_category(categories: list[str], target: str) -> str:
    target_norm = target.strip().lower()
    for cat in categories:
        if cat == target_norm:
            return cat
    for cat in categories:
        if target_norm in cat or cat in target_norm:
            return cat
    raise ValueError(f"Could not match category '{target}' in {categories}")


def proportional_allocation(counts: dict[str, int], total_n: int) -> dict[str, int]:
    """Allocate `total_n` samples across categories proportionally (largest-remainder)."""
    total_available = sum(counts.values())
    if total_n >= total_available:
        return dict(counts)

    exact = {k: (v / total_available) * total_n for k, v in counts.items()}
    alloc = {k: min(counts[k], int(np.floor(val))) for k, val in exact.items()}

    # Ensure every non-empty category gets at least 1 sample if budget permits.
    if total_n >= len(counts):
        for k, avail in counts.items():
            if avail > 0 and alloc[k] == 0:
                alloc[k] = 1

    # Adjust up or down to hit exact `total_n`.
    remainders = sorted(
        counts.keys(),
        key=lambda k: (exact[k] - np.floor(exact[k]), counts[k]),
        reverse=True,
    )
    while sum(alloc.values()) < total_n:
        for k in remainders:
            if sum(alloc.values()) >= total_n:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1

    while sum(alloc.values()) > total_n:
        for k in reversed(remainders):
            if sum(alloc.values()) <= total_n:
                break
            if alloc[k] > 1:
                alloc[k] -= 1

    return alloc


def build_debug_split(
    df: pd.DataFrame,
    video_col: str,
    n_questions: int = 20,
    min_videos: int = 5,
    max_videos: int = 10,
    target_videos: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Select `n_questions` questions spread across [min_videos, max_videos] videos."""
    rng = np.random.default_rng(seed)
    video_counts = df[video_col].value_counts()

    # Prefer videos with >= 3 questions so `target_videos` easily covers `n_questions`.
    eligible = video_counts[video_counts >= 3].index.tolist()
    if len(eligible) < target_videos:
        eligible = video_counts[video_counts >= 2].index.tolist()
    if len(eligible) < min_videos:
        eligible = video_counts.index.tolist()

    n_vids = min(max(target_videos, min_videos), max_videos, len(eligible))

    # Pick videos until their combined question count is >= n_questions.
    shuffled_videos = list(rng.permutation(eligible))
    selected_videos: list = []
    total_q = 0
    for vid in shuffled_videos:
        selected_videos.append(vid)
        total_q += int(video_counts[vid])
        if len(selected_videos) >= n_vids and total_q >= n_questions:
            break
    if len(selected_videos) > max_videos:
        # Fallback: take top-count videos within [min_videos, max_videos].
        selected_videos = video_counts.index[:max_videos].tolist()

    pool = df[df[video_col].isin(selected_videos)].copy()

    # Guarantee at least 1 question per selected video, then fill the remainder.
    chosen_indices: list[int] = []
    for vid in selected_videos:
        vid_indices = pool.index[pool[video_col] == vid].to_numpy()
        pick = int(rng.choice(vid_indices))
        chosen_indices.append(pick)

    remaining_needed = n_questions - len(chosen_indices)
    if remaining_needed > 0:
        remaining_pool = pool.index.difference(chosen_indices).to_numpy()
        extra = rng.choice(remaining_pool, size=remaining_needed, replace=False)
        chosen_indices.extend(int(i) for i in extra)

    debug_df = df.loc[sorted(chosen_indices)].copy()
    n_unique = debug_df[video_col].nunique()
    assert len(debug_df) == n_questions, f"Expected {n_questions} rows, got {len(debug_df)}"
    assert min_videos <= n_unique <= max_videos, (
        f"Expected {min_videos}-{max_videos} unique videos, got {n_unique}"
    )
    return debug_df


def build_eval_subset(
    df: pd.DataFrame,
    cat_col: str,
    n_safety: int = 100,
    n_other: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """All Navigation + ~100 Safety Warnings + ~50 stratified across other categories."""
    norm_cats = normalize_category(df[cat_col])
    unique_cats = sorted(norm_cats.unique().tolist())

    nav_cat = find_category(unique_cats, "navigation")
    safety_cat = find_category(unique_cats, "safety warnings")
    other_cats = [c for c in unique_cats if c not in (nav_cat, safety_cat)]

    parts: list[pd.DataFrame] = []

    # 1. All Navigation questions
    nav_df = df[norm_cats == nav_cat]
    parts.append(nav_df)

    # 2. Sample of Safety Warnings
    safety_df = df[norm_cats == safety_cat]
    safety_sample = safety_df.sample(n=min(n_safety, len(safety_df)), random_state=seed)
    parts.append(safety_sample)

    # 3. Stratified sample across remaining categories
    other_counts = {c: int((norm_cats == c).sum()) for c in other_cats}
    other_alloc = proportional_allocation(other_counts, n_other)
    for idx, cat in enumerate(other_cats):
        cat_df = df[norm_cats == cat]
        k = other_alloc[cat]
        if k > 0:
            parts.append(cat_df.sample(n=k, random_state=seed + idx + 1))

    eval_df = pd.concat(parts, axis=0).sort_index().copy()
    return eval_df


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Create EgoBlind debug and eval splits.")
    parser.add_argument(
        "--input_csv",
        type=Path,
        default=repo_root / "test_half_release.csv",
        help="Path to the EgoBlind test split CSV (default: test_half_release.csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=repo_root / "my_project" / "splits",
        help="Directory where split CSVs will be saved.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    video_col = detect_column(list(df.columns), ["video_name", "video_id", "video"], "video")
    cat_col = detect_column(list(df.columns), ["type", "category", "question_type"], "category")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    debug_df = build_debug_split(df, video_col=video_col, seed=args.seed)
    eval_df = build_eval_subset(df, cat_col=cat_col, seed=args.seed)

    debug_path = args.output_dir / "debug_20.csv"
    eval_path = args.output_dir / "eval_subset.csv"

    debug_df.to_csv(debug_path, index=False)
    eval_df.to_csv(eval_path, index=False)

    print(f"Input CSV: {args.input_csv.name} ({len(df)} rows, {df[video_col].nunique()} videos)")
    print(f"Columns: {list(df.columns)}")
    print("\nNormalized category counts in input CSV:")
    print(normalize_category(df[cat_col]).value_counts().to_string())

    print(
        f"\nSaved {debug_path.relative_to(repo_root)}: "
        f"{len(debug_df)} rows, {debug_df[video_col].nunique()} unique videos"
    )
    print(normalize_category(debug_df[cat_col]).value_counts().to_string())

    print(
        f"\nSaved {eval_path.relative_to(repo_root)}: "
        f"{len(eval_df)} rows, {eval_df[video_col].nunique()} unique videos"
    )
    print(normalize_category(eval_df[cat_col]).value_counts().to_string())


if __name__ == "__main__":
    main()
