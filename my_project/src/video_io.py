"""Strictly causal video frame loading using decord.VideoReader."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

try:
    from decord import VideoReader, cpu
except ImportError:  # pragma: no cover - allows importing module metadata without decord
    VideoReader = None
    cpu = None


def _get_frame_timestamps(vr: "VideoReader") -> np.ndarray:
    """Return 1D float64 array of start timestamps (seconds) for all frames."""
    num_frames = len(vr)
    if num_frames == 0:
        return np.array([], dtype=np.float64)

    try:
        ts_pairs = vr.get_frame_timestamp(np.arange(num_frames))
        pts = np.asarray(ts_pairs[:, 0], dtype=np.float64)
        if len(pts) == num_frames and np.all(np.isfinite(pts)):
            return pts
    except Exception:
        pass

    native_fps = float(vr.get_avg_fps())
    if native_fps <= 0:
        raise ValueError("Unable to determine valid video FPS or frame timestamps.")
    return np.arange(num_frames, dtype=np.float64) / native_fps


def load_causal_frames(
    video_path: Union[str, Path],
    t_q: float,
    fps: float = 2.0,
) -> tuple[np.ndarray, list[float]]:
    """Load RGB frames strictly up to timestamp `t_q` (in seconds) at `fps`.

    Strict causality guarantee:
      - No frame with timestamp > t_q is ever decoded or returned.
      - If t_q exceeds the video duration, sampling stops cleanly at the last frame.

    Args:
        video_path: Path to the video file.
        t_q: Query timestamp in seconds (e.g. `start-time/s` from EgoBlind CSV).
        fps: Target uniform sampling rate in frames per second (must be > 0).

    Returns:
        (frames, timestamps):
            - frames: numpy ndarray of shape (T, H, W, 3), dtype uint8, RGB.
            - timestamps: list of T floats (seconds), all strictly <= t_q.
    """
    if VideoReader is None or cpu is None:
        raise ImportError(
            "decord is required for load_causal_frames. Install it with `pip install decord`."
        )
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    t_q = float(t_q)
    vr = VideoReader(str(video_path), ctx=cpu(0))
    num_frames = len(vr)
    if num_frames == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    pts = _get_frame_timestamps(vr)

    # Strictly causal filter BEFORE any frame decoding.
    valid_indices = np.flatnonzero(pts <= t_q)
    if len(valid_indices) == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    valid_pts = pts[valid_indices]
    t_start = float(valid_pts[0])
    t_end = min(t_q, float(valid_pts[-1]))

    # Build target timestamps spaced by 1 / fps without exceeding t_end.
    step = 1.0 / float(fps)
    n_steps = int(np.floor((t_end - t_start) / step + 1e-9)) + 1
    target_times = t_start + np.arange(max(n_steps, 1), dtype=np.float64) * step
    target_times = target_times[target_times <= t_end + 1e-12]

    # For each target time, select the latest causal frame with pts <= target_time.
    pos = np.searchsorted(valid_pts, target_times, side="right") - 1
    pos = np.clip(pos, 0, len(valid_indices) - 1)
    selected_indices = np.unique(valid_indices[pos])

    # Double-check strict causality before calling get_batch (never decode future frames).
    selected_indices = selected_indices[pts[selected_indices] <= t_q]
    if len(selected_indices) == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    timestamps = [float(pts[i]) for i in selected_indices]
    assert all(ts <= t_q for ts in timestamps), (
        f"Causality violation detected: max_ts={max(timestamps)} > t_q={t_q}"
    )

    frames = vr.get_batch(selected_indices.tolist()).asnumpy()
    return frames, timestamps


def resolve_video_path(video_dir: Path, video_name: Union[str, int]) -> Path | None:
    """Resolve EgoBlind video file path from `video_name` (e.g. 923 -> 923.mp4)."""
    raw = str(video_name).strip()
    candidates = [raw]
    if raw.isdigit():
        padded = f"{int(raw):05d}"
        candidates.extend([padded, f"v_{padded}", f"v_{raw}"])

    exts = (".mp4", ".mkv", ".avi", ".mov")
    for stem in dict.fromkeys(candidates):
        for ext in exts:
            direct = video_dir / f"{stem}{ext}"
            if direct.is_file():
                return direct

    # Fallback: search one level deeper in case Drive archive extracted into a subfolder.
    for stem in dict.fromkeys(candidates):
        for ext in exts:
            matches = list(video_dir.glob(f"**/{stem}{ext}"))
            if matches:
                return matches[0]
    return None


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Validate strictly causal video decoding on unique videos from a split CSV."
    )
    parser.add_argument(
        "--video_dir",
        type=Path,
        required=True,
        help="Directory containing EgoBlind test videos.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "my_project" / "splits" / "debug_20.csv",
        help="Path to split CSV (default: my_project/splits/debug_20.csv).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Sampling FPS for load_causal_frames (default: 2.0).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    # Test every unique video using its maximum start-time/s in the split.
    grouped = (
        df.groupby("video_name", sort=True)["start-time/s"]
        .max()
        .reset_index()
    )

    print(
        f"Testing {len(grouped)} unique videos from {args.csv.name} "
        f"in '{args.video_dir}' at {args.fps} fps...\n"
    )
    print(f"{'video_name':<12} {'t_q (s)':>9} {'frames':>8} {'shape':<18} {'last_ts (s)':>12} {'status'}")
    print("-" * 78)

    ok_count = 0
    err_count = 0

    for _, row in grouped.iterrows():
        video_name = row["video_name"]
        t_q = float(row["start-time/s"])
        vpath = resolve_video_path(args.video_dir, video_name)
        if vpath is None:
            err_count += 1
            print(f"{str(video_name):<12} {t_q:>9.2f} {'-':>8} {'-':<18} {'-':>12} ERROR: file not found")
            continue

        try:
            frames, timestamps = load_causal_frames(vpath, t_q=t_q, fps=args.fps)
            last_ts = timestamps[-1] if timestamps else float("nan")
            causal_ok = (len(timestamps) == 0) or (last_ts <= t_q)
            status = "OK" if causal_ok else "CAUSALITY_FAIL"
            if causal_ok:
                ok_count += 1
            else:
                err_count += 1
            print(
                f"{str(video_name):<12} {t_q:>9.2f} {len(frames):>8} "
                f"{str(tuple(frames.shape)):<18} {last_ts:>12.3f} {status}"
            )
        except Exception as exc:
            err_count += 1
            print(f"{str(video_name):<12} {t_q:>9.2f} {'-':>8} {'-':<18} {'-':>12} ERROR: {exc}")

    print("-" * 78)
    print(f"Summary: {ok_count}/{len(grouped)} OK, {err_count} error(s).")


if __name__ == "__main__":
    main()
