"""Strictly causal video frame loading using decord.VideoReader."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from decord import VideoReader, cpu


def load_causal_frames(video_path: str | Path, t_q: float, fps: float = 2.0) -> tuple[np.ndarray, list[float]]:
    """Decode RGB frames at `fps` strictly up to timestamp `t_q` (no future leakage).

    Args:
        video_path: Path to the video file.
        t_q: Query cutoff timestamp in seconds (`start-time/s`). Never exceeded.
        fps: Target uniform sampling rate in frames per second (> 0).

    Returns:
        Tuple `(frames, timestamps)`:
            - frames: RGB uint8 numpy array of shape `(T, H, W, 3)`.
            - timestamps: List of `T` frame timestamps in seconds, all `<= t_q`.
    """
    assert fps > 0, f"fps must be > 0, got {fps}"
    t_q = float(t_q)
    vr = VideoReader(str(video_path), ctx=cpu(0))
    n = len(vr)
    if n == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    # Read container PTS without decoding pixels; fall back to average FPS if unavailable.
    try:
        pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
    except Exception:
        pts = np.arange(n, dtype=np.float64) / float(vr.get_avg_fps())

    # Filter strictly causal indices BEFORE any decoding (also caps if t_q > video duration).
    valid = np.flatnonzero(pts <= t_q)
    if len(valid) == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    # Uniform target grid in [t_start, min(t_q, last_pts)]; snap left so rounding never crosses t_q.
    t_start, t_end = float(pts[valid[0]]), min(t_q, float(pts[valid[-1]]))
    targets = np.arange(t_start, t_end + 1e-9, 1.0 / fps)
    pos = np.clip(np.searchsorted(pts[valid], targets, side="right") - 1, 0, len(valid) - 1)
    indices = np.unique(valid[pos])

    timestamps = [float(pts[i]) for i in indices]
    assert all(ts <= t_q for ts in timestamps), f"Causality violation: {max(timestamps)} > {t_q}"

    frames = vr.get_batch(indices.tolist()).asnumpy()
    return frames, timestamps


def resolve_video_path(video_dir: Path, video_name: str | int) -> Path | None:
    """Find a video file matching `video_name` under `video_dir`.

    Args:
        video_dir: Root directory containing EgoBlind videos.
        video_name: Video identifier from the CSV (e.g. `923`).

    Returns:
        Matching file Path, or None if not found.
    """
    stem = str(video_name).strip()
    direct = video_dir / f"{stem}.mp4"
    if direct.is_file():
        return direct
    # shortcut: falls back to recursive glob if Drive extracted into subfolders; index once if slow.
    return next(video_dir.rglob(f"{stem}.mp4"), None)


def main() -> None:
    """CLI smoke test: decode all unique videos in debug_20.csv and verify causality."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Verify causal decoding on debug_20.csv.")
    parser.add_argument("--video_dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=root / "my_project/splits/debug_20.csv")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    videos = df.groupby("video_name", sort=True)["start-time/s"].max()

    ok = 0
    for name, t_q in videos.items():
        path = resolve_video_path(args.video_dir, name)
        if not path:
            print(f"[MISSING] {name} (t_q={t_q:.2f}s)")
            continue
        try:
            frames, ts = load_causal_frames(path, t_q=float(t_q), fps=args.fps)
            last_ts = ts[-1] if ts else float("nan")
            ok += 1
            print(f"[OK] {name}: {len(frames)} frames {tuple(frames.shape)}, last_ts={last_ts:.3f}s <= {t_q:.2f}s")
        except Exception as exc:
            print(f"[ERROR] {name}: {exc}")

    print(f"\nSummary: {ok}/{len(videos)} videos decoded causally.")


if __name__ == "__main__":
    main()
