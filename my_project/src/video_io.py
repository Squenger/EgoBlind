"""Strictly causal video frame loading and recursive path resolution for EgoBlind."""

import argparse
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
try:
    from decord import VideoReader, cpu
except ImportError:  # Allow path-indexing helpers on macOS/CPU setups without decord.
    VideoReader = None
    cpu = None

_PREFIX_RE = re.compile(r"^(?:video|vid|v)[_-]?", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")
_CAUSAL_EPS = 1e-6


def _norm_keys(name: str | int) -> tuple[list[str], list[str]]:
    """Return `(primary_keys, fallback_keys)` normalized from a video ID or file stem."""
    raw = str(name).strip()
    stripped = _PREFIX_RE.sub("", raw)
    primary = [raw, stripped] if stripped != raw else [raw]
    fallback: list[str] = []

    if stripped.isdigit():
        num = stripped.lstrip("0") or "0"
        primary.extend([num, num.zfill(5)])
    else:
        # Fallback for filenames with extra prefixes/suffixes (e.g. `clip_00953_test`).
        nums = _DIGITS_RE.findall(stripped)
        if len(nums) == 1:
            num = nums[0].lstrip("0") or "0"
            fallback.extend([nums[0], num, num.zfill(5)])

    return list(dict.fromkeys(primary)), list(dict.fromkeys(fallback))


def is_valid_mp4(path: Path) -> bool:
    """Return True for real `.mp4` files, excluding macOS `._*` and `__MACOSX` metadata."""
    return not path.name.startswith("._") and "__MACOSX" not in str(path)


def list_mp4_files(video_dir: Path) -> list[Path]:
    """Return sorted real `.mp4` files under `video_dir`, skipping macOS metadata."""
    return sorted(p for p in Path(video_dir).rglob("*.mp4") if is_valid_mp4(p))


def build_video_index(video_dir: Path) -> dict[str, Path]:
    """Recursively index all real `.mp4` files under `video_dir` by normalized ID keys."""
    index: dict[str, Path] = {}
    fallbacks: list[tuple[str, Path]] = []

    for path in list_mp4_files(video_dir):
        primary, fb = _norm_keys(path.stem)
        for key in primary:
            index.setdefault(key, path)
        for key in fb:
            fallbacks.append((key, path))

    for key, path in fallbacks:
        index.setdefault(key, path)
    return index


def resolve_video_path(
    video_dir: Path,
    video_name: str | int,
    index: dict[str, Path] | None = None,
) -> Path | None:
    """Resolve a CSV `video_name` to its `.mp4` path using a prebuilt or fresh index."""
    idx = index if index is not None else build_video_index(video_dir)
    primary, fb = _norm_keys(video_name)
    for key in primary + fb:
        if key in idx:
            return idx[key]
    return None


def load_causal_frames(video_path: str | Path, t_q: float, fps: float = 2.0) -> tuple[np.ndarray, list[float]]:
    """Decode RGB frames at `fps` strictly up to `t_q` (never reads future frames).

    Args:
        video_path: Path to the video file.
        t_q: Query cutoff timestamp in seconds (`start-time/s`). Never exceeded.
        fps: Target uniform sampling rate in frames per second (> 0).

    Returns:
        `(frames, timestamps)` where `frames` is uint8 `(T, H, W, 3)` and all
        `timestamps <= t_q + 1e-6`.
    """
    assert fps > 0, f"fps must be > 0, got {fps}"
    if VideoReader is None or cpu is None:
        raise ImportError("decord is required for load_causal_frames.")
    t_q = float(t_q)
    vr = VideoReader(str(video_path), ctx=cpu(0))
    n = len(vr)
    if n == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    # Read container PTS without decoding pixels; fall back to avg FPS if unavailable.
    try:
        pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
    except Exception:
        pts = np.arange(n, dtype=np.float64) / float(vr.get_avg_fps())

    # Strictly causal filter BEFORE decoding (caps naturally when t_q > video duration).
    valid = np.flatnonzero(pts <= t_q + _CAUSAL_EPS)
    if len(valid) == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8), []

    # Uniform target grid in [t_start, min(t_q, last_pts)]; snap left so rounding stays causal.
    t_start, t_end = float(pts[valid[0]]), min(t_q, float(pts[valid[-1]]))
    targets = np.arange(t_start, t_end + 1e-9, 1.0 / fps)
    pos = np.clip(np.searchsorted(pts[valid], targets, side="right") - 1, 0, len(valid) - 1)
    indices = np.unique(valid[pos])

    timestamps = [float(pts[i]) for i in indices]
    assert max(timestamps) <= t_q + _CAUSAL_EPS, f"Causality violation: {max(timestamps)} > {t_q}"

    frames = vr.get_batch(indices.tolist()).asnumpy()
    return frames, timestamps


def verify_causal_csv(
    video_dir: Path,
    csv_path: Path,
    fps: float = 2.0,
    index: dict[str, Path] | None = None,
) -> list[dict]:
    """Decode each unique video in `csv_path` up to its max `start-time/s` and check causality."""
    idx = index if index is not None else build_video_index(video_dir)
    df = pd.read_csv(csv_path)
    videos = df.groupby("video_name", sort=True)["start-time/s"].max()

    rows: list[dict] = []
    for name, t_q in videos.items():
        t_q = float(t_q)
        path = resolve_video_path(video_dir, name, index=idx)
        if not path:
            rows.append({"video_id": str(name), "t_q": t_q, "n_frames": 0, "max_ts": float("nan"), "causal_ok": False, "decode_s": 0.0, "error": "MISSING"})
            continue
        t0 = time.perf_counter()
        try:
            frames, ts = load_causal_frames(path, t_q=t_q, fps=fps)
            dt = time.perf_counter() - t0
            max_ts = max(ts) if ts else float("nan")
            causal_ok = bool(ts) and (max_ts <= t_q + _CAUSAL_EPS)
            rows.append({"video_id": str(name), "t_q": t_q, "n_frames": len(frames), "max_ts": max_ts, "causal_ok": causal_ok, "decode_s": dt, "error": "" if causal_ok else "EMPTY_OR_CAUSAL"})
        except Exception as exc:
            rows.append({"video_id": str(name), "t_q": t_q, "n_frames": 0, "max_ts": float("nan"), "causal_ok": False, "decode_s": time.perf_counter() - t0, "error": str(exc)})
    return rows


def check_coverage(video_dir: Path, csv_path: Path, index: dict[str, Path] | None = None) -> dict:
    """Fast path-only check of how many unique videos in `csv_path` exist under `video_dir`."""
    idx = index if index is not None else build_video_index(video_dir)
    unique_ids = sorted(pd.read_csv(csv_path)["video_name"].astype(str).unique())
    missing = [vid for vid in unique_ids if resolve_video_path(video_dir, vid, index=idx) is None]
    return {"found": len(unique_ids) - len(missing), "total": len(unique_ids), "missing": missing}


def load_last_causal_frame(video_path: str | Path, t_q: float) -> tuple[Image.Image, float]:
    """Decode only the latest strictly causal RGB frame (`pts <= t_q + 1e-6`)."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    t_q_f = float(t_q)

    decord_err: Exception | None = None
    if VideoReader is not None and cpu is not None:
        try:
            vr = VideoReader(str(path), ctx=cpu(0))
            n = len(vr)
            if n == 0:
                raise RuntimeError(f"Empty video (0 frames): {path}")
            try:
                pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
            except Exception:
                fps = float(vr.get_avg_fps())
                if fps <= 0:
                    raise RuntimeError(f"Invalid FPS ({fps}) in {path}")
                pts = np.arange(n, dtype=np.float64) / fps
            valid = np.flatnonzero(pts <= t_q_f + _CAUSAL_EPS)
            if len(valid) == 0:
                raise RuntimeError(f"No video frames at or before t_q={t_q_f:.3f}s in {path}")
            idx = int(valid[-1])
            frame_ts = float(pts[idx])
            assert frame_ts <= t_q_f + _CAUSAL_EPS, f"Causality violation: {frame_ts} > {t_q_f}"
            return Image.fromarray(vr[idx].asnumpy()).convert("RGB"), frame_ts
        except Exception as exc:
            decord_err = exc

    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2.VideoCapture could not open {path} (decord: {decord_err})")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or n <= 0:
            raise RuntimeError(f"Invalid video metadata (fps={fps}, n={n}) for {path}")
        pts = np.arange(n, dtype=np.float64) / fps
        valid = np.flatnonzero(pts <= t_q_f + _CAUSAL_EPS)
        if len(valid) == 0:
            raise RuntimeError(f"No video frames at or before t_q={t_q_f:.3f}s in {path}")
        idx = int(valid[-1])
        frame_ts = float(pts[idx])
        assert frame_ts <= t_q_f + _CAUSAL_EPS, f"Causality violation: {frame_ts} > {t_q_f}"
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"cv2 failed to decode frame {idx} of {path}")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGB"), frame_ts
    finally:
        cap.release()


def main() -> None:
    """CLI smoke test: causal decoding on debug_20.csv + optional coverage check."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Verify causal decoding and dataset coverage.")
    parser.add_argument("--video_dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=root / "my_project/splits/debug_20.csv")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--check_coverage_csv", type=Path, default=None)
    args = parser.parse_args()

    idx = build_video_index(args.video_dir)
    rows = verify_causal_csv(args.video_dir, args.csv, fps=args.fps, index=idx)
    ok = sum(r["causal_ok"] for r in rows)

    for r in rows:
        if r["causal_ok"]:
            print(f"[OK] {r['video_id']}: {r['n_frames']} frames, max_ts={r['max_ts']:.3f}s <= {r['t_q']:.2f}s ({r['decode_s']:.2f}s)")
        else:
            print(f"[{r['error']}] {r['video_id']} (t_q={r['t_q']:.2f}s)")
    print(f"\nSummary: {ok}/{len(rows)} videos decoded causally.")

    cov_ok = True
    if args.check_coverage_csv:
        cov = check_coverage(args.video_dir, args.check_coverage_csv, index=idx)
        print(f"Coverage ({args.check_coverage_csv.name}): {cov['found']}/{cov['total']} unique videos found.")
        if cov["missing"]:
            print(f"Missing sample ({len(cov['missing'])} total): {cov['missing'][:10]}")
            cov_ok = False

    if ok < len(rows) or not cov_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
