"""Unified strictly-causal frame selectors and confidence metrics for EgoBlind (Phases 2–3)."""

from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np

CAUSAL_EPS = 1e-6
DEFAULT_TAU = 0.01  # SigLIP cosines are tight (median margin ~0.0216); tau=0.1 keeps H(w)~0.998.
DEFAULT_MARGIN_THRESH = 0.0216
STRATEGIES = (
    "q_frame", "uniform", "oxford_topk", "topk_spaced", "hybrid", "adaptive",
    "recent", "adaptive_cses",
)
_ALL_STRATEGIES = STRATEGIES
DEFAULT_RECENT_FPS = 1.0
DEFAULT_CSES_P_THRESH = 2.0
CSES_PEAK_STRATEGIES = ("hybrid", "topk_spaced")


@dataclass
class SelectionResult:
    """Output of a causal frame selection call (indices refer to the original input array)."""

    indices: list[int]
    timestamps: list[float]
    strategy: str
    entropy: float | None = None
    margin: float | None = None
    used_fallback: bool = False
    cses_peak_prominence: float | None = None
    cses_branch: str | None = None


def compute_confidence(scores: Sequence[float] | np.ndarray, tau: float = DEFAULT_TAU) -> tuple[np.ndarray, float, float]:
    """Compute stable softmax weights, normalized entropy in [0, 1], and peak-to-median margin.

    Args:
        scores: 1D frame-query relevance scores (e.g. SigLIP/CLIP cosines).
        tau: Softmax temperature (> 0).

    Returns:
        `(weights, entropy_norm, margin)` with `entropy_norm = 0.0` when `M <= 1`.
    """
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    s = np.asarray(scores, dtype=np.float64).ravel()
    m = len(s)
    if m == 0:
        return np.empty(0, dtype=np.float64), 0.0, 0.0
    if m == 1:
        return np.array([1.0], dtype=np.float64), 0.0, 0.0

    # Numerically stable softmax: shift by max before dividing by tau.
    z = (s - float(np.max(s))) / float(tau)
    exp_z = np.exp(z)
    weights = exp_z / float(np.sum(exp_z))
    entropy_norm = float(np.clip(-(1.0 / np.log(m)) * np.sum(weights * np.log(weights + 1e-12)), 0.0, 1.0))
    margin = float(np.max(s) - np.median(s))
    return weights, entropy_norm, margin


def select_recent(m: int, n: int = 8) -> np.ndarray:
    """Select the `min(n, m)` most recent causal frame indices in chronological order."""
    if m <= 0 or n <= 0:
        return np.empty(0, dtype=int)
    return np.arange(max(0, m - n), m, dtype=int)


def compute_cses_peak_prominence(scores: Sequence[float] | np.ndarray) -> float:
    """CSES Peak Prominence `P = (max(r) - median(r)) / (MAD(r) + 1e-6)`."""
    r = np.asarray(scores, dtype=np.float64).ravel()
    if r.size == 0:
        return 0.0
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    return float((float(np.max(r)) - med) / (mad + 1e-6))


def select_recent_spaced(ts: np.ndarray, n: int = 4, fps: float = DEFAULT_RECENT_FPS) -> np.ndarray:
    """Select up to `n` causal frames ending at the last timestamp, spaced at `fps`."""
    if fps <= 0:
        raise ValueError(f"recent fps must be > 0, got {fps}")
    m = len(ts)
    if m <= 0 or n <= 0:
        return np.empty(0, dtype=int)
    if m <= n:
        return np.arange(m, dtype=int)
    t_end = float(ts[-1])
    targets = [t_end - (n - 1 - i) / float(fps) for i in range(n)]
    picked: list[int] = []
    used: set[int] = set()
    for t in targets:
        order = np.argsort(np.abs(ts - t), kind="stable")
        idx = next(int(i) for i in order if int(i) not in used)
        picked.append(idx)
        used.add(idx)
    return np.sort(np.asarray(picked, dtype=int))


def select_uniform(ts: np.ndarray, n: int = 8) -> np.ndarray:
    """Select `min(n, M)` uniformly spaced unique frame indices over `[ts[0], ts[-1]]`."""
    m = len(ts)
    if m <= n:
        return np.arange(m, dtype=int)
    targets = np.linspace(float(ts[0]), float(ts[-1]), n)
    picked: list[int] = []
    used: set[int] = set()
    for t in targets:
        order = np.argsort(np.abs(ts - t), kind="stable")
        idx = next(int(i) for i in order if int(i) not in used)
        picked.append(idx)
        used.add(idx)
    return np.sort(np.asarray(picked, dtype=int))


def select_oxford_topk(scores: np.ndarray, n: int = 8) -> np.ndarray:
    """Select Top-`min(n, M)` highest-scoring frames, sorted chronologically."""
    m = len(scores)
    if m <= n:
        return np.arange(m, dtype=int)
    top = np.argsort(-scores, kind="stable")[:n]
    return np.sort(top.astype(int))


def select_topk_spaced(scores: np.ndarray, ts: np.ndarray, n: int = 8, min_gap: float = 2.0) -> np.ndarray:
    """Greedy Top-`n` selection enforcing `>= min_gap` seconds spacing, with short-video fallback."""
    m = len(scores)
    if m <= n:
        return np.arange(m, dtype=int)
    order = np.argsort(-scores, kind="stable")
    picked: list[int] = []
    for i in order:
        idx = int(i)
        if all(abs(float(ts[idx]) - float(ts[j])) >= min_gap - 1e-9 for j in picked):
            picked.append(idx)
            if len(picked) == n:
                break
    # Greedy score fallback when causal duration is too short for `n` spaced frames.
    if len(picked) < n:
        picked_set = set(picked)
        for i in order:
            idx = int(i)
            if idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)
                if len(picked) == n:
                    break
    return np.sort(np.asarray(picked, dtype=int))


def select_hybrid(
    scores: np.ndarray,
    ts: np.ndarray,
    k1: int = 4,
    k2: int = 4,
    min_gap: float = 2.0,
    n_frames: int | None = None,
) -> np.ndarray:
    """Select `k1` spaced Top-K semantic peaks + `k2` most recent frames, deduplicated & completed."""
    m = len(scores)
    target = min(m, (k1 + k2) if n_frames is None else n_frames)
    if m <= target:
        return np.arange(m, dtype=int)

    n_peaks = min(max(0, k1), target)
    peaks = select_topk_spaced(scores, ts, n=n_peaks, min_gap=min_gap).tolist() if n_peaks > 0 else []
    picked = set(peaks)

    # Add up to `k2` most recent frames (deduplicated against peaks), then complete to `target`.
    recent_needed = min(max(0, k2), target - len(picked))
    recent: list[int] = []
    for idx in range(m - 1, -1, -1):
        if len(recent) >= recent_needed:
            break
        if idx not in picked:
            recent.append(idx)
            picked.add(idx)

    # If `k1 + k2 < target` or overlap left slots open, complete by remaining recency then score.
    if len(picked) < target:
        for idx in range(m - 1, -1, -1):
            if len(picked) >= target:
                break
            if idx not in picked:
                picked.add(idx)

    return np.sort(np.asarray(sorted(picked), dtype=int))


def _filter_causal_unique(
    ts_arr: np.ndarray,
    t_q: float,
    scores_arr: np.ndarray | None,
) -> np.ndarray:
    """Return original indices with `ts <= t_q + CAUSAL_EPS`, sorted & deduplicated by timestamp."""
    valid = np.flatnonzero(ts_arr <= t_q + CAUSAL_EPS)
    if len(valid) == 0:
        return valid
    order = valid[np.argsort(ts_arr[valid], kind="stable")]
    # Collapse exact duplicate timestamps (keep highest-scoring frame if scores exist).
    dedup: list[int] = [int(order[0])]
    for idx_np in order[1:]:
        idx = int(idx_np)
        prev = dedup[-1]
        if float(ts_arr[idx]) == float(ts_arr[prev]):
            if scores_arr is not None and float(scores_arr[idx]) > float(scores_arr[prev]):
                dedup[-1] = idx
        else:
            dedup.append(idx)
    return np.asarray(dedup, dtype=int)


def select_frames(
    timestamps: Sequence[float] | np.ndarray,
    t_q: float,
    strategy: str,
    n_frames: int = 8,
    scores: Sequence[float] | np.ndarray | None = None,
    tau: float = DEFAULT_TAU,
    k1: int = 4,
    k2: int = 4,
    min_gap: float = 2.0,
    entropy_thresh: float = 0.90,
    margin_thresh: float | None = None,
    recent_fps: float = DEFAULT_RECENT_FPS,
    cses_p_thresh: float = DEFAULT_CSES_P_THRESH,
    cses_peak_strategy: str = "hybrid",
) -> SelectionResult:
    """Select causal frames up to `t_q` under one of the unified EgoBlind sampling strategies.

    Supported core strategies:
        - `q_frame`: single closest frame `<= t_q` (ignores `n_frames`).
        - `uniform`: `min(n_frames, M)` evenly spaced frames on `[0, t_q]`.
        - `oxford_topk`: Top-`n_frames` frames by descending relevance score.
        - `topk_spaced`: Top-`n_frames` scores with `>= min_gap` spacing, greedy fill if the video is short.
        - `hybrid`: `k1` spaced Top-K (`>= min_gap`s) + `k2` most recent frames, completed to `min(n_frames, M)`.
        - `adaptive`: falls back to fixed `recent` when `entropy >= entropy_thresh` (or `margin <= margin_thresh`),
          otherwise applies `hybrid`. Default `tau=0.01` is calibrated for SigLIP.
        - `recent`: last `n_frames` causal frames ending at `t_q`, spaced at `recent_fps`.
        - `adaptive_cses`: `hybrid`/`topk_spaced` when CSES `P >= cses_p_thresh`, else `recent` fallback.
    """
    if strategy not in _ALL_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}.")
    if cses_peak_strategy not in CSES_PEAK_STRATEGIES:
        raise ValueError(f"cses_peak_strategy must be one of {CSES_PEAK_STRATEGIES}, got {cses_peak_strategy!r}.")
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")

    ts_arr = np.asarray(timestamps, dtype=np.float64).ravel()
    scores_arr = None if scores is None else np.asarray(scores, dtype=np.float64).ravel()
    if scores_arr is not None and len(scores_arr) != len(ts_arr):
        raise ValueError(f"scores length ({len(scores_arr)}) != timestamps length ({len(ts_arr)})")

    t_q = float(t_q)
    valid_orig = _filter_causal_unique(ts_arr, t_q, scores_arr)
    m = len(valid_orig)
    if m == 0:
        return SelectionResult(indices=[], timestamps=[], strategy=strategy, entropy=None, margin=None, used_fallback=False)

    ts_c = ts_arr[valid_orig]
    s_c = None if scores_arr is None else scores_arr[valid_orig]
    if strategy in {"oxford_topk", "topk_spaced", "hybrid", "adaptive", "adaptive_cses"} and s_c is None:
        raise ValueError(f"Strategy {strategy!r} requires non-None `scores`.")

    entropy: float | None = None
    margin: float | None = None
    if s_c is not None:
        _, entropy, margin = compute_confidence(s_c, tau=tau)

    used_fallback = False
    cses_p: float | None = None
    cses_branch: str | None = None
    if strategy == "q_frame":
        rel_idx = np.array([m - 1], dtype=int)
    elif strategy == "uniform":
        rel_idx = select_uniform(ts_c, n=n_frames)
    elif strategy == "recent":
        rel_idx = select_recent_spaced(ts_c, n=n_frames, fps=recent_fps)
    elif strategy == "oxford_topk":
        rel_idx = select_oxford_topk(s_c, n=n_frames)
    elif strategy == "topk_spaced":
        rel_idx = select_topk_spaced(s_c, ts_c, n=n_frames, min_gap=min_gap)
    elif strategy == "hybrid":
        rel_idx = select_hybrid(s_c, ts_c, k1=k1, k2=k2, min_gap=min_gap, n_frames=n_frames)
    elif strategy == "adaptive_cses":
        cses_p = compute_cses_peak_prominence(s_c)
        if cses_p >= float(cses_p_thresh):
            cses_branch = "peak"
            if cses_peak_strategy == "topk_spaced":
                rel_idx = select_topk_spaced(s_c, ts_c, n=n_frames, min_gap=min_gap)
            else:
                rel_idx = select_hybrid(s_c, ts_c, k1=k1, k2=k2, min_gap=min_gap, n_frames=n_frames)
            # Guarantee the t_Q anchor on the peak branch.
            if m - 1 not in set(int(i) for i in rel_idx):
                rel_idx = np.sort(np.unique(np.append(rel_idx[:-1] if len(rel_idx) else rel_idx, m - 1)))
        else:
            cses_branch = "recent_fallback"
            used_fallback = True
            rel_idx = select_recent_spaced(ts_c, n=n_frames, fps=recent_fps)
    else:  # adaptive
        is_flat = (entropy is not None and entropy >= entropy_thresh) or (
            margin_thresh is not None and margin is not None and margin <= margin_thresh
        )
        if is_flat:
            rel_idx = select_recent(m, n=n_frames)
            used_fallback = True
        else:
            rel_idx = select_hybrid(s_c, ts_c, k1=k1, k2=k2, min_gap=min_gap, n_frames=n_frames)

    orig_idx = [int(valid_orig[i]) for i in rel_idx]
    selected_ts = [float(ts_arr[i]) for i in orig_idx]

    # Mandatory causality & strict monotonic chronological order guardrails.
    assert len(orig_idx) == len(selected_ts)
    assert max(selected_ts) <= t_q + CAUSAL_EPS, f"Causality violation: {max(selected_ts)} > {t_q}"
    assert all(
        selected_ts[i] < selected_ts[i + 1] for i in range(len(selected_ts) - 1)
    ), f"Selected timestamps not strictly increasing: {selected_ts}"

    return SelectionResult(
        indices=orig_idx,
        timestamps=selected_ts,
        strategy=strategy,
        entropy=entropy,
        margin=margin,
        used_fallback=used_fallback,
        cses_peak_prominence=cses_p,
        cses_branch=cses_branch,
    )
