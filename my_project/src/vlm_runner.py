"""Strictly causal frame decoding and BF16 Qwen2.5-VL-7B inference for EgoBlind."""

from collections.abc import Sequence
from pathlib import Path
import re
import time
from typing import Any
import numpy as np
from PIL import Image

CAUSAL_EPS = 1e-6
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_MIN_PIXELS = 4 * 28 * 28
DEFAULT_MAX_PIXELS = 360 * 420  # 151,200 px (~193 visual tokens/frame; fits N<=16 in L4 24GB BF16)
PATCH_FACTOR = 28
MULTI_RES_MODES = ("none", "qframe_high_tq")
TOKEN_PRUNING_MODES = ("none", "flashvid")
DEFAULT_TQ_MAX_PIXELS = 302400
DEFAULT_HIST_MAX_PIXELS = 37800
DEFAULT_FLASHVID_RETENTION = 0.20

# Official EgoBlind Table 12 blind-aware prompt (verbatim from finetune/convert.py).
BLIND_AWARE_PREFIX = (
    "I will provide you with a video each time and one question; "
    "These questions are all questions raised by the blind person in the video "
    "from his own first-person perspective in the current scene. "
    "Your task is to answer the blind person's question which was posed in the last frame of the video. "
    "The answer needs to be based on the content of the picture and the objective characteristics "
    "that the blind person cannot see. "
    "If the question cannot be answered, you can say I don't know. "
    "Do not include Chinese characters in your response. "
    "The question is: "
)

PROMPT_MODES = ("blind_aware", "anti_sycophancy_2step")
DEFAULT_MAX_NEW_TOKENS: dict[str, int] = {
    "blind_aware": 64,
    "anti_sycophancy_2step": 96,
}

# Two-step anti-sycophancy prompt keeping EgoBlind blind-aware framing and concise 2-line output.
ANTI_SYCOPHANCY_2STEP_PREFIX = (
    "I will provide you with a video each time and one question; "
    "These questions are all questions raised by the blind person in the video "
    "from his own first-person perspective in the current scene. "
    "Your task is to answer the blind person's question which was posed in the last frame of the video, "
    "based strictly on what is actually visible in the images and objective visual cues the blind person cannot see. "
    "Do NOT assume the question's premise is true and do NOT guess details that are blurred, occluded, or out of view. "
    "Do not include Chinese characters in your response. "
    "Respond in EXACTLY 2 short lines with no extra text:\n"
    "Visual check: <1 short sentence stating what is clearly visible/readable and whether the question's premise matches the images, or what is blurred/occluded/out of view.>\n"
    "Answer: <1 concise, direct, actionable answer for the blind person, an explicit correction if the premise is false, or 'I don't know.' ONLY when genuinely unanswerable from the images.>\n"
    "The question is: "
)

_IDK_RE = re.compile(r"\bi\s+(?:don'?t|do\s+not)\s+know\b", re.IGNORECASE)
_REFUSAL_RE = re.compile(
    r"\bi\s+(?:don'?t|do\s+not)\s+know\b"
    r"|\b(?:cannot|can'?t|unable\s+to|impossible\s+to|not\s+possible\s+to)\s+(?:determine|tell|answer|verify|confirm|read|identify|say)\b"
    r"|\bnot\s+(?:clearly\s+)?visible\s+(?:enough\s+)?to\s+(?:tell|determine|read|answer|say|confirm)\b"
    r"|\b(?:insufficient|not\s+enough)\s+(?:visual\s+)?information\b"
    r"|^\s*(?:unknown|unanswerable)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_LABEL_VC_RE = re.compile(r"(?:^|\n)[ \t]*(?:\*\*)?visual[ \t]+check(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*", re.IGNORECASE)
_LABEL_ANS_RE = re.compile(r"(?:^|\n)[ \t]*(?:\*\*)?answer(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*", re.IGNORECASE)


def default_max_new_tokens(prompt_mode: str = "blind_aware") -> int:
    """Return default generation budget for `prompt_mode`."""
    if prompt_mode not in DEFAULT_MAX_NEW_TOKENS:
        raise ValueError(f"Unknown prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    return int(DEFAULT_MAX_NEW_TOKENS[prompt_mode])


def is_i_dont_know(answer: str) -> bool:
    """Return True if `answer` explicitly contains 'I don't know' / 'I do not know'."""
    return bool(_IDK_RE.search(str(answer or "")))


def is_refusal_answer(answer: str) -> bool:
    """Return True for honest unanswerable refusals (excluding negative factual scene answers)."""
    text = str(answer or "").strip()
    if not text:
        return False
    return bool(_REFUSAL_RE.search(text))


def _strip_outer_md(text: str) -> str:
    return text.strip().strip("*").strip() if text.strip().startswith("**") and text.strip().endswith("**") else text.strip()


def parse_two_step_response(raw_text: str) -> dict[str, Any]:
    """Parse 2-line `Visual check:` / `Answer:` output into clean fields with strict fallbacks."""
    raw = str(raw_text or "").strip()
    vc_match = _LABEL_VC_RE.search(raw)
    ans_match = _LABEL_ANS_RE.search(raw)

    visual_check = ""
    prediction = ""
    format_ok = False

    if vc_match and ans_match and vc_match.start() < ans_match.start():
        preamble = raw[: vc_match.start()].strip()
        visual_check = _strip_outer_md(raw[vc_match.end() : ans_match.start()])
        prediction = _strip_outer_md(raw[ans_match.end() :])
        format_ok = (not preamble) and bool(visual_check) and bool(prediction)
        if not prediction:
            prediction = visual_check
    elif ans_match:
        prediction = _strip_outer_md(raw[ans_match.end() :])
        if not prediction:
            prediction = raw
    elif vc_match:
        visual_check = _strip_outer_md(raw[vc_match.end() :])
        prediction = visual_check or raw
    else:
        prediction = raw

    return {
        "raw_prediction": raw,
        "visual_check": visual_check,
        "prediction": prediction,
        "format_ok": bool(format_ok),
        "is_refusal": is_refusal_answer(prediction),
    }


def build_prompt(question: str, prompt_mode: str = "blind_aware") -> str:
    """Format the VLM prompt for `question` under `prompt_mode`."""
    q = str(question).strip()
    if prompt_mode == "blind_aware":
        return f"{BLIND_AWARE_PREFIX}{q}"
    if prompt_mode == "anti_sycophancy_2step":
        return f"{ANTI_SYCOPHANCY_2STEP_PREFIX}{q}"
    raise ValueError(f"Unknown prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")


def _validate_causal_timestamps(timestamps: Sequence[float], t_q: float) -> list[float]:
    """Assert non-empty strictly increasing causal timestamps (`<= t_q + 1e-6`)."""
    ts = [float(t) for t in timestamps]
    if not ts:
        raise ValueError("timestamps must be non-empty.")
    t_q_f = float(t_q)
    assert max(ts) <= t_q_f + CAUSAL_EPS, f"Causality violation: {max(ts):.6f} > {t_q_f:.6f}"
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1)), (
        f"Timestamps must be strictly increasing: {ts}"
    )
    return ts


def _nearest_causal_indices(pts: np.ndarray, targets: list[float], t_q: float) -> list[int]:
    """Map target timestamps to nearest strictly causal frame indices via `searchsorted`."""
    valid = np.flatnonzero(pts <= t_q + CAUSAL_EPS)
    if len(valid) == 0:
        raise RuntimeError(f"No video frames available at or before t_q={t_q:.3f}s.")
    valid_pts = pts[valid]
    indices: list[int] = []
    for t in targets:
        pos = int(np.searchsorted(valid_pts, t, side="left"))
        if pos == 0:
            best = 0
        elif pos >= len(valid_pts):
            best = len(valid_pts) - 1
        else:
            best = pos - 1 if (t - valid_pts[pos - 1]) <= (valid_pts[pos] - t) else pos
        indices.append(int(valid[best]))
    return indices


def _decode_with_decord(video_path: Path, ts: list[float], t_q: float) -> list[Image.Image]:
    """Decode only the `len(ts)` requested RGB frames using `decord.VideoReader`."""
    from decord import VideoReader, cpu  # Lazy import so CPU/Mac setups without decord still work.

    vr = VideoReader(str(video_path), ctx=cpu(0))
    n = len(vr)
    if n == 0:
        raise RuntimeError(f"Empty video (0 frames): {video_path}")
    try:
        pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
    except Exception:
        fps = float(vr.get_avg_fps())
        if fps <= 0:
            raise RuntimeError(f"Invalid FPS ({fps}) in {video_path}")
        pts = np.arange(n, dtype=np.float64) / fps

    frame_indices = _nearest_causal_indices(pts, ts, t_q)
    batch = vr.get_batch(frame_indices).asnumpy()
    return [Image.fromarray(arr).convert("RGB") for arr in batch]


def _decode_with_cv2(video_path: Path, ts: list[float], t_q: float) -> list[Image.Image]:
    """Lightweight OpenCV fallback decoding only the `len(ts)` requested causal frames."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2.VideoCapture could not open: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or n_frames <= 0:
            raise RuntimeError(f"Invalid video metadata (fps={fps}, n={n_frames}) for {video_path}")
        pts = np.arange(n_frames, dtype=np.float64) / fps
        frame_indices = _nearest_causal_indices(pts, ts, t_q)

        images: list[Image.Image] = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"cv2 failed to decode frame {idx} of {video_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(rgb).convert("RGB"))
        return images
    finally:
        cap.release()


def smart_resize_hw(
    height: int,
    width: int,
    factor: int = PATCH_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Resize `(height, width)` to multiples of `factor` inside `[min_pixels, max_pixels]`."""
    try:
        from qwen_vl_utils.vision_process import smart_resize

        return tuple(int(x) for x in smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels))
    except Exception:
        pass
    h_bar = max(factor, int(round(height / factor) * factor))
    w_bar = max(factor, int(round(width / factor) * factor))
    if h_bar * w_bar > max_pixels:
        beta = ((height * width) / float(max_pixels)) ** 0.5
        h_bar = max(factor, int(height / beta / factor) * factor)
        w_bar = max(factor, int(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = (float(min_pixels) / float(height * width)) ** 0.5
        h_bar = int(np.ceil(height * beta / factor) * factor)
        w_bar = int(np.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def resize_frame_to_pixel_budget(
    image: Image.Image,
    max_pixels: int,
    min_pixels: int = DEFAULT_MIN_PIXELS,
) -> Image.Image:
    """Pre-resize one RGB frame to a Qwen-compatible pixel budget."""
    img = image.convert("RGB")
    w, h = img.size
    new_h, new_w = smart_resize_hw(h, w, min_pixels=min_pixels, max_pixels=int(max_pixels))
    if (new_w, new_h) == (w, h):
        return img
    return img.resize((new_w, new_h), Image.BICUBIC)


def apply_qframe_multi_res(
    frames: Sequence[Image.Image],
    tq_max_pixels: int = DEFAULT_TQ_MAX_PIXELS,
    hist_max_pixels: int = DEFAULT_HIST_MAX_PIXELS,
) -> list[Image.Image]:
    """Keep the last chronological frame high-res and earlier frames low-res."""
    frame_list = [img.convert("RGB") for img in frames]
    if len(frame_list) < 2:
        return frame_list
    out = [resize_frame_to_pixel_budget(img, hist_max_pixels) for img in frame_list[:-1]]
    out.append(resize_frame_to_pixel_budget(frame_list[-1], tq_max_pixels))
    return out


def assert_flashvid_isolation(multi_res_mode: str, token_pruning: str) -> None:
    """FlashVID needs a uniform per-frame token grid, so multi-resolution is forbidden."""
    if token_pruning == "flashvid":
        assert multi_res_mode == "none", "FlashVID requires multi_res_mode='none' and uniform per-frame resolution."


def count_visual_tokens(processor: Any, input_ids: Any) -> int:
    """Count `<|image_pad|>` and `<|video_pad|>` tokens in a tokenized Qwen2.5-VL prompt."""
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_ids = {
        int(tokenizer.convert_tokens_to_ids("<|image_pad|>")),
        int(tokenizer.convert_tokens_to_ids("<|video_pad|>")),
    }
    ids = input_ids[0] if hasattr(input_ids, "ndim") and int(input_ids.ndim) == 2 else input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return int(sum(1 for tok in ids if int(tok) in pad_ids))


def shrink_placeholder_runs(ids: Sequence[int], pad_ids: set[int], keep_counts: Sequence[int]) -> list[int]:
    """Keep the first `keep_counts[i]` tokens of the i-th contiguous visual-pad run."""
    out: list[int] = []
    run_i = 0
    i = 0
    seq = [int(x) for x in ids]
    while i < len(seq):
        if seq[i] not in pad_ids:
            out.append(seq[i])
            i += 1
            continue
        j = i
        while j < len(seq) and seq[j] in pad_ids:
            j += 1
        keep = int(keep_counts[run_i]) if run_i < len(keep_counts) else 0
        out.extend(seq[i : i + max(0, keep)])
        run_i += 1
        i = j
    return out


def grid_thw_for_token_count(n_tokens: int) -> tuple[int, int, int]:
    """Dummy `(t, h, w)` whose Qwen2.5-VL merge yields exactly `n_tokens` visual tokens."""
    k = max(1, int(n_tokens))
    return (1, 2, 2 * k)


class MergedVisionFeatures(tuple):
    """Per-image merged tensors with the Transformers 5.x `ModelOutput` surface."""

    @property
    def pooler_output(self) -> tuple:
        return tuple(self)

    @property
    def last_hidden_state(self) -> None:
        return None

    def keys(self) -> tuple[str, ...]:
        return ("last_hidden_state", "pooler_output")

    def to_tuple(self) -> tuple:
        return tuple(v for v in (self.last_hidden_state, self.pooler_output) if v is not None)


def dyseg_spatiotemporal_merge(
    frame_tokens: Sequence[np.ndarray],
    retention: float = DEFAULT_FLASHVID_RETENTION,
) -> dict[str, Any]:
    """Training-free spatiotemporal merge: keep salient tokens and denser t_Q coverage.

    Args:
        frame_tokens: per-frame arrays `(N_v, D)`.
        retention: fraction of visual tokens to keep in `(0, 1]`.
    """
    if not (0.0 < float(retention) <= 1.0):
        raise ValueError(f"retention must be in (0, 1], got {retention}")
    arrays = [np.asarray(tok, dtype=np.float32) for tok in frame_tokens]
    before = int(sum(a.shape[0] for a in arrays))
    if before == 0:
        return {"tokens": np.empty((0, 0), dtype=np.float32), "before": 0, "after": 0, "keep_counts": []}

    n_frames = len(arrays)
    target = max(1, int(round(before * float(retention))))
    # Keep t_Q denser: allocate at least half the budget to the last frame when possible.
    last_n = arrays[-1].shape[0]
    last_keep = min(last_n, max(1, target // 2 if n_frames > 1 else target))
    remain = max(0, target - last_keep)
    hist_total = max(1, before - last_n)
    keep_counts: list[int] = []
    merged: list[np.ndarray] = []

    for i, feats in enumerate(arrays):
        n_tok = int(feats.shape[0])
        if i == n_frames - 1:
            k = min(n_tok, last_keep)
        else:
            k = min(n_tok, max(1, int(round(remain * n_tok / hist_total)))) if remain > 0 else 0
        if k <= 0:
            k = 1 if n_tok > 0 else 0
        if k <= 0:
            keep_counts.append(0)
            continue
        # Salience = L2 norm; temporally redundant tokens are merged into nearest kept centroid.
        salience = np.linalg.norm(feats, axis=1)
        keep_idx = np.argsort(-salience, kind="stable")[:k]
        kept = feats[keep_idx]
        if k < n_tok:
            rest_idx = [j for j in range(n_tok) if j not in set(int(x) for x in keep_idx)]
            if rest_idx:
                rest = feats[rest_idx]
                # Assign leftover tokens to nearest kept centroid and average.
                sim = rest @ kept.T
                assign = np.argmax(sim, axis=1)
                for c in range(k):
                    members = rest[assign == c]
                    if len(members):
                        kept[c] = (kept[c] + members.mean(axis=0)) / 2.0
        keep_counts.append(int(k))
        merged.append(kept)

    tokens = np.concatenate(merged, axis=0) if merged else np.empty((0, arrays[0].shape[1]), dtype=np.float32)
    after = int(tokens.shape[0])
    return {"tokens": tokens, "before": before, "after": after, "keep_counts": keep_counts}


def resolve_flashvid_backend() -> str:
    """Return `official` if `flashvid.flashvid` is importable, else the builtin fallback name."""
    try:
        from flashvid import flashvid as _flashvid  # noqa: F401

        return "official"
    except Exception:
        return "builtin_spatiotemporal_fallback"


def wrap_official_flashvid(model: Any, retention: float) -> Any:
    """Apply the official FlashVID wrapper (`retention_ratio`) to a Qwen2.5-VL model."""
    from flashvid import flashvid

    return flashvid(model, retention_ratio=float(retention), alpha=0.7, temporal_threshold=0.8)


def _as_id_list(input_ids: Any) -> list[int]:
    ids = input_ids[0] if hasattr(input_ids, "ndim") and int(input_ids.ndim) == 2 else input_ids
    return [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else ids)]


def _replace_batch_ids(tensor: Any, values: list[int]) -> Any:
    import torch

    return torch.tensor([values], dtype=tensor.dtype, device=tensor.device)


def _select_by_pad_runs(values: Sequence[int], old_ids: Sequence[int], pad_ids: set[int], run_keeps: Sequence[int]) -> list[int]:
    """Keep non-pad positions and the first `run_keeps[i]` tokens of each visual-pad run."""
    out: list[int] = []
    run_i = 0
    i = 0
    while i < len(old_ids):
        if int(old_ids[i]) not in pad_ids:
            out.append(int(values[i]))
            i += 1
            continue
        j = i
        while j < len(old_ids) and int(old_ids[j]) in pad_ids:
            j += 1
        keep = int(run_keeps[run_i]) if run_i < len(run_keeps) else 0
        out.extend(int(v) for v in values[i : i + max(0, keep)])
        run_i += 1
        i = j
    return out


def _resolve_visual(model: Any) -> Any:
    """Return the Qwen vision tower from the wrapper or the inner multimodal model."""
    if hasattr(model, "visual"):
        return model.visual
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "visual"):
        return inner.visual
    raise AttributeError("Qwen2.5-VL visual tower not found on the loaded model.")


def _as_visual_output(template: Any, merged_tensor: Any) -> Any:
    """Mirror the original `visual()` return type with the merged token tensor."""
    if hasattr(template, "pooler_output") and not hasattr(template, "shape"):
        cls = template.__class__
        try:
            return cls(last_hidden_state=merged_tensor, pooler_output=merged_tensor)
        except Exception:
            return cls(pooler_output=merged_tensor)
    return merged_tensor


def compress_builtin_flashvid(
    model: Any,
    processor: Any,
    inputs: dict[str, Any],
    retention: float,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Encode uniform frames, merge visual tokens, and rewrite placeholders to the kept count.

    Returns `(new_inputs, merge_stats, restore_fn)`.
    """
    import torch

    tokenizer = getattr(processor, "tokenizer", processor)
    pad_ids = {
        int(tokenizer.convert_tokens_to_ids("<|image_pad|>")),
        int(tokenizer.convert_tokens_to_ids("<|video_pad|>")),
    }
    use_video = inputs.get("pixel_values_videos") is not None
    pixel_key = "pixel_values_videos" if use_video else "pixel_values"
    grid_key = "video_grid_thw" if use_video else "image_grid_thw"
    pixel_values = inputs[pixel_key]
    grid = inputs[grid_key]
    visual = _resolve_visual(model)
    merge = int(getattr(visual, "spatial_merge_size", 2))
    with torch.inference_mode():
        vision_out = visual(pixel_values.type(visual.dtype), grid_thw=grid)
    feats = vision_out.pooler_output if hasattr(vision_out, "pooler_output") else vision_out
    if isinstance(feats, (tuple, list)):
        feats = torch.cat(list(feats), dim=0)
    counts = [int(x) for x in (grid.prod(-1) // (merge ** 2)).tolist()]
    splits = list(torch.split(feats, counts, dim=0))
    n_v = {int(t.shape[0]) for t in splits}
    assert len(n_v) == 1, f"FlashVID requires uniform tokens per frame, got {sorted(n_v)}"
    frame_tokens = [t.detach().float().cpu().numpy() for t in splits]
    merged = dyseg_spatiotemporal_merge(frame_tokens, retention=retention)
    keep_counts = [int(k) for k in merged["keep_counts"]]
    # One pad-run per image; a packed video is one run, so collapse keep_counts.
    run_keeps = keep_counts if not use_video else [int(merged["after"])]
    old_ids = _as_id_list(inputs["input_ids"])
    new_ids = shrink_placeholder_runs(old_ids, pad_ids, run_keeps)
    new_inputs = dict(inputs)
    new_inputs["input_ids"] = _replace_batch_ids(inputs["input_ids"], new_ids)
    if "attention_mask" in inputs and inputs["attention_mask"] is not None:
        mask = _as_id_list(inputs["attention_mask"])
        new_inputs["attention_mask"] = _replace_batch_ids(
            inputs["attention_mask"], _select_by_pad_runs(mask, old_ids, pad_ids, run_keeps)
        )
    if "mm_token_type_ids" in inputs and inputs["mm_token_type_ids"] is not None:
        types = _as_id_list(inputs["mm_token_type_ids"])
        new_inputs["mm_token_type_ids"] = _replace_batch_ids(
            inputs["mm_token_type_ids"], _select_by_pad_runs(types, old_ids, pad_ids, run_keeps)
        )
    new_grid = torch.tensor(
        [grid_thw_for_token_count(k) for k in (run_keeps if use_video else keep_counts)],
        device=grid.device,
        dtype=grid.dtype,
    )
    new_inputs[grid_key] = new_grid

    merged_tensor = torch.as_tensor(merged["tokens"], device=feats.device, dtype=feats.dtype)
    split_sizes = run_keeps if use_video else keep_counts
    splits = tuple(torch.split(merged_tensor, split_sizes, dim=0))
    try:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        cached = BaseModelOutputWithPooling(last_hidden_state=merged_tensor, pooler_output=splits)
    except Exception:
        cached = MergedVisionFeatures(splits)
    cached_visual = _as_visual_output(vision_out, merged_tensor)
    attr = "get_video_features" if use_video else "get_image_features"
    modality = "video" if use_video else "image"
    # Transformers 5.x generate() inspects get_*_features signatures, pre-encodes, then
    # rejects pixel_values together with mm_encoder_outputs. Drop pixels and inject cache.
    new_inputs.pop(pixel_key, None)
    new_inputs["mm_encoder_outputs"] = {modality: cached}
    targets = [model]
    inner = getattr(model, "model", None)
    if inner is not None and inner is not model:
        targets.append(inner)
    originals: list[tuple[Any, str, Any]] = []

    def _patched_image_features(pixel_values: Any = None, image_grid_thw: Any = None, **_k: Any) -> Any:
        return cached

    def _patched_video_features(pixel_values_videos: Any = None, video_grid_thw: Any = None, **_k: Any) -> Any:
        return cached

    def _patched_visual(*_a: Any, **_k: Any) -> Any:
        return cached_visual

    patched_features = _patched_video_features if use_video else _patched_image_features
    for target in targets:
        if hasattr(target, attr):
            originals.append((target, attr, getattr(target, attr)))
            setattr(target, attr, patched_features)
    originals.append((visual, "forward", visual.forward))
    visual.forward = _patched_visual

    def _restore() -> None:
        for target, name, orig in originals:
            setattr(target, name, orig)

    stats = {"before": int(merged["before"]), "after": int(merged["after"]), "keep_counts": keep_counts}
    return new_inputs, stats, _restore


def decode_frames_at_timestamps(
    video_path: str | Path,
    timestamps: Sequence[float],
    t_q: float,
) -> list[Image.Image]:
    """Decode only the `N` requested causal RGB frames (`<= t_q`) as PIL Images.

    Enforces `max(timestamps) <= t_q + 1e-6` and strictly increasing chronological order
    before touching the video file. Uses `decord.VideoReader` (`searchsorted` + `get_batch`)
    with automatic fallback to `cv2.VideoCapture` if `decord` is unavailable or fails.
    """
    ts = _validate_causal_timestamps(timestamps, t_q)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    decord_err: Exception | None = None
    try:
        return _decode_with_decord(path, ts, float(t_q))
    except Exception as exc:
        decord_err = exc

    try:
        return _decode_with_cv2(path, ts, float(t_q))
    except Exception as cv2_err:
        raise RuntimeError(
            f"Failed to decode {path} (decord: {decord_err}; cv2: {cv2_err})"
        ) from cv2_err


class QwenVLRunner:
    """Zero-shot Qwen2.5-VL-7B-Instruct runner in pure BF16 with fixed iso-resolution."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        device_map: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_name = model_name
        self.max_pixels = int(max_pixels)
        self.min_pixels = min(int(min_pixels), self.max_pixels)
        self.device_map = device_map

        # Lock iso-resolution bounds on the image processor across all strategies & frame budgets.
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is not None:
            if hasattr(img_proc, "min_pixels"):
                img_proc.min_pixels = self.min_pixels
            if hasattr(img_proc, "max_pixels"):
                img_proc.max_pixels = self.max_pixels

        # Pure BF16 only (no 4-bit/8-bit quantization) for L4 24GB / A100 fidelity.
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        ).eval()

        # Silence sampling-param warnings under deterministic greedy decoding.
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(gen_cfg, attr):
                    setattr(gen_cfg, attr, None)

        self.last_timing: dict[str, float | int | None] | None = None
        self._flashvid_wrapped = False

    def generate(
        self,
        frames: Sequence[Image.Image],
        question: str,
        prompt_mode: str = "blind_aware",
        max_new_tokens: int | None = None,
        multi_res_mode: str = "none",
        tq_max_pixels: int = DEFAULT_TQ_MAX_PIXELS,
        hist_max_pixels: int = DEFAULT_HIST_MAX_PIXELS,
        token_pruning: str = "none",
        flashvid_retention: float = DEFAULT_FLASHVID_RETENTION,
    ) -> tuple[str, float]:
        """Run deterministic greedy inference on ordered RGB frames and return `(answer, latency_s)`."""
        import torch

        if multi_res_mode not in MULTI_RES_MODES:
            raise ValueError(f"Unknown multi_res_mode {multi_res_mode!r}; expected one of {MULTI_RES_MODES}.")
        if token_pruning not in TOKEN_PRUNING_MODES:
            raise ValueError(f"Unknown token_pruning {token_pruning!r}; expected one of {TOKEN_PRUNING_MODES}.")
        assert_flashvid_isolation(multi_res_mode, token_pruning)

        frame_list = [img.convert("RGB") for img in frames]
        if not frame_list:
            raise ValueError("frames must be non-empty.")
        if multi_res_mode == "qframe_high_tq" and len(frame_list) >= 2:
            frame_list = apply_qframe_multi_res(frame_list, tq_max_pixels=tq_max_pixels, hist_max_pixels=hist_max_pixels)
        flashvid_backend = None
        visual_tokens_before = None
        restore_flashvid = None
        use_video = False
        if token_pruning == "flashvid":
            flashvid_backend = resolve_flashvid_backend()
            if flashvid_backend == "official":
                try:
                    if not self._flashvid_wrapped:
                        self.model = wrap_official_flashvid(self.model, flashvid_retention)
                        self._flashvid_wrapped = True
                    use_video = True  # Official FlashVID compresses video tokens only.
                except Exception:
                    flashvid_backend = "builtin_spatiotemporal_fallback"
                    use_video = False

        resolved_tokens = (
            default_max_new_tokens(prompt_mode)
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        target_device = next(self.model.parameters()).device
        use_cuda = target_device.type == "cuda"
        if use_cuda:
            torch.cuda.synchronize(target_device)
        t_pre0 = time.perf_counter()

        prompt_text = build_prompt(question, prompt_mode=prompt_mode)
        # Per-image entries preserve distinct native resolutions under Q-Frame multi-res.
        if use_video:
            content = [{"type": "video", "video": frame_list}, {"type": "text", "text": prompt_text}]
        else:
            content = [{"type": "image", "image": img} for img in frame_list]
            content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]

        chat_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        img_proc = getattr(self.processor, "image_processor", None)
        old_max = getattr(img_proc, "max_pixels", None) if img_proc is not None else None
        if multi_res_mode == "qframe_high_tq" and img_proc is not None and hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = max(int(tq_max_pixels), int(self.max_pixels))
        try:
            proc_kwargs: dict[str, Any] = {"text": [chat_prompt], "padding": True, "return_tensors": "pt"}
            if use_video:
                proc_kwargs["videos"] = [frame_list]
            else:
                proc_kwargs["images"] = frame_list
            try:
                inputs = self.processor(**proc_kwargs)
            except Exception:
                if not use_video:
                    raise
                # Official video packing failed; fall back to per-image builtin merge.
                flashvid_backend = "builtin_spatiotemporal_fallback"
                use_video = False
                content = [{"type": "image", "image": img} for img in frame_list]
                content.append({"type": "text", "text": prompt_text})
                messages = [{"role": "user", "content": content}]
                chat_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[chat_prompt], images=frame_list, padding=True, return_tensors="pt")
        finally:
            if img_proc is not None and old_max is not None and hasattr(img_proc, "max_pixels"):
                img_proc.max_pixels = old_max
        inputs = {
            k: (v.to(target_device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }
        n_visual_tokens = count_visual_tokens(self.processor, inputs["input_ids"])
        visual_tokens_before = int(n_visual_tokens)
        visual_tokens_after = int(n_visual_tokens)
        if token_pruning == "flashvid" and flashvid_backend != "official":
            inputs, merge_stats, restore_flashvid = compress_builtin_flashvid(
                self.model, self.processor, inputs, flashvid_retention
            )
            visual_tokens_before = int(merge_stats["before"])
            visual_tokens_after = int(merge_stats["after"])
            n_visual_tokens = visual_tokens_after
        if use_cuda:
            torch.cuda.synchronize(target_device)
        preprocess_s = time.perf_counter() - t_pre0

        timer = _make_first_token_timer(target_device, use_cuda)
        if use_cuda:
            torch.cuda.synchronize(target_device)
        t0 = time.perf_counter()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": resolved_tokens,
            "do_sample": False,
        }
        if timer is not None:
            gen_kwargs["streamer"] = timer

        with torch.inference_mode():
            try:
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("streamer", None)
                timer = None
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            finally:
                if restore_flashvid is not None:
                    restore_flashvid()

        if use_cuda:
            torch.cuda.synchronize(target_device)
        t_end = time.perf_counter()
        latency_s = t_end - t0
        if flashvid_backend == "official":
            cfg = getattr(self.model, "flashvid_config", None)
            after = getattr(cfg, "visual_token_length", None) if cfg is not None else None
            if after is not None:
                visual_tokens_after = int(after)
                n_visual_tokens = visual_tokens_after

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_tokens = out_ids[:, prompt_len:]
        n_gen_tokens = int(gen_tokens.shape[1])
        if timer is not None and timer.t_first is not None:
            ttft_s: float | None = max(0.0, timer.t_first - t0)
            decode_s: float | None = max(0.0, t_end - timer.t_first)
        else:
            ttft_s = None
            decode_s = None
        self.last_timing = {
            "latency_s": float(latency_s),
            "preprocess_s": round(float(preprocess_s), 4),
            "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "decode_s": round(decode_s, 4) if decode_s is not None else None,
            "n_gen_tokens": n_gen_tokens,
            "n_visual_tokens": int(n_visual_tokens),
            "flashvid_backend": flashvid_backend,
            "visual_tokens_before": int(visual_tokens_before),
            "visual_tokens_after": int(visual_tokens_after),
            "multi_res_mode": multi_res_mode,
            "token_pruning": token_pruning,
        }

        answer = self.processor.batch_decode(
            gen_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
        return answer, float(latency_s)


def _make_first_token_timer(target_device: Any, use_cuda: bool) -> Any:
    """Create a tiny streamer recording first-generated-token timestamp (zero extra forward work)."""
    try:
        from transformers.generation.streamers import BaseStreamer

        base_cls: type = BaseStreamer
    except Exception:
        base_cls = object

    class _FirstTokenTimer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.calls = 0
            self.t_first: float | None = None

        def put(self, value: Any) -> None:
            self.calls += 1
            # First call receives the prompt input_ids; second call receives the first generated token.
            if self.calls == 2 and self.t_first is None:
                if use_cuda:
                    import torch

                    torch.cuda.synchronize(target_device)
                self.t_first = time.perf_counter()

        def end(self) -> None:
            return None

    return _FirstTokenTimer()
