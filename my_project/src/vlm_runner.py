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

    def generate(
        self,
        frames: Sequence[Image.Image],
        question: str,
        prompt_mode: str = "blind_aware",
        max_new_tokens: int | None = None,
    ) -> tuple[str, float]:
        """Run deterministic greedy inference on ordered RGB frames and return `(answer, latency_s)`."""
        import torch

        frame_list = [img.convert("RGB") for img in frames]
        if not frame_list:
            raise ValueError("frames must be non-empty.")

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
        content: list[dict] = [{"type": "image"} for _ in frame_list]
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]

        chat_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[chat_prompt],
            images=frame_list,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(target_device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }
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

        if use_cuda:
            torch.cuda.synchronize(target_device)
        t_end = time.perf_counter()
        latency_s = t_end - t0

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
