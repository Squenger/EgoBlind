"""Strictly causal frame decoding and BF16 Qwen2.5-VL-7B inference for EgoBlind."""

from collections.abc import Sequence
from pathlib import Path
import time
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

PROMPT_MODES = ("blind_aware",)


def build_prompt(question: str, prompt_mode: str = "blind_aware") -> str:
    """Format the VLM prompt for `question` under `prompt_mode` (extensible for Phase 4.2)."""
    if prompt_mode == "blind_aware":
        return f"{BLIND_AWARE_PREFIX}{str(question).strip()}"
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

    def generate(
        self,
        frames: Sequence[Image.Image],
        question: str,
        prompt_mode: str = "blind_aware",
        max_new_tokens: int = 64,
    ) -> tuple[str, float]:
        """Run deterministic greedy inference on ordered RGB frames and return `(answer, latency_s)`."""
        import torch

        frame_list = [img.convert("RGB") for img in frames]
        if not frame_list:
            raise ValueError("frames must be non-empty.")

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
        target_device = next(self.model.parameters()).device
        inputs = {
            k: (v.to(target_device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        use_cuda = target_device.type == "cuda"
        if use_cuda:
            torch.cuda.synchronize(target_device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )

        if use_cuda:
            torch.cuda.synchronize(target_device)
        latency_s = time.perf_counter() - t0

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_tokens = out_ids[:, prompt_len:]
        answer = self.processor.batch_decode(
            gen_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
        return answer, float(latency_s)
