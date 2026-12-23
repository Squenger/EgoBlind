"""Part 2.2 (GPU L4): training-free position-debiased visual verifier (VideoRouter-style)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
import ctypes
import gc
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

# Cap glibc per-thread malloc arenas (FFmpeg/decord) and fragmentation on Colab.
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import align_runs, load_all_runs, load_eval_csv
from my_project.src.video_io import build_video_index, resolve_video_path
from my_project.src.vlm_runner import (
    CAUSAL_EPS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_MODEL,
    _nearest_causal_indices,
)

ALLOWED_PAIRS: tuple[str, ...] = (
    "hybrid_n8",
    "topk_spaced_n8",
    "hybrid_n16",
    "topk_spaced_n16",
)

VERIFIER_INSTRUCTIONS = (
    "You are verifying answers for a blind user's egocentric video assistant. "
    "The images are shown in chronological order up to the moment the question was asked "
    "(the last image is the exact moment of the question). "
    "Compare Candidate A and Candidate B against what is visibly supported by the images, "
    "and select the more accurate, visually grounded, and helpful answer. "
    "Reply with a single letter: A or B."
)

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_LIBC: Any = None
_LIBC_PROBED = False


def _release_host_ram() -> None:
    """Run Python GC and return freed C++/FFmpeg heap pages to the OS on Linux."""
    global _LIBC, _LIBC_PROBED
    gc.collect()
    if not _LIBC_PROBED:
        _LIBC_PROBED = True
        if sys.platform.startswith("linux"):
            try:
                _LIBC = ctypes.CDLL("libc.so.6")
            except OSError:
                _LIBC = None
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def _rss_gb() -> float:
    """Read current process RSS in GB on Linux (/proc/self/status) with 0 dependencies."""
    status = Path("/proc/self/status")
    if not status.is_file():
        return 0.0
    try:
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        return 0.0
    return 0.0


def build_verifier_prompt(question: str, cand_a: str, cand_b: str) -> str:
    """Format the neutral position-swappable pairwise verification prompt."""
    return (
        f"{VERIFIER_INSTRUCTIONS}\n\n"
        f"Question: {str(question).strip()}\n"
        f"Candidate A: {str(cand_a).strip()}\n"
        f"Candidate B: {str(cand_b).strip()}"
    )


def normalize_answer(text: str | None) -> str:
    """Lowercase, strip punctuation to spaces, and collapse whitespace for exact-match skipping."""
    cleaned = _PUNCT_RE.sub(" ", str(text or "").lower())
    return " ".join(cleaned.split())


def extract_timestamps(rec: dict[str, Any]) -> list[float] | None:
    """Extract frame timestamps from Part 1 records (`selected_timestamps` in raw JSONL)."""
    for field in ("selected_timestamps", "timestamps", "frame_timestamps"):
        raw = rec.get(field)
        if isinstance(raw, (list, tuple)) and len(raw) > 0:
            return [float(t) for t in raw]
    return None


def build_verifier_timestamps(
    hist_ts: Sequence[float] | None,
    qframe_ts: Sequence[float] | None,
    t_q: float,
    dedup_tol: float = 1e-3,
) -> list[float]:
    """Return deduplicated, strictly causal, chronologically sorted union of history and q_frame timestamps."""
    if not hist_ts:
        raise ValueError("Missing history timestamps for verifier frame selection.")
    t_q_f = float(t_q)
    qf_list = [float(t) for t in qframe_ts] if qframe_ts else [t_q_f]
    all_ts = [float(t) for t in hist_ts] + qf_list
    assert max(all_ts) <= t_q_f + CAUSAL_EPS, f"Causality violation: {max(all_ts):.6f} > {t_q_f:.6f}"

    ordered = sorted(all_ts)
    dedup: list[float] = [ordered[0]]
    for t in ordered[1:]:
        if t - dedup[-1] > dedup_tol:
            dedup.append(t)
    assert all(dedup[i] < dedup[i + 1] for i in range(len(dedup) - 1)), f"Non-increasing timestamps: {dedup}"
    return dedup


def score_ab_logits(
    next_logits: Any,
    id_a: int,
    id_b: int,
    decode_fn: Callable[[int], str],
) -> dict[str, Any]:
    """Compute exact 2-class softmax over logits ('A', 'B') plus full-vocab top-1 compliance check."""
    if hasattr(next_logits, "detach"):
        arr = next_logits.detach().float().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(next_logits, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D logits vector, got shape {arr.shape}")

    logit_a = float(arr[id_a])
    logit_b = float(arr[id_b])
    m = max(logit_a, logit_b)
    ea = math.exp(logit_a - m)
    eb = math.exp(logit_b - m)
    denom = ea + eb

    top1_id = int(np.argmax(arr))
    max_all = float(arr[top1_id])
    lse = max_all + float(np.log(np.sum(np.exp(arr - max_all))))
    top1_prob = float(math.exp(max_all - lse))

    return {
        "logit_a": logit_a,
        "logit_b": logit_b,
        "p_a": ea / denom,
        "p_b": eb / denom,
        "top1_token": str(decode_fn(top1_id)),
        "top1_prob": top1_prob,
    }


def aggregate_debiased_passes(pass1: dict[str, Any], pass2: dict[str, Any]) -> dict[str, Any]:
    """Aggregate pass 1 (A=q_frame, B=hist) and pass 2 (A=hist, B=q_frame) to remove position bias."""
    p1_hist = float(pass1["p_b"])
    p2_hist = float(pass2["p_a"])
    p_hist = 0.5 * (p1_hist + p2_hist)
    return {
        "p1_history": p1_hist,
        "p2_history": p2_hist,
        "p_history": p_hist,
        "decision": "HISTORY" if p_hist >= 0.5 else "RECENT",
        "position_consistent": (p1_hist >= 0.5) == (p2_hist >= 0.5),
        "top1_pass1": str(pass1["top1_token"]),
        "top1_pass2": str(pass2["top1_token"]),
        "top1_prob_pass1": float(pass1["top1_prob"]),
        "top1_prob_pass2": float(pass2["top1_prob"]),
    }


class _CausalVideoHandle:
    """Open an MP4 once and decode causal RGB frame batches on demand (decord with cv2 fallback)."""

    def __init__(self, video_path: Path) -> None:
        self.path = Path(video_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self._backend = ""
        self._vr: Any = None
        self._cap: Any = None
        self._pts: np.ndarray

        decord_err: Exception | None = None
        try:
            from decord import VideoReader, cpu

            try:
                vr = VideoReader(str(self.path), ctx=cpu(0), num_threads=2)
            except TypeError:
                vr = VideoReader(str(self.path), ctx=cpu(0))
            n = len(vr)
            if n == 0:
                raise RuntimeError(f"Empty video (0 frames): {self.path}")
            try:
                pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
            except Exception:
                fps = float(vr.get_avg_fps())
                if fps <= 0:
                    raise RuntimeError(f"Invalid FPS ({fps}) in {self.path}")
                pts = np.arange(n, dtype=np.float64) / fps
            self._backend = "decord"
            self._vr = vr
            self._pts = pts
            return
        except Exception as exc:
            decord_err = exc

        import cv2

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open {self.path} (decord: {decord_err})")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or n <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video metadata (fps={fps}, n={n}) for {self.path}")
        self._backend = "cv2"
        self._cap = cap
        self._pts = np.arange(n, dtype=np.float64) / fps

    def decode_at(self, timestamps: Sequence[float], t_q: float) -> tuple[list[Image.Image], list[float]]:
        """Decode unique nearest strictly causal frames in ascending chronological order."""
        t_q_f = float(t_q)
        raw_indices = _nearest_causal_indices(self._pts, [float(t) for t in timestamps], t_q_f)
        indices = sorted(set(raw_indices))
        actual_ts = [float(self._pts[i]) for i in indices]
        assert max(actual_ts) <= t_q_f + CAUSAL_EPS, f"Causality violation: {max(actual_ts):.6f} > {t_q_f:.6f}"

        if self._backend == "decord":
            batch = self._vr.get_batch(indices).asnumpy()
            images = [Image.fromarray(arr).convert("RGB") for arr in batch]
            del batch
            return images, actual_ts

        import cv2

        images: list[Image.Image] = []
        for idx in indices:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"cv2 failed to decode frame {idx} of {self.path}")
            images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGB"))
        return images, actual_ts

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._vr = None
        gc.collect()

    def __enter__(self) -> _CausalVideoHandle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class QwenVerifier:
    """Pure BF16 Qwen2.5-VL-7B-Instruct pairwise verifier (2 single-token forward passes)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        device_map: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._torch = torch
        self.model_name = model_name
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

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

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            low_cpu_mem_usage=True,
        ).eval()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self._fwd_kwargs = _build_forward_kwargs(self.model.forward)
        _release_host_ram()

        ids_a = self.tokenizer.encode("A", add_special_tokens=False)
        ids_b = self.tokenizer.encode("B", add_special_tokens=False)
        assert len(ids_a) == 1 and len(ids_b) == 1, f"Expected 1-token letters, got A={ids_a}, B={ids_b}"
        self.id_a = int(ids_a[0])
        self.id_b = int(ids_b[0])
        self.device = next(self.model.parameters()).device
        self.use_cuda = self.device.type == "cuda"

    def _prepare_inputs(self, frames: Sequence[Image.Image], prompt_text: str) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "image"} for _ in frames]
        content.append({"type": "text", "text": prompt_text})
        chat = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(text=[chat], images=list(frames), padding=True, return_tensors="pt")
        return {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    def _single_pass(self, frames: Sequence[Image.Image], prompt_text: str) -> dict[str, Any]:
        inputs = self._prepare_inputs(frames, prompt_text)
        with self._torch.inference_mode():
            out = self.model(**inputs, **self._fwd_kwargs)
            logits = out.logits[0, -1, :].detach().float().cpu().numpy()
        del out, inputs
        return score_ab_logits(
            logits,
            id_a=self.id_a,
            id_b=self.id_b,
            decode_fn=lambda tid: self.tokenizer.decode([tid]),
        )

    def verify(
        self,
        frames: Sequence[Image.Image],
        question: str,
        q_frame_pred: str,
        hist_pred: str,
    ) -> tuple[dict[str, Any], float]:
        """Run position-swapped 2-pass verification and return `(aggregated_scores, verifier_latency_s)`."""
        frame_list = [img.convert("RGB") for img in frames]
        p1_prompt = build_verifier_prompt(question, q_frame_pred, hist_pred)
        p2_prompt = build_verifier_prompt(question, hist_pred, q_frame_pred)

        if self.use_cuda:
            self._torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        pass1 = self._single_pass(frame_list, p1_prompt)
        pass2 = self._single_pass(frame_list, p2_prompt)

        if self.use_cuda:
            self._torch.cuda.synchronize(self.device)
        return aggregate_debiased_passes(pass1, pass2), float(time.perf_counter() - t0)

    def release(self) -> None:
        del self.model, self.processor, self.tokenizer
        _release_host_ram()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _build_forward_kwargs(forward_fn: Callable[..., Any]) -> dict[str, Any]:
    """Skip KV-cache allocation and full-sequence lm_head materialization when supported."""
    try:
        params = inspect.signature(forward_fn).parameters
    except (TypeError, ValueError):
        return {}
    kwargs: dict[str, Any] = {}
    if "use_cache" in params:
        kwargs["use_cache"] = False
    if "logits_to_keep" in params:
        kwargs["logits_to_keep"] = 1
    return kwargs


def _empty_verifier_cuda_cache(verifier: Any) -> None:
    torch_mod = getattr(verifier, "_torch", None)
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _load_completed_qids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                qid = str(json.loads(s).get("question_id", "")).strip()
            except json.JSONDecodeError:
                continue
            if qid:
                done.add(qid)
    return done


def _base_record(pair: str, q_rec: dict[str, Any], h_rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": q_rec["question_id"],
        "video_id": q_rec["video_id"],
        "question": q_rec["question"],
        "category": q_rec["category"],
        "t_q": float(q_rec["t_q"]),
        "pair": pair,
        "q_frame_pred": q_rec["pred"],
        "hist_pred": h_rec["pred"],
    }


def _skipped_record(pair: str, q_rec: dict[str, Any], h_rec: dict[str, Any]) -> dict[str, Any]:
    return {
        **_base_record(pair, q_rec, h_rec),
        "skipped_identical": True,
        "p1_history": None,
        "p2_history": None,
        "p_history": 0.5,
        "decision": "RECENT",
        "position_consistent": None,
        "top1_pass1": None,
        "top1_pass2": None,
        "top1_prob_pass1": None,
        "top1_prob_pass2": None,
        "n_verifier_frames": 0,
        "verifier_timestamps": [],
        "verifier_latency_s": 0.0,
        "decode_latency_s": 0.0,
        "model_name": DEFAULT_MODEL,
        "dtype": "skipped",
    }


def _parse_pairs(raw: str | Sequence[str]) -> list[str]:
    items = [p.strip() for p in (raw.split(",") if isinstance(raw, str) else raw) if p.strip()]
    invalid = [p for p in items if p not in ALLOWED_PAIRS]
    if not items or invalid:
        raise ValueError(f"Invalid --pairs {items}; allowed: {ALLOWED_PAIRS}")
    return items


def run_videorouter(
    exp_dir: Path,
    video_dir: Path,
    out_dir: Path,
    pairs: Sequence[str] = ALLOWED_PAIRS,
    eval_csv: Path | None = None,
    limit: int | None = None,
    resume: bool = False,
    verifier: Any = None,
    video_opener: Callable[[Path], Any] | None = None,
) -> dict[str, Path]:
    """Run position-debiased pairwise visual verification grouped by video_id with JSONL resume."""
    pair_list = _parse_pairs(pairs)
    eval_path = Path(eval_csv) if eval_csv is not None else (_ROOT / "my_project/splits/eval_subset.csv")
    eval_meta = load_eval_csv(eval_path) if eval_path.is_file() else {}
    stem = eval_path.stem if eval_path.stem else "eval_subset"
    runs, _ = load_all_runs(Path(exp_dir), eval_meta, stem=stem)
    if "q_frame_n1" not in runs:
        raise FileNotFoundError(f"q_frame_n1 run not found in {exp_dir}")
    missing_pairs = [p for p in pair_list if p not in runs]
    if missing_pairs:
        raise FileNotFoundError(f"Missing Part 1 runs in {exp_dir}: {missing_pairs}")

    aligned = align_runs(runs, eval_meta)
    keys = aligned["common_keys"]
    if limit is not None:
        keys = keys[: max(0, int(limit))]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_index = build_video_index(Path(video_dir))
    opener = video_opener if video_opener is not None else _CausalVideoHandle

    active_verifier = verifier
    owns_verifier = False
    out_paths: dict[str, Path] = {}

    try:
        for pair in pair_list:
            out_jsonl = out_dir / f"videorouter_{pair}.jsonl"
            out_paths[pair] = out_jsonl
            done_qids = _load_completed_qids(out_jsonl) if resume else set()
            pending_keys = [k for k in keys if k[0] not in done_qids]

            qf_runs = runs["q_frame_n1"]
            hist_runs = runs[pair]
            by_vid: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for k in pending_keys:
                by_vid[k[1]].append(k)

            n_written = n_skipped = n_verified = n_consistent = n_hist = 0
            v_lat_sum = d_lat_sum = 0.0
            file_mode = "a" if resume else "w"

            with out_jsonl.open(file_mode, encoding="utf-8") as fout:
                for vid_id, vid_keys in by_vid.items():
                    non_identical: list[tuple[str, str, str]] = []
                    for k in vid_keys:
                        q_rec, h_rec = qf_runs[k], hist_runs[k]
                        if normalize_answer(q_rec["pred"]) == normalize_answer(h_rec["pred"]):
                            fout.write(json.dumps(_skipped_record(pair, q_rec, h_rec), ensure_ascii=False) + "\n")
                            fout.flush()
                            n_written += 1
                            n_skipped += 1
                        else:
                            non_identical.append(k)

                    if not non_identical:
                        continue

                    if active_verifier is None:
                        active_verifier = QwenVerifier()
                        owns_verifier = True

                    vpath = resolve_video_path(Path(video_dir), vid_id, index=vid_index)
                    if vpath is None:
                        raise FileNotFoundError(f"Video not found for video_id={vid_id!r} in {video_dir}")

                    handle = opener(vpath)
                    try:
                        for idx, k in enumerate(non_identical):
                            q_rec, h_rec = qf_runs[k], hist_runs[k]
                            t_q = float(q_rec["t_q"])
                            ts_req = build_verifier_timestamps(
                                hist_ts=extract_timestamps(h_rec),
                                qframe_ts=extract_timestamps(q_rec),
                                t_q=t_q,
                            )
                            td0 = time.perf_counter()
                            frames, actual_ts = handle.decode_at(ts_req, t_q)
                            if idx == len(non_identical) - 1:
                                # Close VideoReader before VLM passes so FFmpeg & Qwen buffers do not overlap.
                                handle.close()
                            decode_latency_s = float(time.perf_counter() - td0)
                            assert max(actual_ts) <= t_q + CAUSAL_EPS

                            scored, verifier_latency_s = active_verifier.verify(
                                frames=frames,
                                question=q_rec["question"],
                                q_frame_pred=q_rec["pred"],
                                hist_pred=h_rec["pred"],
                            )
                            del frames
                            _empty_verifier_cuda_cache(active_verifier)

                            rec = {
                                **_base_record(pair, q_rec, h_rec),
                                "skipped_identical": False,
                                **scored,
                                "n_verifier_frames": len(actual_ts),
                                "verifier_timestamps": actual_ts,
                                "verifier_latency_s": float(verifier_latency_s),
                                "decode_latency_s": decode_latency_s,
                                "model_name": getattr(active_verifier, "model_name", DEFAULT_MODEL),
                                "dtype": "bfloat16",
                            }
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()

                            n_written += 1
                            n_verified += 1
                            n_consistent += int(bool(scored["position_consistent"]))
                            n_hist += int(scored["decision"] == "HISTORY")
                            v_lat_sum += float(verifier_latency_s)
                            d_lat_sum += decode_latency_s
                            if n_written % 25 == 0:
                                print(
                                    f"[{pair}] progress {len(done_qids) + n_written}/{len(keys)} "
                                    f"(verified={n_verified}, skipped={n_skipped}, rss={_rss_gb():.2f}GB)",
                                    flush=True,
                                )
                    finally:
                        handle.close()
                        _release_host_ram()

            if n_written:
                cons_s = f"{100.0 * n_consistent / n_verified:.1f}%" if n_verified else "n/a"
                v_ms = 1000.0 * v_lat_sum / n_verified if n_verified else 0.0
                d_ms = 1000.0 * d_lat_sum / n_verified if n_verified else 0.0
                print(
                    f"[{pair}] wrote {n_written} rows (resumed={len(done_qids)}, skipped_identical={n_skipped}, "
                    f"verified={n_verified}) -> {out_jsonl} | pos_consistent={cons_s} | "
                    f"HISTORY={100.0 * n_hist / n_written:.1f}% | verif={v_ms:.1f}ms | decode={d_ms:.1f}ms"
                )
            else:
                print(f"[{pair}] nothing pending (already done={len(done_qids)}) -> {out_jsonl}")
        return out_paths
    finally:
        if owns_verifier and active_verifier is not None and hasattr(active_verifier, "release"):
            active_verifier.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Part 2.2 training-free VideoRouter visual verifier.")
    parser.add_argument("--exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments/videorouter"))
    parser.add_argument("--eval_csv", type=Path, default=Path("my_project/splits/eval_subset.csv"))
    parser.add_argument("--pairs", type=str, default=",".join(ALLOWED_PAIRS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if (args.eval_csv and args.eval_csv.is_file()) else (_ROOT / args.eval_csv if args.eval_csv else None)
    run_videorouter(
        exp_dir=args.exp_dir,
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        pairs=_parse_pairs(args.pairs),
        eval_csv=eval_csv,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
