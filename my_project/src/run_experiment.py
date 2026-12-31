"""Phases 2.2 & 3.1-3.3 experiment orchestrator: sampling -> causal decode -> Qwen2.5-VL JSONL."""

import argparse
from collections.abc import Callable, Sequence
import gc
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import samplers
from my_project.src.video_io import build_video_index, resolve_video_path
from my_project.src.vlm_runner import (
    CAUSAL_EPS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MODEL,
    PROMPT_MODES,
    QwenVLRunner,
    decode_frames_at_timestamps,
    default_max_new_tokens,
    parse_two_step_response,
)

SCORED_STRATEGIES = frozenset({"oxford_topk", "topk_spaced", "hybrid", "adaptive", "adaptive_cses"})
DEFAULT_SIGLIP_MODEL = "google/siglip-base-patch16-224"


def _empty_cuda_cache() -> None:
    """Release unused CUDA blocks after SigLIP/Qwen steps and after recoverable errors."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _DryRunRunner:
    """No-op VLM runner used under `--dry_run` to validate the full pipeline without loading Qwen."""

    def __init__(self) -> None:
        self.last_timing: dict[str, float | int | None] | None = None

    def generate(
        self,
        frames: Sequence[Any],
        question: str,
        prompt_mode: str = "blind_aware",
        max_new_tokens: int = 64,
        **_unused: Any,
    ) -> tuple[str, float]:
        assert len(frames) > 0 and str(question).strip()
        self.last_timing = {
            "latency_s": 0.0, "ttft_s": 0.0, "decode_s": 0.0, "n_gen_tokens": 12,
            "n_visual_tokens": 16 * len(frames), "visual_tokens_before": 16 * len(frames),
            "visual_tokens_after": 16 * len(frames),
            "flashvid_backend": "builtin_spatiotemporal_fallback" if _unused.get("token_pruning") == "flashvid" else None,
        }
        if prompt_mode == "anti_sycophancy_2step":
            return (
                f"Visual check: Synthetic {len(frames)} frames visible.\n"
                f"Answer: [DRY_RUN:{prompt_mode}:{len(frames)}f]",
                0.0,
            )
        return f"[DRY_RUN:{prompt_mode}:{len(frames)}f]", 0.0


def _as_tensor(out: torch.Tensor | object) -> torch.Tensor:
    """Handle Tensor or BaseModelOutputWithPooling returns across transformers versions."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def _normalize_category(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    text = str(val).strip().lower().rstrip(".")
    return text if text and text != "nan" else "unknown"


def _extract_gt_answers(row: pd.Series, ans_cols: list[str]) -> list[str]:
    answers: list[str] = []
    for col in ans_cols:
        val = row.get(col)
        if pd.isna(val):
            continue
        text = str(val).strip()
        if text and text.lower() not in {"nan", "none"}:
            answers.append(text)
    return answers


def _load_completed_ids(out_jsonl: Path) -> set[str]:
    """Read already-written `question_id` keys from `out_jsonl` for automatic resume."""
    done: set[str] = set()
    if not out_jsonl.is_file():
        return done
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                qid = rec.get("question_id")
                if qid is not None and str(qid).strip():
                    done.add(str(qid).strip())
            except json.JSONDecodeError:
                continue
    return done


def encode_questions_siglip(
    questions: Sequence[str],
    model_name: str = DEFAULT_SIGLIP_MODEL,
    batch_size: int = 128,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Encode unique questions with SigLIP (`padding='max_length', truncation=True`, L2-norm)."""
    unique = list(dict.fromkeys(str(q).strip() for q in questions))
    if not unique:
        return {}

    from transformers import AutoModel, AutoProcessor

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    out: dict[str, np.ndarray] = {}

    try:
        with torch.inference_mode():
            for i in tqdm(range(0, len(unique), batch_size), desc="SigLIP text", unit="batch"):
                batch = unique[i : i + batch_size]
                # Mandatory fixed max_length padding for SigLIP cosine alignment.
                inputs = processor(text=batch, padding="max_length", truncation=True, return_tensors="pt")
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                feats = _as_tensor(model.get_text_features(**inputs))
                feats = F.normalize(feats.float(), p=2, dim=-1).cpu().numpy()
                for txt, vec in zip(batch, feats):
                    out[txt] = vec
    finally:
        # Release SigLIP VRAM before loading Qwen2.5-VL-7B in BF16.
        del model, processor
        gc.collect()
        _empty_cuda_cache()
    return out


def _resolve_cache_path(cache_dir: Path, vid_id: str) -> Path | None:
    """Resolve `<vid_id>.pt` (trying raw, stripped-zero, and 5-digit padded forms)."""
    raw = str(vid_id).strip()
    candidates = [raw]
    if raw.isdigit():
        num = raw.lstrip("0") or "0"
        candidates.extend([num, num.zfill(5)])
    for key in dict.fromkeys(candidates):
        p = cache_dir / f"{key}.pt"
        if p.is_file():
            return p
    return None


def _probe_video_timestamps_2fps(video_path: Path, t_q: float, fps: float = 2.0) -> np.ndarray:
    """Metadata-only 2 FPS causal timestamp fallback when a score-free strategy has no `.pt` cache."""
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0))
        n = len(vr)
        try:
            pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
        except Exception:
            pts = np.arange(n, dtype=np.float64) / float(vr.get_avg_fps())
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            v_fps = float(cap.get(cv2.CAP_PROP_FPS))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if v_fps <= 0 or n <= 0:
            return np.empty(0, dtype=np.float64)
        pts = np.arange(n, dtype=np.float64) / v_fps

    valid = np.flatnonzero(pts <= t_q + CAUSAL_EPS)
    if len(valid) == 0:
        return np.empty(0, dtype=np.float64)
    t_start, t_end = float(pts[valid[0]]), min(float(t_q), float(pts[valid[-1]]))
    targets = np.arange(t_start, t_end + 1e-9, 1.0 / fps)
    pos = np.clip(np.searchsorted(pts[valid], targets, side="right") - 1, 0, len(valid) - 1)
    return pts[np.unique(valid[pos])]


def _load_video_features(
    vid_id: str,
    cache_dir: Path,
    cache_mem: dict[str, tuple[np.ndarray, np.ndarray | None]],
    needs_scores: bool,
    video_path: Path,
    t_q: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load `(timestamps, embeddings)` from SigLIP `.pt` cache (with metadata fallback if score-free)."""
    if vid_id in cache_mem:
        return cache_mem[vid_id]

    pt_path = _resolve_cache_path(cache_dir, vid_id)
    if pt_path is not None:
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        ts = data["timestamps"].float().numpy().astype(np.float64)
        embs = data["embeddings"].float().numpy() if needs_scores else None
        cache_mem[vid_id] = (ts, embs)
        return ts, embs

    if needs_scores:
        raise FileNotFoundError(f"Missing SigLIP cache for video {vid_id!r} in {cache_dir}")
    # Score-free fallback (not cached across different t_q since grid caps at t_q).
    return _probe_video_timestamps_2fps(video_path, t_q=t_q), None


def run_experiment(
    csv_path: Path,
    video_dir: Path,
    cache_dir: Path,
    out_jsonl: Path,
    strategy: str,
    n_frames: int = 8,
    k1: int = 4,
    k2: int = 4,
    min_gap: float = 2.0,
    tau: float = samplers.DEFAULT_TAU,
    entropy_thresh: float = 0.90,
    margin_thresh: float | None = None,
    siglip_model: str = DEFAULT_SIGLIP_MODEL,
    vlm_model: str = DEFAULT_MODEL,
    prompt_mode: str = "blind_aware",
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_new_tokens: int | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    resume: bool = True,
    runner: Any = None,
    text_encoder: Callable[[Sequence[str]], dict[str, np.ndarray]] | None = None,
    frame_decoder: Callable[[str | Path, Sequence[float], float], list[Any]] = decode_frames_at_timestamps,
    recent_fps: float = samplers.DEFAULT_RECENT_FPS,
    cses_p_thresh: float = samplers.DEFAULT_CSES_P_THRESH,
    cses_peak_strategy: str = "hybrid",
    multi_res_mode: str = "none",
    tq_max_pixels: int = 302400,
    hist_max_pixels: int = 37800,
    token_pruning: str = "none",
    flashvid_retention: float = 0.20,
) -> dict[str, Any]:
    """Run causal sampling + VLM inference with immediate JSONL flushing and auto-resume."""
    if strategy not in samplers.STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {samplers.STRATEGIES}.")
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unknown prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    if token_pruning == "flashvid":
        assert multi_res_mode == "none", "FlashVID requires multi_res_mode='none'."

    resolved_max_tokens = (
        default_max_new_tokens(prompt_mode)
        if max_new_tokens is None
        else int(max_new_tokens)
    )

    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.iloc[: int(limit)].copy()
    ans_cols = [c for c in df.columns if c.startswith("answer")]

    done_ids = _load_completed_ids(out_jsonl) if resume else set()
    pending_rows: list[pd.Series] = []
    skipped = 0
    for _, row in df.iterrows():
        qid = str(row["question_id"]).strip()
        if qid in done_ids:
            skipped += 1
        else:
            pending_rows.append(row)

    needs_scores = strategy in SCORED_STRATEGIES
    text_embs: dict[str, np.ndarray] = {}
    if needs_scores and pending_rows:
        pending_qs = [str(r["question"]).strip() for r in pending_rows]
        if text_encoder is not None:
            text_embs = text_encoder(pending_qs)
        else:
            text_embs = encode_questions_siglip(pending_qs, model_name=siglip_model)

    active_runner = runner
    if active_runner is None and pending_rows:
        active_runner = (
            _DryRunRunner()
            if dry_run
            else QwenVLRunner(model_name=vlm_model, max_pixels=max_pixels)
        )

    video_index = build_video_index(video_dir)
    cache_mem: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    errors = 0
    fallback_count = 0
    latencies: list[float] = []
    t_wall0 = time.perf_counter()

    err_path = out_jsonl.with_name(out_jsonl.name + ".errors.txt")
    if err_path.exists():
        err_path.unlink()
    open_mode = "a" if resume else "w"
    with out_jsonl.open(open_mode, encoding="utf-8") as fout:
        for row in tqdm(pending_rows, desc=f"{strategy} (N={n_frames})", unit="q"):
            qid = str(row["question_id"]).strip()
            vid_id = str(row["video_name"]).strip()
            question = str(row["question"]).strip()
            t_q = float(row["start-time/s"])
            category = _normalize_category(row.get("type", "unknown"))
            gt_answers = _extract_gt_answers(row, ans_cols)

            try:
                video_path = resolve_video_path(video_dir, vid_id, index=video_index)
                if video_path is None:
                    raise FileNotFoundError(f"Video {vid_id!r} not found under {video_dir}")

                ts, embs = _load_video_features(
                    vid_id=vid_id,
                    cache_dir=cache_dir,
                    cache_mem=cache_mem,
                    needs_scores=needs_scores,
                    video_path=video_path,
                    t_q=t_q,
                )
                scores = (embs @ text_embs[question]) if (needs_scores and embs is not None) else None

                sel = samplers.select_frames(
                    timestamps=ts,
                    t_q=t_q,
                    strategy=strategy,
                    n_frames=n_frames,
                    scores=scores,
                    tau=tau,
                    k1=k1,
                    k2=k2,
                    min_gap=min_gap,
                    entropy_thresh=entropy_thresh,
                    margin_thresh=margin_thresh,
                    recent_fps=recent_fps,
                    cses_p_thresh=cses_p_thresh,
                    cses_peak_strategy=cses_peak_strategy,
                )
                if not sel.timestamps:
                    raise RuntimeError(f"No causal frames selected for {qid} (t_q={t_q:.2f}s)")

                frames = frame_decoder(video_path, sel.timestamps, t_q)
                raw_output, latency_s = active_runner.generate(
                    frames=frames,
                    question=question,
                    prompt_mode=prompt_mode,
                    max_new_tokens=resolved_max_tokens,
                    multi_res_mode=multi_res_mode,
                    tq_max_pixels=tq_max_pixels,
                    hist_max_pixels=hist_max_pixels,
                    token_pruning=token_pruning,
                    flashvid_retention=flashvid_retention,
                )

                parsed_2step = (
                    parse_two_step_response(raw_output)
                    if prompt_mode == "anti_sycophancy_2step"
                    else None
                )
                prediction = parsed_2step["prediction"] if parsed_2step is not None else raw_output

                record = {
                    "question_id": qid,
                    "video_id": vid_id,
                    "category": category,
                    "question": question,
                    "t_q": t_q,
                    "gt_answers": gt_answers,
                    "prediction": prediction,
                    "pred": prediction,  # Alias for seamless eval_gemini.py / eval.py compatibility.
                    "strategy": strategy,
                    "n_frames": len(sel.timestamps),
                    "selected_timestamps": sel.timestamps,
                    "entropy": sel.entropy,
                    "margin": sel.margin,
                    "used_fallback": bool(sel.used_fallback),
                    "latency_s": round(float(latency_s), 4),
                    "prompt_mode": prompt_mode,
                    "max_pixels": int(max_pixels),
                    "multi_res_mode": multi_res_mode,
                    "token_pruning": token_pruning,
                }
                if sel.cses_peak_prominence is not None:
                    record["cses_peak_prominence"] = float(sel.cses_peak_prominence)
                    record["cses_branch"] = sel.cses_branch
                if parsed_2step is not None:
                    record.update({
                        "raw_prediction": parsed_2step["raw_prediction"],
                        "visual_check": parsed_2step["visual_check"],
                        "format_ok": bool(parsed_2step["format_ok"]),
                        "is_refusal": bool(parsed_2step["is_refusal"]),
                    })
                timing = getattr(active_runner, "last_timing", None)
                if isinstance(timing, dict):
                    for t_key in (
                        "ttft_s", "decode_s", "n_gen_tokens", "n_visual_tokens",
                        "flashvid_backend", "visual_tokens_before", "visual_tokens_after",
                    ):
                        if t_key in timing:
                            record[t_key] = timing[t_key]
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

                done_ids.add(qid)
                processed += 1
                latencies.append(float(latency_s))
                if sel.used_fallback:
                    fallback_count += 1
            except Exception as exc:
                errors += 1
                print(f"[ERROR] {qid} (vid={vid_id}, t_q={t_q:.2f}s): {exc}", file=sys.stderr)
                traceback.print_exc()
                with err_path.open("a", encoding="utf-8") as err_f:
                    err_f.write(f"[ERROR] {qid} (vid={vid_id}, t_q={t_q:.2f}s): {exc}\n")
                    traceback.print_exc(file=err_f)
                    err_f.write("\n")
            finally:
                _empty_cuda_cache()

    mean_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
    fallback_rate = (fallback_count / processed) if (strategy == "adaptive" and processed > 0) else None
    return {
        "strategy": strategy,
        "csv": str(csv_path),
        "out_jsonl": str(out_jsonl),
        "dry_run": dry_run,
        "total_csv": len(df),
        "processed": processed,
        "skipped": skipped,
        "errors": errors,
        "mean_latency_s": mean_latency,
        "wall_time_s": time.perf_counter() - t_wall0,
        "fallback_count": fallback_count,
        "fallback_rate": fallback_rate,
    }


def format_run_summary(stats: dict[str, Any]) -> str:
    """Format a compact end-of-run summary."""
    lines = [
        f"\n=== EgoBlind VLM Run Summary ({stats['strategy']}{' [DRY RUN]' if stats['dry_run'] else ''}) ===",
        f"Output JSONL   : {stats['out_jsonl']}",
        f"Processed      : {stats['processed']} | Skipped (resume): {stats['skipped']} | Errors: {stats['errors']} (CSV={stats['total_csv']})",
        f"Mean latency   : {stats['mean_latency_s']:.3f}s / question (wall={stats['wall_time_s']:.1f}s)",
    ]
    if stats["fallback_rate"] is not None:
        lines.append(
            f"Adaptive fallbk: {stats['fallback_count']}/{stats['processed']} ({100.0 * stats['fallback_rate']:.1f}%)"
        )
    return "\n".join(lines)


def _resolve_path(path: Path) -> Path:
    return path if path.exists() else (_ROOT / path)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phases 2.2 & 3.1-3.3 VLM runs."""
    parser = argparse.ArgumentParser(description="Run causal frame sampling + Qwen2.5-VL-7B inference on EgoBlind.")
    parser.add_argument("--csv", type=Path, default=Path("my_project/splits/debug_20.csv"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--cache_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/siglip_cache/siglip_base_2fps"))
    parser.add_argument("--out_jsonl", type=Path, required=True)
    parser.add_argument("--strategy", type=str, choices=list(samplers.STRATEGIES), required=True)
    parser.add_argument("--n_frames", type=int, default=8)
    parser.add_argument("--k1", type=int, default=4)
    parser.add_argument("--k2", type=int, default=4)
    parser.add_argument("--min_gap", type=float, default=2.0)
    parser.add_argument("--tau", type=float, default=samplers.DEFAULT_TAU)
    parser.add_argument("--entropy_thresh", type=float, default=0.90)
    parser.add_argument("--margin_thresh", type=float, default=samplers.DEFAULT_MARGIN_THRESH)
    parser.add_argument("--siglip_model", type=str, default=DEFAULT_SIGLIP_MODEL)
    parser.add_argument("--vlm_model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--prompt_mode", type=str, choices=list(PROMPT_MODES), default="blind_aware")
    parser.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Auto: 64 for blind_aware, 96 for anti_sycophancy_2step.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=True, help="Resume incrementally from existing out_jsonl (default: enabled).")
    parser.add_argument("--dry_run", action="store_true", help="Validate full pipeline without loading Qwen2.5-VL-7B.")
    parser.add_argument("--recent_fps", type=float, default=samplers.DEFAULT_RECENT_FPS)
    parser.add_argument("--cses_p_thresh", type=float, default=samplers.DEFAULT_CSES_P_THRESH)
    parser.add_argument("--cses_peak_strategy", type=str, choices=list(samplers.CSES_PEAK_STRATEGIES), default="hybrid")
    parser.add_argument("--multi_res_mode", type=str, choices=["none", "qframe_high_tq"], default="none")
    parser.add_argument("--tq_max_pixels", type=int, default=302400)
    parser.add_argument("--hist_max_pixels", type=int, default=37800)
    parser.add_argument("--token_pruning", type=str, choices=["none", "flashvid"], default="none")
    parser.add_argument("--flashvid_retention", type=float, default=0.20)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    hook_src = Path(__file__).resolve().parent.joinpath("vlm_runner.py").read_text(encoding="utf-8")
    print(f"flashvid_hook={'_patched_visual' in hook_src}")
    args = build_parser().parse_args(argv)
    stats = run_experiment(
        csv_path=_resolve_path(args.csv),
        video_dir=args.video_dir,
        cache_dir=args.cache_dir,
        out_jsonl=args.out_jsonl,
        strategy=args.strategy,
        n_frames=args.n_frames,
        k1=args.k1,
        k2=args.k2,
        min_gap=args.min_gap,
        tau=args.tau,
        entropy_thresh=args.entropy_thresh,
        margin_thresh=args.margin_thresh,
        siglip_model=args.siglip_model,
        vlm_model=args.vlm_model,
        prompt_mode=args.prompt_mode,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        dry_run=args.dry_run,
        resume=args.resume,
        recent_fps=args.recent_fps,
        cses_p_thresh=args.cses_p_thresh,
        cses_peak_strategy=args.cses_peak_strategy,
        multi_res_mode=args.multi_res_mode,
        tq_max_pixels=args.tq_max_pixels,
        hist_max_pixels=args.hist_max_pixels,
        token_pruning=args.token_pruning,
        flashvid_retention=args.flashvid_retention,
    )
    print(format_run_summary(stats))
    if stats["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
