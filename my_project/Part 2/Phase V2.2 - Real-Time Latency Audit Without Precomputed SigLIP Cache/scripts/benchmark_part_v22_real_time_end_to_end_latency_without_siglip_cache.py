"""Phase V2.2: CUDA-synchronized real-time latency audit with online SigLIP (no .pt cache)."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import samplers
from my_project.src.video_io import (
    build_video_index,
    load_causal_frames,
    load_last_causal_frame,
    resolve_video_path,
)
from my_project.src.vlm_runner import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_MODEL,
    decode_frames_at_timestamps,
)

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.2 - Real-Time Latency Audit Without Precomputed SigLIP Cache"
DEFAULT_CSV = _ROOT / "my_project" / "splits" / "eval_subset.csv"
DEFAULT_SIGLIP = "google/siglip-base-patch16-224"
ALIGNED_DROP_IDS = frozenset({"v_01306_2"})  # Missing from multi-frame Part 1 runs; keep N=344 pool.
SEED = 42
N_SHORT, N_MEDIUM, N_LONG = 17, 17, 16
FPS = 2.0
WARMUP_ITERS = 2
STRATEGIES = (
    {"key": "q_frame_n1", "strategy": "q_frame", "n_frames": 1, "k1": 0, "k2": 0, "needs_siglip": False},
    {"key": "hybrid_n8", "strategy": "hybrid", "n_frames": 8, "k1": 6, "k2": 2, "needs_siglip": True},
    {"key": "topk_spaced_n16", "strategy": "topk_spaced", "n_frames": 16, "k1": 0, "k2": 0, "needs_siglip": True},
)


def duration_bucket(t_q: float) -> str:
    """Map query time to Short / Medium / Long duration buckets."""
    t = float(t_q)
    if t < 20.0:
        return "short"
    if t <= 60.0:
        return "medium"
    return "long"


def load_aligned_eval_rows(csv_path: Path) -> pd.DataFrame:
    """Load eval_subset.csv and drop the Part 1 unaligned question."""
    df = pd.read_csv(csv_path)
    df["question_id"] = df["question_id"].astype(str).str.strip()
    df["video_name"] = df["video_name"].astype(str).str.strip()
    df["question"] = df["question"].astype(str).str.strip()
    return df.loc[~df["question_id"].isin(ALIGNED_DROP_IDS)].reset_index(drop=True)


def select_stratified_samples(
    csv_path: Path,
    n_short: int = N_SHORT,
    n_medium: int = N_MEDIUM,
    n_long: int = N_LONG,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Deterministic stratified sample of unique (video_id, question_id) pairs, seed=42."""
    df = load_aligned_eval_rows(csv_path)
    df["t_q"] = df["start-time/s"].astype(float)
    df["bucket"] = df["t_q"].map(duration_bucket)
    rng = np.random.default_rng(int(seed))
    quotas = {"short": int(n_short), "medium": int(n_medium), "long": int(n_long)}
    picked: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}

    for bucket, n_take in quotas.items():
        pool = df.loc[df["bucket"] == bucket].drop_duplicates(["question_id", "video_name"])
        if len(pool) < n_take:
            raise ValueError(f"Bucket {bucket!r} has {len(pool)} rows; need {n_take}.")
        idx = rng.choice(len(pool), size=n_take, replace=False)
        for rec in pool.iloc[np.sort(idx)].to_dict(orient="records"):
            picked[bucket].append({
                "question_id": str(rec["question_id"]),
                "video_id": str(rec["video_name"]),
                "question": str(rec["question"]),
                "t_q": float(rec["t_q"]),
                "category": str(rec.get("type", "unknown")),
                "bucket": bucket,
            })

    # Round-robin so a --limit 5 smoke test covers all three duration buckets.
    ordered: list[dict[str, Any]] = []
    for i in range(max(len(v) for v in picked.values())):
        for bucket in ("short", "medium", "long"):
            if i < len(picked[bucket]):
                ordered.append(picked[bucket][i])
    return ordered


def streaming_query_latency_s(row: dict[str, Any]) -> float:
    """Perceived streaming latency at t_q (vision already encoded online)."""
    return float(
        row["siglip_text_encode_s"]
        + row["cosine_similarity_and_sampling_s"]
        + row["vlm_preprocess_s"]
        + row["vlm_ttft_s"]
        + row["vlm_decode_s"]
    )


def cold_end_to_end_latency_s(row: dict[str, Any]) -> float:
    """Cold on-demand latency: decode + SigLIP vision + query-time stages."""
    return float(
        row["cold_video_decode_s"]
        + row["cold_siglip_vision_encode_s"]
        + streaming_query_latency_s(row)
    )


def vlm_total_s(row: dict[str, Any]) -> float:
    """TTFT + remaining decode; must match generate latency."""
    return float(row["vlm_ttft_s"] + row["vlm_decode_s"])


def default_tmp_dir() -> Path:
    return Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())


def _cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _as_tensor(out: Any) -> Any:
    return out if hasattr(out, "shape") else out.pooler_output


def _load_completed_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                qid = json.loads(s).get("question_id")
            except json.JSONDecodeError:
                continue
            if qid:
                done.add(str(qid).strip())
    return done


def stage_videos_to_tmp(
    samples: list[dict[str, Any]],
    video_dir: Path,
    tmp_dir: Path,
) -> dict[str, Path]:
    """Copy unique source MP4s to local SSD/tmp so Drive FUSE jitter is excluded from timings."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    index = build_video_index(video_dir)
    staged: dict[str, Path] = {}
    for sample in samples:
        vid = sample["video_id"]
        if vid in staged:
            continue
        src = resolve_video_path(video_dir, vid, index=index)
        if src is None:
            raise FileNotFoundError(f"Video {vid!r} not found under {video_dir}")
        dst = tmp_dir / src.name
        if (not dst.is_file()) or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        staged[vid] = dst
    return staged


def probe_drive_vs_tmp_decode(
    samples: list[dict[str, Any]],
    video_dir: Path,
    staged: dict[str, Path],
    n: int = 5,
) -> list[dict[str, Any]]:
    """Time causal 2 fps decode from Drive vs local tmp on the first n unique videos."""
    index = build_video_index(video_dir)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for sample in samples:
        vid = sample["video_id"]
        if vid in seen:
            continue
        seen.add(vid)
        src = resolve_video_path(video_dir, vid, index=index)
        t_q = float(sample["t_q"])
        t0 = time.perf_counter()
        frames_d, ts_d = load_causal_frames(src, t_q=t_q, fps=FPS)
        drive_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        frames_t, ts_t = load_causal_frames(staged[vid], t_q=t_q, fps=FPS)
        tmp_s = time.perf_counter() - t1
        rows.append({
            "video_id": vid,
            "t_q": t_q,
            "n_frames_drive": int(len(frames_d)),
            "n_frames_tmp": int(len(frames_t)),
            "drive_decode_s": round(drive_s, 4),
            "tmp_decode_s": round(tmp_s, 4),
            "same_timestamps": ts_d == ts_t,
        })
        if len(rows) >= n:
            break
    return rows


class SiglipBundle:
    """Keep SigLIP vision+text towers resident for online encoding."""

    def __init__(self, model_name: str, device: str) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype).to(device).eval()

    def encode_vision(self, frames: np.ndarray, batch_size: int) -> np.ndarray:
        from my_project.src.extract_vision_cache import encode_frames_siglip

        embs = encode_frames_siglip(frames, self.model, self.processor, self.device, batch_size=batch_size)
        return embs.float().numpy()

    def encode_text(self, question: str) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        inputs = self.processor(text=[question], padding="max_length", truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            feats = _as_tensor(self.model.get_text_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats.detach().cpu().numpy()[0]


def _time_call(fn):
    _cuda_sync()
    t0 = time.perf_counter()
    out = fn()
    _cuda_sync()
    return out, time.perf_counter() - t0


def _select_strategy(
    spec: dict[str, Any],
    timestamps: list[float],
    t_q: float,
    scores: np.ndarray | None,
) -> samplers.SelectionResult:
    return samplers.select_frames(
        timestamps=timestamps,
        t_q=t_q,
        strategy=spec["strategy"],
        n_frames=spec["n_frames"],
        scores=scores,
        k1=spec["k1"] or 4,
        k2=spec["k2"] or 4,
        min_gap=2.0,
    )


def _run_vlm(runner: Any, frames: list, question: str) -> dict[str, Any]:
    answer, latency_s = runner.generate(
        frames=frames,
        question=question,
        prompt_mode="blind_aware",
        max_new_tokens=64,
    )
    timing = runner.last_timing or {}
    ttft = timing.get("ttft_s")
    decode = timing.get("decode_s")
    preprocess = float(timing.get("preprocess_s") or 0.0)
    if ttft is None or decode is None:
        ttft = float(latency_s)
        decode = 0.0
    return {
        "prediction": answer,
        "vlm_preprocess_s": round(preprocess, 4),
        "vlm_ttft_s": round(float(ttft), 4),
        "vlm_decode_s": round(float(decode), 4),
        "vlm_generate_s": round(float(latency_s), 4),
        "n_generated_tokens": int(timing.get("n_gen_tokens") or 0),
    }


def _online_siglip_stream(siglip: SiglipBundle, frames: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Encode each 2 fps frame independently (batch=1) and record per-frame milliseconds."""
    per_ms: list[float] = []
    chunks: list[np.ndarray] = []
    for i in range(len(frames)):
        emb, dt = _time_call(lambda i=i: siglip.encode_vision(frames[i : i + 1], batch_size=1))
        chunks.append(emb)
        per_ms.append(dt * 1000.0)
    stacked = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 768), dtype=np.float32)
    return stacked, per_ms


def benchmark_one_sample(
    sample: dict[str, Any],
    video_path: Path,
    siglip: SiglipBundle,
    runner: Any,
) -> dict[str, Any]:
    """Time streaming and cold regimes for all three strategies on one causal sample."""
    t_q = float(sample["t_q"])
    question = sample["question"]

    (frames, timestamps), stream_decode_s = _time_call(lambda: load_causal_frames(video_path, t_q=t_q, fps=FPS))
    if not timestamps or max(timestamps) > t_q + 1e-6:
        raise RuntimeError(f"Causal decode failed for {sample['question_id']}")

    stream_embs, per_ms = _online_siglip_stream(siglip, frames)
    (_, _), cold_decode_s = _time_call(lambda: load_causal_frames(video_path, t_q=t_q, fps=FPS))
    cold_embs, cold_siglip_s = _time_call(lambda: siglip.encode_vision(frames, batch_size=64))

    strategies: dict[str, Any] = {}
    for spec in STRATEGIES:
        text_s = 0.0
        sample_s = 0.0
        scores = None
        if spec["needs_siglip"]:
            text_vec, text_s = _time_call(lambda: siglip.encode_text(question))
            scores_box: dict[str, np.ndarray] = {}

            def _score_and_select():
                scores_box["scores"] = stream_embs @ text_vec
                return _select_strategy(spec, timestamps, t_q, scores_box["scores"])

            sel, sample_s = _time_call(_score_and_select)
            scores = scores_box["scores"]
        else:
            sel, sample_s = _time_call(lambda: _select_strategy(spec, timestamps, t_q, None))

        if spec["strategy"] == "q_frame":
            (q_img, q_ts), selected_decode_s = _time_call(lambda: load_last_causal_frame(video_path, t_q))
            vlm_frames = [q_img]
            selected_ts = [float(q_ts)]
        else:
            vlm_frames, selected_decode_s = _time_call(
                lambda: decode_frames_at_timestamps(video_path, sel.timestamps, t_q)
            )
            selected_ts = list(sel.timestamps)

        vlm = _run_vlm(runner, vlm_frames, question)
        row = {
            "strategy_key": spec["key"],
            "n_selected": len(selected_ts),
            "selected_timestamps": selected_ts,
            "siglip_text_encode_s": round(float(text_s), 4),
            "cosine_similarity_and_sampling_s": round(float(sample_s), 4),
            "selected_frame_decode_s": round(float(selected_decode_s), 4),
            "cold_video_decode_s": round(float(cold_decode_s if spec["needs_siglip"] else selected_decode_s), 4),
            "cold_siglip_vision_encode_s": round(float(cold_siglip_s if spec["needs_siglip"] else 0.0), 4),
            **vlm,
        }
        row["streaming_query_latency_s"] = round(streaming_query_latency_s(row), 4)
        row["cold_end_to_end_latency_s"] = round(cold_end_to_end_latency_s(row), 4)
        row["vlm_total_s"] = round(vlm_total_s(row), 4)
        strategies[spec["key"]] = row
        del scores

    peak_mem_gb = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_mem_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    except Exception:
        peak_mem_gb = None

    return {
        "question_id": sample["question_id"],
        "video_id": sample["video_id"],
        "question": question,
        "t_q": t_q,
        "bucket": sample["bucket"],
        "category": sample["category"],
        "n_causal_frames": len(timestamps),
        "stream_buffer_decode_s": round(float(stream_decode_s), 4),
        "siglip_vision_per_frame_ms": [round(x, 3) for x in per_ms],
        "siglip_vision_per_frame_ms_mean": round(float(np.mean(per_ms)) if per_ms else 0.0, 3),
        "siglip_vision_per_frame_ms_p95": round(float(np.percentile(per_ms, 95)) if per_ms else 0.0, 3),
        "online_siglip_query_overhead_s": round(float(np.mean(per_ms) / 1000.0) if per_ms else 0.0, 4),
        "cold_video_decode_s": round(float(cold_decode_s), 4),
        "cold_siglip_vision_encode_s": round(float(cold_siglip_s), 4),
        "peak_cuda_mem_gb": peak_mem_gb,
        "prompt_mode": "blind_aware",
        "max_pixels": DEFAULT_MAX_PIXELS,
        "min_pixels": DEFAULT_MIN_PIXELS,
        "used_siglip_cache": False,
        "strategies": strategies,
    }


def _warmup(sample: dict[str, Any], video_path: Path, siglip: SiglipBundle, runner: Any) -> None:
    for i in range(WARMUP_ITERS):
        print(f"[warmup {i + 1}/{WARMUP_ITERS}] discarded timing pass on {sample['question_id']}", flush=True)
        benchmark_one_sample(sample, video_path, siglip, runner)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def run_benchmark(
    csv_path: Path,
    video_dir: Path,
    out_jsonl: Path,
    tmp_dir: Path | None = None,
    io_probe_json: Path | None = None,
    limit: int | None = None,
    resume: bool = True,
    siglip_model: str = DEFAULT_SIGLIP,
    vlm_model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run the 50-sample (or --limit) latency audit and append JSONL records live."""
    import torch

    samples = select_stratified_samples(csv_path)
    if limit is not None:
        samples = samples[: int(limit)]
    tmp_root = Path(tmp_dir) if tmp_dir is not None else default_tmp_dir() / "egoblind_v22_videos"
    staged = stage_videos_to_tmp(samples, video_dir, tmp_root)

    probe_rows = probe_drive_vs_tmp_decode(samples, video_dir, staged, n=min(5, len(samples)))
    if io_probe_json is not None:
        io_probe_json.parent.mkdir(parents=True, exist_ok=True)
        io_probe_json.write_text(json.dumps(probe_rows, indent=2), encoding="utf-8")

    done = _load_completed_ids(out_jsonl) if resume else set()
    pending = [s for s in samples if s["question_id"] not in done]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Phase V2.2 latency audit requires a CUDA GPU.")

    print(f"Loading SigLIP {siglip_model} and {vlm_model} on {device}...", flush=True)
    from my_project.src.vlm_runner import QwenVLRunner

    siglip = SiglipBundle(siglip_model, device=device)
    runner = QwenVLRunner(model_name=vlm_model, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    torch.cuda.reset_peak_memory_stats()

    if pending:
        _warmup(pending[0], staged[pending[0]["video_id"]], siglip, runner)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    processed = errors = 0
    open_mode = "a" if resume else "w"
    with out_jsonl.open(open_mode, encoding="utf-8") as fout:
        for sample in pending:
            try:
                rec = benchmark_one_sample(sample, staged[sample["video_id"]], siglip, runner)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                processed += 1
                qf = rec["strategies"]["q_frame_n1"]["streaming_query_latency_s"]
                hy = rec["strategies"]["hybrid_n8"]["streaming_query_latency_s"]
                print(
                    f"[OK] {sample['question_id']} bucket={sample['bucket']} "
                    f"siglip={rec['siglip_vision_per_frame_ms_mean']:.1f} ms/frame "
                    f"stream Q-Frame={qf:.3f}s Hybrid={hy:.3f}s",
                    flush=True,
                )
            except Exception as exc:
                errors += 1
                print(f"[ERROR] {sample['question_id']}: {exc}", file=sys.stderr, flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    return {
        "n_selected": len(samples),
        "processed": processed,
        "skipped": len(samples) - len(pending),
        "errors": errors,
        "out_jsonl": str(out_jsonl),
        "io_probe": probe_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase V2.2 real-time latency audit without SigLIP cache.")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    p.add_argument("--out_jsonl", type=Path, default=None)
    p.add_argument("--tmp_dir", type=Path, default=None)
    p.add_argument("--io_probe_json", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--write_subset_csv", type=Path, default=None)
    p.add_argument("--siglip_model", type=str, default=DEFAULT_SIGLIP)
    p.add_argument("--vlm_model", type=str, default=DEFAULT_MODEL)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    csv_path = args.csv if args.csv.is_file() else (_ROOT / args.csv)
    if args.write_subset_csv is not None:
        rows = select_stratified_samples(csv_path)
        args.write_subset_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.write_subset_csv, index=False)
        print(f"Wrote stratified subset ({len(rows)} rows) -> {args.write_subset_csv}")
        if args.out_jsonl is None:
            return
    if args.out_jsonl is None:
        raise ValueError("--out_jsonl is required unless --write_subset_csv is used alone.")
    stats = run_benchmark(
        csv_path=csv_path,
        video_dir=args.video_dir,
        out_jsonl=args.out_jsonl,
        tmp_dir=args.tmp_dir,
        io_probe_json=args.io_probe_json,
        limit=args.limit,
        resume=not args.no_resume,
        siglip_model=args.siglip_model,
        vlm_model=args.vlm_model,
    )
    print(
        f"V2.2 benchmark done: processed={stats['processed']} skipped={stats['skipped']} "
        f"errors={stats['errors']} -> {stats['out_jsonl']}"
    )
    if stats["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
