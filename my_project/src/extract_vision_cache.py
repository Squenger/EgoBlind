"""Phase 0.2: Strictly causal SigLIP vision feature extraction and per-video Drive caching."""

import argparse
import sys
import time
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.video_io import build_video_index, load_causal_frames, resolve_video_path

_CAUSAL_EPS = 1e-6


def _as_tensor(out: torch.Tensor | object) -> torch.Tensor:
    """Handle both Tensor and BaseModelOutputWithPooling returns across transformers versions."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def _is_valid_cache(path: Path, t_q_max: float, model_name: str) -> bool:
    """Return True if `path` is a readable `.pt` cache covering `t_q_max` for `model_name`."""
    if not path.is_file():
        return False
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        return (
            isinstance(data, dict)
            and {"embeddings", "timestamps", "t_q_max", "model"} <= data.keys()
            and data["model"] == model_name
            and float(data["t_q_max"]) >= t_q_max - _CAUSAL_EPS
            and len(data["timestamps"]) == int(data["embeddings"].shape[0])
        )
    except Exception:
        return False


def encode_frames_siglip(
    frames,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    """Encode RGB uint8 frames `(M, H, W, 3)` into L2-normalized float16 embeddings `(M, D)`."""
    if len(frames) == 0:
        dim = getattr(model.config.vision_config, "hidden_size", 768)
        return torch.empty((0, dim), dtype=torch.float16)

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    chunks: list[torch.Tensor] = []

    with torch.inference_mode():
        for i in range(0, len(frames), batch_size):
            batch = list(frames[i : i + batch_size])
            inputs = processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype, non_blocking=True)
            feats = _as_tensor(model.get_image_features(pixel_values=pixel_values))
            feats = F.normalize(feats.float(), p=2, dim=-1).to(dtype=torch.float16).cpu()
            chunks.append(feats)

    return torch.cat(chunks, dim=0)


def extract_cache(
    video_dir: Path,
    csv_path: Path,
    cache_dir: Path,
    model_name: str = "google/siglip-base-patch16-224",
    fps: float = 2.0,
    batch_size: int = 64,
    limit: int | None = None,
    device: str | None = None,
) -> dict:
    """Extract and atomically save per-video causal SigLIP features to `cache_dir`."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    videos = df.groupby("video_name", sort=True)["start-time/s"].max()
    items = list(videos.items())[:limit] if limit else list(videos.items())

    index = build_video_index(video_dir)
    stats = {"processed": 0, "skipped": 0, "missing": 0, "errors": 0, "causal_violations": 0}
    proc_times: list[float] = []

    # Lazy-load SigLIP only if at least one video actually needs encoding.
    model = processor = None
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    for vid, t_q_max in tqdm(items, desc="SigLIP cache", unit="vid"):
        vid_id = str(vid).strip()
        t_q_max = float(t_q_max)
        out_path = cache_dir / f"{vid_id}.pt"

        if _is_valid_cache(out_path, t_q_max, model_name):
            stats["skipped"] += 1
            continue

        video_path = resolve_video_path(video_dir, vid_id, index=index)
        if video_path is None:
            stats["missing"] += 1
            continue

        if model is None:
            processor = AutoProcessor.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

        t0 = time.perf_counter()
        try:
            frames, ts = load_causal_frames(video_path, t_q=t_q_max, fps=fps)
            if ts and max(ts) > t_q_max + _CAUSAL_EPS:
                stats["causal_violations"] += 1
                raise AssertionError(f"Causality violation on {vid_id}: {max(ts):.4f} > {t_q_max:.4f}")

            embs = encode_frames_siglip(frames, model, processor, device=device, batch_size=batch_size)
            payload = {
                "embeddings": embs,
                "timestamps": torch.tensor(ts, dtype=torch.float32),
                "t_q_max": t_q_max,
                "model": model_name,
            }
            # Atomic write so Drive never keeps a partially written .pt on preemption.
            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_path)
            tmp_path.replace(out_path)

            stats["processed"] += 1
            proc_times.append(time.perf_counter() - t0)
        except Exception as exc:
            stats["errors"] += 1
            print(f"[ERROR] {vid_id}: {exc}", file=sys.stderr)

    pt_files = list(cache_dir.glob("*.pt"))
    stats["total_cached_files"] = len(pt_files)
    stats["cache_size_mb"] = sum(p.stat().st_size for p in pt_files) / (1024 * 1024)
    stats["mean_s_per_video"] = sum(proc_times) / len(proc_times) if proc_times else 0.0
    stats["device"] = device
    stats["model"] = model_name
    return stats


def _resolve_csv(path: Path) -> Path:
    return path if path.is_file() else (_ROOT / path)


def main() -> None:
    """CLI entrypoint for Phase 0.2 causal SigLIP caching."""
    parser = argparse.ArgumentParser(description="Extract causal SigLIP frame embeddings to Drive.")
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--csv", type=Path, default=Path("test.csv"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--model", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--cache_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/siglip_cache/siglip_base_2fps"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    stats = extract_cache(
        video_dir=args.video_dir,
        csv_path=_resolve_csv(args.csv),
        cache_dir=args.cache_dir,
        model_name=args.model,
        fps=args.fps,
        batch_size=args.batch_size,
        limit=args.limit,
        device=args.device,
    )

    print(
        f"\n=== Phase 0.2 Cache Summary ({stats['model']} on {stats['device']}) ===\n"
        f"Processed        : {stats['processed']}\n"
        f"Skipped (cached) : {stats['skipped']}\n"
        f"Missing videos   : {stats['missing']}\n"
        f"Errors           : {stats['errors']}\n"
        f"Causal violations: {stats['causal_violations']}\n"
        f"Mean time / vid  : {stats['mean_s_per_video']:.2f}s\n"
        f"Cache total      : {stats['total_cached_files']} files ({stats['cache_size_mb']:.1f} MB)"
    )
    if stats["causal_violations"] > 0 or stats["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
