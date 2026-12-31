"""Phase V2.3a (CPU): calibrate CSES Peak Prominence on the existing SigLIP 2 fps cache."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.samplers import compute_cses_peak_prominence

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.3 - Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID"
DEFAULT_CSV = _ROOT / "my_project" / "splits" / "eval_subset.csv"
ALIGNED_DROP_IDS = frozenset({"v_01306_2"})
QUANTILES = (10, 25, 50, 75, 90)
TOP3 = ("navigation", "safety warnings", "information reading")
CSV_NAME = "Table - Part V2.3a CSES Peak Prominence Calibration Summary on SigLIP Cache.csv"
MD_NAME = "Calibration Output - Part V2.3a CSES Peak Prominence Distribution and Thresholds.md"


def _norm_cat(val: object) -> str:
    return str(val or "unknown").strip().lower().rstrip(".")


def _resolve_cache(cache_dir: Path, vid_id: str) -> Path | None:
    raw = str(vid_id).strip()
    keys = [raw]
    if raw.isdigit():
        num = raw.lstrip("0") or "0"
        keys.extend([num, num.zfill(5)])
    for key in dict.fromkeys(keys):
        path = cache_dir / f"{key}.pt"
        if path.is_file():
            return path
    return None


def load_cache_features(cache_dir: Path, vid_id: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    path = _resolve_cache(cache_dir, vid_id)
    if path is None:
        raise FileNotFoundError(f"Missing SigLIP cache for video {vid_id!r} in {cache_dir}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    ts = data["timestamps"].float().numpy().astype(np.float64)
    embs = data["embeddings"].float().numpy()
    return ts, embs


def encode_questions(questions: list[str], model_name: str) -> dict[str, np.ndarray]:
    """Encode unique questions with SigLIP on CPU."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out: dict[str, np.ndarray] = {}
    unique = list(dict.fromkeys(questions))
    with torch.inference_mode():
        for text in unique:
            inputs = processor(text=[text], padding="max_length", truncation=True, return_tensors="pt")
            feats = model.get_text_features(**inputs)
            feats = feats if isinstance(feats, torch.Tensor) else feats.pooler_output
            out[text] = F.normalize(feats.float(), p=2, dim=-1).cpu().numpy()[0]
    return out


def causal_scores(ts: np.ndarray, embs: np.ndarray, text_vec: np.ndarray, t_q: float) -> np.ndarray:
    valid = ts <= float(t_q) + 1e-6
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    return (embs[valid] @ text_vec).astype(np.float64)


def recommend_threshold(values: list[float]) -> dict[str, Any]:
    """Pick a non-degenerate threshold near the median, avoiding 0% or 100% fallback."""
    arr = np.asarray(values, dtype=np.float64)
    qs = {f"p{q}": float(np.percentile(arr, q)) for q in QUANTILES}
    candidates = [qs["p50"], qs["p25"], qs["p75"], 2.0]
    chosen = qs["p50"]
    best_gap = 1e9
    for thr in candidates:
        peak_rate = float(np.mean(arr >= thr)) if arr.size else 0.0
        fallback = 1.0 - peak_rate
        if 0.15 <= fallback <= 0.85:
            gap = abs(fallback - 0.50)
            if gap < best_gap:
                best_gap = gap
                chosen = float(thr)
    peak_rate = float(np.mean(arr >= chosen)) if arr.size else 0.0
    return {
        "recommended_cses_p_thresh": round(float(chosen), 4),
        "peak_rate": peak_rate,
        "fallback_rate": 1.0 - peak_rate,
        "quantiles": qs,
    }


def calibrate(
    csv_path: Path,
    cache_dir: Path,
    text_encoder=None,
    cache_loader=None,
    siglip_model: str = "google/siglip-base-patch16-224",
) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    df = df.loc[~df["question_id"].astype(str).isin(ALIGNED_DROP_IDS)].copy()
    questions = [str(q).strip() for q in df["question"].tolist()]
    encoder = text_encoder or (lambda qs: encode_questions(qs, siglip_model))
    loader = cache_loader or (lambda vid: load_cache_features(cache_dir, vid))
    text_embs = encoder(questions)

    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        qid = str(rec["question_id"]).strip()
        vid = str(rec["video_name"]).strip()
        question = str(rec["question"]).strip()
        t_q = float(rec["start-time/s"])
        ts, embs = loader(vid)
        scores = causal_scores(ts, embs, text_embs[question], t_q)
        p_val = compute_cses_peak_prominence(scores)
        rows.append({
            "question_id": qid,
            "video_id": vid,
            "question": question,
            "t_q": t_q,
            "category": _norm_cat(rec.get("type")),
            "n_causal_frames": int(len(scores)),
            "cses_peak_prominence": float(p_val),
        })

    values = [r["cses_peak_prominence"] for r in rows]
    rec = recommend_threshold(values)
    by_cat: dict[str, Any] = {}
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        buckets[row["category"]].append(row["cses_peak_prominence"])
    for cat in TOP3:
        arr = buckets.get(cat, [])
        by_cat[cat] = {
            "n": len(arr),
            "mean": float(np.mean(arr)) if arr else 0.0,
            "median": float(np.median(arr)) if arr else 0.0,
        }
    rec.update({"n": len(rows), "by_category": by_cat, "rows": rows})
    return rec


def write_outputs(result: dict[str, Any], data_dir: Path, outputs_dir: Path) -> tuple[Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / CSV_NAME
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Question ID", "Video ID", "Category", "Question time (s)",
                "Causal frames", "CSES Peak Prominence",
            ],
        )
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({
                "Question ID": row["question_id"],
                "Video ID": row["video_id"],
                "Category": row["category"],
                "Question time (s)": row["t_q"],
                "Causal frames": row["n_causal_frames"],
                "CSES Peak Prominence": row["cses_peak_prominence"],
            })
    md_path = outputs_dir / MD_NAME
    q = result["quantiles"]
    lines = [
        "# Calibration Output - Part V2.3a CSES Peak Prominence Distribution and Thresholds",
        "",
        f"- Questions: **{result['n']}**",
        f"- Recommended `--cses_p_thresh`: **{result['recommended_cses_p_thresh']}**",
        f"- Peak rate at threshold: **{100.0 * result['peak_rate']:.1f}%**",
        f"- Recent fallback rate: **{100.0 * result['fallback_rate']:.1f}%**",
        "",
        "## Quantiles",
        f"- p10={q['p10']:.3f}, p25={q['p25']:.3f}, p50={q['p50']:.3f}, p75={q['p75']:.3f}, p90={q['p90']:.3f}",
        "",
        "## Category breakdown",
    ]
    for cat, stats in result["by_category"].items():
        lines.append(f"- {cat}: n={stats['n']}, mean={stats['mean']:.3f}, median={stats['median']:.3f}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_dir / "Metrics - Part V2.3a CSES Calibration.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2),
        encoding="utf-8",
    )
    return csv_path, md_path


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate CSES Peak Prominence on the SigLIP cache.")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--cache_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/siglip_cache/siglip_base_2fps"))
    p.add_argument("--data_dir", type=Path, default=PHASE_DIR / "data")
    p.add_argument("--outputs_dir", type=Path, default=PHASE_DIR / "outputs")
    args = p.parse_args()
    result = calibrate(args.csv, args.cache_dir)
    csv_path, md_path = write_outputs(result, args.data_dir, args.outputs_dir)
    print(f"Recommended --cses_p_thresh = {result['recommended_cses_p_thresh']}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
