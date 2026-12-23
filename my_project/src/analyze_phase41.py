"""Phase 4.1 (CPU-only): audit 11 judged EgoBlind runs, Oracle Router, error analysis & Fig. 4 panels."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import textwrap
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.eval_gemini import CATEGORIES, load_jsonl, mcnemar_test, normalize_category
from my_project.src.samplers import (
    CAUSAL_EPS,
    DEFAULT_MARGIN_THRESH,
    DEFAULT_TAU,
    compute_confidence,
    select_frames,
)
from my_project.src.video_io import build_video_index, resolve_video_path
from my_project.src.vlm_runner import decode_frames_at_timestamps

EXPECTED_RUNS: tuple[tuple[str, int], ...] = (
    ("q_frame", 1),
    ("uniform", 8),
    ("oxford_topk", 8),
    ("topk_spaced", 8),
    ("hybrid", 8),
    ("adaptive", 8),
    ("uniform", 16),
    ("oxford_topk", 16),
    ("topk_spaced", 16),
    ("hybrid", 16),
    ("adaptive", 16),
)
MAJOR_CATS: tuple[str, ...] = ("navigation", "safety warnings", "information reading")
CAT_SHORT = {
    "GLOBAL": "GLOBAL",
    "top3_subtotal": "Top-3",
    "navigation": "Navigation",
    "safety warnings": "Safety Warn.",
    "information reading": "Info Reading",
    "other resources": "Other Res.",
    "tool use": "Tool Use",
    "social communication": "Social Comm.",
}
PALETTE = {
    "q_frame_n1": "#7f8c8d",
    "uniform_n8": "#95a5a6",
    "uniform_n16": "#566573",
    "oxford_topk_n8": "#e67e22",
    "oxford_topk_n16": "#d35400",
    "topk_spaced_n8": "#3498db",
    "topk_spaced_n16": "#1f618d",
    "hybrid_n8": "#27ae60",
    "hybrid_n16": "#196f3d",
    "adaptive_n8": "#9b59b6",
    "adaptive_n16": "#6c3483",
}
DEFAULT_SIGLIP_MODEL = "google/siglip-base-patch16-224"
ORACLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("q_frame_n1", "hybrid_n8"),
    ("q_frame_n1", "topk_spaced_n16"),
    ("q_frame_n1", "uniform_n8"),
    ("q_frame_n1", "uniform_n16"),
)
ORACLE_TRIO: tuple[str, str, str] = ("q_frame_n1", "hybrid_n8", "topk_spaced_n16")
ERROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("uniform_n8", "hybrid_n8"),
    ("uniform_n16", "topk_spaced_n16"),
    ("q_frame_n1", "hybrid_n8"),
    ("q_frame_n1", "topk_spaced_n16"),
)
HYBRID_K: dict[int, tuple[int, int]] = {8: (6, 2), 16: (12, 4)}

# Matches diagnostic_siglip.py heuristics without importing torch at module level.
_EXISTENTIAL_THERE = re.compile(r"\b(?:is|are|was|were)\s+there\b", re.I)
_EXPLETIVE_IT = re.compile(
    r"\b(?:is|was)\s+it\s+(?:safe|possible|okay|ok|clear|easy|hard|necessary|allowed|fine|crowded|busy|dark|raining)\b",
    re.I,
)
_REL_THAT = re.compile(
    r"\b(?:obstacles?|objects?|items?|things?|signs?|people|persons?|barriers?|steps?|hazards?|cars?|vehicles?|words?|text)\s+that\b",
    re.I,
)
_REF_RE = re.compile(
    r"\b(?:here|there|it)\b"
    r"|\b(?:this|that|these|those)\b(?=\s*(?:[?.,!]|$|(?:is|are|was|were|be|been|mean|means|say|says|look|looks|for|called|used|one|ones|thing|things|stuff|object|objects|item|items|place|area|way|direction|side|spot)\b))",
    re.I,
)
_YESNO_RE = re.compile(r"^(?:is|are|am|can|could|do|does|did|will|would|should|has|have|was|were)\b", re.I)


def run_id(strategy: str, n_frames: int) -> str:
    return f"{strategy}_n{n_frames}"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def is_referential(question: str) -> bool:
    cleaned = _REL_THAT.sub("", _EXPLETIVE_IT.sub("", _EXISTENTIAL_THERE.sub("", str(question))))
    return bool(_REF_RE.search(cleaned))


def is_binary_yesno(question: str) -> bool:
    return bool(_YESNO_RE.match(str(question).strip()))


def duration_bin(t_q: float) -> str:
    if t_q < 15.0:
        return "short (<15s)"
    if t_q <= 30.0:
        return "medium (15-30s)"
    return "long (>30s)"


def tag_question(question: str, t_q: float) -> dict[str, Any]:
    return {
        "is_referential": is_referential(question),
        "is_binary_yesno": is_binary_yesno(question),
        "duration_bin": duration_bin(t_q),
    }


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfbfc",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
    })


def _resolve_cache_path(cache_dir: Path, vid_id: str) -> Path | None:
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


def load_eval_csv(eval_csv: Path) -> dict[str, dict[str, Any]]:
    """Load `eval_subset.csv` indexed by `question_id`, preserving row order."""
    out: dict[str, dict[str, Any]] = {}
    with Path(eval_csv).open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            qid = str(row.get("question_id", "")).strip()
            if not qid:
                continue
            gt_answers = [
                str(row[c]).strip()
                for c in (f"answer{i}" for i in range(4))
                if row.get(c) and str(row[c]).strip().lower() not in {"", "nan", "none", "n/a"}
            ]
            out[qid] = {
                "csv_idx": idx,
                "question_id": qid,
                "video_id": str(row.get("video_name", "")).strip(),
                "question": str(row.get("question", "")).strip(),
                "category": normalize_category(row.get("type", "unknown")),
                "t_q": float(row.get("start-time/s", 0.0) or 0.0),
                "gt_answers": gt_answers,
            }
    return out


def _find_run_files(exp_dir: Path, stem: str, strategy: str, n_frames: int) -> tuple[Path | None, Path | None]:
    exact_eval = exp_dir / f"{stem}_{strategy}_n{n_frames}_eval.jsonl"
    if not exact_eval.is_file():
        matches = sorted(exp_dir.glob(f"*_{strategy}_n{n_frames}_eval.jsonl"))
        exact_eval = matches[0] if matches else None
    if exact_eval is None:
        return None, None
    raw_path = exact_eval.with_name(exact_eval.name[: -len("_eval.jsonl")] + ".jsonl")
    return exact_eval, (raw_path if raw_path.is_file() else None)


def load_all_runs(
    exp_dir: Path,
    eval_meta: dict[str, dict[str, Any]],
    stem: str = "eval_subset",
) -> tuple[dict[str, dict[tuple[str, str, str], dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Load the 11 judged runs joined with optional raw prediction JSONL and `eval_csv` metadata."""
    exp_dir = Path(exp_dir)
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    run_info: dict[str, dict[str, Any]] = {}

    for strategy, n_frames in EXPECTED_RUNS:
        rid = run_id(strategy, n_frames)
        eval_path, raw_path = _find_run_files(exp_dir, stem, strategy, n_frames)
        if eval_path is None:
            continue

        raw_by_qid: dict[str, dict[str, Any]] = {}
        if raw_path is not None:
            for p_idx, raw_rec in enumerate(load_jsonl(raw_path)):
                qid = str(raw_rec.get("question_id", "")).strip()
                if qid:
                    raw_by_qid[qid] = {"pred_idx": p_idx, **raw_rec}

        records: dict[tuple[str, str, str], dict[str, Any]] = {}
        for e_idx, rec in enumerate(load_jsonl(eval_path)):
            qid = str(rec.get("question_id", "")).strip()
            raw = raw_by_qid.get(qid, {})
            meta = eval_meta.get(qid, {})
            vid = str(raw.get("video_id") or rec.get("video_id") or rec.get("video_name") or meta.get("video_id") or "").strip()
            q = str(rec.get("question") or raw.get("question") or meta.get("question") or "").strip()
            cat = normalize_category(rec.get("category") or raw.get("category") or meta.get("category") or "unknown")
            t_q = _safe_float(rec.get("t_q"))
            if t_q is None:
                t_q = _safe_float(raw.get("t_q"))
            if t_q is None:
                t_q = float(meta.get("t_q", 0.0))

            gt_answers = [
                str(rec[c]).strip()
                for c in (f"answer{i}" for i in range(4))
                if rec.get(c) and str(rec[c]).strip().lower() not in {"", "nan", "none", "n/a"}
            ] or list(meta.get("gt_answers", []))

            pred_text = str(rec.get("pred") if rec.get("pred") is not None else raw.get("prediction", "")).strip()
            judge_pred = str(rec.get("judge_pred", "")).strip().lower()
            judge_score = int(round(float(rec.get("judge_score", 0))))
            key = (qid, vid, q)
            records[key] = {
                "question_id": qid,
                "video_id": vid,
                "question": q,
                "category": cat,
                "t_q": float(t_q),
                "gt_answers": gt_answers,
                "pred": pred_text,
                "judge_pred": judge_pred,
                "judge_ok": judge_pred == "yes",
                "judge_score": judge_score,
                "strategy": strategy,
                "n_frames": int(n_frames),
                "csv_idx": int(meta.get("csv_idx", e_idx)),
                "pred_idx": int(raw["pred_idx"]) if "pred_idx" in raw else e_idx,
                "latency_s": _safe_float(raw.get("latency_s")),
                "selected_timestamps": raw.get("selected_timestamps"),
                "entropy": _safe_float(raw.get("entropy")),
                "margin": _safe_float(raw.get("margin")),
                "used_fallback": raw.get("used_fallback"),
                "max_pixels": raw.get("max_pixels"),
                "prompt_mode": raw.get("prompt_mode"),
            }

        runs[rid] = records
        run_info[rid] = {
            "strategy": strategy,
            "n_frames": int(n_frames),
            "eval_path": str(eval_path),
            "raw_path": str(raw_path) if raw_path is not None else None,
            "n_eval": len(records),
            "n_raw": len(raw_by_qid),
            "has_latency": any(r["latency_s"] is not None for r in records.values()),
        }

    return runs, run_info


def align_runs(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    eval_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Intersect all loaded runs on `(question_id, video_id, question)` and report missing/duplicates."""
    if not runs:
        raise ValueError("No judged runs found in exp_dir.")

    key_sets = [set(recs.keys()) for recs in runs.values()]
    common_set = set.intersection(*key_sets)
    if not common_set:
        raise ValueError("Empty intersection across loaded runs.")

    sample_run = next(iter(runs.values()))
    common_keys = sorted(common_set, key=lambda k: (sample_run[k]["csv_idx"], k[0]))
    common_qids = {k[0] for k in common_keys}

    missing_vs_csv = [
        {
            "question_id": m["question_id"],
            "video_id": m["video_id"],
            "category": m["category"],
            "t_q": m["t_q"],
            "question": m["question"],
            "missing_in": sorted(rid for rid, recs in runs.items() if (m["question_id"], m["video_id"], m["question"]) not in recs),
        }
        for m in sorted(eval_meta.values(), key=lambda x: x["csv_idx"])
        if m["question_id"] not in common_qids
    ]

    missing_vs_qframe: list[dict[str, Any]] = []
    if "q_frame_n1" in runs:
        qf_keys = runs["q_frame_n1"]
        for k in sorted(set(qf_keys) - common_set, key=lambda x: x[0]):
            r = qf_keys[k]
            missing_vs_qframe.append({
                "question_id": r["question_id"],
                "video_id": r["video_id"],
                "category": r["category"],
                "t_q": r["t_q"],
                "question": r["question"],
                "missing_in": sorted(rid for rid, recs in runs.items() if k not in recs),
            })

    # Explicitly surface duplicate (video_id, question) pairs kept distinct via question_id/t_q.
    by_vq: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for k in common_keys:
        r = sample_run[k]
        by_vq[(k[1], k[2])].append({"question_id": k[0], "t_q": r["t_q"], "category": r["category"]})
    duplicate_vq = [
        {"video_id": vid, "question": q, "occurrences": occs}
        for (vid, q), occs in sorted(by_vq.items())
        if len(occs) > 1
    ]

    cat_counts = dict(Counter(sample_run[k]["category"] for k in common_keys))
    return {
        "n_csv": len(eval_meta),
        "n_common": len(common_keys),
        "n_unique_video_question": len(by_vq),
        "common_keys": common_keys,
        "category_counts": cat_counts,
        "missing_vs_csv": missing_vs_csv,
        "missing_vs_qframe": missing_vs_qframe,
        "duplicate_video_question": duplicate_vq,
    }


def _paired_mcnemar(
    recs_a: dict[tuple[str, str, str], dict[str, Any]],
    recs_b: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    saved = broken = both_ok = both_wrong = 0
    for k in keys:
        a = bool(recs_a[k]["judge_ok"])
        b = bool(recs_b[k]["judge_ok"])
        if a and b:
            both_ok += 1
        elif not a and b:
            saved += 1
        elif a and not b:
            broken += 1
        else:
            both_wrong += 1
    mc = mcnemar_test(saved, broken)
    return {
        "both_ok": both_ok,
        "saved": saved,
        "broken": broken,
        "both_wrong": both_wrong,
        "n_discordant": int(mc["n_discordant"]),
        "p_value": float(mc["p_value"]),
        "chi2_cc": float(mc["chi2_cc"]),
    }


def _subset_stats(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    yes = sum(1 for r in recs if r["judge_ok"])
    score_sum = sum(float(r["judge_score"]) for r in recs)
    return {
        "n": n,
        "yes": yes,
        "accuracy": (yes / n) if n else 0.0,
        "avg_score": (score_sum / n) if n else 0.0,
    }


def compute_aligned_table(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
) -> dict[str, dict[str, Any]]:
    """Compute global, Top-3 subtotal, per-category metrics, and McNemar vs uniform & vs q_frame."""
    table: dict[str, dict[str, Any]] = {}
    for strategy, n_frames in EXPECTED_RUNS:
        rid = run_id(strategy, n_frames)
        if rid not in runs:
            continue
        recs = runs[rid]
        aligned = [recs[k] for k in common_keys]
        by_cat: dict[str, dict[str, Any]] = {
            "GLOBAL": _subset_stats(aligned),
            "top3_subtotal": _subset_stats([r for r in aligned if r["category"] in MAJOR_CATS]),
        }
        for cat in CATEGORIES:
            sub = [r for r in aligned if r["category"] == cat]
            if sub:
                by_cat[cat] = _subset_stats(sub)

        uni_ref = None
        if strategy == "q_frame" and "uniform_n8" in runs:
            uni_ref = "uniform_n8"
        elif strategy != "uniform" and f"uniform_n{n_frames}" in runs:
            uni_ref = f"uniform_n{n_frames}"

        mc_uni = _paired_mcnemar(runs[uni_ref], recs, common_keys) if uni_ref else None
        mc_qf = _paired_mcnemar(runs["q_frame_n1"], recs, common_keys) if (strategy != "q_frame" and "q_frame_n1" in runs) else None

        table[rid] = {
            "strategy": strategy,
            "n_frames": int(n_frames),
            "categories": by_cat,
            "vs_uniform_ref": uni_ref,
            "mcnemar_vs_uniform": mc_uni,
            "mcnemar_vs_qframe": mc_qf,
        }
    return table


def audit_latency(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
) -> dict[str, dict[str, Any]]:
    """Compute latency warmup (first 10 vs rest), median, P90, and response-length stats."""
    out: dict[str, dict[str, Any]] = {}
    for strategy, n_frames in EXPECTED_RUNS:
        rid = run_id(strategy, n_frames)
        if rid not in runs:
            continue
        ordered = sorted((runs[rid][k] for k in common_keys), key=lambda r: r["pred_idx"])
        words = [len(r["pred"].split()) for r in ordered]
        chars = [len(r["pred"]) for r in ordered]
        lat_pairs = [(r["latency_s"], len(r["pred"].split()), len(r["pred"])) for r in ordered if r["latency_s"] is not None]

        entry: dict[str, Any] = {
            "n": len(ordered),
            "n_latency": len(lat_pairs),
            "mean_words": float(np.mean(words)) if words else None,
            "median_words": float(np.median(words)) if words else None,
            "mean_chars": float(np.mean(chars)) if chars else None,
            "median_chars": float(np.median(chars)) if chars else None,
            "mean_s": None,
            "median_s": None,
            "p90_s": None,
            "first_10_mean_s": None,
            "rest_mean_s": None,
            "warmup_diff_s": None,
            "corr_words": None,
            "corr_chars": None,
        }
        if lat_pairs:
            lats = np.asarray([p[0] for p in lat_pairs], dtype=np.float64)
            lw = [float(p[1]) for p in lat_pairs]
            lc = [float(p[2]) for p in lat_pairs]
            first10 = float(np.mean(lats[:10])) if len(lats) else None
            rest = float(np.mean(lats[10:])) if len(lats) > 10 else None
            entry.update({
                "mean_s": float(np.mean(lats)),
                "median_s": float(np.median(lats)),
                "p90_s": float(np.percentile(lats, 90)),
                "first_10_mean_s": first10,
                "rest_mean_s": rest,
                "warmup_diff_s": (first10 - rest) if (first10 is not None and rest is not None) else None,
                "corr_words": _pearson(lats.tolist(), lw),
                "corr_chars": _pearson(lats.tolist(), lc),
            })
        out[rid] = entry
    return out


def _encode_questions_siglip_cpu(questions: Sequence[str], model_name: str = DEFAULT_SIGLIP_MODEL) -> dict[str, np.ndarray]:
    """Lazy CPU SigLIP text encoder (only invoked for missing metadata or <=8 qualitative panels)."""
    unique = list(dict.fromkeys(str(q).strip() for q in questions if str(q).strip()))
    if not unique:
        return {}
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        inputs = processor(text=unique, padding="max_length", truncation=True, return_tensors="pt")
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = F.normalize(feats.float(), p=2, dim=-1).cpu().numpy()
        for q, vec in zip(unique, feats):
            out[q] = vec
    return out


def _load_siglip_curves_from_cache(
    items: Sequence[dict[str, Any]],
    cache_dir: Path,
    model_name: str = DEFAULT_SIGLIP_MODEL,
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]:
    """Load causal SigLIP `(ts, scores)` curves for a small set of items using `.pt` cache + CPU text encoder."""
    if not cache_dir.is_dir():
        return {}
    import torch

    text_embs = _encode_questions_siglip_cpu([it["question"] for it in items], model_name=model_name)
    vid_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    out: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for it in items:
        vid = it["video_id"]
        if vid not in vid_cache:
            pt_path = _resolve_cache_path(cache_dir, vid)
            if pt_path is None:
                continue
            data = torch.load(pt_path, map_location="cpu", weights_only=True)
            vid_cache[vid] = (
                data["timestamps"].float().numpy().astype(np.float64),
                data["embeddings"].float().numpy(),
            )
        ts_all, embs_all = vid_cache[vid]
        mask = ts_all <= float(it["t_q"]) + CAUSAL_EPS
        if not np.any(mask):
            continue
        scores = embs_all[mask] @ text_embs[it["question"]]
        out[(it["question_id"], vid, it["question"])] = (ts_all[mask], scores.astype(np.float64))
    return out


def audit_adaptive(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
    cache_dir: Path | None = None,
    tau: float = DEFAULT_TAU,
    entropy_thresh: float = 0.90,
    margin_thresh: float = DEFAULT_MARGIN_THRESH,
) -> dict[str, dict[str, Any]]:
    """Count `recent` (fallback) vs `hybrid` (non-fallback) branches and accuracy for adaptive runs."""
    out: dict[str, dict[str, Any]] = {}
    for n_frames in (8, 16):
        rid = run_id("adaptive", n_frames)
        if rid not in runs:
            continue
        recs = runs[rid]
        logged_flags = [recs[k]["used_fallback"] for k in common_keys if isinstance(recs[k]["used_fallback"], bool)]
        flags: dict[tuple[str, str, str], bool] = {}
        entropies: list[float] = []
        margins: list[float] = []
        source = "logged"

        if len(logged_flags) == len(common_keys):
            for k in common_keys:
                flags[k] = bool(recs[k]["used_fallback"])
                if recs[k]["entropy"] is not None:
                    entropies.append(float(recs[k]["entropy"]))
                if recs[k]["margin"] is not None:
                    margins.append(float(recs[k]["margin"]))
        elif cache_dir is not None and Path(cache_dir).is_dir():
            source = "recomputed"
            items = [recs[k] for k in common_keys]
            curves = _load_siglip_curves_from_cache(items, Path(cache_dir))
            for k in common_keys:
                if isinstance(recs[k]["used_fallback"], bool):
                    flags[k] = bool(recs[k]["used_fallback"])
                elif k in curves:
                    _, h_val, m_val = compute_confidence(curves[k][1], tau=tau)
                    entropies.append(h_val)
                    margins.append(m_val)
                    flags[k] = (h_val >= entropy_thresh) or (m_val <= margin_thresh)
        else:
            source = "unavailable"

        def _branch(is_fb: bool) -> dict[str, Any]:
            sub = [recs[k] for k in common_keys if k in flags and flags[k] is is_fb]
            cat_stats = {
                cat: _subset_stats([r for r in sub if r["category"] == cat])
                for cat in MAJOR_CATS
            }
            return {**_subset_stats(sub), "by_category": cat_stats}

        n_known = len(flags)
        n_fb = sum(1 for v in flags.values() if v)
        n_hyb = n_known - n_fb
        out[rid] = {
            "source": source,
            "n_total": len(common_keys),
            "n_known": n_known,
            "recent_fallback": {**_branch(True), "share": (n_fb / n_known) if n_known else None},
            "hybrid_active": {**_branch(False), "share": (n_hyb / n_known) if n_known else None},
            "median_entropy": float(np.median(entropies)) if entropies else None,
            "median_margin": float(np.median(margins)) if margins else None,
            "active_params": {"k1": HYBRID_K[n_frames][0], "k2": HYBRID_K[n_frames][1], "tau": tau, "entropy_thresh": entropy_thresh, "margin_thresh": margin_thresh},
        }
    return out


def compute_oracle_router(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Compute theoretical Oracle Router accuracies and contingency tables over aligned questions."""
    def _pair_stats(ra: str, rb: str, keys: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
        both_ok = a_only = b_only = both_wrong = 0
        for k in keys:
            a = bool(runs[ra][k]["judge_ok"])
            b = bool(runs[rb][k]["judge_ok"])
            if a and b:
                both_ok += 1
            elif a and not b:
                a_only += 1
            elif not a and b:
                b_only += 1
            else:
                both_wrong += 1
        n = len(keys)
        acc_a = ((both_ok + a_only) / n) if n else 0.0
        acc_b = ((both_ok + b_only) / n) if n else 0.0
        oracle_acc = ((both_ok + a_only + b_only) / n) if n else 0.0
        best_single = max(acc_a, acc_b)
        return {
            "n": n,
            "acc_q_frame": acc_a,
            "acc_multiframe": acc_b,
            "oracle_acc": oracle_acc,
            "best_single_acc": best_single,
            "headroom_pp": 100.0 * (oracle_acc - best_single),
            "both_ok": both_ok,
            "q_frame_only": a_only,
            "multiframe_only": b_only,
            "both_wrong": both_wrong,
        }

    pairs: dict[str, Any] = {}
    sample_run = next(iter(runs.values()))
    present_cats = [c for c in CATEGORIES if any(sample_run[k]["category"] == c for k in common_keys)]

    for ra, rb in ORACLE_PAIRS:
        if ra not in runs or rb not in runs:
            continue
        pid = f"{ra}+{rb}"
        by_cat: dict[str, Any] = {
            "GLOBAL": _pair_stats(ra, rb, common_keys),
            "top3_subtotal": _pair_stats(ra, rb, [k for k in common_keys if sample_run[k]["category"] in MAJOR_CATS]),
        }
        for cat in present_cats:
            by_cat[cat] = _pair_stats(ra, rb, [k for k in common_keys if sample_run[k]["category"] == cat])
        pairs[pid] = {"q_frame": ra, "multiframe": rb, "by_category": by_cat}

    trio: dict[str, Any] | None = None
    if all(r in runs for r in ORACLE_TRIO):
        rq, rh, rt = ORACLE_TRIO
        def _trio_stats(keys: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
            n = len(keys)
            oracle_yes = sum(1 for k in keys if runs[rq][k]["judge_ok"] or runs[rh][k]["judge_ok"] or runs[rt][k]["judge_ok"])
            acc_q = (sum(1 for k in keys if runs[rq][k]["judge_ok"]) / n) if n else 0.0
            acc_h = (sum(1 for k in keys if runs[rh][k]["judge_ok"]) / n) if n else 0.0
            acc_t = (sum(1 for k in keys if runs[rt][k]["judge_ok"]) / n) if n else 0.0
            best = max(acc_q, acc_h, acc_t)
            return {
                "n": n,
                "acc_q_frame": acc_q,
                "acc_hybrid_n8": acc_h,
                "acc_topk_spaced_n16": acc_t,
                "oracle_acc": (oracle_yes / n) if n else 0.0,
                "best_single_acc": best,
                "headroom_pp": 100.0 * (((oracle_yes / n) if n else 0.0) - best),
                "all_ok": sum(1 for k in keys if runs[rq][k]["judge_ok"] and runs[rh][k]["judge_ok"] and runs[rt][k]["judge_ok"]),
                "q_frame_only": sum(1 for k in keys if runs[rq][k]["judge_ok"] and not runs[rh][k]["judge_ok"] and not runs[rt][k]["judge_ok"]),
                "hybrid_n8_only": sum(1 for k in keys if not runs[rq][k]["judge_ok"] and runs[rh][k]["judge_ok"] and not runs[rt][k]["judge_ok"]),
                "topk_spaced_n16_only": sum(1 for k in keys if not runs[rq][k]["judge_ok"] and not runs[rh][k]["judge_ok"] and runs[rt][k]["judge_ok"]),
                "multiframe_only": sum(1 for k in keys if not runs[rq][k]["judge_ok"] and (runs[rh][k]["judge_ok"] or runs[rt][k]["judge_ok"])),
                "all_wrong": n - oracle_yes,
            }

        trio_cats: dict[str, Any] = {
            "GLOBAL": _trio_stats(common_keys),
            "top3_subtotal": _trio_stats([k for k in common_keys if sample_run[k]["category"] in MAJOR_CATS]),
        }
        for cat in present_cats:
            trio_cats[cat] = _trio_stats([k for k in common_keys if sample_run[k]["category"] == cat])
        trio = {"methods": list(ORACLE_TRIO), "by_category": trio_cats}

    return {"pairs": pairs, "trio": trio}


def _case_dict(
    key: tuple[str, str, str],
    base_rid: str,
    other_rid: str,
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    bucket: str,
) -> dict[str, Any]:
    rb = runs[base_rid][key]
    ro = runs[other_rid][key]
    tags = tag_question(rb["question"], rb["t_q"])
    return {
        "bucket": bucket,
        "question_id": rb["question_id"],
        "video_id": rb["video_id"],
        "category": rb["category"],
        "t_q": rb["t_q"],
        "question": rb["question"],
        "gt_answers": rb["gt_answers"],
        "base_run": base_rid,
        "base_pred": rb["pred"],
        "base_ok": rb["judge_ok"],
        "base_score": rb["judge_score"],
        "other_run": other_rid,
        "other_pred": ro["pred"],
        "other_ok": ro["judge_ok"],
        "other_score": ro["judge_score"],
        **tags,
    }


def _tag_breakdown(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases)
    dur_counts = Counter(c["duration_bin"] for c in cases)
    return {
        "n": n,
        "referential": sum(1 for c in cases if c["is_referential"]),
        "binary_yesno": sum(1 for c in cases if c["is_binary_yesno"]),
        "duration_bins": {b: dur_counts.get(b, 0) for b in ("short (<15s)", "medium (15-30s)", "long (>30s)")},
    }


def extract_error_analysis(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Extract Saved/Broken pairs, heuristic tags, and 20 curated examples."""
    pairs_out: dict[str, Any] = {}
    for base_rid, other_rid in ERROR_PAIRS:
        if base_rid not in runs or other_rid not in runs:
            continue
        saved = [_case_dict(k, base_rid, other_rid, runs, "saved") for k in common_keys if not runs[base_rid][k]["judge_ok"] and runs[other_rid][k]["judge_ok"]]
        broken = [_case_dict(k, base_rid, other_rid, runs, "broken") for k in common_keys if runs[base_rid][k]["judge_ok"] and not runs[other_rid][k]["judge_ok"]]
        both_wrong = [_case_dict(k, base_rid, other_rid, runs, "both_wrong") for k in common_keys if not runs[base_rid][k]["judge_ok"] and not runs[other_rid][k]["judge_ok"]]
        pairs_out[f"{other_rid}_vs_{base_rid}"] = {
            "base_run": base_rid,
            "other_run": other_rid,
            "n_saved": len(saved),
            "n_broken": len(broken),
            "n_both_wrong": len(both_wrong),
            "tags_saved": _tag_breakdown(saved),
            "tags_broken": _tag_breakdown(broken),
            "tags_both_wrong": _tag_breakdown(both_wrong),
            "saved": saved,
            "broken": broken,
        }

    # Global tag stats across all common questions for baseline context.
    sample_run = next(iter(runs.values()))
    all_tags = _tag_breakdown([tag_question(sample_run[k]["question"], sample_run[k]["t_q"]) for k in common_keys])

    # Curate 20 diverse illustrative examples across key comparisons.
    curated: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    def _add(items: Sequence[dict[str, Any]], label: str, limit: int) -> None:
        picked = 0
        for item in sorted(items, key=lambda c: (-abs(c["other_score"] - c["base_score"]), -c["t_q"], c["question_id"])):
            if picked >= limit or len(curated) >= 20:
                break
            if item["question_id"] in seen_qids:
                continue
            curated.append({**item, "highlight_group": label})
            seen_qids.add(item["question_id"])
            picked += 1

    if "hybrid_n8_vs_uniform_n8" in pairs_out:
        p = pairs_out["hybrid_n8_vs_uniform_n8"]
        _add([c for c in p["saved"] if c["category"] == "navigation"] or p["saved"], "Saved hybrid N=8 vs uniform N=8", 4)
        _add(p["broken"], "Broken hybrid N=8 vs uniform N=8", 3)
    if "topk_spaced_n16_vs_uniform_n16" in pairs_out:
        p = pairs_out["topk_spaced_n16_vs_uniform_n16"]
        _add([c for c in p["saved"] if c["category"] == "safety warnings"] or p["saved"], "Saved topk_spaced N=16 vs uniform N=16", 4)
        _add(p["broken"], "Broken topk_spaced N=16 vs uniform N=16", 3)
    if "hybrid_n8_vs_q_frame_n1" in pairs_out:
        _add(pairs_out["hybrid_n8_vs_q_frame_n1"]["broken"], "q_frame-only win vs hybrid N=8", 3)
    if all(r in runs for r in ("q_frame_n1", "uniform_n8", "hybrid_n8", "topk_spaced_n16")):
        common_fail = [
            _case_dict(k, "q_frame_n1", "hybrid_n8", runs, "common_failure")
            for k in common_keys
            if not any(runs[r][k]["judge_ok"] for r in ("q_frame_n1", "uniform_n8", "hybrid_n8", "topk_spaced_n16"))
        ]
        _add(common_fail, "Common failure (all wrong)", 3)

    return {"all_questions_tags": all_tags, "pairs": pairs_out, "curated_20": curated}


def plot_fig1_category_comparison(
    table: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Fig 1 (300 dpi): accuracy across GLOBAL, Top-3, Navigation, Safety Warnings, Info Reading."""
    _apply_style()
    methods = [m for m in ("q_frame_n1", "uniform_n8", "hybrid_n8", "uniform_n16", "topk_spaced_n16") if m in table]
    groups = ["GLOBAL", "top3_subtotal", "navigation", "safety warnings", "information reading"]
    ref = table[methods[0]]["categories"]
    groups = [g for g in groups if g in ref]

    fig, ax = plt.subplots(figsize=(11.8, 5.2), constrained_layout=True)
    x = np.arange(len(groups))
    w = 0.8 / max(1, len(methods))
    for i, rid in enumerate(methods):
        vals = [100.0 * float(table[rid]["categories"].get(g, {}).get("accuracy", 0.0)) for g in groups]
        bars = ax.bar(
            x + (i - (len(methods) - 1) / 2.0) * w,
            vals,
            width=w,
            label=rid,
            color=PALETTE.get(rid, "#34495e"),
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{CAT_SHORT[g]}\n(n={ref[g]['n']})" for g in groups])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Judge Accuracy [%]")
    ax.set_title("Phase 4.1 — Aligned Accuracy Comparison by Category", fontweight="bold")
    ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True, fontsize=8.5)
    ax.axvline(1.5, color="#bdc3c7", ls=":", lw=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_oracle_router_headroom(
    table: dict[str, dict[str, Any]],
    oracle: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 2 (300 dpi): standalone strategies vs theoretical Oracle Router headroom."""
    _apply_style()
    groups = [g for g in ("GLOBAL", "navigation", "safety warnings") if any(g in v["categories"] for v in table.values())]
    series: list[tuple[str, str, Callable[[str], float | None], bool]] = []
    for rid, clr in [("q_frame_n1", "#7f8c8d"), ("hybrid_n8", "#27ae60"), ("topk_spaced_n16", "#1f618d")]:
        if rid in table:
            series.append((rid, clr, lambda g, r=rid: table[r]["categories"][g]["accuracy"] if g in table[r]["categories"] else None, False))
    for pid, lbl, clr in [
        ("q_frame_n1+hybrid_n8", "Oracle(qf+hyb8)", "#58d68d"),
        ("q_frame_n1+topk_spaced_n16", "Oracle(qf+sp16)", "#5dade2"),
    ]:
        if pid in oracle["pairs"]:
            series.append((lbl, clr, lambda g, p=pid: oracle["pairs"][p]["by_category"][g]["oracle_acc"] if g in oracle["pairs"][p]["by_category"] else None, True))
    if oracle.get("trio") is not None:
        series.append(("Oracle(trio)", "#8e44ad", lambda g: oracle["trio"]["by_category"][g]["oracle_acc"] if g in oracle["trio"]["by_category"] else None, True))

    fig, ax = plt.subplots(figsize=(11.8, 5.2), constrained_layout=True)
    x = np.arange(len(groups))
    w = 0.82 / max(1, len(series))
    for i, (lbl, clr, fn, is_oracle) in enumerate(series):
        vals = [100.0 * (fn(g) or 0.0) for g in groups]
        bars = ax.bar(
            x + (i - (len(series) - 1) / 2.0) * w,
            vals,
            width=w,
            label=lbl,
            color=clr,
            edgecolor="#2c3e50" if is_oracle else "white",
            hatch="//" if is_oracle else None,
            alpha=0.92,
        )
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([CAT_SHORT[g] for g in groups])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy [%]")
    ax.set_title("Phase 4.1 — Theoretical Oracle Router Headroom (Single vs Pair / Trio)", fontweight="bold")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=True, fontsize=8.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_latency_audit(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
    lat_stats: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Fig 3 (300 dpi): latency vs question index (warmup detection) + distribution & verbosity."""
    _apply_style()
    focus = [rid for rid in ("q_frame_n1", "uniform_n8", "uniform_n16") if rid in runs]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

    box_data: list[list[float]] = []
    box_labels: list[str] = []
    for rid in focus:
        ordered = sorted((runs[rid][k] for k in common_keys), key=lambda r: r["pred_idx"])
        xs = [r["pred_idx"] for r in ordered if r["latency_s"] is not None]
        ys = [float(r["latency_s"]) for r in ordered if r["latency_s"] is not None]
        st = lat_stats[rid]
        if ys:
            clr = PALETTE.get(rid, "#34495e")
            axes[0].plot(xs, ys, lw=0.6, alpha=0.25, color=clr)
            win = min(15, max(1, len(ys) // 6))
            kernel = np.ones(win) / win
            smooth = np.convolve(ys, kernel, mode="valid")
            axes[0].plot(xs[win - 1 :], smooth, lw=1.9, color=clr, label=f"{rid} (med={st['median_s']:.2f}s)")
            box_data.append(ys)
            box_labels.append(f"{rid}\n({st['mean_words']:.1f} words)")

    axes[0].axvline(10, color="#c0392b", ls="--", lw=1.2, label="Warmup cutoff (idx=10)")
    axes[0].set_xlabel("Prediction index (raw JSONL order)")
    axes[0].set_ylabel("Latency [s]")
    axes[0].set_title("Latency over question index (rolling mean)", fontweight="bold")
    axes[0].legend(fontsize=8, frameon=True)

    if box_data:
        bp = axes[1].boxplot(box_data, patch_artist=True, showfliers=True, widths=0.52)
        for patch, rid in zip(bp["boxes"], [r for r in focus if lat_stats[r]["n_latency"] > 0]):
            patch.set_facecolor(PALETTE.get(rid, "#5dade2"))
            patch.set_alpha(0.65)
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.7)
        for i, rid in enumerate([r for r in focus if lat_stats[r]["n_latency"] > 0], start=1):
            p90 = lat_stats[rid]["p90_s"]
            if p90 is not None:
                axes[1].scatter([i], [p90], color="#c0392b", marker="D", s=36, zorder=5, label="P90" if i == 1 else "")
        axes[1].set_xticks(range(1, len(box_labels) + 1))
        axes[1].set_xticklabels(box_labels)
        axes[1].legend(fontsize=8, frameon=True)
    else:
        axes[1].text(0.5, 0.5, "No latency_s found in raw JSONL", ha="center", va="center")
    axes[1].set_ylabel("Latency [s]")
    axes[1].set_title("Latency distribution & avg answer length", fontweight="bold")

    fig.suptitle("Phase 4.1 — Latency & Warmup Audit (q_frame vs uniform N=8 / N=16)", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def select_qualitative_panel_cases(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Auto-select 8 panel cases: 2 Saved hyb8 Nav, 2 Saved sp16 Safety, 2 q_frame-only, 2 common failures."""
    buckets: list[tuple[str, str, str, Callable[[tuple[str, str, str]], bool]]] = [
        (
            "saved_hyb8_nav",
            "Saved hybrid N=8 (Navigation)",
            "hybrid_n8",
            lambda k: (
                "hybrid_n8" in runs and "uniform_n8" in runs
                and runs["hybrid_n8"][k]["category"] == "navigation"
                and not runs["uniform_n8"][k]["judge_ok"] and runs["hybrid_n8"][k]["judge_ok"]
            ),
        ),
        (
            "saved_sp16_safety",
            "Saved topk_spaced N=16 (Safety Warnings)",
            "topk_spaced_n16",
            lambda k: (
                "topk_spaced_n16" in runs and "uniform_n16" in runs
                and runs["topk_spaced_n16"][k]["category"] == "safety warnings"
                and not runs["uniform_n16"][k]["judge_ok"] and runs["topk_spaced_n16"][k]["judge_ok"]
            ),
        ),
        (
            "qframe_only",
            "q_frame-only win",
            "hybrid_n8",
            lambda k: (
                "q_frame_n1" in runs and "hybrid_n8" in runs and "topk_spaced_n16" in runs
                and runs["q_frame_n1"][k]["judge_ok"]
                and not runs["hybrid_n8"][k]["judge_ok"] and not runs["topk_spaced_n16"][k]["judge_ok"]
            ),
        ),
        (
            "common_failure",
            "Common failure (all wrong)",
            "hybrid_n8",
            lambda k: all(r in runs and not runs[r][k]["judge_ok"] for r in ("q_frame_n1", "uniform_n8", "hybrid_n8", "topk_spaced_n16")),
        ),
    ]
    sample_run = next(iter(runs.values()))
    chosen: list[dict[str, Any]] = []
    used_keys: set[tuple[str, str, str]] = set()
    used_vids: set[str] = set()

    for slug, label, highlight_rid, pred in buckets:
        cands = [k for k in common_keys if k not in used_keys and pred(k)]
        cands.sort(key=lambda k: (k[1] in used_vids, sample_run[k]["t_q"] < 5.0, -sample_run[k]["t_q"], k[0]))
        for k in cands[:2]:
            chosen.append({"key": k, "slug": slug, "label": label, "highlight_rid": highlight_rid})
            used_keys.add(k)
            used_vids.add(k[1])
    return chosen


def generate_qualitative_panels(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    common_keys: Sequence[tuple[str, str, str]],
    out_dir: Path,
    cache_dir: Path | None = None,
    video_dir: Path | None = None,
    score_provider: Callable[[Sequence[dict[str, Any]]], dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]] | None = None,
    frame_decoder: Callable[[str | Path, Sequence[float], float], list[Any]] = decode_frames_at_timestamps,
    n_thumbs: int = 5,
) -> list[Path]:
    """Render up to 8 Oxford Fig. 4-style qualitative panels at 300 dpi."""
    panel_dir = out_dir / "figures" / "qualitative_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    cases = select_qualitative_panel_cases(runs, common_keys)
    if not cases:
        return []

    sample_run = next(iter(runs.values()))
    items = [sample_run[c["key"]] for c in cases]
    if score_provider is not None:
        curves = score_provider(items)
    elif cache_dir is not None and Path(cache_dir).is_dir():
        curves = _load_siglip_curves_from_cache(items, Path(cache_dir))
    else:
        curves = {}

    vid_index = build_video_index(Path(video_dir)) if (video_dir is not None and Path(video_dir).is_dir()) else None
    _apply_style()
    saved: list[Path] = []

    for idx, case in enumerate(cases, start=1):
        k = case["key"]
        meta = sample_run[k]
        t_q = float(meta["t_q"])
        highlight_rid = case["highlight_rid"]
        use_n16 = highlight_rid.endswith("_n16")
        curve = curves.get(k)

        ts_sel: dict[str, list[float]] = {}
        if curve is not None:
            ts_c, s_c = curve
            if use_n16:
                strategies = [("uniform", 16, 12, 4), ("oxford_topk", 16, 12, 4), ("topk_spaced", 16, 12, 4), ("q_frame", 1, 1, 0)]
            else:
                strategies = [("uniform", 8, 6, 2), ("oxford_topk", 8, 6, 2), ("hybrid", 8, 6, 2), ("q_frame", 1, 1, 0)]
            for strat, nf, k1, k2 in strategies:
                sel = select_frames(ts_c, t_q=t_q, strategy=strat, n_frames=nf, scores=s_c, k1=k1, k2=k2, min_gap=2.0)
                ts_sel[strat] = sel.timestamps
        else:
            for rid in ("uniform_n8", "oxford_topk_n8", "hybrid_n8", "uniform_n16", "oxford_topk_n16", "topk_spaced_n16", "q_frame_n1"):
                if rid in runs and runs[rid][k]["selected_timestamps"]:
                    ts_sel[rid.rsplit("_n", 1)[0]] = [float(t) for t in runs[rid][k]["selected_timestamps"]]

        focus_strat = "topk_spaced" if use_n16 else "hybrid"
        thumb_src = ts_sel.get(focus_strat) or ts_sel.get("uniform") or ([max(0.0, t_q)] if t_q >= 0 else [0.0])
        thumb_src = sorted(t for t in set(thumb_src) if t <= t_q + CAUSAL_EPS)
        if len(thumb_src) > n_thumbs:
            pick = np.linspace(0, len(thumb_src) - 1, n_thumbs).round().astype(int)
            thumb_ts = sorted({thumb_src[int(i)] for i in pick})
        else:
            thumb_ts = thumb_src

        vpath = resolve_video_path(Path(video_dir), meta["video_id"], index=vid_index) if vid_index is not None else None
        thumbs: list[Any] = [None] * len(thumb_ts)
        if vpath is not None and thumb_ts:
            try:
                thumbs = frame_decoder(vpath, thumb_ts, t_q)
            except Exception:
                thumbs = [None] * len(thumb_ts)

        fig = plt.figure(figsize=(13.5, 7.6))
        gs = GridSpec(3, max(1, len(thumb_ts)), figure=fig, height_ratios=[1.55, 1.35, 1.25], hspace=0.42, wspace=0.10)

        # Top: SigLIP similarity curve + strategy markers.
        ax_s = fig.add_subplot(gs[0, :])
        if curve is not None:
            ts_c, s_c = curve
            ax_s.plot(ts_c, s_c, color="#2c3e50", lw=1.6, label="SigLIP $s(t)$")
            ax_s.fill_between(ts_c, float(np.min(s_c)), s_c, color="#3498db", alpha=0.10)
            marker_specs = [
                ("uniform", "#7f8c8d", "o", 38, 1.0, "uniform"),
                ("oxford_topk", "#e67e22", "^", 46, 0.9, "oxford_topk"),
                (focus_strat, "#27ae60" if not use_n16 else "#1f618d", "s", 52, 0.95, f"{focus_strat} N={'16' if use_n16 else '8'}"),
                ("q_frame", "#c0392b", "*", 130, 1.0, "q_frame"),
            ]
            for st_key, clr, mk, sz, alp, lbl in marker_specs:
                pts = ts_sel.get(st_key, [])
                if not pts:
                    continue
                ys = np.interp(pts, ts_c, s_c)
                ax_s.scatter(pts, ys, color=clr, marker=mk, s=sz, alpha=alp, zorder=5, label=lbl)
            ax_s.set_xlim(0.0, max(t_q, float(ts_c[-1]) + 0.1))
            ax_s.legend(loc="best", ncol=5, fontsize=8, frameon=True)
        else:
            ax_s.text(0.5, 0.5, "SigLIP curve unavailable (no cache / encoder)", ha="center", va="center", color="#7f8c8d")
        ax_s.axvline(t_q, color="#c0392b", ls="--", lw=1.2)
        ax_s.set_xlabel("Time [s] (causal window [0, t_q])")
        ax_s.set_ylabel("Cosine $s(t)$")
        ax_s.set_title(
            f"[{case['label']}] {meta['question_id']} | vid={meta['video_id']} | cat={meta['category']} | t_q={t_q:.2f}s",
            fontweight="bold",
            loc="left",
        )

        # Middle: causal thumbnails (t <= t_q).
        for c_i, t_val in enumerate(thumb_ts):
            ax_im = fig.add_subplot(gs[1, c_i])
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            if thumbs[c_i] is not None:
                ax_im.imshow(thumbs[c_i])
            else:
                ax_im.set_facecolor("#ecf0f1")
                ax_im.text(0.5, 0.5, f"vid {meta['video_id']}\nt={t_val:.2f}s", ha="center", va="center", fontsize=8)
            is_last = abs(t_val - t_q) <= 0.55
            ax_im.set_title(f"t={t_val:.2f}s" + (" (t_q)" if is_last else ""), fontsize=8.2, color="#c0392b" if is_last else "#2c3e50")
            for sp in ax_im.spines.values():
                sp.set_visible(True)
                sp.set_color("#c0392b" if is_last else "#bdc3c7")
                sp.set_linewidth(1.5 if is_last else 0.8)

        # Bottom: clean text banner.
        ax_txt = fig.add_subplot(gs[2, :])
        ax_txt.axis("off")
        lines = [
            f"Q: {textwrap.fill(meta['question'], width=118)}",
            f"GT: {textwrap.fill(' | '.join(meta['gt_answers'][:2]) or 'N/A', width=116)}",
        ]
        for rid in ("q_frame_n1", "uniform_n8", "hybrid_n8", "uniform_n16", "topk_spaced_n16"):
            if rid not in runs:
                continue
            r = runs[rid][k]
            verdict = "OK" if r["judge_ok"] else "KO"
            pred_s = textwrap.shorten(r["pred"].replace("\n", " "), width=110, placeholder="...")
            lines.append(f"[{verdict} {r['judge_score']}/5] {rid:<16}: {pred_s}")
        ax_txt.text(
            0.01,
            0.95,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=8.4,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8f9f9", "edgecolor": "#d5d8dc"},
        )

        out_path = panel_dir / f"panel_{idx:02d}_{case['slug']}_{meta['question_id']}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def _fmt_pct(v: float | None) -> str:
    return f"{100.0 * v:.2f}%" if v is not None else "n/a"


def _fmt_num(v: float | None, digits: int = 3) -> str:
    return f"{v:.{digits}f}" if v is not None else "n/a"


def write_error_summary_md(error_analysis: dict[str, Any], out_path: Path) -> Path:
    """Write `error_cases_summary.md` with tag distributions and the 20 curated examples."""
    lines = [
        "# Phase 4.1 — Saved / Broken & Error Pre-Taxonomy Summary",
        "",
        "## Heuristic Tag Distribution",
        "",
        "| Subset | N | Referential | Binary yes/no | Short (<15s) | Medium (15-30s) | Long (>30s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    all_t = error_analysis["all_questions_tags"]
    lines.append(
        f"| ALL aligned questions | {all_t['n']} | {all_t['referential']} | {all_t['binary_yesno']} | "
        f"{all_t['duration_bins']['short (<15s)']} | {all_t['duration_bins']['medium (15-30s)']} | {all_t['duration_bins']['long (>30s)']} |"
    )
    for pid, pdata in error_analysis["pairs"].items():
        for bucket, key in (("saved", "tags_saved"), ("broken", "tags_broken"), ("both_wrong", "tags_both_wrong")):
            tb = pdata[key]
            lines.append(
                f"| {pid} ({bucket}) | {tb['n']} | {tb['referential']} | {tb['binary_yesno']} | "
                f"{tb['duration_bins']['short (<15s)']} | {tb['duration_bins']['medium (15-30s)']} | {tb['duration_bins']['long (>30s)']} |"
            )

    lines.extend(["", "## Top 20 Curated Examples", ""])
    for i, ex in enumerate(error_analysis["curated_20"], start=1):
        tags = []
        if ex["is_referential"]:
            tags.append("ref")
        if ex["is_binary_yesno"]:
            tags.append("yes/no")
        tags.append(ex["duration_bin"])
        lines.extend([
            f"### {i}. [{ex['highlight_group']}] `{ex['question_id']}` (vid `{ex['video_id']}`, `{ex['category']}`, t_q={ex['t_q']:.2f}s, {', '.join(tags)})",
            f"- **Question**: {ex['question']}",
            f"- **GT**: {' | '.join(ex['gt_answers'][:2]) or 'N/A'}",
            f"- **{ex['base_run']}** (`{'OK' if ex['base_ok'] else 'KO'}`, {ex['base_score']}/5): {ex['base_pred']}",
            f"- **{ex['other_run']}** (`{'OK' if ex['other_ok'] else 'KO'}`, {ex['other_score']}/5): {ex['other_pred']}",
            "",
        ])

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def write_report_md(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write consolidated `phase41_report.md` ready to copy-paste."""
    al = metrics["alignment"]
    lines = [
        "# EgoBlind — Phase 4.1 Audit, Oracle Router & Error Analysis",
        "",
        "## 0. Technical Audit of `vlm_runner.py` (`q_frame` N=1) & `samplers.py` (`adaptive`)",
        "",
        "- **`q_frame` (N=1) vs multi-frame (`N=8`, `N=16`) in `my_project/src/vlm_runner.py`**: "
        "identical code path. `QwenVLRunner.generate` always builds multi-image chat content "
        "`[{'type': 'image'} for _ in frame_list]` and calls `processor(..., images=frame_list)` "
        "(no separate video mode), with identical iso-resolution (`min_pixels=3136`, `max_pixels=151200`), "
        "identical `blind_aware` prompt (still says *\"posed in the last frame of the video\"*), "
        "pure BF16 weights, and greedy decoding (`do_sample=False`, `max_new_tokens=64`).",
        "- **`adaptive` routing in `my_project/src/samplers.py`**: "
        "when `entropy >= entropy_thresh` (`0.90`) or `margin <= margin_thresh` (`0.0216`, `tau=0.01`), "
        "`adaptive` switches to `select_recent` (`used_fallback=True`); otherwise it calls `select_hybrid` "
        "(with `k1=6, k2=2` for N=8 and `k1=12, k2=4` for N=16 in notebook 04 — **not** pure `topk_spaced`).",
        "",
        "## 1. Strict Alignment",
        "",
        f"- CSV rows (`eval_subset.csv`): **{al['n_csv']}**",
        f"- Common aligned questions (`(question_id, video_id, question)` intersection across {len(metrics['runs'])} runs): **{al['n_common']}**",
        f"- Distinct `(video_id, question)` pairs inside aligned set: **{al['n_unique_video_question']}**",
        f"- Missing vs `eval_subset.csv`: **{len(al['missing_vs_csv'])}**",
    ]
    for m in al["missing_vs_csv"]:
        lines.append(f"  - `{m['question_id']}` (vid `{m['video_id']}`, `{m['category']}`, t_q={m['t_q']:.2f}s): *{m['question']}* — missing in {', '.join(m['missing_in'])}")
    lines.append(f"- Missing vs `q_frame_n1`: **{len(al['missing_vs_qframe'])}**")
    for m in al["missing_vs_qframe"]:
        lines.append(f"  - `{m['question_id']}` (vid `{m['video_id']}`, `{m['category']}`, t_q={m['t_q']:.2f}s): *{m['question']}*")
    if al["duplicate_video_question"]:
        lines.append("- Duplicate `(video_id, question)` pairs preserved at distinct `question_id` / `t_q`:")
        for d in al["duplicate_video_question"]:
            occs = ", ".join(f"`{o['question_id']}` (t_q={o['t_q']:.2f}s)" for o in d["occurrences"])
            lines.append(f"  - vid `{d['video_id']}`: *{d['question']}* -> {occs}")

    lines.extend([
        "",
        "## 2. Aligned Accuracy Table & Paired McNemar Tests",
        "",
        "| Run | N | Global | Top-3 | Nav | Safety | Info | AvgScore | vs uniform (S/B, p) | vs q_frame (S/B, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rid, row in metrics["aligned_table"].items():
        c = row["categories"]
        mu = row["mcnemar_vs_uniform"]
        mq = row["mcnemar_vs_qframe"]
        mu_s = f"{mu['saved']}/{mu['broken']}, p={mu['p_value']:.4g}" if mu else "—"
        mq_s = f"{mq['saved']}/{mq['broken']}, p={mq['p_value']:.4g}" if mq else "—"
        lines.append(
            f"| `{rid}` | {c['GLOBAL']['n']} | {_fmt_pct(c['GLOBAL']['accuracy'])} | "
            f"{_fmt_pct(c['top3_subtotal']['accuracy'])} | {_fmt_pct(c.get('navigation', {}).get('accuracy'))} | "
            f"{_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | {_fmt_pct(c.get('information reading', {}).get('accuracy'))} | "
            f"{c['GLOBAL']['avg_score']:.2f} | {mu_s} | {mq_s} |"
        )

    lines.extend([
        "",
        "## 3. Latency & Warmup Audit (`q_frame` vs `uniform` N=8 / N=16)",
        "",
        "| Run | Mean (s) | Median (s) | P90 (s) | First 10 (s) | Rest (s) | Words (mean) | Chars (mean) | r(lat, chars) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rid in ("q_frame_n1", "uniform_n8", "uniform_n16"):
        if rid not in metrics["latency_audit"]:
            continue
        ls = metrics["latency_audit"][rid]
        lines.append(
            f"| `{rid}` | {_fmt_num(ls['mean_s'])} | {_fmt_num(ls['median_s'])} | {_fmt_num(ls['p90_s'])} | "
            f"{_fmt_num(ls['first_10_mean_s'])} | {_fmt_num(ls['rest_mean_s'])} | "
            f"{_fmt_num(ls['mean_words'], 2)} | {_fmt_num(ls['mean_chars'], 1)} | {_fmt_num(ls['corr_chars'])} |"
        )

    lines.extend([
        "",
        "## 4. `adaptive` Branch Diagnostic (`recent` fallback vs `hybrid` active)",
        "",
        "| Run | Source | Branch | N | Share | Global Acc | Nav Acc | Safety Acc | Info Acc |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for rid, ad in metrics["adaptive_audit"].items():
        for bkey, blabel in (("recent_fallback", "recent (fallback)"), ("hybrid_active", "hybrid (active)")):
            b = ad[bkey]
            bc = b["by_category"]
            lines.append(
                f"| `{rid}` | {ad['source']} | {blabel} | {b['n']} | {_fmt_pct(b['share'])} | "
                f"{_fmt_pct(b['accuracy'])} | {_fmt_pct(bc['navigation']['accuracy'])} | "
                f"{_fmt_pct(bc['safety warnings']['accuracy'])} | {_fmt_pct(bc['information reading']['accuracy'])} |"
            )

    lines.extend([
        "",
        "## 5. Free Oracle Router Test",
        "",
        "| Pair | Scope | N | q_frame | multiframe | Oracle | Headroom | both_ok | qf_only | mf_only | both_wrong |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pid, pdata in metrics["oracle_router"]["pairs"].items():
        for scope in ("GLOBAL", "top3_subtotal", "navigation", "safety warnings", "information reading"):
            st = pdata["by_category"].get(scope)
            if st is None:
                continue
            lines.append(
                f"| `{pid}` | {scope} | {st['n']} | {_fmt_pct(st['acc_q_frame'])} | {_fmt_pct(st['acc_multiframe'])} | "
                f"{_fmt_pct(st['oracle_acc'])} | +{st['headroom_pp']:.2f}pp | "
                f"{st['both_ok']} | {st['q_frame_only']} | {st['multiframe_only']} | {st['both_wrong']} |"
            )

    trio = metrics["oracle_router"].get("trio")
    if trio is not None:
        lines.extend([
            "",
            f"### Trio Oracle (`{' + '.join(trio['methods'])}`)",
            "",
            "| Scope | N | q_frame | hybrid_n8 | topk_spaced_n16 | Oracle | Headroom | qf_only | hyb8_only | sp16_only | mf_only | all_wrong |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for scope in ("GLOBAL", "top3_subtotal", "navigation", "safety warnings", "information reading"):
            st = trio["by_category"].get(scope)
            if st is None:
                continue
            lines.append(
                f"| {scope} | {st['n']} | {_fmt_pct(st['acc_q_frame'])} | {_fmt_pct(st['acc_hybrid_n8'])} | "
                f"{_fmt_pct(st['acc_topk_spaced_n16'])} | {_fmt_pct(st['oracle_acc'])} | +{st['headroom_pp']:.2f}pp | "
                f"{st['q_frame_only']} | {st['hybrid_n8_only']} | {st['topk_spaced_n16_only']} | {st['multiframe_only']} | {st['all_wrong']} |"
            )

    lines.extend([
        "",
        "## 6. Saved / Broken Summary",
        "",
        "| Comparison | Saved | Broken | Both wrong | Referential (S/B) | Binary yes/no (S/B) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for pid, pdata in metrics["error_summary"].items():
        lines.append(
            f"| `{pid}` | {pdata['n_saved']} | {pdata['n_broken']} | {pdata['n_both_wrong']} | "
            f"{pdata['tags_saved']['referential']}/{pdata['tags_broken']['referential']} | "
            f"{pdata['tags_saved']['binary_yesno']}/{pdata['tags_broken']['binary_yesno']} |"
        )
    lines.extend(["", "Full curated examples: `error_cases.json` and `error_cases_summary.md`.", ""])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_phase41(
    exp_dir: Path,
    eval_csv: Path,
    out_dir: Path,
    cache_dir: Path | None = None,
    video_dir: Path | None = None,
    skip_panels: bool = False,
    score_provider: Callable[[Sequence[dict[str, Any]]], dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]] | None = None,
    frame_decoder: Callable[[str | Path, Sequence[float], float], list[Any]] = decode_frames_at_timestamps,
) -> dict[str, Any]:
    """Run the full Phase 4.1 CPU audit, exports, figures, and optional Fig. 4 panels."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    eval_meta = load_eval_csv(Path(eval_csv))
    runs, run_info = load_all_runs(Path(exp_dir), eval_meta, stem=Path(eval_csv).stem)
    alignment = align_runs(runs, eval_meta)
    common_keys = alignment["common_keys"]

    aligned_table = compute_aligned_table(runs, common_keys)
    latency_stats = audit_latency(runs, common_keys)
    adaptive_stats = audit_adaptive(runs, common_keys, cache_dir=cache_dir)
    oracle = compute_oracle_router(runs, common_keys)
    errors = extract_error_analysis(runs, common_keys)

    (out_dir / "error_cases.json").write_text(json.dumps(_clean_json(errors), indent=2, ensure_ascii=False), encoding="utf-8")
    write_error_summary_md(errors, out_dir / "error_cases_summary.md")

    figures: dict[str, str] = {
        "fig1_category_comparison": str(plot_fig1_category_comparison(aligned_table, fig_dir / "fig1_category_comparison.png")),
        "fig2_oracle_router_headroom": str(plot_fig2_oracle_router_headroom(aligned_table, oracle, fig_dir / "fig2_oracle_router_headroom.png")),
        "fig3_latency_audit": str(plot_fig3_latency_audit(runs, common_keys, latency_stats, fig_dir / "fig3_latency_audit.png")),
    }
    panel_paths: list[Path] = []
    if not skip_panels:
        panel_paths = generate_qualitative_panels(
            runs=runs,
            common_keys=common_keys,
            out_dir=out_dir,
            cache_dir=cache_dir,
            video_dir=video_dir,
            score_provider=score_provider,
            frame_decoder=frame_decoder,
        )

    metrics = _clean_json({
        "runs": run_info,
        "alignment": {k: v for k, v in alignment.items() if k != "common_keys"},
        "aligned_table": aligned_table,
        "latency_audit": latency_stats,
        "adaptive_audit": adaptive_stats,
        "oracle_router": oracle,
        "error_summary": {
            k: {fk: fv for fk, fv in v.items() if fk not in {"saved", "broken"}}
            for k, v in errors["pairs"].items()
        },
        "figures": figures,
        "qualitative_panels": [str(p) for p in panel_paths],
    })
    (out_dir / "phase41_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report_md(metrics, out_dir / "phase41_report.md")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 4.1 CPU audit, Oracle Router, error analysis, and figures.")
    parser.add_argument("--exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--eval_csv", type=Path, default=Path("my_project/splits/eval_subset.csv"))
    parser.add_argument("--cache_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/siglip_cache/siglip_base_2fps"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/outputs/phase41"))
    parser.add_argument("--skip_panels", action="store_true", help="Skip Fig. 4 qualitative panel rendering.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if args.eval_csv.is_file() else (_ROOT / args.eval_csv)
    metrics = run_phase41(
        exp_dir=args.exp_dir,
        eval_csv=eval_csv,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        video_dir=args.video_dir,
        skip_panels=args.skip_panels,
    )
    print(f"[DONE] Phase 4.1 aligned N={metrics['alignment']['n_common']} -> {args.out_dir}")
    print(f"       Report : {args.out_dir / 'phase41_report.md'}")
    print(f"       Metrics: {args.out_dir / 'phase41_metrics.json'}")
    print(f"       Errors : {args.out_dir / 'error_cases.json'}")
    print(f"       Panels : {len(metrics['qualitative_panels'])} rendered")


if __name__ == "__main__":
    main()
