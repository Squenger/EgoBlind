"""Part 2.2 (CPU-only): VideoRouter replay, 5-fold question-form router, metrics & 4 report figures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import (
    CAT_SHORT,
    MAJOR_CATS,
    _clean_json,
    _paired_mcnemar,
    _subset_stats,
    align_runs,
    load_all_runs,
    load_eval_csv,
)
from my_project.src.eval_gemini import CATEGORIES, load_jsonl

BUDGETS: tuple[int, ...] = (8, 16)
BRANCHES: tuple[str, ...] = ("hybrid", "topk_spaced")
PAIR_KEYS: tuple[str, ...] = ("hybrid_n8", "topk_spaced_n8", "hybrid_n16", "topk_spaced_n16")
PART21_MODES: tuple[str, ...] = ("text_05b", "vision_3b")
BEST_BRANCH_BY_BUDGET: dict[int, str] = {8: "hybrid", 16: "topk_spaced"}

QUESTION_FORM_CLASSES: tuple[str, ...] = (
    "Where",
    "What",
    "Is/Are/Can/Do/Does/Did",
    "How",
    "Other",
)
_AUX_STARTERS = frozenset({"is", "are", "can", "do", "does", "did"})
_FIRST_WORD_RE = re.compile(r"[A-Za-z]+")

DEFAULT_IMAGES_DIR: Path = _ROOT / "images" / "Part 2.2 - VideoRouter"

FIGURE_FILES: dict[str, str] = {
    "discriminants_n8": "Figure 1a - VideoRouter Sampling Choice on Discriminant Cases (Budget N=8).png",
    "discriminants_n16": "Figure 1b - VideoRouter Sampling Choice on Discriminant Cases (Budget N=16).png",
    "accuracy_overview": "Figure 2 - Overall Accuracy of VideoRouter vs Baselines and Prior Routers (N=8 and N=16).png",
    "category_breakdown": "Figure 3 - Per-Category EgoBlind Accuracy for VideoRouter (N=8 and N=16).png",
}
SWEEP_THRESHOLDS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
SWEEP_FIGURE_FILES: dict[str, str] = {
    "threshold_global": "Figure 4 - VideoRouter Threshold Sweep on Global Accuracy (N=8 and N=16).png",
    "threshold_discriminant": "Figure 5 - VideoRouter Threshold Sweep on Discriminant Cases (N=8 and N=16).png",
}
QFORM_DISPLAY_NAMES: dict[str, str] = {
    "Where": "Where",
    "What": "What",
    "Is/Are/Can/Do/Does/Did": "Yes/No",
    "How": "How",
    "Other": "Other",
}

BASELINE_LABELS: dict[str, str] = {
    "q_frame_n1": "Single Frame at tQ (Q-Frame, N=1)",
    "uniform_n8": "Uniform Sampling (N=8)",
    "uniform_n16": "Uniform Sampling (N=16)",
    "hybrid_n8": "Hybrid 6+2 (N=8)",
    "hybrid_n16": "Hybrid 12+4 (N=16)",
    "topk_spaced_n8": "Top-K Spaced (N=8)",
    "topk_spaced_n16": "Top-K Spaced (N=16)",
}
BRANCH_LABELS: dict[tuple[str, int], str] = {
    ("hybrid", 8): "Hybrid 6+2 (N=8)",
    ("hybrid", 16): "Hybrid 12+4 (N=16)",
    ("topk_spaced", 8): "Top-K Spaced (N=8)",
    ("topk_spaced", 16): "Top-K Spaced (N=16)",
}
METHOD_LABELS_MULTILINE: dict[str, str] = {
    "oracle": "Oracle (perfect choice)",
    "videorouter": "VideoRouter\nVisual Verifier — Qwen2.5-VL-7B-Instruct",
    "qform": "Question-Form Router\n(5-fold CV, 0 GPU)",
    "text_05b": "Text Router (Part 2.1)\nQwen2.5-0.5B-Instruct",
    "vision_3b": "Vision + Text Router (Part 2.1)\nQwen2.5-VL-3B-Instruct (frame at tQ)",
}
METHOD_LABELS_INLINE: dict[str, str] = {
    "videorouter": "VideoRouter — Visual Verifier Qwen2.5-VL-7B-Instruct",
    "qform": "Question-Form Router (5-fold CV, 0 GPU)",
    "text_05b": "Text Router — Qwen2.5-0.5B-Instruct (Part 2.1)",
    "vision_3b": "Vision + Text Router — Qwen2.5-VL-3B-Instruct (Part 2.1)",
}
CAT_LABELS: dict[str, str] = {
    "GLOBAL": "Global",
    "navigation": "Navigation",
    "safety warnings": "Safety\nWarnings",
    "information reading": "Information\nReading",
}

GOOD_COLOR = "#2E8B57"
BAD_COLOR = "#D9534F"
METHOD_COLORS: dict[str, str] = {
    "q_frame_n1": "#64748B",
    "uniform": "#94A3B8",
    "hybrid": "#334155",
    "topk_spaced": "#1E3A5F",
    "text_05b": "#E69F00",
    "vision_3b": "#009E73",
    "qform": "#CC79A7",
    "videorouter": "#0072B2",
}


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def _pct(val: float, digits: int = 1) -> str:
    return f"{100.0 * val:.{digits}f}%"


def _apply_report_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.6,
    })


def classify_question_form(question: str) -> str:
    """Bucket a question by its leading English word (zero GPU heuristic)."""
    m = _FIRST_WORD_RE.search(str(question or ""))
    if not m:
        return "Other"
    w = m.group(0).lower()
    if w == "where":
        return "Where"
    if w == "what":
        return "What"
    if w in _AUX_STARTERS:
        return "Is/Are/Can/Do/Does/Did"
    if w == "how":
        return "How"
    return "Other"


def make_stratified_folds(
    keys: Sequence[tuple[str, str, str]],
    strata: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[list[tuple[str, str, str]]]:
    """Deterministic stratified round-robin K-fold split (stdlib only, zero sklearn)."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if len(keys) != len(strata):
        raise ValueError("keys and strata must have identical lengths.")
    rng = random.Random(seed)
    by_stratum: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for k, s in zip(keys, strata):
        by_stratum[str(s)].append(k)
    folds: list[list[tuple[str, str, str]]] = [[] for _ in range(n_splits)]
    cursor = 0
    for s in sorted(by_stratum):
        bucket = list(by_stratum[s])
        rng.shuffle(bucket)
        for k in bucket:
            folds[cursor % n_splits].append(k)
            cursor += 1
    return folds


def _category_breakdown(recs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {
        "GLOBAL": _subset_stats(recs),
        "top3_subtotal": _subset_stats([r for r in recs if r["category"] in MAJOR_CATS]),
    }
    for cat in CATEGORIES:
        sub = [r for r in recs if r["category"] == cat]
        if sub:
            out[cat] = _subset_stats(sub)
    return out


def _discriminant_from_decisions(
    qf_recs: dict[tuple[str, str, str], dict[str, Any]],
    mf_recs: dict[tuple[str, str, str], dict[str, Any]],
    decisions_hist: dict[tuple[str, str, str], bool],
    keys: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Compute discriminant confusion metrics (HISTORY / mf_only is positive class)."""
    both_ok = qf_only = mf_only = both_wrong = 0
    tp = fn = tn = fp = 0
    for k in keys:
        q_ok = bool(qf_recs[k]["judge_ok"])
        m_ok = bool(mf_recs[k]["judge_ok"])
        pred_hist = bool(decisions_hist[k])
        if q_ok and m_ok:
            both_ok += 1
        elif q_ok and not m_ok:
            qf_only += 1
            if pred_hist:
                fp += 1
            else:
                tn += 1
        elif not q_ok and m_ok:
            mf_only += 1
            if pred_hist:
                tp += 1
            else:
                fn += 1
        else:
            both_wrong += 1

    n_total = len(keys)
    n_disc = qf_only + mf_only
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    return {
        "n_both_ok": both_ok,
        "n_qf_only": qf_only,
        "n_mf_only": mf_only,
        "n_both_wrong": both_wrong,
        "n_discriminant": n_disc,
        "oracle_acc": _safe_div(both_ok + n_disc, n_total),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "discriminant_accuracy": _safe_div(tp + tn, n_disc),
        "history_precision": prec,
        "history_recall": rec,
        "recent_recall": _safe_div(tn, tn + fp),
        "history_f1": _safe_div(2.0 * prec * rec, prec + rec),
    }


def _baseline_stats(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    rid: str,
    keys: Sequence[tuple[str, str, str]],
    budget: int,
) -> dict[str, Any]:
    aligned = [runs[rid][k] for k in keys]
    lats = [float(r["latency_s"]) for r in aligned if r.get("latency_s") is not None]
    return {
        "run_id": rid,
        "avg_frames": 1.0 if rid == "q_frame_n1" else float(budget),
        "mean_total_latency_s": float(np.mean(lats)) if lats else None,
        "categories": _category_breakdown(aligned),
    }


def _record_key(rec: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(rec.get("question_id", "")).strip(),
        str(rec.get("video_id", "")).strip(),
        str(rec.get("question", "")).strip(),
    )


def load_and_align_videorouter(
    exp_dir: Path,
    vr_dir: Path,
    router_dir: Path | None = None,
    eval_csv: Path | None = None,
) -> dict[str, Any]:
    """Load Part 1 runs, VideoRouter JSONLs, and optional Part 2.1 router JSONLs with strict alignment."""
    eval_path = Path(eval_csv) if eval_csv is not None else None
    eval_meta = load_eval_csv(eval_path) if (eval_path is not None and eval_path.is_file()) else {}
    stem = eval_path.stem if (eval_path is not None and eval_path.stem) else "eval_subset"
    runs, _ = load_all_runs(Path(exp_dir), eval_meta, stem=stem)
    part1_al = align_runs(runs, eval_meta)

    vr_dir = Path(vr_dir)
    vr_runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for pair in PAIR_KEYS:
        p = vr_dir / f"videorouter_{pair}.jsonl"
        if p.is_file():
            vr_runs[pair] = {_record_key(r): r for r in load_jsonl(p)}
    if not vr_runs:
        raise FileNotFoundError(f"No videorouter_{{pair}}.jsonl files found in {vr_dir}")

    part21: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    if router_dir is not None and Path(router_dir).is_dir():
        for mode in PART21_MODES:
            p = Path(router_dir) / f"router_{mode}.jsonl"
            if p.is_file():
                part21[mode] = {_record_key(r): r for r in load_jsonl(p)}

    sets = [set(part1_al["common_keys"]), *(set(d.keys()) for d in vr_runs.values())]
    if part21:
        sets.extend(set(d.keys()) for d in part21.values())
    common_set = set.intersection(*sets)
    if not common_set:
        raise ValueError("Empty intersection between Part 1, VideoRouter, and Part 2.1 router runs.")
    common_keys = [k for k in part1_al["common_keys"] if k in common_set]

    sample_run = next(iter(runs.values()))
    by_vq: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for k in common_keys:
        r = sample_run[k]
        by_vq[(k[1], k[2])].append({"question_id": k[0], "t_q": r["t_q"], "category": r["category"]})
    dup_vq = [
        {"video_id": vid, "question": q, "occurrences": occs}
        for (vid, q), occs in sorted(by_vq.items())
        if len(occs) > 1
    ]

    return {
        "runs": runs,
        "vr_runs": vr_runs,
        "part21": part21,
        "common_keys": common_keys,
        "alignment": {
            "n_part1_common": part1_al["n_common"],
            "n_aligned": len(common_keys),
            "n_unique_video_question": len(by_vq),
            "duplicate_video_question": dup_vq,
            "pairs_loaded": list(vr_runs.keys()),
            "part21_modes_loaded": list(part21.keys()),
            "category_counts": dict(Counter(sample_run[k]["category"] for k in common_keys)),
        },
    }


def evaluate_videorouter_pair(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    vr_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    budget: int,
    branch: str,
) -> dict[str, Any]:
    """Evaluate VideoRouter on `(q_frame_n1, {branch}_n{budget})` using `decision == 'HISTORY'`."""
    mf_rid = f"{branch}_n{budget}"
    uni_rid = f"uniform_n{budget}"
    qf_recs = runs["q_frame_n1"]
    mf_recs = runs[mf_rid]

    decisions_hist: dict[tuple[str, str, str], bool] = {}
    routed: dict[tuple[str, str, str], dict[str, Any]] = {}
    n_skipped = n_verified = n_consistent = n_hist = 0
    comp_p1 = comp_p2 = comp_both = 0
    qf_lats: list[float] = []
    hist_lats: list[float] = []
    ver_lats: list[float] = []
    dec_lats: list[float] = []
    tot_lats: list[float] = []
    v_frames: list[int] = []

    for k in keys:
        vrec = vr_recs[k]
        # Respect explicit decision so skipped identical rows (p_history=0.5, RECENT) stay RECENT.
        use_hist = str(vrec.get("decision", "")).strip().upper() == "HISTORY"
        decisions_hist[k] = use_hist
        n_hist += int(use_hist)
        routed[k] = mf_recs[k] if use_hist else qf_recs[k]

        skipped = bool(vrec.get("skipped_identical", False))
        if skipped:
            n_skipped += 1
        else:
            n_verified += 1
            n_consistent += int(bool(vrec.get("position_consistent", False)))
            ok1 = str(vrec.get("top1_pass1", "")) in {"A", "B"}
            ok2 = str(vrec.get("top1_pass2", "")) in {"A", "B"}
            comp_p1 += int(ok1)
            comp_p2 += int(ok2)
            comp_both += int(ok1 and ok2)
            v_frames.append(int(vrec.get("n_verifier_frames", 0)))

        vl = float(vrec.get("verifier_latency_s") or 0.0)
        dl = float(vrec.get("decode_latency_s") or 0.0)
        ver_lats.append(vl)
        dec_lats.append(dl)
        ql = qf_recs[k].get("latency_s")
        hl = mf_recs[k].get("latency_s")
        if ql is not None and hl is not None:
            qf_lats.append(float(ql))
            hist_lats.append(float(hl))
            tot_lats.append(float(ql) + float(hl) + vl)

    n_total = len(keys)
    hist_rate = _safe_div(n_hist, n_total)
    return {
        "pair": mf_rid,
        "budget": int(budget),
        "branch": branch,
        "categories": _category_breakdown([routed[k] for k in keys]),
        "n_history": n_hist,
        "n_recent": n_total - n_hist,
        "history_rate": hist_rate,
        "diagnostics": {
            "n_total": n_total,
            "n_skipped_identical": n_skipped,
            "skipped_identical_rate": _safe_div(n_skipped, n_total),
            "n_verified": n_verified,
            "position_consistency_rate": _safe_div(n_consistent, n_verified) if n_verified else None,
            "compliance_pass1_rate": _safe_div(comp_p1, n_verified) if n_verified else None,
            "compliance_pass2_rate": _safe_div(comp_p2, n_verified) if n_verified else None,
            "compliance_both_rate": _safe_div(comp_both, n_verified) if n_verified else None,
            "mean_verifier_frames_verified": float(np.mean(v_frames)) if v_frames else 0.0,
        },
        "latency": {
            "mean_qframe_latency_s": float(np.mean(qf_lats)) if qf_lats else None,
            "mean_hist_latency_s": float(np.mean(hist_lats)) if hist_lats else None,
            "mean_verifier_latency_s": float(np.mean(ver_lats)) if ver_lats else None,
            "mean_decode_latency_s": float(np.mean(dec_lats)) if dec_lats else None,
            "mean_total_latency_s": float(np.mean(tot_lats)) if tot_lats else None,
        },
        "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
        "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
        "mcnemar_vs_hist": _paired_mcnemar(mf_recs, routed, keys),
        "discriminant": _discriminant_from_decisions(qf_recs, mf_recs, decisions_hist, keys),
    }


def evaluate_question_form_router_cv(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    budget: int,
    branch: str,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Leak-free stratified 5-fold CV router choosing RECENT vs HISTORY by leading question word."""
    mf_rid = f"{branch}_n{budget}"
    uni_rid = f"uniform_n{budget}"
    qf_recs = runs["q_frame_n1"]
    mf_recs = runs[mf_rid]

    forms = {k: classify_question_form(qf_recs[k]["question"]) for k in keys}
    folds = make_stratified_folds(keys, [forms[k] for k in keys], n_splits=n_splits, seed=seed)

    oof_hist: dict[tuple[str, str, str], bool] = {}
    fold_policies: list[dict[str, str]] = []
    for f_idx in range(n_splits):
        val_keys = folds[f_idx]
        train_keys = [k for j, fld in enumerate(folds) if j != f_idx for k in fld]

        tr_qf_global = sum(int(bool(qf_recs[k]["judge_ok"])) for k in train_keys)
        tr_mf_global = sum(int(bool(mf_recs[k]["judge_ok"])) for k in train_keys)
        global_hist = tr_mf_global > tr_qf_global

        policy: dict[str, str] = {}
        for cls in QUESTION_FORM_CLASSES:
            cls_tr = [k for k in train_keys if forms[k] == cls]
            if not cls_tr:
                use_hist = global_hist
            else:
                q_wins = sum(int(bool(qf_recs[k]["judge_ok"])) for k in cls_tr)
                m_wins = sum(int(bool(mf_recs[k]["judge_ok"])) for k in cls_tr)
                use_hist = (m_wins > q_wins) if m_wins != q_wins else global_hist
            policy[cls] = "HISTORY" if use_hist else "RECENT"
        fold_policies.append(policy)

        for k in val_keys:
            oof_hist[k] = policy[forms[k]] == "HISTORY"

    routed = {k: (mf_recs[k] if oof_hist[k] else qf_recs[k]) for k in keys}
    n_total = len(keys)
    n_hist = sum(int(oof_hist[k]) for k in keys)
    hist_rate = _safe_div(n_hist, n_total)
    lats = [float(routed[k]["latency_s"]) for k in keys if routed[k].get("latency_s") is not None]

    by_form: dict[str, dict[str, Any]] = {}
    for cls in QUESTION_FORM_CLASSES:
        ck = [k for k in keys if forms[k] == cls]
        if ck:
            by_form[cls] = {
                "n": len(ck),
                "qf_wins": sum(int(bool(qf_recs[k]["judge_ok"])) for k in ck),
                "hist_wins": sum(int(bool(mf_recs[k]["judge_ok"])) for k in ck),
                "oof_history_rate": _safe_div(sum(int(oof_hist[k]) for k in ck), len(ck)),
            }

    return {
        "pair": mf_rid,
        "budget": int(budget),
        "branch": branch,
        "n_splits": int(n_splits),
        "seed": int(seed),
        "categories": _category_breakdown([routed[k] for k in keys]),
        "n_history": n_hist,
        "n_recent": n_total - n_hist,
        "history_rate": hist_rate,
        "avg_frames": 1.0 * (1.0 - hist_rate) + float(budget) * hist_rate,
        "mean_total_latency_s": float(np.mean(lats)) if lats else None,
        "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
        "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
        "mcnemar_vs_hist": _paired_mcnemar(mf_recs, routed, keys),
        "discriminant": _discriminant_from_decisions(qf_recs, mf_recs, oof_hist, keys),
        "by_form": by_form,
        "fold_policies": fold_policies,
    }


def _evaluate_part21_mode(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    router_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    budget: int,
    branch: str,
) -> dict[str, Any]:
    mf_rid = f"{branch}_n{budget}"
    uni_rid = f"uniform_n{budget}"
    qf_recs = runs["q_frame_n1"]
    mf_recs = runs[mf_rid]
    decisions_hist = {k: float(router_recs[k]["p_history"]) >= 0.5 for k in keys}
    routed = {k: (mf_recs[k] if decisions_hist[k] else qf_recs[k]) for k in keys}
    n_hist = sum(int(v) for v in decisions_hist.values())
    hist_rate = _safe_div(n_hist, len(keys))
    tot_lats = [
        float(router_recs[k].get("router_latency_s") or 0.0) + float(routed[k]["latency_s"])
        for k in keys
        if routed[k].get("latency_s") is not None
    ]
    return {
        "pair": mf_rid,
        "categories": _category_breakdown([routed[k] for k in keys]),
        "history_rate": hist_rate,
        "avg_frames": 1.0 * (1.0 - hist_rate) + float(budget) * hist_rate,
        "mean_total_latency_s": float(np.mean(tot_lats)) if tot_lats else None,
        "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
        "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
        "mcnemar_vs_hist": _paired_mcnemar(mf_recs, routed, keys),
        "discriminant": _discriminant_from_decisions(qf_recs, mf_recs, decisions_hist, keys),
    }


def _plot_discriminant_figure(metrics: dict[str, Any], budget: int, out_path: Path) -> Path:
    """Two-panel 100% stacked horizontal bars on discriminant questions."""
    _apply_report_style()
    blk = metrics["blocks"][f"N={budget}"]
    p21_modes = [m for m in PART21_MODES if m in blk["part21"]]
    method_order = ["oracle", "videorouter", "qform", *p21_modes]
    row_labels = [METHOD_LABELS_MULTILINE[m] for m in method_order]
    y_pos = np.arange(len(row_labels))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.5), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.73, bottom=0.13, wspace=0.10)

    for ax, branch in zip(axes, BRANCHES):
        pair = f"{branch}_n{budget}"
        if pair not in blk["videorouter"]:
            ax.set_visible(False)
            continue

        vr_ds = blk["videorouter"][pair]["discriminant"]
        n_disc = int(vr_ds["n_discriminant"])
        n_qf = int(vr_ds["n_qf_only"])
        n_mf = int(vr_ds["n_mf_only"])

        rows: list[tuple[int, int, int]] = []
        for m in method_order:
            if m == "oracle":
                rows.append((n_disc, n_qf, n_mf))
            elif m == "videorouter":
                rows.append((int(vr_ds["tp"] + vr_ds["tn"]), int(vr_ds["tn"]), int(vr_ds["tp"])))
            elif m == "qform":
                ds = blk["qform_cv"][pair]["discriminant"]
                rows.append((int(ds["tp"] + ds["tn"]), int(ds["tn"]), int(ds["tp"])))
            else:
                ds = blk["part21"][m][pair]["discriminant"]
                rows.append((int(ds["tp"] + ds["tn"]), int(ds["tn"]), int(ds["tp"])))

        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        for y, (good, tn, tp) in zip(y_pos, rows):
            good_rate = _safe_div(good, n_disc)
            good_pct = 100.0 * good_rate
            bad_pct = 100.0 - good_pct

            ax.barh(y, good_pct, height=0.44, color=GOOD_COLOR, edgecolor="white", linewidth=0.8)
            if bad_pct > 0.0:
                ax.barh(y, bad_pct, left=good_pct, height=0.44, color=BAD_COLOR, edgecolor="white", linewidth=0.8)

            score_txt = f"{good}/{n_disc} ({_pct(good_rate, 1)})"
            if good_pct >= 28.0:
                ax.text(good_pct / 2.0, y, score_txt, va="center", ha="center", color="white", fontweight="bold", fontsize=10.2)
            else:
                ax.text(
                    min(good_pct + 2.0, 98.0), y, score_txt, va="center", ha="left",
                    color="#1F2937", fontweight="bold", fontsize=9.8,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                )
            ax.text(1.0, y + 0.34, f"Frame tQ: {tn}/{n_qf}  |  History: {tp}/{n_mf}", va="center", ha="left", fontsize=9.3, color="#4A5568")

        ax.axvline(50.0, color="#4A5568", ls="--", lw=1.4, zorder=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(row_labels, fontsize=9.8)
        ax.set_ylim(len(row_labels) - 0.30, -0.55)
        ax.set_xlim(0.0, 102.0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Share of discriminant cases (%)")
        ax.set_title(
            f"Single Frame at tQ vs {BRANCH_LABELS[(branch, budget)]}\nN = {n_disc} discriminant cases",
            fontweight="bold", pad=12,
        )

    handles = [
        Patch(facecolor=GOOD_COLOR, label="Good sampling chosen"),
        Patch(facecolor=BAD_COLOR, label="Wrong sampling chosen"),
        Line2D([0], [0], color="#4A5568", ls="--", lw=1.4, label="Chance (50%)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.58, 0.87), ncol=3, frameon=True, edgecolor="#CBD5E1")
    fig.suptitle(
        "VideoRouter Sampling Choice on Discriminant Cases\n"
        f"(Budget N = {budget} — Training-free post-hoc visual verification)",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_accuracy_overview(metrics: dict[str, Any], out_path: Path) -> Path:
    """Two-panel horizontal bars comparing baselines, prior routers, question-form CV, and VideoRouter."""
    _apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 8.0))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.86, bottom=0.20, wspace=0.62)

    for ax, n_val in zip(axes, BUDGETS):
        blk = metrics["blocks"][f"N={n_val}"]
        labels: list[str] = []
        vals: list[float] = []
        colors: list[str] = []
        hatches: list[str | None] = []

        for rid, ckey in (
            ("q_frame_n1", "q_frame_n1"),
            (f"uniform_n{n_val}", "uniform"),
            (f"hybrid_n{n_val}", "hybrid"),
            (f"topk_spaced_n{n_val}", "topk_spaced"),
        ):
            if rid in blk["baselines"]:
                labels.append(BASELINE_LABELS[rid])
                vals.append(100.0 * blk["baselines"][rid]["categories"]["GLOBAL"]["accuracy"])
                colors.append(METHOD_COLORS[ckey])
                hatches.append(None)

        n_base = len(labels)
        p21_modes = [m for m in PART21_MODES if m in blk["part21"]]
        for src_key, getter in [
            *((m, lambda br, _m=m: blk["part21"][_m].get(f"{br}_n{n_val}")) for m in p21_modes),
            ("qform", lambda br: blk["qform_cv"].get(f"{br}_n{n_val}")),
            ("videorouter", lambda br: blk["videorouter"].get(f"{br}_n{n_val}")),
        ]:
            for br, ht in (("hybrid", None), ("topk_spaced", "//")):
                entry = getter(br)
                if entry is None:
                    continue
                labels.append(f"{METHOD_LABELS_INLINE[src_key]}\n+ {BRANCH_LABELS[(br, n_val)]}")
                vals.append(100.0 * entry["categories"]["GLOBAL"]["accuracy"])
                colors.append(METHOD_COLORS[src_key])
                hatches.append(ht)

        y_pos = np.arange(len(labels))
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        bars = ax.barh(y_pos, vals, height=0.66, color=colors, edgecolor="white", linewidth=0.8)
        for bar, ht, v in zip(bars, hatches, vals):
            if ht:
                bar.set_hatch(ht)
                bar.set_edgecolor("#1F2937")
            ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2.0, _pct(v / 100.0, 2), va="center", ha="left", fontsize=9.2, fontweight="bold", color="#1F2937")

        if n_base > 0:
            ax.axhline(n_base - 0.5, color="#CBD5E1", lw=1.2)

        qf_acc = blk["baselines"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
        oracle_vals = [v["discriminant"]["oracle_acc"] for v in blk["videorouter"].values()]
        or_best = max(oracle_vals) if oracle_vals else qf_acc
        ax.axvline(100.0 * qf_acc, color="#475569", ls="--", lw=1.3, label=f"Single Frame at tQ ({_pct(qf_acc, 2)})")
        ax.axvline(100.0 * or_best, color="#1E8449", ls="--", lw=1.4, label=f"Oracle ({_pct(or_best, 2)})")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(82.0, 100.0 * or_best + 10.0))
        ax.set_xlabel("Overall accuracy (%)")
        ax.set_title(f"Budget N = {n_val}", fontweight="bold", pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=1, frameon=True, edgecolor="#CBD5E1", fontsize=9.3)

    fig.suptitle(
        f"Overall Accuracy of VideoRouter vs Baselines and Prior Routers (N = {metrics['alignment']['n_aligned']} aligned questions)",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_category_breakdown(metrics: dict[str, Any], out_path: Path) -> Path:
    """Two-panel grouped bars comparing q_frame, best multi-frame baseline, and VideoRouter on 4 slices."""
    _apply_report_style()
    cat_keys = ("GLOBAL", "navigation", "safety warnings", "information reading")
    x = np.arange(len(cat_keys))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.5), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.18, wspace=0.10)

    for i, (ax, n_val) in enumerate(zip(axes, BUDGETS)):
        blk = metrics["blocks"][f"N={n_val}"]
        best_br = BEST_BRANCH_BY_BUDGET[n_val]
        best_rid = f"{best_br}_n{n_val}"

        qf_cats = blk["baselines"]["q_frame_n1"]["categories"]
        mf_cats = blk["baselines"][best_rid]["categories"] if best_rid in blk["baselines"] else qf_cats
        vr_entry = blk["videorouter"].get(best_rid)
        vr_cats = vr_entry["categories"] if vr_entry is not None else mf_cats

        series = [
            ("Single Frame at tQ (Q-Frame, N=1)", [100.0 * qf_cats.get(c, {}).get("accuracy", 0.0) for c in cat_keys], METHOD_COLORS["q_frame_n1"]),
            (BASELINE_LABELS[best_rid], [100.0 * mf_cats.get(c, {}).get("accuracy", 0.0) for c in cat_keys], METHOD_COLORS[best_br]),
            ("VideoRouter — Qwen2.5-VL-7B-Instruct", [100.0 * vr_cats.get(c, {}).get("accuracy", 0.0) for c in cat_keys], METHOD_COLORS["videorouter"]),
        ]
        for j, (lbl, ys, clr) in enumerate(series):
            bars = ax.bar(x + (j - 1) * width, ys, width=width, color=clr, edgecolor="white", linewidth=0.8, label=lbl)
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, color="#1F2937")

        ax.set_xticks(x)
        ax.set_xticklabels([CAT_LABELS[c] for c in cat_keys], fontsize=10.0)
        ax.set_ylim(0.0, 95.0)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Budget N = {n_val} — {BASELINE_LABELS[best_rid]}", fontweight="bold", pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, edgecolor="#CBD5E1", fontsize=9.0)

    fig.suptitle(
        "Per-Category EgoBlind Accuracy for VideoRouter (N=8 and N=16)",
        fontsize=13.5, fontweight="bold", y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _fmt_pct(val: float | None) -> str:
    return f"{100.0 * val:.2f}%" if val is not None else "n/a"


def _fmt_s(val: float | None) -> str:
    return f"{val:.3f}s" if val is not None else "n/a"


def _fmt_mc(mc: dict[str, Any] | None) -> str:
    return f"{mc['saved']}/{mc['broken']} (p={mc['p_value']:.4g})" if mc else "n/a"


def write_report_md(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write Markdown report with separate N=8 and N=16 blocks, diagnostics, and 5-fold CV control."""
    al = metrics["alignment"]
    lines = [
        "# EgoBlind — Part 2.2: VideoRouter Visual Verifier & Question-Form Control (0 GPU)",
        "",
        "## 1. Strict Alignment",
        "",
        f"- Part 1 common questions: **{al['n_part1_common']}**",
        f"- Aligned questions (`(question_id, video_id, question)`): **{al['n_aligned']}**",
        f"- Unique `(video_id, question)` pairs: **{al['n_unique_video_question']}** "
        f"({len(al['duplicate_video_question'])} duplicate pairs preserved at distinct `question_id`/`t_q`)",
        f"- VideoRouter pairs loaded: {', '.join(f'`{p}`' for p in al['pairs_loaded'])}",
        f"- Part 2.1 routers loaded: {', '.join(f'`{m}`' for m in al['part21_modes_loaded']) or 'none'}",
        "",
        "## 2. Verifier Diagnostics (non-skipped pairs for 1-token & position consistency)",
        "",
        "| Pair | % Identical skipped | 1-token P1 | 1-token P2 | 1-token both | % Position consistent | % HISTORY | Mean verifier frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        for pair, vr in blk["videorouter"].items():
            d = vr["diagnostics"]
            lines.append(
                f"| `{pair}` | {_fmt_pct(d['skipped_identical_rate'])} | "
                f"{_fmt_pct(d['compliance_pass1_rate'])} | {_fmt_pct(d['compliance_pass2_rate'])} | "
                f"{_fmt_pct(d['compliance_both_rate'])} | {_fmt_pct(d['position_consistency_rate'])} | "
                f"{_fmt_pct(vr['history_rate'])} | {d['mean_verifier_frames_verified']:.2f} |"
            )

    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        lines.extend([
            "",
            f"## 3.{1 if n_val == 8 else 2}. Iso-Budget Block N={n_val}",
            "",
            "| Method | Global | Top-3 | Nav | Safety | Info | % HIST | Total Lat. | vs q_frame | vs uniform | vs hist |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rid in ("q_frame_n1", f"uniform_n{n_val}", f"hybrid_n{n_val}", f"topk_spaced_n{n_val}"):
            if rid not in blk["baselines"]:
                continue
            b = blk["baselines"][rid]
            c = b["categories"]
            h_str = "0.00%" if rid == "q_frame_n1" else "100.00%"
            lines.append(
                f"| `{rid}` | {_fmt_pct(c['GLOBAL']['accuracy'])} | {_fmt_pct(c['top3_subtotal']['accuracy'])} | "
                f"{_fmt_pct(c.get('navigation', {}).get('accuracy'))} | {_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | "
                f"{_fmt_pct(c.get('information reading', {}).get('accuracy'))} | {h_str} | "
                f"{_fmt_s(b['mean_total_latency_s'])} | — | — | — |"
            )
        for pair, vr in blk["videorouter"].items():
            c = vr["categories"]
            lines.append(
                f"| `VideoRouter ({pair})` | {_fmt_pct(c['GLOBAL']['accuracy'])} | {_fmt_pct(c['top3_subtotal']['accuracy'])} | "
                f"{_fmt_pct(c.get('navigation', {}).get('accuracy'))} | {_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | "
                f"{_fmt_pct(c.get('information reading', {}).get('accuracy'))} | {_fmt_pct(vr['history_rate'])} | "
                f"{_fmt_s(vr['latency']['mean_total_latency_s'])} | {_fmt_mc(vr['mcnemar_vs_qframe'])} | "
                f"{_fmt_mc(vr['mcnemar_vs_uniform'])} | {_fmt_mc(vr['mcnemar_vs_hist'])} |"
            )
        for pair, qf in blk["qform_cv"].items():
            c = qf["categories"]
            lines.append(
                f"| `QuestionForm CV5 ({pair})` | {_fmt_pct(c['GLOBAL']['accuracy'])} | {_fmt_pct(c['top3_subtotal']['accuracy'])} | "
                f"{_fmt_pct(c.get('navigation', {}).get('accuracy'))} | {_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | "
                f"{_fmt_pct(c.get('information reading', {}).get('accuracy'))} | {_fmt_pct(qf['history_rate'])} | "
                f"{_fmt_s(qf['mean_total_latency_s'])} | {_fmt_mc(qf['mcnemar_vs_qframe'])} | "
                f"{_fmt_mc(qf['mcnemar_vs_uniform'])} | {_fmt_mc(qf['mcnemar_vs_hist'])} |"
            )

    lines.extend([
        "",
        "## 4. Transparent End-to-End Latency (`q_frame + hist + verifier`, mean over aligned questions)",
        "",
        "| Pair | q_frame | hist | verifier (2 passes) | decode (CPU) | Total deployment |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for n_val in BUDGETS:
        for pair, vr in metrics["blocks"][f"N={n_val}"]["videorouter"].items():
            lat = vr["latency"]
            lines.append(
                f"| `{pair}` | {_fmt_s(lat['mean_qframe_latency_s'])} | {_fmt_s(lat['mean_hist_latency_s'])} | "
                f"{_fmt_s(lat['mean_verifier_latency_s'])} | {_fmt_s(lat['mean_decode_latency_s'])} | "
                f"{_fmt_s(lat['mean_total_latency_s'])} |"
            )

    lines.extend([
        "",
        "## 5. Discriminant Cases (`qf_only` vs `mf_only`)",
        "",
        "| Method | n_disc (qf/mf) | Oracle | Disc. Acc | Frame tQ | History | F1 (HIST) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        for pair, vr in blk["videorouter"].items():
            ds = vr["discriminant"]
            lines.append(
                f"| `VideoRouter ({pair})` | {ds['n_discriminant']} ({ds['n_qf_only']}/{ds['n_mf_only']}) | "
                f"{_fmt_pct(ds['oracle_acc'])} | {_fmt_pct(ds['discriminant_accuracy'])} | "
                f"{ds['tn']}/{ds['n_qf_only']} | {ds['tp']}/{ds['n_mf_only']} | {_fmt_pct(ds['history_f1'])} |"
            )
            qd = blk["qform_cv"][pair]["discriminant"]
            lines.append(
                f"| `QuestionForm CV5 ({pair})` | {qd['n_discriminant']} ({qd['n_qf_only']}/{qd['n_mf_only']}) | "
                f"{_fmt_pct(qd['oracle_acc'])} | {_fmt_pct(qd['discriminant_accuracy'])} | "
                f"{qd['tn']}/{qd['n_qf_only']} | {qd['tp']}/{qd['n_mf_only']} | {_fmt_pct(qd['history_f1'])} |"
            )

    lines.extend([
        "",
        "## 6. Per-Category Accuracy Breakdown (6 EgoBlind Categories)",
        "",
        "| Method | " + " | ".join(CAT_SHORT.get(c, c) for c in CATEGORIES) + " |",
        "|---|" + "|".join(["---:"] * len(CATEGORIES)) + "|",
    ])
    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        for pair, vr in blk["videorouter"].items():
            vals = [_fmt_pct(vr["categories"].get(cat, {}).get("accuracy")) for cat in CATEGORIES]
            lines.append(f"| `VideoRouter ({pair})` | " + " | ".join(vals) + " |")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def _vr_decisions_at_threshold(
    vr_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    threshold: float,
) -> dict[tuple[str, str, str], bool]:
    """Return HISTORY flags at `threshold`; skipped identical rows always stay RECENT."""
    return {
        k: (not bool(vr_recs[k].get("skipped_identical", False)))
        and (float(vr_recs[k]["p_history"]) >= float(threshold))
        for k in keys
    }


def _pair_budget_and_branch(pair: str) -> tuple[int, str]:
    branch, n_str = pair.rsplit("_n", 1)
    return int(n_str), branch


def sweep_videorouter_thresholds(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    vr_runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
) -> dict[str, Any]:
    """Sweep `p_history` thresholds (0.05..0.95) for each loaded VideoRouter pair."""
    qf_recs = runs["q_frame_n1"]
    qframe_acc = _safe_div(sum(int(bool(qf_recs[k]["judge_ok"])) for k in keys), len(keys))
    out: dict[str, Any] = {}

    for pair in PAIR_KEYS:
        if pair not in vr_runs or pair not in runs:
            continue
        budget, branch = _pair_budget_and_branch(pair)
        uni_rid = f"uniform_n{budget}"
        mf_recs = runs[pair]
        vr_recs = vr_runs[pair]

        points: list[dict[str, Any]] = []
        for thr in thresholds:
            t_val = float(thr)
            decs = _vr_decisions_at_threshold(vr_recs, keys, t_val)
            routed = {k: (mf_recs[k] if decs[k] else qf_recs[k]) for k in keys}
            n_hist = sum(int(v) for v in decs.values())
            disc = _discriminant_from_decisions(qf_recs, mf_recs, decs, keys)
            points.append({
                "threshold": t_val,
                "global_accuracy": _safe_div(sum(int(bool(routed[k]["judge_ok"])) for k in keys), len(keys)),
                "discriminant_accuracy": disc["discriminant_accuracy"],
                "discriminant": disc,
                "history_rate": _safe_div(n_hist, len(keys)),
                "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
                "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
                "mcnemar_vs_hist": _paired_mcnemar(mf_recs, routed, keys),
            })

        default_pt = min(points, key=lambda p: abs(p["threshold"] - 0.5))
        best_pt = max(
            points,
            key=lambda p: (p["global_accuracy"], p["discriminant_accuracy"], -abs(p["threshold"] - 0.5)),
        )
        out[pair] = {
            "pair": pair,
            "budget": budget,
            "branch": branch,
            "qframe_acc": qframe_acc,
            "oracle_acc": points[0]["discriminant"]["oracle_acc"],
            "default_050": default_pt,
            "best_posthoc": {**best_pt, "label": "post-hoc"},
            "points": points,
        }
    return out


def eval_cv5_threshold(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    vr_runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Leak-free stratified 5-fold CV picking the best threshold on 4 train folds only."""
    qf_recs = runs["q_frame_n1"]
    strata = [qf_recs[k]["category"] for k in keys]
    folds = make_stratified_folds(keys, strata, n_splits=n_splits, seed=seed)
    out: dict[str, Any] = {}

    for pair in PAIR_KEYS:
        if pair not in vr_runs or pair not in runs:
            continue
        budget, branch = _pair_budget_and_branch(pair)
        uni_rid = f"uniform_n{budget}"
        mf_recs = runs[pair]
        vr_recs = vr_runs[pair]

        oof_hist: dict[tuple[str, str, str], bool] = {}
        fold_thresholds: list[float] = []
        for f_idx in range(n_splits):
            val_keys = folds[f_idx]
            train_keys = [k for j, fld in enumerate(folds) if j != f_idx for k in fld]

            best_thr = 0.5
            best_score = (-1.0, -999.0)
            for thr in thresholds:
                t_val = float(thr)
                tr_decs = _vr_decisions_at_threshold(vr_recs, train_keys, t_val)
                tr_acc = _safe_div(
                    sum(int(bool((mf_recs[k] if tr_decs[k] else qf_recs[k])["judge_ok"])) for k in train_keys),
                    len(train_keys),
                )
                score = (tr_acc, -abs(t_val - 0.5))
                if score > best_score:
                    best_score = score
                    best_thr = t_val

            fold_thresholds.append(best_thr)
            val_decs = _vr_decisions_at_threshold(vr_recs, val_keys, best_thr)
            oof_hist.update(val_decs)

        routed = {k: (mf_recs[k] if oof_hist[k] else qf_recs[k]) for k in keys}
        disc = _discriminant_from_decisions(qf_recs, mf_recs, oof_hist, keys)
        out[pair] = {
            "pair": pair,
            "budget": budget,
            "branch": branch,
            "n_splits": int(n_splits),
            "seed": int(seed),
            "global_accuracy": _safe_div(sum(int(bool(routed[k]["judge_ok"])) for k in keys), len(keys)),
            "discriminant_accuracy": disc["discriminant_accuracy"],
            "discriminant": disc,
            "mean_threshold": float(np.mean(fold_thresholds)),
            "fold_thresholds": fold_thresholds,
            "history_rate": _safe_div(sum(int(v) for v in oof_hist.values()), len(keys)),
            "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
            "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
            "mcnemar_vs_hist": _paired_mcnemar(mf_recs, routed, keys),
        }
    return out


def inspect_question_form_rules(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Return fold-by-fold Question-Form Router choices ('Frame tQ' vs 'History') per pair."""
    out: dict[str, Any] = {}
    for pair in PAIR_KEYS:
        if pair not in runs:
            continue
        budget, branch = _pair_budget_and_branch(pair)
        res = evaluate_question_form_router_cv(runs, keys, budget=budget, branch=branch, n_splits=n_splits, seed=seed)
        buckets: dict[str, dict[str, Any]] = {}
        for cls in QUESTION_FORM_CLASSES:
            display = QFORM_DISPLAY_NAMES[cls]
            info = res["by_form"].get(cls, {"n": 0, "qf_wins": 0, "hist_wins": 0, "oof_history_rate": 0.0})
            fold_choices = [
                "History" if fp[cls] == "HISTORY" else "Frame tQ"
                for fp in res["fold_policies"]
            ]
            n_hist_f = sum(1 for c in fold_choices if c == "History")
            maj = "History" if n_hist_f >= (n_splits - n_hist_f) else "Frame tQ"
            buckets[display] = {
                "n": int(info["n"]),
                "qf_wins": int(info["qf_wins"]),
                "hist_wins": int(info["hist_wins"]),
                "fold_choices": fold_choices,
                "majority_choice": maj,
                "agreement": f"{max(n_hist_f, n_splits - n_hist_f)}/{n_splits}",
            }
        out[pair] = {
            "pair": pair,
            "global_accuracy": res["categories"]["GLOBAL"]["accuracy"],
            "discriminant_accuracy": res["discriminant"]["discriminant_accuracy"],
            "buckets": buckets,
        }
    return out


def _fmt_p(mc: dict[str, Any] | None) -> str:
    return f"p={mc['p_value']:.4g}" if mc else "n/a"


def format_threshold_summary_md(sweep_res: dict[str, Any], cv5_res: dict[str, Any]) -> str:
    """Markdown table comparing Default (0.50), 5-Fold CV (unbiased), and Best (post-hoc)."""
    lines = [
        "### VideoRouter Threshold Sweep: Default (0.50) vs 5-Fold CV (Unbiased) vs Best (Post-Hoc)",
        "",
        "| Pair | Setting | Threshold | Global Acc | Disc. Acc | % History | vs q_frame | vs uniform |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in PAIR_KEYS:
        if pair not in sweep_res:
            continue
        sw = sweep_res[pair]
        rows = [
            ("Default (0.50)", f"{sw['default_050']['threshold']:.2f}", sw["default_050"]),
            ("5-Fold CV (unbiased)", f"{cv5_res[pair]['mean_threshold']:.2f} (mean)", cv5_res[pair]),
            ("Best (post-hoc)", f"{sw['best_posthoc']['threshold']:.2f}", sw["best_posthoc"]),
        ]
        for label, thr_s, r in rows:
            lines.append(
                f"| `{pair}` | {label} | {thr_s} | {_fmt_pct(r['global_accuracy'])} | "
                f"{_fmt_pct(r['discriminant_accuracy'])} | {_fmt_pct(r['history_rate'])} | "
                f"{_fmt_p(r['mcnemar_vs_qframe'])} | {_fmt_p(r['mcnemar_vs_uniform'])} |"
            )
    return "\n".join(lines)


def format_question_form_rules_md(rules_res: dict[str, Any]) -> str:
    """Markdown tables showing per-bucket Question-Form routing rules across all 5 folds."""
    lines = ["### Question-Form Router — Fold-by-Fold Learned Rules (5-Fold CV, 0 GPU)"]
    for pair in PAIR_KEYS:
        if pair not in rules_res:
            continue
        pr = rules_res[pair]
        lines.extend([
            "",
            f"**{pair}** — OOF Global: {_fmt_pct(pr['global_accuracy'])} | Disc.: {_fmt_pct(pr['discriminant_accuracy'])}",
            "",
            "| Form | N | F1 | F2 | F3 | F4 | F5 | Majority (Agreement) |",
            "|---|---:|---|---|---|---|---|---|",
        ])
        for disp, b in pr["buckets"].items():
            fc = b["fold_choices"]
            lines.append(
                f"| {disp} | {b['n']} | {fc[0]} | {fc[1]} | {fc[2]} | {fc[3]} | {fc[4]} | "
                f"{b['majority_choice']} ({b['agreement']}) |"
            )
    return "\n".join(lines)


def plot_videorouter_threshold_sweeps(
    sweep_res: dict[str, Any],
    cv5_res: dict[str, Any],
    images_dir: Path | None = None,
    drive_images_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate Figures 4 & 5 (300 dpi, white bg, zero underscores) and copy to Drive if requested."""
    _apply_report_style()
    img_dir = Path(images_dir) if images_dir is not None else DEFAULT_IMAGES_DIR
    img_dir.mkdir(parents=True, exist_ok=True)
    branch_styles = {
        "hybrid": (METHOD_COLORS["videorouter"], "-", "o"),
        "topk_spaced": ("#D55E00", "--", "s"),
    }

    paths: dict[str, Path] = {}
    specs = (
        ("threshold_global", "global_accuracy", "Global Accuracy (%)", "VideoRouter Threshold Sweep on Global Accuracy (N=8 and N=16)"),
        ("threshold_discriminant", "discriminant_accuracy", "Discriminant Accuracy (%)", "VideoRouter Threshold Sweep on Discriminant Cases (N=8 and N=16)"),
    )

    for key, metric_field, ylabel, suptitle in specs:
        out_path = img_dir / SWEEP_FIGURE_FILES[key]
        fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), sharey=(key == "threshold_discriminant"))
        fig.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.25, wspace=0.14)

        for i, (ax, n_val) in enumerate(zip(axes, BUDGETS)):
            all_ys: list[float] = []
            qframe_acc: float | None = None
            oracle_max = 0.0

            for br in BRANCHES:
                pair = f"{br}_n{n_val}"
                if pair not in sweep_res:
                    continue
                sw = sweep_res[pair]
                cv = cv5_res[pair]
                qframe_acc = sw["qframe_acc"]
                oracle_max = max(oracle_max, sw["oracle_acc"])
                clr, ls, mk = branch_styles[br]
                xs = [p["threshold"] for p in sw["points"]]
                ys = [100.0 * p[metric_field] for p in sw["points"]]
                all_ys.extend(ys)
                lbl = f"{BRANCH_LABELS[(br, n_val)]} — 5-Fold CV: {_pct(cv[metric_field], 1)} (thr {cv['mean_threshold']:.2f})"
                ax.plot(xs, ys, color=clr, ls=ls, marker=mk, ms=4.2, lw=2.0, label=lbl, zorder=4)

                # Highlight default 0.50 threshold.
                d_pt = sw["default_050"]
                ax.scatter([d_pt["threshold"]], [100.0 * d_pt[metric_field]], color=clr, marker="*", s=200, edgecolor="black", linewidth=0.8, zorder=6)

                # Annotate peak with explicit (post-hoc) warning.
                peak_pt = max(sw["points"], key=lambda p: (p[metric_field], -abs(p["threshold"] - 0.5)))
                px, py = peak_pt["threshold"], 100.0 * peak_pt[metric_field]
                dx = 0.04 if px < 0.72 else -0.04
                dy = 2.6 if br == "hybrid" else -3.8
                ax.annotate(
                    f"{py:.1f}% at {px:.2f} (post-hoc)",
                    xy=(px, py),
                    xytext=(float(np.clip(px + dx, 0.08, 0.92)), py + dy),
                    ha="left" if dx > 0 else "right",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=clr,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": clr, "alpha": 0.92},
                    arrowprops={"arrowstyle": "->", "color": clr, "lw": 1.0},
                    zorder=7,
                )

            if key == "threshold_global" and qframe_acc is not None:
                ax.axhline(100.0 * qframe_acc, color="#475569", ls="--", lw=1.3, label=f"Single Frame at tQ ({_pct(qframe_acc, 2)})")
                ax.axhline(100.0 * oracle_max, color="#1E8449", ls=":", lw=1.6, label=f"Oracle ({_pct(oracle_max, 2)})")
                lo = min(all_ys + [100.0 * qframe_acc]) - 6.0
                hi = max(all_ys + [100.0 * oracle_max]) + 6.5
                ax.set_ylim(max(0.0, lo), min(100.0, hi))
            else:
                ax.axhline(50.0, color="#4A5568", ls="--", lw=1.4, label="Chance (50%)")
                lo = min(all_ys + [50.0]) - 6.0
                hi = max(all_ys + [50.0]) + 7.5
                ax.set_ylim(max(0.0, lo), min(100.0, hi))

            ax.scatter([], [], color="white", marker="*", s=160, edgecolor="black", linewidth=0.9, label="Default threshold (0.50)")
            ax.set_xlim(0.02, 0.98)
            ax.set_xticks([0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95])
            ax.set_xlabel("Decision Threshold on P(History)")
            if i == 0:
                ax.set_ylabel(ylabel)
            ax.set_title(f"Budget N = {n_val}", fontweight="bold", pad=10)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, edgecolor="#CBD5E1", fontsize=8.4)

        fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.96)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths[key] = out_path

        if drive_images_dir is not None:
            drv_dir = Path(drive_images_dir)
            drv_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, drv_dir / out_path.name)

    return paths


def run_eval_videorouter(
    exp_dir: Path,
    vr_dir: Path,
    out_dir: Path,
    router_dir: Path | None = None,
    eval_csv: Path | None = None,
    images_dir: Path | None = None,
    drive_images_dir: Path | None = None,
) -> dict[str, Any]:
    """Run CPU evaluation, 5-fold question-form router, 4 clean PNGs, JSON, and Markdown report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(images_dir) if images_dir is not None else DEFAULT_IMAGES_DIR
    img_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_and_align_videorouter(
        exp_dir=exp_dir,
        vr_dir=vr_dir,
        router_dir=router_dir,
        eval_csv=eval_csv,
    )
    runs = loaded["runs"]
    vr_runs = loaded["vr_runs"]
    part21 = loaded["part21"]
    keys = loaded["common_keys"]

    blocks: dict[str, Any] = {}
    for n_val in BUDGETS:
        baselines = {
            rid: _baseline_stats(runs, rid, keys, budget=n_val)
            for rid in ("q_frame_n1", f"uniform_n{n_val}", f"hybrid_n{n_val}", f"topk_spaced_n{n_val}")
            if rid in runs
        }
        vr_block: dict[str, Any] = {}
        qf_block: dict[str, Any] = {}
        p21_block: dict[str, dict[str, Any]] = {m: {} for m in part21}
        for br in BRANCHES:
            pair = f"{br}_n{n_val}"
            if pair not in vr_runs or pair not in runs:
                continue
            vr_block[pair] = evaluate_videorouter_pair(runs, vr_runs[pair], keys, budget=n_val, branch=br)
            qf_block[pair] = evaluate_question_form_router_cv(runs, keys, budget=n_val, branch=br)
            for m, rrecs in part21.items():
                p21_block[m][pair] = _evaluate_part21_mode(runs, rrecs, keys, budget=n_val, branch=br)
        blocks[f"N={n_val}"] = {
            "baselines": baselines,
            "videorouter": vr_block,
            "qform_cv": qf_block,
            "part21": p21_block,
        }

    metrics = _clean_json({"alignment": loaded["alignment"], "blocks": blocks})
    fig_paths = {
        "discriminants_n8": _plot_discriminant_figure(metrics, 8, img_dir / FIGURE_FILES["discriminants_n8"]),
        "discriminants_n16": _plot_discriminant_figure(metrics, 16, img_dir / FIGURE_FILES["discriminants_n16"]),
        "accuracy_overview": _plot_accuracy_overview(metrics, img_dir / FIGURE_FILES["accuracy_overview"]),
        "category_breakdown": _plot_category_breakdown(metrics, img_dir / FIGURE_FILES["category_breakdown"]),
    }
    metrics["figures"] = {k: str(p) for k, p in fig_paths.items()}

    if drive_images_dir is not None:
        drv_dir = Path(drive_images_dir)
        drv_dir.mkdir(parents=True, exist_ok=True)
        copied: dict[str, str] = {}
        for k, src in fig_paths.items():
            dst = drv_dir / src.name
            shutil.copy2(src, dst)
            copied[k] = str(dst)
        metrics["drive_figures"] = copied

    (out_dir / "part22_videorouter_metrics.json").write_text(
        json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report_md(metrics, out_dir / "part22_videorouter_report.md")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Part 2.2 CPU-only VideoRouter & question-form CV evaluation.")
    parser.add_argument("--exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--vr_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments/videorouter"))
    parser.add_argument("--router_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments/router"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/outputs/part22_videorouter"))
    parser.add_argument("--eval_csv", type=Path, default=Path("my_project/splits/eval_subset.csv"))
    parser.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--drive_images_dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if (args.eval_csv and args.eval_csv.is_file()) else (_ROOT / args.eval_csv if args.eval_csv else None)
    metrics = run_eval_videorouter(
        exp_dir=args.exp_dir,
        vr_dir=args.vr_dir,
        out_dir=args.out_dir,
        router_dir=args.router_dir,
        eval_csv=eval_csv,
        images_dir=args.images_dir,
        drive_images_dir=args.drive_images_dir,
    )
    print(f"[DONE] Part 2.2 VideoRouter aligned N={metrics['alignment']['n_aligned']} -> {args.out_dir}")
    print(f"       Report : {args.out_dir / 'part22_videorouter_report.md'}")
    print(f"       Metrics: {args.out_dir / 'part22_videorouter_metrics.json'}")
    for p in metrics["figures"].values():
        print(f"       Figure : {p}")
    for p in metrics.get("drive_figures", {}).values():
        print(f"       Drive  : {p}")


if __name__ == "__main__":
    main()
