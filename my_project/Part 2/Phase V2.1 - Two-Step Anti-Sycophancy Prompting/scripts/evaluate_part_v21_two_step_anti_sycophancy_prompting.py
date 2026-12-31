"""Phase V2.1 (0 GPU): smoke-test check, strict alignment, Critic audit, tables, and 4 figures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import (
    MAJOR_CATS,
    _clean_json,
    _paired_mcnemar,
    _safe_float,
    _subset_stats,
    load_eval_csv,
)
from my_project.src.eval_gemini import CATEGORIES, load_jsonl, normalize_category
from my_project.src.eval_videorouter import evaluate_question_form_router_cv
from my_project.src.vlm_runner import (
    DEFAULT_MAX_NEW_TOKENS,
    is_i_dont_know,
    is_refusal_answer,
    parse_two_step_response,
)

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.1 - Two-Step Anti-Sycophancy Prompting"
DEFAULT_OUTPUTS_DIR = PHASE_DIR / "outputs"
DEFAULT_IMAGES_DIR = PHASE_DIR / "images"
DEFAULT_DATA_DIR = PHASE_DIR / "data"

SMOKE_FORMAT_MIN = 0.90
SMOKE_REFUSAL_MAX = 0.25
MAX_NEW_TOKENS_2STEP = DEFAULT_MAX_NEW_TOKENS["anti_sycophancy_2step"]

DATA_FILES = {
    "accuracy_table": "Table - Part V2.1 Global and Per-Category Accuracy McNemar and Latency Comparison.csv",
    "metrics_json": "Metrics - Part V2.1 Full Aligned Evaluation and Critic Audit Breakdown.json",
    "common_failures_csv": "Table - Part V2.1 Rescued and Broken Cases Among 102 Common Failures.csv",
    "compliance_csv": "Table - Part V2.1 Refusal Rate and Two-Line Format Compliance Statistics.csv",
}
OUTPUT_FILES = {
    "smoke_report": "Smoke Test Output - Part V2.1 15-Question Format and Refusal Check.md",
    "critic_report": "Report - Part V2.1 Two-Step Anti-Sycophancy Prompting Critic Audit and Verdict.md",
    "qualitative_md": "Qualitative Comparison - Part V2.1 Rescued and Broken Common Failure Examples.md",
}
FIGURE_FILES = {
    "accuracy_comparison": "Figure 1 - Accuracy Comparison Baseline vs Two-Step Anti-Sycophancy Prompting on Q-Frame and Hybrid N8.png",
    "category_delta": "Figure 2 - Per-Category Accuracy Delta Baseline vs Two-Step Anti-Sycophancy Prompting.png",
    "rescued_broken": "Figure 3 - Rescued and Broken Breakdown on All Questions and 102 Common Failures.png",
    "diagnostics_latency": "Figure 4 - Refusal Rate Format Compliance and Inference Latency Overhead.png",
}

# Explicit report-ready display names (zero underscores, matching AGENTS.md).
METHOD_LABELS: dict[str, str] = {
    "q_frame_n1": "Single Frame at tQ (Q-Frame, N=1)",
    "hybrid_n8": "Hybrid 6+2 (N=8)",
    "uniform_n8": "Uniform Sampling (N=8)",
    "qform_cv5_hybrid_n8": "Question-Form Router (5-fold CV)\n+ Hybrid 6+2 (N=8)",
    "oracle_pair": "Oracle (perfect choice)\nQ-Frame vs Hybrid 6+2",
}
CAT_LABELS: dict[str, str] = {
    "GLOBAL": "Global",
    "top3_subtotal": "Top-3 Categories",
    "navigation": "Navigation",
    "safety warnings": "Safety Warnings",
    "information reading": "Information Reading",
    "other resources": "Other Resources",
    "tool use": "Tool Use",
    "social communication": "Social Communication",
}

# Sober Okabe-Ito inspired colorblind-friendly palette.
BASELINE_COLOR = "#64748B"
TWOSTEP_COLOR = "#0072B2"
REF_COLOR = "#94A3B8"
GOOD_COLOR = "#009E73"
BAD_COLOR = "#D55E00"
WARN_COLOR = "#E69F00"
NEUTRAL_COLOR = "#CBD5E1"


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
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.4,
    })


def _with_iter(filename: str, iteration_label: str) -> str:
    label = str(iteration_label or "").strip().replace("_", " ")
    if not label:
        return filename
    p = Path(filename)
    return f"{p.stem} ({label}){p.suffix}"


def _mirror_to_drive(paths: Sequence[Path], drive_dir: Path | None, subdir: str) -> list[Path]:
    if drive_dir is None:
        return []
    target_dir = Path(drive_dir) / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src in paths:
        if src.is_file():
            dst = target_dir / src.name
            shutil.copy2(src, dst)
            copied.append(dst)
    return copied


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def _pct(val: float | None, digits: int = 2) -> str:
    return f"{100.0 * val:.{digits}f}%" if val is not None else "n/a"


def _fmt_s(val: float | None) -> str:
    return f"{val:.3f}s" if val is not None else "n/a"


def _has_gt_refusal(gt_answers: Sequence[str]) -> bool:
    return any(is_refusal_answer(a) or is_i_dont_know(a) for a in gt_answers)


def _find_first(directory: Path, patterns: Sequence[str]) -> Path | None:
    for pat in patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return matches[0]
    return None


def _load_joined_run(
    eval_path: Path | None,
    raw_path: Path | None,
    eval_meta: dict[str, dict[str, Any]],
    strategy: str,
    n_frames: int,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Join judged JSONL (optional for smoke) with raw JSONL and CSV metadata."""
    raw_by_qid: dict[str, dict[str, Any]] = {}
    if raw_path is not None and raw_path.is_file():
        for idx, rec in enumerate(load_jsonl(raw_path)):
            qid = str(rec.get("question_id", "")).strip()
            if qid:
                raw_by_qid[qid] = {"pred_idx": idx, **rec}

    eval_rows = load_jsonl(eval_path) if (eval_path is not None and eval_path.is_file()) else []
    source_rows = eval_rows if eval_rows else list(raw_by_qid.values())
    records: dict[tuple[str, str, str], dict[str, Any]] = {}

    for idx, rec in enumerate(source_rows):
        qid = str(rec.get("question_id", "")).strip()
        if not qid:
            continue
        raw = raw_by_qid.get(qid, rec if not eval_rows else {})
        meta = eval_meta.get(qid, {})
        vid = str(
            raw.get("video_id")
            or rec.get("video_id")
            or rec.get("video_name")
            or meta.get("video_id")
            or ""
        ).strip()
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
        ] or list(raw.get("gt_answers", [])) or list(meta.get("gt_answers", []))

        pred_text = str(
            rec.get("pred")
            if (eval_rows and rec.get("pred") is not None)
            else raw.get("prediction", rec.get("prediction", rec.get("pred", "")))
        ).strip()
        raw_pred = str(raw.get("raw_prediction", pred_text)).strip()
        visual_check = str(raw.get("visual_check", "")).strip()
        fmt_ok = raw.get("format_ok")
        if fmt_ok is None and raw.get("prompt_mode") == "anti_sycophancy_2step":
            parsed = parse_two_step_response(raw_pred)
            fmt_ok = parsed["format_ok"]
            visual_check = visual_check or parsed["visual_check"]
            pred_text = parsed["prediction"] or pred_text
        is_ref = raw.get("is_refusal")
        if is_ref is None:
            is_ref = is_refusal_answer(pred_text)

        judge_pred = str(rec.get("judge_pred", "")).strip().lower() if eval_rows else ""
        judge_score = int(round(float(rec.get("judge_score", 0)))) if eval_rows else 0
        key = (qid, vid, q)
        records[key] = {
            "question_id": qid,
            "video_id": vid,
            "question": q,
            "category": cat,
            "t_q": float(t_q),
            "gt_answers": gt_answers,
            "gt_has_refusal": _has_gt_refusal(gt_answers),
            "pred": pred_text,
            "raw_prediction": raw_pred,
            "visual_check": visual_check,
            "format_ok": None if fmt_ok is None else bool(fmt_ok),
            "is_refusal": bool(is_ref),
            "is_idk": is_i_dont_know(pred_text),
            "judge_pred": judge_pred,
            "judge_ok": judge_pred == "yes",
            "judge_score": judge_score,
            "strategy": strategy,
            "n_frames": int(n_frames),
            "csv_idx": int(meta.get("csv_idx", idx)),
            "pred_idx": int(raw.get("pred_idx", idx)),
            "latency_s": _safe_float(raw.get("latency_s")),
            "ttft_s": _safe_float(raw.get("ttft_s")),
            "decode_s": _safe_float(raw.get("decode_s")),
            "n_gen_tokens": _safe_float(raw.get("n_gen_tokens")),
            "prompt_mode": str(raw.get("prompt_mode", rec.get("prompt_mode", "blind_aware"))),
            "selected_timestamps": raw.get("selected_timestamps"),
        }
    return records


def build_smoke_subset_csv(
    eval_csv: Path,
    baseline_exp_dir: Path | None,
    out_csv: Path,
    n: int = 15,
) -> Path:
    """Create a deterministic mixed 15-question smoke CSV (common failures, Safety, Nav/Info)."""
    with Path(eval_csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty eval CSV: {eval_csv}")
    fieldnames = list(rows[0].keys())
    by_qid = {str(r["question_id"]).strip(): r for r in rows if r.get("question_id")}

    qf_eval = _find_first(Path(baseline_exp_dir), ["*q_frame_n1_eval.jsonl"]) if (baseline_exp_dir and Path(baseline_exp_dir).is_dir()) else None
    hy_eval = _find_first(Path(baseline_exp_dir), ["*hybrid_n8_eval.jsonl"]) if (baseline_exp_dir and Path(baseline_exp_dir).is_dir()) else None

    picked: list[dict[str, str]] = []
    used: set[str] = set()

    def _take(qids: Sequence[str], limit: int) -> None:
        for qid in qids:
            if len(picked) >= n or limit <= 0:
                break
            if qid in used or qid not in by_qid:
                continue
            picked.append(by_qid[qid])
            used.add(qid)
            limit -= 1

    if qf_eval and hy_eval:
        qf_map = {str(r["question_id"]).strip(): r for r in load_jsonl(qf_eval)}
        hy_map = {str(r["question_id"]).strip(): r for r in load_jsonl(hy_eval)}
        common_qids = [str(r["question_id"]).strip() for r in rows if str(r["question_id"]).strip() in qf_map and str(r["question_id"]).strip() in hy_map]

        def _is_ok(m: dict[str, dict[str, Any]], qid: str) -> bool:
            return str(m[qid].get("judge_pred", "")).strip().lower() == "yes"

        def _gt_ref(qid: str) -> bool:
            r = by_qid[qid]
            return _has_gt_refusal([str(r.get(f"answer{i}", "")) for i in range(4)])

        # 5 known common failures (prioritize GT refusal + diverse categories).
        both_wrong = [q for q in common_qids if not _is_ok(qf_map, q) and not _is_ok(hy_map, q)]
        both_wrong.sort(key=lambda q: (not _gt_ref(q), normalize_category(by_qid[q].get("type", "")), q))
        cf_pick: list[str] = []
        seen_cats: set[str] = set()
        for q in both_wrong:
            cat = normalize_category(by_qid[q].get("type", ""))
            if cat not in seen_cats:
                cf_pick.append(q)
                seen_cats.add(cat)
        cf_pick.extend(q for q in both_wrong if q not in cf_pick)
        _take(cf_pick, 5)

        # 5 Safety Warnings (prioritize baseline-correct to catch over-refusal).
        safety = [q for q in common_qids if q not in used and normalize_category(by_qid[q].get("type", "")) == "safety warnings"]
        safety.sort(key=lambda q: (not (_is_ok(qf_map, q) and _is_ok(hy_map, q)), not _is_ok(qf_map, q), q))
        _take(safety, 5)

        # 4 Navigation + 1 Information Reading (prioritize baseline-correct).
        nav = [q for q in common_qids if q not in used and normalize_category(by_qid[q].get("type", "")) == "navigation"]
        nav.sort(key=lambda q: (not (_is_ok(qf_map, q) and _is_ok(hy_map, q)), not _is_ok(hy_map, q), q))
        _take(nav, 4)

        info = [q for q in common_qids if q not in used and normalize_category(by_qid[q].get("type", "")) == "information reading"]
        info.sort(key=lambda q: (not (_is_ok(qf_map, q) and _is_ok(hy_map, q)), q))
        _take(info, 1)
    else:
        for cat, quota in (("safety warnings", 5), ("navigation", 7), ("information reading", 3)):
            cands = [str(r["question_id"]).strip() for r in rows if normalize_category(r.get("type", "")) == cat]
            _take(cands, quota)

    # Top up deterministically if any bucket was short.
    _take([str(r["question_id"]).strip() for r in rows], n - len(picked))

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(picked)
    return out_csv


def _summarize_format_and_refusal(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    fmt_flags = [r["format_ok"] for r in recs if r["format_ok"] is not None]
    n_fmt_ok = sum(1 for x in fmt_flags if x)
    n_missing_vc = sum(1 for r in recs if not r["visual_check"])
    n_missing_ans = sum(1 for r in recs if not parse_two_step_response(r["raw_prediction"])["prediction"] or (r["prompt_mode"] == "anti_sycophancy_2step" and "answer:" not in r["raw_prediction"].lower()))
    n_trunc = sum(1 for r in recs if r["n_gen_tokens"] is not None and r["n_gen_tokens"] >= MAX_NEW_TOKENS_2STEP - 1)
    n_ref = sum(1 for r in recs if r["is_refusal"])
    n_idk = sum(1 for r in recs if r["is_idk"])

    gt_unans = [r for r in recs if r["gt_has_refusal"]]
    gt_ans = [r for r in recs if not r["gt_has_refusal"]]
    ref_on_unans = sum(1 for r in gt_unans if r["is_refusal"])
    ref_on_ans = sum(1 for r in gt_ans if r["is_refusal"])

    lats = [float(r["latency_s"]) for r in recs if r["latency_s"] is not None]
    ttfts = [float(r["ttft_s"]) for r in recs if r["ttft_s"] is not None]
    decs = [float(r["decode_s"]) for r in recs if r["decode_s"] is not None]
    toks = [float(r["n_gen_tokens"]) for r in recs if r["n_gen_tokens"] is not None]
    words = [len(r["pred"].split()) for r in recs]
    raw_words = [len(r["raw_prediction"].split()) for r in recs]

    return {
        "n": n,
        "n_format_checked": len(fmt_flags),
        "n_format_ok": n_fmt_ok,
        "format_ok_rate": _safe_div(n_fmt_ok, len(fmt_flags)) if fmt_flags else None,
        "n_missing_visual_check": n_missing_vc,
        "n_missing_answer_label": n_missing_ans,
        "n_truncated_96tok": n_trunc,
        "truncated_rate": _safe_div(n_trunc, n),
        "n_refusal": n_ref,
        "refusal_rate": _safe_div(n_ref, n),
        "n_i_dont_know": n_idk,
        "i_dont_know_rate": _safe_div(n_idk, n),
        "n_gt_unanswerable": len(gt_unans),
        "n_refusal_on_gt_unanswerable": ref_on_unans,
        "refusal_recall_on_gt_unanswerable": _safe_div(ref_on_unans, len(gt_unans)) if gt_unans else None,
        "n_gt_answerable": len(gt_ans),
        "n_refusal_on_gt_answerable": ref_on_ans,
        "over_refusal_rate_on_gt_answerable": _safe_div(ref_on_ans, len(gt_ans)) if gt_ans else None,
        "refusal_precision": _safe_div(ref_on_unans, n_ref) if n_ref else None,
        "mean_latency_s": float(np.mean(lats)) if lats else None,
        "median_latency_s": float(np.median(lats)) if lats else None,
        "p90_latency_s": float(np.percentile(lats, 90)) if lats else None,
        "mean_ttft_s": float(np.mean(ttfts)) if ttfts else None,
        "mean_decode_s": float(np.mean(decs)) if decs else None,
        "mean_gen_tokens": float(np.mean(toks)) if toks else None,
        "mean_answer_words": float(np.mean(words)) if words else None,
        "mean_raw_words": float(np.mean(raw_words)) if raw_words else None,
    }


def generate_smoke_report(
    smoke_dir: Path,
    eval_csv: Path,
    baseline_exp_dir: Path | None,
    out_md: Path,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate the 15-question smoke-test audit Markdown and check format/refusal gates."""
    eval_meta = load_eval_csv(eval_csv) if eval_csv.is_file() else {}
    smoke_dir = Path(smoke_dir)
    specs = (
        ("q_frame_n1", "q_frame", 1, ["*q_frame_n1*.jsonl"]),
        ("hybrid_n8", "hybrid", 8, ["*hybrid_n8*.jsonl"]),
    )

    loaded: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for rid, strat, nf, pats in specs:
        p = _find_first(smoke_dir, [pat for pat in pats])
        if p is not None and not p.name.endswith("_eval.jsonl"):
            loaded[rid] = _load_joined_run(None, p, eval_meta, strat, nf)

    if not loaded:
        raise FileNotFoundError(f"No smoke JSONL files found in {smoke_dir}")

    base_verdicts: dict[str, dict[str, str]] = {}
    if baseline_exp_dir and Path(baseline_exp_dir).is_dir():
        for rid in ("q_frame_n1", "hybrid_n8"):
            ep = _find_first(Path(baseline_exp_dir), [f"*{rid}_eval.jsonl"])
            if ep is not None:
                base_verdicts[rid] = {
                    str(r["question_id"]).strip(): str(r.get("judge_pred", "")).strip().lower()
                    for r in load_jsonl(ep)
                }

    summaries: dict[str, dict[str, Any]] = {}
    gate_pass = True
    lines = [
        "# Smoke Test Output — Part V2.1: 15-Question Format and Refusal Check",
        "",
        f"Gates: `format_ok >= {100.0 * SMOKE_FORMAT_MIN:.0f}%` and `is_refusal <= {100.0 * SMOKE_REFUSAL_MAX:.0f}%`.",
        "",
        "## Summary Metrics",
        "",
        "| Run | N | Format OK | Missing Answer | Truncated (96 tok) | Refusal (`is_refusal`) | Explicit `I don't know` | Mean Latency | TTFT | Decode | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rid, recs in loaded.items():
        st = _summarize_format_and_refusal(list(recs.values()))
        summaries[rid] = st
        fmt_ok = st["format_ok_rate"] is not None and st["format_ok_rate"] >= SMOKE_FORMAT_MIN
        ref_ok = st["refusal_rate"] <= SMOKE_REFUSAL_MAX
        run_pass = fmt_ok and ref_ok
        gate_pass = gate_pass and run_pass
        lines.append(
            f"| {METHOD_LABELS[rid]} | {st['n']} | {_pct(st['format_ok_rate'], 1)} | "
            f"{st['n_missing_answer_label']} | {st['n_truncated_96tok']} | {_pct(st['refusal_rate'], 1)} | "
            f"{_pct(st['i_dont_know_rate'], 1)} | {_fmt_s(st['mean_latency_s'])} | "
            f"{_fmt_s(st['mean_ttft_s'])} | {_fmt_s(st['mean_decode_s'])} | "
            f"{'PASS' if run_pass else 'REFINE REQUIRED'} |"
        )

    lines.extend([
        "",
        f"**Overall Smoke Gate: {'PASS — Ready for full 344-question runs' if gate_pass else 'FAIL — Refine prompt once BEFORE running 344 questions'}**",
        "",
    ])

    for rid, recs in loaded.items():
        lines.extend([f"## Detailed Outputs — {METHOD_LABELS[rid]}", ""])
        for r in sorted(recs.values(), key=lambda x: x["pred_idx"]):
            qid = r["question_id"]
            b_v = base_verdicts.get(rid, {}).get(qid, "n/a")
            gt_s = " | ".join(r["gt_answers"][:2]) or "N/A"
            lines.extend([
                f"### `{qid}` ({r['category']}, tQ={r['t_q']:.2f}s, base={b_v}, format_ok={r['format_ok']}, refusal={r['is_refusal']})",
                f"- **Question**: {r['question']}",
                f"- **GT**: {gt_s}",
                f"- **Visual check**: {r['visual_check'] or '(missing)'}",
                f"- **Answer**: {r['pred']}",
                "",
            ])

    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _mirror_to_drive([out_md], drive_dir, "outputs")
    return {"gate_pass": gate_pass, "summaries": summaries, "report_path": str(out_md)}


def _category_stats_map(recs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {
        "GLOBAL": _subset_stats(recs),
        "top3_subtotal": _subset_stats([r for r in recs if r["category"] in MAJOR_CATS]),
    }
    for cat in CATEGORIES:
        sub = [r for r in recs if r["category"] == cat]
        if sub:
            out[cat] = _subset_stats(sub)
    return out


def _analyze_common_failures_and_transitions(
    base_qf: dict[tuple[str, str, str], dict[str, Any]],
    base_hy: dict[tuple[str, str, str], dict[str, Any]],
    v21_qf: dict[tuple[str, str, str], dict[str, Any]],
    v21_hy: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Track rescued/broken transitions across all 4 baseline buckets, highlighting the 102 common failures."""
    cf_keys = [k for k in keys if not base_qf[k]["judge_ok"] and not base_hy[k]["judge_ok"]]
    both_ok_keys = [k for k in keys if base_qf[k]["judge_ok"] and base_hy[k]["judge_ok"]]
    qf_only_keys = [k for k in keys if base_qf[k]["judge_ok"] and not base_hy[k]["judge_ok"]]
    hy_only_keys = [k for k in keys if not base_qf[k]["judge_ok"] and base_hy[k]["judge_ok"]]

    rescued_qf = [k for k in cf_keys if v21_qf[k]["judge_ok"]]
    rescued_hy = [k for k in cf_keys if v21_hy[k]["judge_ok"]]
    rescued_either = [k for k in cf_keys if v21_qf[k]["judge_ok"] or v21_hy[k]["judge_ok"]]
    rescued_both = [k for k in cf_keys if v21_qf[k]["judge_ok"] and v21_hy[k]["judge_ok"]]
    still_failed = [k for k in cf_keys if not v21_qf[k]["judge_ok"] and not v21_hy[k]["judge_ok"]]

    # Broken cases on baseline-correct questions (diagnostic for over-refusal).
    broken_qf = [k for k in keys if base_qf[k]["judge_ok"] and not v21_qf[k]["judge_ok"]]
    broken_hy = [k for k in keys if base_hy[k]["judge_ok"] and not v21_hy[k]["judge_ok"]]
    broken_qf_ref = sum(1 for k in broken_qf if v21_qf[k]["is_refusal"])
    broken_hy_ref = sum(1 for k in broken_hy if v21_hy[k]["is_refusal"])

    cat_rows: dict[str, dict[str, int]] = {}
    for cat in CATEGORIES:
        sub = [k for k in cf_keys if base_qf[k]["category"] == cat]
        if sub:
            cat_rows[cat] = {
                "n_common_fail": len(sub),
                "rescued_qframe": sum(1 for k in sub if v21_qf[k]["judge_ok"]),
                "rescued_hybrid": sum(1 for k in sub if v21_hy[k]["judge_ok"]),
                "rescued_either": sum(1 for k in sub if v21_qf[k]["judge_ok"] or v21_hy[k]["judge_ok"]),
                "rescued_both": sum(1 for k in sub if v21_qf[k]["judge_ok"] and v21_hy[k]["judge_ok"]),
            }

    detail_rows: list[dict[str, Any]] = []
    for k in cf_keys:
        rq, rh = v21_qf[k], v21_hy[k]
        bq, bh = base_qf[k], base_hy[k]
        if rq["judge_ok"] and rh["judge_ok"]:
            status = "Rescued by both"
        elif rq["judge_ok"]:
            status = "Rescued by Q-Frame only"
        elif rh["judge_ok"]:
            status = "Rescued by Hybrid 6+2 only"
        else:
            status = "Still failed by both"
        detail_rows.append({
            "question_id": bq["question_id"],
            "video_id": bq["video_id"],
            "category": bq["category"],
            "t_q": round(bq["t_q"], 2),
            "question": bq["question"],
            "gt_answers": " | ".join(bq["gt_answers"]),
            "gt_has_refusal": bq["gt_has_refusal"],
            "baseline_qframe_pred": bq["pred"],
            "baseline_hybrid_pred": bh["pred"],
            "twostep_qframe_visual_check": rq["visual_check"],
            "twostep_qframe_answer": rq["pred"],
            "twostep_qframe_ok": rq["judge_ok"],
            "twostep_qframe_refusal": rq["is_refusal"],
            "twostep_qframe_format_ok": rq["format_ok"],
            "twostep_hybrid_visual_check": rh["visual_check"],
            "twostep_hybrid_answer": rh["pred"],
            "twostep_hybrid_ok": rh["judge_ok"],
            "twostep_hybrid_refusal": rh["is_refusal"],
            "twostep_hybrid_format_ok": rh["format_ok"],
            "status": status,
        })

    # Add broken baseline-correct rows (so CSV covers rescued AND broken).
    for k in sorted(set(broken_qf) | set(broken_hy)):
        rq, rh = v21_qf[k], v21_hy[k]
        bq, bh = base_qf[k], base_hy[k]
        is_bq_brk = k in broken_qf
        is_bh_brk = k in broken_hy
        if is_bq_brk and is_bh_brk:
            status = "Broken on both"
        elif is_bq_brk:
            status = "Broken on Q-Frame"
        else:
            status = "Broken on Hybrid 6+2"
        detail_rows.append({
            "question_id": bq["question_id"],
            "video_id": bq["video_id"],
            "category": bq["category"],
            "t_q": round(bq["t_q"], 2),
            "question": bq["question"],
            "gt_answers": " | ".join(bq["gt_answers"]),
            "gt_has_refusal": bq["gt_has_refusal"],
            "baseline_qframe_pred": bq["pred"],
            "baseline_hybrid_pred": bh["pred"],
            "twostep_qframe_visual_check": rq["visual_check"],
            "twostep_qframe_answer": rq["pred"],
            "twostep_qframe_ok": rq["judge_ok"],
            "twostep_qframe_refusal": rq["is_refusal"],
            "twostep_qframe_format_ok": rq["format_ok"],
            "twostep_hybrid_visual_check": rh["visual_check"],
            "twostep_hybrid_answer": rh["pred"],
            "twostep_hybrid_ok": rh["judge_ok"],
            "twostep_hybrid_refusal": rh["is_refusal"],
            "twostep_hybrid_format_ok": rh["format_ok"],
            "status": status,
        })

    summary = {
        "n_common_failures": len(cf_keys),
        "n_both_ok_baseline": len(both_ok_keys),
        "n_qf_only_baseline": len(qf_only_keys),
        "n_hybrid_only_baseline": len(hy_only_keys),
        "rescued_qframe": len(rescued_qf),
        "rescued_hybrid": len(rescued_hy),
        "rescued_either": len(rescued_either),
        "rescued_both": len(rescued_both),
        "still_failed_both": len(still_failed),
        "broken_qframe_total": len(broken_qf),
        "broken_qframe_due_to_refusal": broken_qf_ref,
        "broken_hybrid_total": len(broken_hy),
        "broken_hybrid_due_to_refusal": broken_hy_ref,
        "broken_qframe_by_bucket": {
            "both_ok": sum(1 for k in both_ok_keys if not v21_qf[k]["judge_ok"]),
            "qf_only": sum(1 for k in qf_only_keys if not v21_qf[k]["judge_ok"]),
        },
        "broken_hybrid_by_bucket": {
            "both_ok": sum(1 for k in both_ok_keys if not v21_hy[k]["judge_ok"]),
            "hybrid_only": sum(1 for k in hy_only_keys if not v21_hy[k]["judge_ok"]),
        },
        "by_category": cat_rows,
    }
    return summary, detail_rows


def _compute_verdict(metrics: dict[str, Any], iteration_label: str) -> dict[str, Any]:
    """Compute objective, falsifiable GO / REFINE / NO-GO verdict for Phase V2.1."""
    b_qf = metrics["baseline"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
    b_hy = metrics["baseline"]["hybrid_n8"]["categories"]["GLOBAL"]["accuracy"]
    b_cv = metrics["baseline"]["qform_cv5_hybrid_n8"]["categories"]["GLOBAL"]["accuracy"]
    v_qf = metrics["twostep"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
    v_hy = metrics["twostep"]["hybrid_n8"]["categories"]["GLOBAL"]["accuracy"]
    v_cv = metrics["twostep"]["qform_cv5_hybrid_n8"]["categories"]["GLOBAL"]["accuracy"]

    d_qf = 100.0 * (v_qf - b_qf)
    d_hy = 100.0 * (v_hy - b_hy)
    d_cv = 100.0 * (v_cv - b_cv)
    best_delta = max(d_qf, d_hy, d_cv)

    diag_qf = metrics["diagnostics"]["twostep_q_frame_n1"]
    diag_hy = metrics["diagnostics"]["twostep_hybrid_n8"]
    min_fmt = min(
        diag_qf["format_ok_rate"] if diag_qf["format_ok_rate"] is not None else 0.0,
        diag_hy["format_ok_rate"] if diag_hy["format_ok_rate"] is not None else 0.0,
    )
    max_idk = max(diag_qf["i_dont_know_rate"], diag_hy["i_dont_know_rate"])
    max_over_ref = max(
        diag_qf["over_refusal_rate_on_gt_answerable"] or 0.0,
        diag_hy["over_refusal_rate_on_gt_answerable"] or 0.0,
    )

    cf = metrics["common_failures"]
    rescued_either = cf["rescued_either"]
    broken_ref_share_qf = _safe_div(cf["broken_qframe_due_to_refusal"], cf["broken_qframe_total"])
    broken_ref_share_hy = _safe_div(cf["broken_hybrid_due_to_refusal"], cf["broken_hybrid_total"])
    is_iter2 = "2" in str(iteration_label)

    format_pathology = min_fmt < SMOKE_FORMAT_MIN
    over_refusal_pathology = (
        max_idk > SMOKE_REFUSAL_MAX
        or max_over_ref >= 0.15
        or max(broken_ref_share_qf, broken_ref_share_hy) >= 0.40
    )

    reasons: list[str] = []
    if best_delta >= 1.0 and not format_pathology and not over_refusal_pathology:
        decision = "GO"
        reasons.append(f"Best global gain is {best_delta:+.2f}pp (>= +1.00pp threshold).")
        reasons.append(f"Two-line format compliance is healthy ({_pct(min_fmt, 1)} >= 90%).")
        reasons.append(f"Refusal behavior is calibrated (max 'I don't know'={_pct(max_idk, 1)}, max over-refusal={_pct(max_over_ref, 1)}).")
    elif rescued_either >= 10 and min(d_qf, d_hy, d_cv) >= 0.0 and not format_pathology and not over_refusal_pathology:
        decision = "GO"
        reasons.append(f"Rescued {rescued_either}/{cf['n_common_failures']} common failures with zero global regression.")
    elif (format_pathology or over_refusal_pathology) and not is_iter2:
        decision = "REFINE (Iteration 2)"
        if format_pathology:
            reasons.append(f"Format compliance dropped below 90% (min={_pct(min_fmt, 1)}).")
        if over_refusal_pathology:
            reasons.append(
                f"Over-refusal pathology detected (max 'I don't know'={_pct(max_idk, 1)}, "
                f"max over-refusal on GT-answerable={_pct(max_over_ref, 1)}, "
                f"refusal share of broken: QF={_pct(broken_ref_share_qf, 1)}, HY={_pct(broken_ref_share_hy, 1)})."
            )
        reasons.append("Run at most ONE targeted prompt refinement (Iteration 2) and re-evaluate.")
    else:
        decision = "NO-GO"
        reasons.append(f"Insufficient net gain over baseline (QF={d_qf:+.2f}pp, HY={d_hy:+.2f}pp, CV5={d_cv:+.2f}pp).")
        if format_pathology:
            reasons.append(f"Format compliance remained low (min={_pct(min_fmt, 1)}).")
        if over_refusal_pathology:
            reasons.append(f"Over-refusal remained elevated (max over-refusal={_pct(max_over_ref, 1)}).")
        reasons.append("Report Phase V2.1 as a clean negative result; keep Table 12 blind-aware prompt for V2.2-V2.5.")

    return {
        "decision": decision,
        "deltas_pp": {"q_frame_n1": d_qf, "hybrid_n8": d_hy, "qform_cv5_hybrid_n8": d_cv},
        "format_pathology": format_pathology,
        "over_refusal_pathology": over_refusal_pathology,
        "reasons": reasons,
    }


def _plot_figure1_accuracy(metrics: dict[str, Any], out_path: Path) -> Path:
    _apply_report_style()
    fig, ax = plt.subplots(figsize=(11.8, 5.6))

    groups = [
        ("Single Frame at tQ\n(Q-Frame, N=1)", "q_frame_n1"),
        ("Hybrid 6+2\n(N=8)", "hybrid_n8"),
        ("Question-Form Router\n(5-fold CV) + Hybrid 6+2", "qform_cv5_hybrid_n8"),
    ]
    x = np.arange(len(groups))
    w = 0.34

    base_vals = [100.0 * metrics["baseline"][k]["categories"]["GLOBAL"]["accuracy"] for _, k in groups]
    two_vals = [100.0 * metrics["twostep"][k]["categories"]["GLOBAL"]["accuracy"] for _, k in groups]

    b1 = ax.bar(x - w / 2.0, base_vals, width=w, color=BASELINE_COLOR, edgecolor="white", linewidth=0.8, label="Baseline Prompt (Table 12)")
    b2 = ax.bar(x + w / 2.0, two_vals, width=w, color=TWOSTEP_COLOR, edgecolor="white", linewidth=0.8, label="Two-Step Anti-Sycophancy Prompt")

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.9, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#1F2937")

    for i, (bv, tv) in enumerate(zip(base_vals, two_vals)):
        delta = tv - bv
        clr = GOOD_COLOR if delta > 0.0 else (BAD_COLOR if delta < 0.0 else "#475569")
        ax.text(i, max(bv, tv) + 5.2, f"{delta:+.2f} pp", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=clr)

    if "uniform_n8" in metrics["baseline"]:
        uni_acc = 100.0 * metrics["baseline"]["uniform_n8"]["categories"]["GLOBAL"]["accuracy"]
        ax.axhline(uni_acc, color=REF_COLOR, ls="--", lw=1.4, label=f"Uniform Sampling (N=8) baseline ({uni_acc:.2f}%)")

    or_base = 100.0 * metrics["oracle_pair"]["baseline"]["oracle_acc"]
    or_two = 100.0 * metrics["oracle_pair"]["twostep"]["oracle_acc"]
    ax.axhline(or_base, color="#475569", ls=":", lw=1.4, label=f"Oracle pair — Baseline ({or_base:.2f}%)")
    ax.axhline(or_two, color=GOOD_COLOR, ls=":", lw=1.6, label=f"Oracle pair — Two-Step ({or_two:.2f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in groups])
    ax.set_ylim(0.0, max(86.0, or_base + 12.0, or_two + 12.0))
    ax.set_ylabel("Global judge accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(
        f"Global Accuracy: Baseline vs Two-Step Anti-Sycophancy Prompting\n"
        f"(Qwen2.5-VL-7B-Instruct BF16 — N = {metrics['alignment']['n_aligned']} aligned questions)",
        fontweight="bold", pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, edgecolor="#CBD5E1")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_figure2_category_delta(metrics: dict[str, Any], out_path: Path) -> Path:
    _apply_report_style()
    cat_keys = [c for c in ("GLOBAL", "navigation", "safety warnings", "information reading") if c in metrics["baseline"]["q_frame_n1"]["categories"]]
    y = np.arange(len(cat_keys))
    h = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    for i, (ax, rid, title) in enumerate(zip(
        axes,
        ("q_frame_n1", "hybrid_n8"),
        ("Single Frame at tQ (Q-Frame, N=1)", "Hybrid 6+2 (N=8)"),
    )):
        deltas = [
            100.0 * (
                metrics["twostep"][rid]["categories"][c]["accuracy"]
                - metrics["baseline"][rid]["categories"][c]["accuracy"]
            )
            for c in cat_keys
        ]
        clrs = [GOOD_COLOR if d >= 0.0 else BAD_COLOR for d in deltas]
        bars = ax.barh(y, deltas, height=0.52, color=clrs, edgecolor="white", linewidth=0.8)
        ax.axvline(0.0, color="#334155", lw=1.2)
        lim = max(8.0, max(abs(d) for d in deltas) + 4.5)
        ax.set_xlim(-lim, lim)
        for bar, d, c in zip(bars, deltas, cat_keys):
            n_c = int(metrics["baseline"][rid]["categories"][c]["n"])
            ha = "left" if d >= 0.0 else "right"
            pad = 0.35 if d >= 0.0 else -0.35
            ax.text(d + pad, bar.get_y() + bar.get_height() / 2.0, f"{d:+.2f} pp (n={n_c})", va="center", ha=ha, fontsize=9.2, fontweight="bold", color="#1F2937")
        ax.set_yticks(y)
        ax.set_yticklabels([CAT_LABELS[c] for c in cat_keys], fontsize=10.2)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy change vs Table 12 baseline (percentage points)")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.set_title(title, fontweight="bold", pad=10)

    handles = [
        Patch(facecolor=GOOD_COLOR, label="Gain over baseline"),
        Patch(facecolor=BAD_COLOR, label="Regression vs baseline"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=True, edgecolor="#CBD5E1")
    fig.suptitle(
        "Per-Category Accuracy Delta: Two-Step Anti-Sycophancy vs Baseline Prompt",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_figure3_rescued_broken(metrics: dict[str, Any], out_path: Path) -> Path:
    _apply_report_style()
    cf = metrics["common_failures"]
    mc_qf = metrics["mcnemar"]["twostep_qframe_vs_baseline_qframe"]
    mc_hy = metrics["mcnemar"]["twostep_hybrid_vs_baseline_hybrid"]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
    fig.subplots_adjust(wspace=0.28)

    # Left panel: Saved vs Broken across all aligned questions (with refusal share hatched).
    ax0 = axes[0]
    labels = ["Single Frame at tQ\n(Q-Frame, N=1)", "Hybrid 6+2\n(N=8)"]
    x = np.arange(len(labels))
    w = 0.34
    saved_vals = [int(mc_qf["saved"]), int(mc_hy["saved"])]
    broken_vals = [int(mc_qf["broken"]), int(mc_hy["broken"])]
    broken_ref = [int(cf["broken_qframe_due_to_refusal"]), int(cf["broken_hybrid_due_to_refusal"])]

    bs = ax0.bar(x - w / 2.0, saved_vals, width=w, color=GOOD_COLOR, edgecolor="white", label="Saved (baseline wrong, Two-Step right)")
    bb = ax0.bar(x + w / 2.0, broken_vals, width=w, color=BAD_COLOR, edgecolor="white", label="Broken (baseline right, Two-Step wrong)")
    ax0.bar(x + w / 2.0, broken_ref, width=w, color=WARN_COLOR, edgecolor="#1F2937", hatch="//", label="Broken due to refusal")

    for bar in bs:
        ax0.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.7, str(int(bar.get_height())), ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    for bar, ref_v in zip(bb, broken_ref):
        ax0.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.7, f"{int(bar.get_height())}\n({ref_v} ref.)", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Number of questions")
    ax0.set_ylim(0.0, max(12.0, max(saved_vals + broken_vals) * 1.28))
    ax0.grid(axis="x", visible=False)
    ax0.set_title("Paired Transitions Across All Aligned Questions", fontweight="bold", pad=10)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True, edgecolor="#CBD5E1")

    # Right panel: Rescued among the common failure pool.
    ax1 = axes[1]
    n_cf = int(cf["n_common_failures"])
    cf_labels = [
        "Rescued by\nQ-Frame only",
        "Rescued by\nHybrid 6+2 only",
        "Rescued by\nboth runs",
        "Still failed\nby both runs",
    ]
    q_only = int(cf["rescued_qframe"] - cf["rescued_both"])
    h_only = int(cf["rescued_hybrid"] - cf["rescued_both"])
    both_r = int(cf["rescued_both"])
    still = int(cf["still_failed_both"])
    vals_cf = [q_only, h_only, both_r, still]
    clrs_cf = [TWOSTEP_COLOR, GOOD_COLOR, "#0F766E", NEUTRAL_COLOR]
    y1 = np.arange(len(cf_labels))
    bars_cf = ax1.barh(y1, vals_cf, height=0.56, color=clrs_cf, edgecolor="white")
    for bar, v in zip(bars_cf, vals_cf):
        pct_s = _pct(_safe_div(v, n_cf), 1)
        ax1.text(v + max(0.4, n_cf * 0.015), bar.get_y() + bar.get_height() / 2.0, f"{v}/{n_cf} ({pct_s})", va="center", ha="left", fontsize=9.3, fontweight="bold", color="#1F2937")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(cf_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max(10.0, n_cf * 1.18))
    ax1.set_xlabel("Number of common failures")
    ax1.grid(axis="y", visible=False)
    ax1.set_title(f"Breakdown of {n_cf} Baseline Common Failures", fontweight="bold", pad=10)

    fig.suptitle(
        "Rescued vs Broken Cases: Two-Step Anti-Sycophancy Prompting",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_figure4_diagnostics_latency(metrics: dict[str, Any], out_path: Path) -> Path:
    _apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
    fig.subplots_adjust(wspace=0.28)

    d_bq = metrics["diagnostics"]["baseline_q_frame_n1"]
    d_bh = metrics["diagnostics"]["baseline_hybrid_n8"]
    d_vq = metrics["diagnostics"]["twostep_q_frame_n1"]
    d_vh = metrics["diagnostics"]["twostep_hybrid_n8"]

    # Left: Format compliance & refusal rates.
    ax0 = axes[0]
    cats = ["Two-Line Format\nCompliance", "Explicit\n'I don't know'", "Over-Refusal\n(GT answerable)"]
    x = np.arange(len(cats))
    w = 0.34
    q_vals = [
        100.0 * (d_vq["format_ok_rate"] or 0.0),
        100.0 * d_vq["i_dont_know_rate"],
        100.0 * (d_vq["over_refusal_rate_on_gt_answerable"] or 0.0),
    ]
    h_vals = [
        100.0 * (d_vh["format_ok_rate"] or 0.0),
        100.0 * d_vh["i_dont_know_rate"],
        100.0 * (d_vh["over_refusal_rate_on_gt_answerable"] or 0.0),
    ]
    bars_q = ax0.bar(x - w / 2.0, q_vals, width=w, color=TWOSTEP_COLOR, edgecolor="white", label="Two-Step — Q-Frame (N=1)")
    bars_h = ax0.bar(x + w / 2.0, h_vals, width=w, color=GOOD_COLOR, edgecolor="white", label="Two-Step — Hybrid 6+2 (N=8)")
    for bars in (bars_q, bars_h):
        for bar in bars:
            v = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats)
    ax0.set_ylim(0.0, 114.0)
    ax0.set_ylabel("Rate (%)")
    ax0.grid(axis="x", visible=False)
    ax0.set_title("Format Compliance and Refusal Calibration", fontweight="bold", pad=10)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, edgecolor="#CBD5E1")

    # Right: Latency comparison (stacked TTFT + Decode when available).
    ax1 = axes[1]
    lat_labels = ["Q-Frame\nBaseline", "Q-Frame\nTwo-Step", "Hybrid 6+2\nBaseline", "Hybrid 6+2\nTwo-Step"]
    diags = [d_bq, d_vq, d_bh, d_vh]
    xl = np.arange(len(lat_labels))
    for i, d in enumerate(diags):
        tot = d["mean_latency_s"] or 0.0
        ttft = d["mean_ttft_s"]
        dec = d["mean_decode_s"]
        if ttft is not None and dec is not None and (ttft + dec) > 0:
            ax1.bar(i, ttft, width=0.56, color=BASELINE_COLOR, edgecolor="white", label="TTFT (prefill)" if i == 1 else None)
            ax1.bar(i, dec, bottom=ttft, width=0.56, color=TWOSTEP_COLOR, edgecolor="white", label="Decode (generation)" if i == 1 else None)
        else:
            clr = BASELINE_COLOR if i in (0, 2) else WARN_COLOR
            ax1.bar(i, tot, width=0.56, color=clr, edgecolor="white", label="Total latency (end-to-end)" if i == 0 else None)
        ax1.text(i, tot + max(0.06, tot * 0.04), f"{tot:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax1.set_xticks(xl)
    ax1.set_xticklabels(lat_labels)
    ax1.set_ylabel("Mean latency per question (seconds)")
    max_lat = max((d["mean_latency_s"] or 0.0) for d in diags)
    ax1.set_ylim(0.0, max(1.0, max_lat * 1.28))
    ax1.grid(axis="x", visible=False)
    ax1.set_title("Inference Latency Overhead (Pure BF16)", fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, edgecolor="#CBD5E1")

    fig.suptitle(
        "Operational Diagnostics: Format Compliance, Refusals, and Latency Overhead",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _build_critic_report_md(metrics: dict[str, Any], iteration_label: str) -> str:
    al = metrics["alignment"]
    verdict = metrics["verdict"]
    cf = metrics["common_failures"]
    mc = metrics["mcnemar"]
    tag = f" ({iteration_label})" if iteration_label else ""

    lines = [
        f"# Phase V2.1 — Two-Step Anti-Sycophancy Prompting: Critic Audit and Verdict{tag}",
        "",
        "## 1. Executive Verdict",
        "",
        f"- **Decision**: **{verdict['decision']}**",
    ]
    for r in verdict["reasons"]:
        lines.append(f"- {r}")
    lines.extend([
        "",
        "## 2. Strict Alignment & Experimental Controls",
        "",
        f"- Aligned questions `(question_id, video_id, question)`: **{al['n_aligned']}**",
        f"- Unique `(video_id, question)` pairs: **{al['n_unique_video_question']}** "
        f"({len(al['duplicate_video_question'])} duplicate pairs preserved at distinct `t_q`)",
        "- Frozen backbone & visual settings: `Qwen/Qwen2.5-VL-7B-Instruct` pure BF16, greedy decoding (`do_sample=False`), `min_pixels=3136`, `max_pixels=151200`, strict causality `t <= t_Q`, ascending timestamps.",
        f"- Token budget: Table 12 baseline = `64`, Two-Step anti-sycophancy = `{MAX_NEW_TOKENS_2STEP}`.",
        "- Judge neutrality: `gemini-3.8-flash` (Vertex AI `egoblind-mva`, Table 14 verbatim) graded ONLY the extracted `Answer:` line.",
        "",
        "## 3. Iso-Budget Global & Key-Category Comparison",
        "",
        "| Method | Global | Top-3 | Navigation | Safety Warnings | Info Reading | Avg Score | Mean Lat. | vs Baseline Same-Sampling (S/B, p) | vs Q-Frame Baseline (S/B, p) | vs Uniform N=8 (S/B, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _mc_s(key: str) -> str:
        if key not in mc:
            return "—"
        m = mc[key]
        return f"{m['saved']}/{m['broken']} (p={m['p_value']:.4g})"

    row_defs = [
        ("Baseline — Single Frame at tQ (Q-Frame, N=1)", metrics["baseline"]["q_frame_n1"], metrics["diagnostics"]["baseline_q_frame_n1"], "", "", ""),
        ("Two-Step — Single Frame at tQ (Q-Frame, N=1)", metrics["twostep"]["q_frame_n1"], metrics["diagnostics"]["twostep_q_frame_n1"], "twostep_qframe_vs_baseline_qframe", "twostep_qframe_vs_baseline_qframe", "twostep_qframe_vs_uniform_n8"),
        ("Baseline — Hybrid 6+2 (N=8)", metrics["baseline"]["hybrid_n8"], metrics["diagnostics"]["baseline_hybrid_n8"], "", "", ""),
        ("Two-Step — Hybrid 6+2 (N=8)", metrics["twostep"]["hybrid_n8"], metrics["diagnostics"]["twostep_hybrid_n8"], "twostep_hybrid_vs_baseline_hybrid", "twostep_hybrid_vs_baseline_qframe", "twostep_hybrid_vs_uniform_n8"),
        ("Baseline — Question-Form CV5 + Hybrid 6+2 (N=8)", metrics["baseline"]["qform_cv5_hybrid_n8"], None, "", "", ""),
        ("Two-Step — Question-Form CV5 + Hybrid 6+2 (N=8)", metrics["twostep"]["qform_cv5_hybrid_n8"], None, "twostep_qform_vs_baseline_qform", "twostep_qform_vs_baseline_qframe", "twostep_qform_vs_uniform_n8"),
    ]
    for label, entry, diag, k_same, k_qf, k_uni in row_defs:
        c = entry["categories"]
        lat_s = _fmt_s(diag["mean_latency_s"]) if diag else _fmt_s(entry.get("mean_total_latency_s"))
        lines.append(
            f"| {label} | {_pct(c['GLOBAL']['accuracy'])} | {_pct(c['top3_subtotal']['accuracy'])} | "
            f"{_pct(c.get('navigation', {}).get('accuracy'))} | {_pct(c.get('safety warnings', {}).get('accuracy'))} | "
            f"{_pct(c.get('information reading', {}).get('accuracy'))} | {c['GLOBAL']['avg_score']:.2f} | {lat_s} | "
            f"{_mc_s(k_same)} | {_mc_s(k_qf)} | {_mc_s(k_uni)} |"
        )

    lines.extend([
        "",
        "## 4. Oracle Pair Ceiling",
        "",
        f"- Baseline pair (`Q-Frame` + `Hybrid 6+2`): **{_pct(metrics['oracle_pair']['baseline']['oracle_acc'])}**",
        f"- Two-Step pair (`Q-Frame` + `Hybrid 6+2`): **{_pct(metrics['oracle_pair']['twostep']['oracle_acc'])}**",
        "",
        "## 5. Rescued and Broken Cases on the Common Failure Pool",
        "",
        f"- Baseline common failures (`Q-Frame` wrong AND `Hybrid 6+2` wrong): **{cf['n_common_failures']}** ({_pct(_safe_div(cf['n_common_failures'], al['n_aligned']))})",
        f"- Rescued by Two-Step `Q-Frame (N=1)`: **{cf['rescued_qframe']}/{cf['n_common_failures']}**",
        f"- Rescued by Two-Step `Hybrid 6+2 (N=8)`: **{cf['rescued_hybrid']}/{cf['n_common_failures']}**",
        f"- Rescued by either run (union): **{cf['rescued_either']}/{cf['n_common_failures']}**",
        f"- Rescued by both runs: **{cf['rescued_both']}/{cf['n_common_failures']}**",
        f"- Still failed by both runs: **{cf['still_failed_both']}/{cf['n_common_failures']}**",
        f"- Broken on baseline-correct questions — `Q-Frame`: **{cf['broken_qframe_total']}** ({cf['broken_qframe_due_to_refusal']} due to refusal); "
        f"`Hybrid 6+2`: **{cf['broken_hybrid_total']}** ({cf['broken_hybrid_due_to_refusal']} due to refusal)",
        "",
        "## 6. Format Compliance, Refusal Calibration & Latency Overhead",
        "",
        "| Run | Format OK | Truncated (96 tok) | `is_refusal` | Explicit `I don't know` | Refusal on GT-Unans | Over-Refusal (GT-Ans) | Refusal Precision | Mean Lat. | Median | P90 | TTFT | Decode | Mean Tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, key in (
        ("Baseline Q-Frame", "baseline_q_frame_n1"),
        ("Two-Step Q-Frame", "twostep_q_frame_n1"),
        ("Baseline Hybrid 6+2", "baseline_hybrid_n8"),
        ("Two-Step Hybrid 6+2", "twostep_hybrid_n8"),
    ):
        d = metrics["diagnostics"][key]
        tok_s = f"{d['mean_gen_tokens']:.1f}" if d["mean_gen_tokens"] is not None else "n/a"
        lines.append(
            f"| {label} | {_pct(d['format_ok_rate'], 1)} | {_pct(d['truncated_rate'], 1)} | "
            f"{_pct(d['refusal_rate'], 1)} | {_pct(d['i_dont_know_rate'], 1)} | "
            f"{_pct(d['refusal_recall_on_gt_unanswerable'], 1)} | {_pct(d['over_refusal_rate_on_gt_answerable'], 1)} | "
            f"{_pct(d['refusal_precision'], 1)} | {_fmt_s(d['mean_latency_s'])} | "
            f"{_fmt_s(d['median_latency_s'])} | {_fmt_s(d['p90_latency_s'])} | "
            f"{_fmt_s(d['mean_ttft_s'])} | {_fmt_s(d['mean_decode_s'])} | {tok_s} |"
        )

    lines.extend([
        "",
        "## 7. Critic Epistemic Audit (ARA Six Dimensions)",
        "",
        "- **Evidence Relevance (D1)**: Paired evaluation isolates ONLY the prompt + 2-line format while keeping visual frames, backbone precision, decoding, and judge rubric strictly frozen.",
        "- **Falsifiability (D2)**: Explicit quantitative gates (`>= +1.00pp`, `format_ok >= 90%`, `I don't know <= 25%`, over-refusal `< 15%`) determine GO / REFINE / NO-GO independently of narrative bias.",
        "- **Scope Calibration (D3)**: Claims apply strictly to `Qwen2.5-VL-7B-Instruct` zero-shot BF16 on the 344 aligned EgoBlind questions (`N=1` and `N=8` Hybrid 6+2). No claim is made for `N=16` or fine-tuned models.",
        "- **Argument Coherence (D4)**: Directly tests the hypothesis that the 102 common failures stem from sycophantic guessing rather than purely visual/sampling blind spots.",
        "- **Exploration Integrity (D5)**: Both rescued and broken cases (including over-refusal regressions and format failures) are fully documented; negative outcomes are reported cleanly as NO-GO.",
        "- **Methodological Rigor (D6)**: Exact two-sided McNemar tests, judge prefix stripping (`Answer:` only), duplicate `(video_id, question)` preservation, and leak-free 5-fold CV Question-Form replay.",
        "",
    ])
    return "\n".join(lines)


def _build_qualitative_md(detail_rows: Sequence[dict[str, Any]], iteration_label: str) -> str:
    tag = f" ({iteration_label})" if iteration_label else ""
    rescued = [r for r in detail_rows if r["status"].startswith("Rescued")]
    broken = [r for r in detail_rows if r["status"].startswith("Broken")]
    broken_ref = [r for r in broken if r["twostep_qframe_refusal"] or r["twostep_hybrid_refusal"]]
    still = [r for r in detail_rows if r["status"] == "Still failed by both"]

    lines = [
        f"# Qualitative Comparison — Part V2.1: Rescued and Broken Common Failure Examples{tag}",
        "",
        "Curated side-by-side examples showing `Visual check:` and extracted `Answer:` against Table 12 baseline outputs.",
        "",
    ]

    def _emit_section(title: str, items: Sequence[dict[str, Any]], limit: int) -> None:
        lines.extend([f"## {title} (showing {min(limit, len(items))} of {len(items)})", ""])
        if not items:
            lines.extend(["_No cases in this bucket._", ""])
            return
        for r in items[:limit]:
            lines.extend([
                f"### `{r['question_id']}` — {r['category']} (tQ={r['t_q']:.2f}s) — **{r['status']}**",
                f"- **Question**: {r['question']}",
                f"- **Ground Truth**: {r['gt_answers'] or 'N/A'}",
                f"- **Baseline Q-Frame**: {r['baseline_qframe_pred']}",
                f"- **Two-Step Q-Frame** (ok={r['twostep_qframe_ok']}, refusal={r['twostep_qframe_refusal']}, format_ok={r['twostep_qframe_format_ok']}):",
                f"  - `Visual check:` {r['twostep_qframe_visual_check'] or '(missing)'}",
                f"  - `Answer:` {r['twostep_qframe_answer']}",
                f"- **Baseline Hybrid 6+2**: {r['baseline_hybrid_pred']}",
                f"- **Two-Step Hybrid 6+2** (ok={r['twostep_hybrid_ok']}, refusal={r['twostep_hybrid_refusal']}, format_ok={r['twostep_hybrid_format_ok']}):",
                f"  - `Visual check:` {r['twostep_hybrid_visual_check'] or '(missing)'}",
                f"  - `Answer:` {r['twostep_hybrid_answer']}",
                "",
            ])

    _emit_section("1. Rescued Common Failures", rescued, 10)
    _emit_section("2. Broken Cases Due to Over-Refusal", broken_ref, 8)
    _emit_section("3. Other Broken Baseline-Correct Cases", [r for r in broken if r not in broken_ref], 6)
    _emit_section("4. Persistent Common Failures", still, 6)
    return "\n".join(lines)


def run_evaluation(
    baseline_exp_dir: Path,
    v21_dir: Path,
    eval_csv: Path,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    drive_dir: Path | None = None,
    iteration_label: str = "",
) -> dict[str, Any]:
    """Run strict aligned evaluation, Critic audit, CSV/JSON tables, Markdown reports, and 4 PNG figures."""
    eval_meta = load_eval_csv(eval_csv) if Path(eval_csv).is_file() else {}
    b_dir, v_dir = Path(baseline_exp_dir), Path(v21_dir)

    b_qf = _load_joined_run(_find_first(b_dir, ["*q_frame_n1_eval.jsonl"]), _find_first(b_dir, ["*q_frame_n1.jsonl"]), eval_meta, "q_frame", 1)
    b_hy = _load_joined_run(_find_first(b_dir, ["*hybrid_n8_eval.jsonl"]), _find_first(b_dir, ["*hybrid_n8.jsonl"]), eval_meta, "hybrid", 8)
    b_uni_eval = _find_first(b_dir, ["*uniform_n8_eval.jsonl"])
    b_uni = _load_joined_run(b_uni_eval, _find_first(b_dir, ["*uniform_n8.jsonl"]), eval_meta, "uniform", 8) if b_uni_eval else {}

    v_qf_eval = _find_first(v_dir, ["*q_frame_n1*_eval.jsonl", "*q_frame*_eval.jsonl"])
    v_qf_raw = _find_first(v_dir, ["*q_frame_n1*.jsonl", "*q_frame*.jsonl"])
    if v_qf_raw and v_qf_raw.name.endswith("_eval.jsonl"):
        cands = [p for p in sorted(v_dir.glob("*q_frame*.jsonl")) if not p.name.endswith("_eval.jsonl")]
        v_qf_raw = cands[0] if cands else None
    v_hy_eval = _find_first(v_dir, ["*hybrid_n8*_eval.jsonl", "*hybrid*_eval.jsonl"])
    v_hy_raw = _find_first(v_dir, ["*hybrid_n8*.jsonl", "*hybrid*.jsonl"])
    if v_hy_raw and v_hy_raw.name.endswith("_eval.jsonl"):
        cands = [p for p in sorted(v_dir.glob("*hybrid*.jsonl")) if not p.name.endswith("_eval.jsonl")]
        v_hy_raw = cands[0] if cands else None

    if not v_qf_eval or not v_hy_eval:
        raise FileNotFoundError(f"Expected judged V2.1 JSONL files for q_frame_n1 and hybrid_n8 under {v_dir}")

    v_qf = _load_joined_run(v_qf_eval, v_qf_raw, eval_meta, "q_frame", 1)
    v_hy = _load_joined_run(v_hy_eval, v_hy_raw, eval_meta, "hybrid", 8)

    key_sets = [set(b_qf), set(b_hy), set(v_qf), set(v_hy)]
    if b_uni:
        key_sets.append(set(b_uni))
    common_set = set.intersection(*key_sets)
    if not common_set:
        raise ValueError("Empty intersection across baseline and Two-Step V2.1 runs.")
    common_keys = sorted(common_set, key=lambda k: (b_qf[k]["csv_idx"], k[0]))

    by_vq: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for k in common_keys:
        r = b_qf[k]
        by_vq[(k[1], k[2])].append({"question_id": k[0], "t_q": r["t_q"], "category": r["category"]})
    dup_vq = [
        {"video_id": vid, "question": q, "occurrences": occs}
        for (vid, q), occs in sorted(by_vq.items())
        if len(occs) > 1
    ]

    base_runs_dict = {"q_frame_n1": b_qf, "hybrid_n8": b_hy}
    two_runs_dict = {"q_frame_n1": v_qf, "hybrid_n8": v_hy}
    if b_uni:
        base_runs_dict["uniform_n8"] = b_uni
        two_runs_dict["uniform_n8"] = b_uni

    cv_base = evaluate_question_form_router_cv(base_runs_dict, common_keys, budget=8, branch="hybrid", n_splits=5, seed=42)
    cv_two = evaluate_question_form_router_cv(two_runs_dict, common_keys, budget=8, branch="hybrid", n_splits=5, seed=42)

    # Reconstruct OOF QuestionForm predictions for paired McNemar tests.
    def _oof_recs(cv_res: dict[str, Any], runs_map: dict[str, dict[tuple[str, str, str], dict[str, Any]]]) -> dict[tuple[str, str, str], dict[str, Any]]:
        from my_project.src.eval_videorouter import classify_question_form, make_stratified_folds

        qf_m, hy_m = runs_map["q_frame_n1"], runs_map["hybrid_n8"]
        forms = {k: classify_question_form(qf_m[k]["question"]) for k in common_keys}
        folds = make_stratified_folds(common_keys, [forms[k] for k in common_keys], n_splits=5, seed=42)
        out: dict[tuple[str, str, str], dict[str, Any]] = {}
        for f_idx, val_keys in enumerate(folds):
            pol = cv_res["fold_policies"][f_idx]
            for k in val_keys:
                out[k] = hy_m[k] if pol[forms[k]] == "HISTORY" else qf_m[k]
        return out

    oof_base = _oof_recs(cv_base, base_runs_dict)
    oof_two = _oof_recs(cv_two, two_runs_dict)

    mc: dict[str, dict[str, Any]] = {
        "twostep_qframe_vs_baseline_qframe": _paired_mcnemar(b_qf, v_qf, common_keys),
        "twostep_hybrid_vs_baseline_hybrid": _paired_mcnemar(b_hy, v_hy, common_keys),
        "twostep_hybrid_vs_baseline_qframe": _paired_mcnemar(b_qf, v_hy, common_keys),
        "twostep_qform_vs_baseline_qform": _paired_mcnemar(oof_base, oof_two, common_keys),
        "twostep_qform_vs_baseline_qframe": _paired_mcnemar(b_qf, oof_two, common_keys),
    }
    if b_uni:
        mc["twostep_qframe_vs_uniform_n8"] = _paired_mcnemar(b_uni, v_qf, common_keys)
        mc["twostep_hybrid_vs_uniform_n8"] = _paired_mcnemar(b_uni, v_hy, common_keys)
        mc["twostep_qform_vs_uniform_n8"] = _paired_mcnemar(b_uni, oof_two, common_keys)

    cf_summary, cf_detail_rows = _analyze_common_failures_and_transitions(b_qf, b_hy, v_qf, v_hy, common_keys)

    diagnostics = {
        "baseline_q_frame_n1": _summarize_format_and_refusal([b_qf[k] for k in common_keys]),
        "baseline_hybrid_n8": _summarize_format_and_refusal([b_hy[k] for k in common_keys]),
        "twostep_q_frame_n1": _summarize_format_and_refusal([v_qf[k] for k in common_keys]),
        "twostep_hybrid_n8": _summarize_format_and_refusal([v_hy[k] for k in common_keys]),
    }

    metrics: dict[str, Any] = {
        "phase": "V2.1 - Two-Step Anti-Sycophancy Prompting",
        "iteration_label": iteration_label or "Iteration 1",
        "alignment": {
            "n_aligned": len(common_keys),
            "n_unique_video_question": len(by_vq),
            "duplicate_video_question": dup_vq,
            "category_counts": dict(Counter(b_qf[k]["category"] for k in common_keys)),
            "has_uniform_n8": bool(b_uni),
        },
        "baseline": {
            "q_frame_n1": {"categories": _category_stats_map([b_qf[k] for k in common_keys])},
            "hybrid_n8": {"categories": _category_stats_map([b_hy[k] for k in common_keys])},
            "qform_cv5_hybrid_n8": cv_base,
        },
        "twostep": {
            "q_frame_n1": {"categories": _category_stats_map([v_qf[k] for k in common_keys])},
            "hybrid_n8": {"categories": _category_stats_map([v_hy[k] for k in common_keys])},
            "qform_cv5_hybrid_n8": cv_two,
        },
        "oracle_pair": {
            "baseline": {
                "oracle_acc": _safe_div(sum(1 for k in common_keys if b_qf[k]["judge_ok"] or b_hy[k]["judge_ok"]), len(common_keys)),
            },
            "twostep": {
                "oracle_acc": _safe_div(sum(1 for k in common_keys if v_qf[k]["judge_ok"] or v_hy[k]["judge_ok"]), len(common_keys)),
            },
        },
        "mcnemar": mc,
        "common_failures": cf_summary,
        "diagnostics": diagnostics,
    }
    if b_uni:
        metrics["baseline"]["uniform_n8"] = {"categories": _category_stats_map([b_uni[k] for k in common_keys])}

    metrics["verdict"] = _compute_verdict(metrics, iteration_label=iteration_label)

    # Save structured data artifacts.
    outputs_dir, images_dir, data_dir = Path(outputs_dir), Path(images_dir), Path(data_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / _with_iter(DATA_FILES["metrics_json"], iteration_label)
    json_path.write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    acc_rows: list[dict[str, Any]] = []
    for prompt_lbl, src in (("Baseline (Table 12)", metrics["baseline"]), ("Two-Step Anti-Sycophancy", metrics["twostep"])):
        for rid in ("q_frame_n1", "hybrid_n8", "qform_cv5_hybrid_n8"):
            cats = src[rid]["categories"]
            diag_key = f"{'baseline' if 'Baseline' in prompt_lbl else 'twostep'}_{rid}"
            d = diagnostics.get(diag_key)
            for cat in ("GLOBAL", "top3_subtotal", *CATEGORIES):
                if cat not in cats:
                    continue
                acc_rows.append({
                    "prompt_variant": prompt_lbl,
                    "method": METHOD_LABELS[rid].replace("\n", " "),
                    "category": CAT_LABELS.get(cat, cat),
                    "n": cats[cat]["n"],
                    "yes": cats[cat]["yes"],
                    "accuracy_pct": round(100.0 * cats[cat]["accuracy"], 2),
                    "avg_judge_score": round(cats[cat]["avg_score"], 3),
                    "mean_latency_s": round(d["mean_latency_s"], 4) if (d and d["mean_latency_s"] is not None) else "",
                    "mean_ttft_s": round(d["mean_ttft_s"], 4) if (d and d["mean_ttft_s"] is not None) else "",
                    "mean_decode_s": round(d["mean_decode_s"], 4) if (d and d["mean_decode_s"] is not None) else "",
                    "mcnemar_vs_same_baseline_p": (
                        round(mc["twostep_qframe_vs_baseline_qframe"]["p_value"], 6)
                        if (cat == "GLOBAL" and "Two-Step" in prompt_lbl and rid == "q_frame_n1")
                        else (
                            round(mc["twostep_hybrid_vs_baseline_hybrid"]["p_value"], 6)
                            if (cat == "GLOBAL" and "Two-Step" in prompt_lbl and rid == "hybrid_n8")
                            else (
                                round(mc["twostep_qform_vs_baseline_qform"]["p_value"], 6)
                                if (cat == "GLOBAL" and "Two-Step" in prompt_lbl and rid == "qform_cv5_hybrid_n8")
                                else ""
                            )
                        )
                    ),
                })
    acc_csv_path = _write_csv(
        data_dir / _with_iter(DATA_FILES["accuracy_table"], iteration_label),
        acc_rows,
        ["prompt_variant", "method", "category", "n", "yes", "accuracy_pct", "avg_judge_score", "mean_latency_s", "mean_ttft_s", "mean_decode_s", "mcnemar_vs_same_baseline_p"],
    )

    cf_csv_path = _write_csv(
        data_dir / _with_iter(DATA_FILES["common_failures_csv"], iteration_label),
        cf_detail_rows,
        [
            "question_id", "video_id", "category", "t_q", "question", "gt_answers", "gt_has_refusal",
            "baseline_qframe_pred", "baseline_hybrid_pred",
            "twostep_qframe_visual_check", "twostep_qframe_answer", "twostep_qframe_ok", "twostep_qframe_refusal", "twostep_qframe_format_ok",
            "twostep_hybrid_visual_check", "twostep_hybrid_answer", "twostep_hybrid_ok", "twostep_hybrid_refusal", "twostep_hybrid_format_ok",
            "status",
        ],
    )

    comp_rows = [{"run_key": k, **v} for k, v in diagnostics.items()]
    comp_csv_path = _write_csv(
        data_dir / _with_iter(DATA_FILES["compliance_csv"], iteration_label),
        comp_rows,
        list(comp_rows[0].keys()),
    )

    # Save Markdown reports.
    critic_md_path = outputs_dir / _with_iter(OUTPUT_FILES["critic_report"], iteration_label)
    critic_md_path.write_text(_build_critic_report_md(metrics, iteration_label=iteration_label), encoding="utf-8")

    qual_md_path = outputs_dir / _with_iter(OUTPUT_FILES["qualitative_md"], iteration_label)
    qual_md_path.write_text(_build_qualitative_md(cf_detail_rows, iteration_label=iteration_label), encoding="utf-8")

    # Save 4 report-ready PNG figures (zero underscores in filenames or visuals).
    fig1 = _plot_figure1_accuracy(metrics, images_dir / _with_iter(FIGURE_FILES["accuracy_comparison"], iteration_label))
    fig2 = _plot_figure2_category_delta(metrics, images_dir / _with_iter(FIGURE_FILES["category_delta"], iteration_label))
    fig3 = _plot_figure3_rescued_broken(metrics, images_dir / _with_iter(FIGURE_FILES["rescued_broken"], iteration_label))
    fig4 = _plot_figure4_diagnostics_latency(metrics, images_dir / _with_iter(FIGURE_FILES["diagnostics_latency"], iteration_label))

    data_paths = [json_path, acc_csv_path, cf_csv_path, comp_csv_path]
    output_paths = [critic_md_path, qual_md_path]
    image_paths = [fig1, fig2, fig3, fig4]

    _mirror_to_drive(data_paths, drive_dir, "data")
    _mirror_to_drive(output_paths, drive_dir, "outputs")
    _mirror_to_drive(image_paths, drive_dir, "images")

    return {
        "metrics": metrics,
        "data_files": [str(p) for p in data_paths],
        "output_files": [str(p) for p in output_paths],
        "image_files": [str(p) for p in image_paths],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase V2.1 Two-Step Anti-Sycophancy evaluation and Critic audit.")
    parser.add_argument("--eval_csv", type=Path, default=_ROOT / "my_project" / "splits" / "eval_subset.csv")
    parser.add_argument("--baseline_exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--v21_dir", type=Path, default=None)
    parser.add_argument("--outputs_dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--drive_dir", type=Path, default=None)
    parser.add_argument("--iteration_label", type=str, default="")
    parser.add_argument("--make_smoke_csv", type=Path, default=None, help="Build deterministic 15-question mixed smoke CSV.")
    parser.add_argument("--smoke_report", action="store_true", help="Generate smoke-test Markdown audit report.")
    parser.add_argument("--smoke_dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.make_smoke_csv is not None:
        out = build_smoke_subset_csv(args.eval_csv, args.baseline_exp_dir, args.make_smoke_csv, n=15)
        print(f"Wrote 15-question smoke CSV -> {out}")
        return
    if args.smoke_report:
        if args.smoke_dir is None:
            raise ValueError("--smoke_dir is required with --smoke_report.")
        out_md = args.outputs_dir / _with_iter(OUTPUT_FILES["smoke_report"], args.iteration_label)
        res = generate_smoke_report(args.smoke_dir, args.eval_csv, args.baseline_exp_dir, out_md, drive_dir=args.drive_dir)
        print(f"Smoke report -> {res['report_path']} | gate_pass={res['gate_pass']}")
        return
    if args.v21_dir is None:
        raise ValueError("--v21_dir is required for full evaluation.")
    res = run_evaluation(
        baseline_exp_dir=args.baseline_exp_dir,
        v21_dir=args.v21_dir,
        eval_csv=args.eval_csv,
        outputs_dir=args.outputs_dir,
        images_dir=args.images_dir,
        data_dir=args.data_dir,
        drive_dir=args.drive_dir,
        iteration_label=args.iteration_label,
    )
    print(f"Phase V2.1 evaluation complete | Verdict: {res['metrics']['verdict']['decision']}")
    for group in ("output_files", "data_files", "image_files"):
        for p in res[group]:
            print(f"  [{group}] {p}")


if __name__ == "__main__":
    main()
