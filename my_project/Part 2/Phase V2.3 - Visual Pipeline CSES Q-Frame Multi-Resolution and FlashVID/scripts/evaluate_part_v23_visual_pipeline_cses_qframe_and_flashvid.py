"""Phase V2.3 (0 GPU): aligned evaluation, Critic audit, tables, and report-ready figures."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import _paired_mcnemar, _subset_stats, load_eval_csv
from my_project.src.eval_gemini import CATEGORIES, load_jsonl

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.3 - Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID"
ROOT_IMAGES = _ROOT / "images" / "Phase V2.3 - Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID"
ALIGNED_DROP = "v_01306_2"
TOP3 = ("navigation", "safety warnings", "information reading")

METHOD_LABELS = {
    "q_frame_n1": "Single Frame at tQ (Q-Frame, N=1)",
    "uniform_n8": "Uniform Sampling (N=8)",
    "hybrid_n8": "Hybrid 6+2 (N=8)",
    "topk_spaced_n16": "Top-K Spaced (N=16)",
    "recent_n4": "Recent Window (SimpleStream, N=4)",
    "adaptive_cses_n8": "Adaptive CSES Peak Prominence (N=8)",
    "qframe_multires_hybrid_n8": "Q-Frame Multi-Resolution on Hybrid 6+2 (N=8)",
    "qframe_multires_cses_n8": "Q-Frame Multi-Resolution on Adaptive CSES (N=8)",
    "flashvid_topk_spaced_n16": "FlashVID Token Merging on Top-K Spaced (N=16)",
    "flashvid_topk_spaced_n32": "FlashVID Token Merging on Top-K Spaced (N=32)",
}
BASELINE_GLOBS = {
    "q_frame_n1": ["*q_frame_n1_eval.jsonl", "*q_frame*n1*eval.jsonl"],
    "uniform_n8": ["*uniform_n8_eval.jsonl"],
    "hybrid_n8": ["*hybrid_n8_eval.jsonl"],
    "topk_spaced_n16": ["*topk_spaced_n16_eval.jsonl"],
}
V23_GLOBS = {
    "recent_n4": ["*recent_n4*eval.jsonl"],
    "adaptive_cses_n8": ["*adaptive_cses*n8*eval.jsonl"],
    "qframe_multires_hybrid_n8": ["*qframe_multires_hybrid_n8*eval.jsonl", "*multires*hybrid*eval.jsonl"],
    "qframe_multires_cses_n8": ["*qframe_multires_cses_n8*eval.jsonl"],
    "flashvid_topk_spaced_n16": ["*flashvid_topk_spaced_n16*eval.jsonl"],
    "flashvid_topk_spaced_n32": ["*flashvid_topk_spaced_n32*eval.jsonl"],
}
FIGURE_FILES = {
    "acc_tokens_latency": "Figure 1 - Global Accuracy vs Visual Tokens and Latency for CSES Q-Frame Multi-Resolution and FlashVID.png",
    "category": "Figure 2 - Per-Category Accuracy Comparison Across Navigation Safety Warnings and Information Reading.png",
    "cses": "Figure 3 - CSES Peak Prominence Routing Distribution and Fallback Behavior on EgoBlind.png",
    "ttft_decode": "Figure 4 - TTFT vs Decode Latency Breakdown Across Visual Optimization Methods.png",
}
DATA_FILES = {
    "table": "Table - Part V2.3 Global and Per-Category Accuracy McNemar Tokens and Latency Comparison.csv",
    "metrics": "Metrics - Part V2.3 Full Aligned Evaluation and Visual Token Efficiency Breakdown.json",
}
REPORT_NAME = "Report - Part V2.3 Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID Critic Audit.md"
COLORS = ["#0072B2", "#009E73", "#D55E00", "#E69F00", "#56B4E9", "#CC79A7", "#64748B"]


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linestyle": "--",
        "font.size": 10.5,
    })


def find_first(root: Path, patterns: list[str]) -> Path | None:
    if not root.is_dir():
        return None
    for pat in patterns:
        hits = sorted(root.rglob(pat))
        if hits:
            return hits[0]
    return None


def record_key(rec: dict[str, Any], meta: dict[str, dict[str, Any]]) -> tuple[str, str, str] | None:
    qid = str(rec.get("question_id", "")).strip()
    info = meta.get(qid, {})
    vid = str(rec.get("video_id", rec.get("video_name", info.get("video_id", "")))).strip()
    question = str(rec.get("question", info.get("question", ""))).strip()
    if not qid or not vid or not question:
        return None
    return (qid, vid, question)


def load_judged_run(eval_path: Path, raw_path: Path | None, meta: dict[str, dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    raw_by_qid: dict[str, dict[str, Any]] = {}
    if raw_path and raw_path.is_file():
        for rec in load_jsonl(raw_path):
            raw_by_qid[str(rec.get("question_id", "")).strip()] = rec
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in load_jsonl(eval_path):
        qid = str(rec.get("question_id", "")).strip()
        raw = raw_by_qid.get(qid, {})
        merged = {**raw, **rec}
        key = record_key(merged, meta)
        if key is None:
            continue
        judge = str(merged.get("judge_pred", merged.get("pred_judge", ""))).strip().lower()
        if judge not in {"yes", "no"}:
            # Some judged files store correctness in `correct` or keep judge dict.
            judge = "yes" if str(merged.get("correct", "")).strip().lower() in {"1", "true", "yes"} else judge
        merged["judge_ok"] = judge == "yes"
        merged["judge_score"] = float(merged.get("judge_score", merged.get("score", 0)) or 0)
        merged["category"] = str(merged.get("category", meta.get(qid, {}).get("category", "unknown")))
        out[key] = merged
    return out


def aligned_keys(meta: dict[str, dict[str, Any]], runs: dict[str, dict]) -> list[tuple[str, str, str]]:
    keys = []
    for qid, info in meta.items():
        if qid == ALIGNED_DROP:
            continue
        keys.append((qid, info["video_id"], info["question"]))
    if runs:
        common = set.intersection(*[set(r) for r in runs.values()]) if runs else set()
        keys = [k for k in keys if k in common] if common else keys
    return keys


def oracle_pair_accuracy(a: dict, b: dict, keys: list) -> float:
    ok = sum(1 for k in keys if a[k]["judge_ok"] or b[k]["judge_ok"])
    return ok / len(keys) if keys else 0.0


def mean_field(run: dict, keys: list, field: str) -> float | None:
    vals = [float(run[k][field]) for k in keys if run[k].get(field) is not None]
    return float(np.mean(vals)) if vals else None


def category_accuracy(run: dict, keys: list, cat: str) -> float:
    sub = [run[k] for k in keys if str(run[k].get("category", "")).lower() == cat]
    return _subset_stats(sub)["accuracy"] if sub else 0.0


def build_metrics(part1_runs: dict, v23_runs: dict, keys: list) -> dict[str, Any]:
    all_runs = {**part1_runs, **v23_runs}
    table = []
    per_run = {}
    q_frame = part1_runs.get("q_frame_n1")
    for rid, run in all_runs.items():
        stats = _subset_stats([run[k] for k in keys])
        top3_recs = [run[k] for k in keys if str(run[k].get("category", "")).lower() in TOP3]
        row = {
            "method": METHOD_LABELS.get(rid, rid),
            "run_id": rid,
            "n": stats["n"],
            "global_accuracy": stats["accuracy"],
            "top3_accuracy": _subset_stats(top3_recs)["accuracy"] if top3_recs else 0.0,
            "mean_n_visual_tokens": mean_field(run, keys, "n_visual_tokens"),
            "mean_ttft_s": mean_field(run, keys, "ttft_s"),
            "mean_decode_s": mean_field(run, keys, "decode_s"),
            "mean_latency_s": mean_field(run, keys, "latency_s"),
            "oracle_with_q_frame": oracle_pair_accuracy(q_frame, run, keys) if q_frame and rid != "q_frame_n1" else None,
        }
        cat_acc = {cat: category_accuracy(run, keys, cat) for cat in CATEGORIES}
        mcnemar = {}
        csv_row = {
            "Method": row["method"],
            "N": row["n"],
            "Global accuracy": round(100.0 * row["global_accuracy"], 2),
            "Top-3 accuracy": round(100.0 * row["top3_accuracy"], 2),
            "Navigation accuracy": round(100.0 * cat_acc["navigation"], 2),
            "Safety Warnings accuracy": round(100.0 * cat_acc["safety warnings"], 2),
            "Information Reading accuracy": round(100.0 * cat_acc["information reading"], 2),
            "Mean visual tokens": row["mean_n_visual_tokens"],
            "Mean TTFT seconds": row["mean_ttft_s"],
            "Mean decode seconds": row["mean_decode_s"],
            "Mean latency seconds": row["mean_latency_s"],
            "Oracle with Q-Frame": row["oracle_with_q_frame"],
        }
        for base_id, base_label in (
            ("q_frame_n1", "Q-Frame"),
            ("uniform_n8", "Uniform N=8"),
            ("hybrid_n8", "Hybrid N=8"),
            ("topk_spaced_n16", "Top-K Spaced N=16"),
        ):
            if base_id in part1_runs and rid != base_id:
                mcnemar[base_id] = _paired_mcnemar(part1_runs[base_id], run, keys)
                csv_row[f"McNemar p vs {base_label}"] = mcnemar[base_id]["p_value"]
                csv_row[f"Saved vs {base_label}"] = mcnemar[base_id]["saved"]
                csv_row[f"Broken vs {base_label}"] = mcnemar[base_id]["broken"]
        per_run[rid] = {**row, "category_accuracy": cat_acc, "mcnemar": mcnemar}
        table.append(csv_row)

    cses_run = v23_runs.get("adaptive_cses_n8", {})
    branches = [cses_run[k].get("cses_branch") for k in keys if k in cses_run]
    prominences = [float(cses_run[k]["cses_peak_prominence"]) for k in keys if cses_run.get(k, {}).get("cses_peak_prominence") is not None]
    best_v23 = None
    if v23_runs:
        best_v23 = max(v23_runs, key=lambda rid: per_run[rid]["global_accuracy"])
    verdict = "NO-GO"
    if best_v23 and per_run[best_v23]["global_accuracy"] > 0.5814:
        verdict = "GO"
    return {
        "n_aligned": len(keys),
        "duplicate_pairs_preserved": True,
        "per_run": per_run,
        "table_rows": table,
        "cses_branch_counts": {
            "peak": sum(1 for b in branches if b == "peak"),
            "recent_fallback": sum(1 for b in branches if b == "recent_fallback"),
        },
        "cses_prominence": prominences,
        "best_v23": best_v23,
        "verdict": verdict,
    }


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_figures(metrics: dict[str, Any], images_dir: Path) -> list[Path]:
    _apply_style()
    paths: list[Path] = []
    runs = metrics["per_run"]
    labels = [runs[r]["method"] for r in runs]
    acc = [100.0 * runs[r]["global_accuracy"] for r in runs]
    tokens = [runs[r]["mean_n_visual_tokens"] or 0.0 for r in runs]
    lats = [runs[r]["mean_latency_s"] or 0.0 for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    y = np.arange(len(labels))
    axes[0].barh(y, acc, color=COLORS[0])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Global accuracy (%)")
    axes[1].barh(y, tokens, color=COLORS[1])
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Mean visual tokens")
    axes[2].barh(y, lats, color=COLORS[2])
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([])
    axes[2].set_xlabel("Mean latency (s)")
    fig.suptitle("Global Accuracy vs Visual Tokens and Latency for CSES, Q-Frame Multi-Resolution and FlashVID")
    paths.append(_save(fig, images_dir / FIGURE_FILES["acc_tokens_latency"]))

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    cats = [("navigation", "Navigation"), ("safety warnings", "Safety Warnings"), ("information reading", "Information Reading")]
    x = np.arange(len(runs))
    w = 0.25
    for i, (cat, lab) in enumerate(cats):
        vals = [100.0 * category_accuracy_from_row(runs[r], cat) for r in runs]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lab, color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Category Accuracy Comparison Across Navigation, Safety Warnings and Information Reading")
    ax.legend(frameon=False)
    paths.append(_save(fig, images_dir / FIGURE_FILES["category"]))

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    prom = metrics.get("cses_prominence") or [0.0]
    ax.hist(prom, bins=16, color=COLORS[0], edgecolor="white")
    ax.set_xlabel("CSES Peak Prominence")
    ax.set_ylabel("Number of questions")
    counts = metrics.get("cses_branch_counts", {})
    ax.set_title(
        "CSES Peak Prominence Routing Distribution and Fallback Behavior on EgoBlind"
        f" (peak={counts.get('peak', 0)}, recent fallback={counts.get('recent_fallback', 0)})"
    )
    paths.append(_save(fig, images_dir / FIGURE_FILES["cses"]))

    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ttft = [runs[r]["mean_ttft_s"] or 0.0 for r in runs]
    decode = [runs[r]["mean_decode_s"] or 0.0 for r in runs]
    ax.barh(y, ttft, color=COLORS[0], label="Time to first token")
    ax.barh(y, decode, left=ttft, color=COLORS[3], label="Autoregressive decode")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean latency (s)")
    ax.set_title("TTFT vs Decode Latency Breakdown Across Visual Optimization Methods")
    ax.legend(frameon=False)
    paths.append(_save(fig, images_dir / FIGURE_FILES["ttft_decode"]))
    return paths


def category_accuracy_from_row(row: dict[str, Any], cat: str) -> float:
    return float(row.get("category_accuracy", {}).get(cat, 0.0))


def write_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# Report - Part V2.3 Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID Critic Audit",
        "",
        f"- Aligned questions: **{metrics['n_aligned']}**",
        f"- Best V2.3 run: **{METHOD_LABELS.get(metrics['best_v23'], metrics['best_v23'])}**",
        f"- Verdict vs Q-Frame 58.14%: **{metrics['verdict']}**",
        "",
        "## Global accuracy and efficiency",
        "",
        "| Method | Global | Tokens | TTFT (s) | Decode (s) | Latency (s) | Oracle with Q-Frame |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, row in metrics["per_run"].items():
        oracle = "" if row["oracle_with_q_frame"] is None else f"{100.0 * row['oracle_with_q_frame']:.2f}%"
        tok = "" if row["mean_n_visual_tokens"] is None else f"{row['mean_n_visual_tokens']:.1f}"
        ttft = "" if row["mean_ttft_s"] is None else f"{row['mean_ttft_s']:.3f}"
        dec = "" if row["mean_decode_s"] is None else f"{row['mean_decode_s']:.3f}"
        lat = "" if row["mean_latency_s"] is None else f"{row['mean_latency_s']:.3f}"
        lines.append(
            f"| {row['method']} | {100.0 * row['global_accuracy']:.2f}% | {tok} | {ttft} | {dec} | {lat} | {oracle} |"
        )
    lines.extend([
        "",
        "## Phase V2.4 handoff",
        "Oracle pair accuracy with Single Frame at tQ (Q-Frame, N=1) estimates remaining routing headroom for ReQuest.",
        "Keep official Table 12 prompt. Compare N=8 and N=16 in separate tables.",
        "",
    ])
    return "\n".join(lines)


def _mirror(paths: list[Path], drive_dir: Path | None, sub: str) -> None:
    if drive_dir is None:
        return
    dest = Path(drive_dir) / sub
    dest.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy2(p, dest / p.name)


def run_evaluation(
    part1_exp_dir: Path,
    v23_exp_dir: Path,
    eval_csv: Path,
    out_dir: Path,
    images_dir: Path,
    data_dir: Path,
    drive_mirror_dir: Path | None = None,
) -> dict[str, Any]:
    meta = load_eval_csv(eval_csv)
    part1_runs = {}
    for rid, pats in BASELINE_GLOBS.items():
        path = find_first(part1_exp_dir, pats)
        if path:
            raw = path.with_name(path.name.replace("_eval.jsonl", ".jsonl"))
            part1_runs[rid] = load_judged_run(path, raw if raw.is_file() else None, meta)
    v23_runs = {}
    search_roots = [v23_exp_dir, out_dir, PHASE_DIR]
    for rid, pats in V23_GLOBS.items():
        path = None
        for root in search_roots:
            path = find_first(root, pats)
            if path:
                break
        if path:
            raw = path.with_name(path.name.replace("_eval.jsonl", ".jsonl"))
            v23_runs[rid] = load_judged_run(path, raw if raw.is_file() else None, meta)
    if not part1_runs and not v23_runs:
        raise FileNotFoundError("No judged JSONL files found for Part 1 baselines or V2.3 runs.")
    keys = aligned_keys(meta, {**part1_runs, **v23_runs})
    # Keep only keys present in every loaded run.
    loaded = {**part1_runs, **v23_runs}
    keys = [k for k in keys if all(k in run for run in loaded.values())]
    metrics = build_metrics(part1_runs, v23_runs, keys)

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    figs = plot_figures(metrics, images_dir)
    table_path = data_dir / DATA_FILES["table"]
    with table_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames: list[str] = []
        for csv_row in metrics["table_rows"]:
            for key in csv_row:
                if key not in fieldnames:
                    fieldnames.append(key)
        if not fieldnames:
            fieldnames = ["Method"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics["table_rows"])
    metrics_path = data_dir / DATA_FILES["metrics"]
    serial = {k: v for k, v in metrics.items() if k != "table_rows"}
    metrics_path.write_text(json.dumps(serial, indent=2, default=str), encoding="utf-8")
    report_path = out_dir / REPORT_NAME
    report_path.write_text(write_report(metrics), encoding="utf-8")

    if Path(images_dir).resolve() == (PHASE_DIR / "images").resolve():
        ROOT_IMAGES.mkdir(parents=True, exist_ok=True)
        for fig in figs:
            shutil.copy2(fig, ROOT_IMAGES / fig.name)
    _mirror([table_path, metrics_path], drive_mirror_dir, "data")
    _mirror([report_path], drive_mirror_dir, "outputs")
    _mirror(figs, drive_mirror_dir, "images")
    return {"metrics": metrics, "figures": [str(p) for p in figs], "report": str(report_path)}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Phase V2.3 visual pipeline runs.")
    p.add_argument("--part1_exp_dir", type=Path, required=True)
    p.add_argument("--v23_exp_dir", type=Path, required=True)
    p.add_argument("--eval_csv", type=Path, default=_ROOT / "my_project" / "splits" / "eval_subset.csv")
    p.add_argument("--out_dir", type=Path, default=PHASE_DIR / "outputs")
    p.add_argument("--images_dir", type=Path, default=PHASE_DIR / "images")
    p.add_argument("--data_dir", type=Path, default=PHASE_DIR / "data")
    p.add_argument("--drive_mirror_dir", type=Path, default=None)
    args = p.parse_args()
    res = run_evaluation(
        part1_exp_dir=args.part1_exp_dir,
        v23_exp_dir=args.v23_exp_dir,
        eval_csv=args.eval_csv,
        out_dir=args.out_dir,
        images_dir=args.images_dir,
        data_dir=args.data_dir,
        drive_mirror_dir=args.drive_mirror_dir,
    )
    print(f"V2.3 evaluation complete | Verdict: {res['metrics']['verdict']}")
    print(res["report"])


if __name__ == "__main__":
    main()
