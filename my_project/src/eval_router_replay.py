"""Part 2 (CPU-only): exact iso-budget replay evaluation and figures for EgoBlind routers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import (
    CAT_SHORT,
    MAJOR_CATS,
    _apply_style,
    _clean_json,
    _paired_mcnemar,
    _subset_stats,
    align_runs,
    load_all_runs,
    load_eval_csv,
)
from my_project.src.eval_gemini import CATEGORIES, load_jsonl

ROUTER_MODES: tuple[str, ...] = ("text_05b", "text_3b", "vision_3b")
BUDGETS: tuple[int, ...] = (8, 16)
# Strict policy: never route uniform or oxford_topk.
REPLAY_BRANCHES: tuple[str, ...] = ("hybrid", "topk_spaced")
THRESHOLDS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
MODE_COLORS: dict[str, str] = {
    "text_05b": "#e67e22",
    "text_3b": "#2980b9",
    "vision_3b": "#27ae60",
}


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def load_and_align(
    exp_dir: Path,
    router_dir: Path,
    eval_csv: Path | None = None,
) -> dict[str, Any]:
    """Load Part 1 judged runs and existing router_{mode}.jsonl files, aligned on (question_id, video_id, question)."""
    eval_path = Path(eval_csv) if eval_csv is not None else None
    eval_meta = load_eval_csv(eval_path) if (eval_path is not None and eval_path.is_file()) else {}
    stem = eval_path.stem if (eval_path is not None and eval_path.stem) else "eval_subset"
    runs, _ = load_all_runs(Path(exp_dir), eval_meta, stem=stem)
    part1_al = align_runs(runs, eval_meta)

    router_dir = Path(router_dir)
    routers: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for mode in ROUTER_MODES:
        rpath = router_dir / f"router_{mode}.jsonl"
        if not rpath.is_file():
            continue
        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for rec in load_jsonl(rpath):
            key = (
                str(rec.get("question_id", "")).strip(),
                str(rec.get("video_id", "")).strip(),
                str(rec.get("question", "")).strip(),
            )
            by_key[key] = rec
        routers[mode] = by_key

    if not routers:
        raise FileNotFoundError(f"No router_{{mode}}.jsonl files found in {router_dir}")

    common_set = set(part1_al["common_keys"]).intersection(*(set(m.keys()) for m in routers.values()))
    if not common_set:
        raise ValueError("Empty intersection between Part 1 runs and router outputs.")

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
        "routers": routers,
        "common_keys": common_keys,
        "alignment": {
            "n_part1_common": part1_al["n_common"],
            "n_aligned": len(common_keys),
            "n_unique_video_question": len(by_vq),
            "duplicate_video_question": dup_vq,
            "modes_loaded": list(routers.keys()),
            "category_counts": dict(Counter(sample_run[k]["category"] for k in common_keys)),
        },
    }


def compute_discriminant_metrics(
    qf_recs: dict[tuple[str, str, str], dict[str, Any]],
    mf_recs: dict[tuple[str, str, str], dict[str, Any]],
    router_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate router accuracy/precision/recall on discriminant cases (qf_only vs mf_only)."""
    both_ok = qf_only = mf_only = both_wrong = 0
    tp = fn = tn = fp = 0  # HISTORY (mf_only) is the positive class.
    for k in keys:
        q_ok = bool(qf_recs[k]["judge_ok"])
        m_ok = bool(mf_recs[k]["judge_ok"])
        pred_hist = float(router_recs[k]["p_history"]) >= threshold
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


def replay_router_branch(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    router_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    budget: int,
    branch: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Exact iso-budget replay: RECENT -> q_frame_n1, HISTORY -> {branch}_n{budget}."""
    if branch not in REPLAY_BRANCHES:
        raise ValueError(f"Branch {branch!r} not allowed; expected one of {REPLAY_BRANCHES}")

    qf_rid = "q_frame_n1"
    mf_rid = f"{branch}_n{budget}"
    uni_rid = f"uniform_n{budget}"
    qf_recs = runs[qf_rid]
    mf_recs = runs[mf_rid]

    routed: dict[tuple[str, str, str], dict[str, Any]] = {}
    n_hist = 0
    r_lats: list[float] = []
    d_lats: list[float] = []
    v_lats: list[float] = []
    tot_lats: list[float] = []

    for k in keys:
        rrec = router_recs[k]
        use_hist = float(rrec["p_history"]) >= threshold
        n_hist += int(use_hist)
        chosen = mf_recs[k] if use_hist else qf_recs[k]
        routed[k] = chosen

        rl = float(rrec.get("router_latency_s") or 0.0)
        dl = float(rrec.get("decode_latency_s") or 0.0)
        r_lats.append(rl)
        d_lats.append(dl)
        vl = chosen.get("latency_s")
        if vl is not None:
            v_lats.append(float(vl))
            tot_lats.append(rl + float(vl))

    n_total = len(keys)
    n_recent = n_total - n_hist
    hist_rate = _safe_div(n_hist, n_total)
    rec_rate = _safe_div(n_recent, n_total)
    aligned = [routed[k] for k in keys]

    by_cat: dict[str, dict[str, Any]] = {
        "GLOBAL": _subset_stats(aligned),
        "top3_subtotal": _subset_stats([r for r in aligned if r["category"] in MAJOR_CATS]),
    }
    for cat in CATEGORIES:
        sub = [r for r in aligned if r["category"] == cat]
        if sub:
            by_cat[cat] = _subset_stats(sub)

    return {
        "budget": int(budget),
        "branch": branch,
        "mf_run": mf_rid,
        "threshold": float(threshold),
        "categories": by_cat,
        "n_history": n_hist,
        "n_recent": n_recent,
        "history_rate": hist_rate,
        "recent_rate": rec_rate,
        "avg_frames": 1.0 * rec_rate + float(budget) * hist_rate,
        "mean_router_latency_s": float(np.mean(r_lats)) if r_lats else None,
        "mean_decode_latency_s": float(np.mean(d_lats)) if d_lats else None,
        "mean_vlm_latency_s": float(np.mean(v_lats)) if v_lats else None,
        "mean_total_latency_s": float(np.mean(tot_lats)) if tot_lats else None,
        "mcnemar_vs_qframe": _paired_mcnemar(qf_recs, routed, keys),
        "mcnemar_vs_uniform": _paired_mcnemar(runs[uni_rid], routed, keys) if uni_rid in runs else None,
        "discriminant": compute_discriminant_metrics(qf_recs, mf_recs, router_recs, keys, threshold=threshold),
    }


def _baseline_stats(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    rid: str,
    keys: Sequence[tuple[str, str, str]],
    budget: int,
) -> dict[str, Any]:
    recs = runs[rid]
    aligned = [recs[k] for k in keys]
    lats = [float(r["latency_s"]) for r in aligned if r.get("latency_s") is not None]
    by_cat: dict[str, dict[str, Any]] = {
        "GLOBAL": _subset_stats(aligned),
        "top3_subtotal": _subset_stats([r for r in aligned if r["category"] in MAJOR_CATS]),
    }
    for cat in CATEGORIES:
        sub = [r for r in aligned if r["category"] == cat]
        if sub:
            by_cat[cat] = _subset_stats(sub)
    return {
        "run_id": rid,
        "avg_frames": 1.0 if rid == "q_frame_n1" else float(budget),
        "mean_total_latency_s": float(np.mean(lats)) if lats else None,
        "categories": by_cat,
    }


def sweep_thresholds(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    router_recs: dict[tuple[str, str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str, str]],
    budget: int,
    branch: str,
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict[str, Any]:
    """Sweep p_history threshold and report the best point clearly labeled post-hoc."""
    points: list[dict[str, Any]] = []
    for thr in thresholds:
        rep = replay_router_branch(runs, router_recs, keys, budget=budget, branch=branch, threshold=thr)
        points.append({
            "threshold": float(thr),
            "accuracy": rep["categories"]["GLOBAL"]["accuracy"],
            "history_rate": rep["history_rate"],
            "avg_frames": rep["avg_frames"],
            "mean_total_latency_s": rep["mean_total_latency_s"],
            "discriminant_accuracy": rep["discriminant"]["discriminant_accuracy"],
        })
    best = max(points, key=lambda p: (p["accuracy"], -p["avg_frames"], -abs(p["threshold"] - 0.5)))
    return {
        "points": points,
        "best_posthoc": {**best, "label": "post-hoc"},
    }


def _router_diagnostics(
    routers: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mode, recs in routers.items():
        rows = [recs[k] for k in keys]
        n = len(rows)
        comp = sum(1 for r in rows if str(r.get("top1_token", "")) in {"1", "2"})
        hist = sum(1 for r in rows if float(r["p_history"]) >= 0.5)
        out[mode] = {
            "n": n,
            "compliance_rate": _safe_div(comp, n),
            "mean_top1_prob": float(np.mean([float(r.get("top1_prob", 0.0)) for r in rows])) if n else None,
            "history_rate": _safe_div(hist, n),
            "mean_router_latency_s": float(np.mean([float(r.get("router_latency_s") or 0.0) for r in rows])) if n else None,
            "mean_decode_latency_s": float(np.mean([float(r.get("decode_latency_s") or 0.0) for r in rows])) if n else None,
        }
    return out


def plot_fig1_accuracy(metrics: dict[str, Any], out_path: Path) -> Path:
    """Two-panel (N=8, N=16) comparison: Baselines vs Routers vs Oracle."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True, constrained_layout=True)
    modes = metrics["alignment"]["modes_loaded"]

    for ax, n_val in zip(axes, BUDGETS):
        blk = metrics["blocks"][f"N={n_val}"]
        labels: list[str] = []
        vals: list[float] = []
        colors: list[str] = []
        hatches: list[str | None] = []

        for rid, lbl, clr in [
            ("q_frame_n1", "q_frame\n(N=1)", "#7f8c8d"),
            (f"uniform_n{n_val}", f"uniform\n(N={n_val})", "#95a5a6"),
            (f"hybrid_n{n_val}", f"hybrid\n(N={n_val})", "#2c3e50"),
            (f"topk_spaced_n{n_val}", f"topk_sp\n(N={n_val})", "#34495e"),
        ]:
            if rid in blk["baselines"]:
                labels.append(lbl)
                vals.append(100.0 * blk["baselines"][rid]["categories"]["GLOBAL"]["accuracy"])
                colors.append(clr)
                hatches.append(None)

        for mode in modes:
            for br, br_lbl, ht in (("hybrid", "hyb", None), ("topk_spaced", "sp", "//")):
                rep = blk["routed"][mode][br]
                labels.append(f"{mode}\n+{br_lbl}")
                vals.append(100.0 * rep["categories"]["GLOBAL"]["accuracy"])
                colors.append(MODE_COLORS.get(mode, "#8e44ad"))
                hatches.append(ht)

        x = np.arange(len(labels))
        bars = ax.bar(x, vals, width=0.72, color=colors, edgecolor="white")
        for bar, ht, v in zip(bars, hatches, vals):
            if ht:
                bar.set_hatch(ht)
                bar.set_edgecolor("#1b2631")
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

        first_mode = modes[0]
        or_hyb = 100.0 * blk["routed"][first_mode]["hybrid"]["discriminant"]["oracle_acc"]
        or_sp = 100.0 * blk["routed"][first_mode]["topk_spaced"]["discriminant"]["oracle_acc"]
        ax.axhline(or_hyb, color="#196f3d", ls="--", lw=1.3, label=f"Oracle(qf+hyb) {or_hyb:.2f}%")
        ax.axhline(or_sp, color="#1f618d", ls=":", lw=1.4, label=f"Oracle(qf+sp) {or_sp:.2f}%")
        ax.axvline(3.5, color="#bdc3c7", ls="-", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_ylim(0, max(82.0, or_hyb + 8.0, or_sp + 8.0))
        ax.set_title(f"Iso-Budget Block N={n_val}", fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    axes[0].set_ylabel("Judge Accuracy [%]")
    fig.suptitle(
        f"Part 2 — Training-Free Router Replay vs Baselines & Oracle (N={metrics['alignment']['n_aligned']} aligned)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_threshold_sweep(metrics: dict[str, Any], out_path: Path) -> Path:
    """2x2 grid: Accuracy vs avg frames across p_history threshold sweep (0.05..0.95)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    modes = metrics["alignment"]["modes_loaded"]

    for row_i, branch in enumerate(REPLAY_BRANCHES):
        for col_i, n_val in enumerate(BUDGETS):
            ax = axes[row_i, col_i]
            blk = metrics["blocks"][f"N={n_val}"]
            qf_acc = 100.0 * blk["baselines"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
            br_acc = 100.0 * blk["baselines"][f"{branch}_n{n_val}"]["categories"]["GLOBAL"]["accuracy"]
            uni_rid = f"uniform_n{n_val}"
            if uni_rid in blk["baselines"]:
                uni_acc = 100.0 * blk["baselines"][uni_rid]["categories"]["GLOBAL"]["accuracy"]
                ax.scatter([n_val], [uni_acc], color="#7f8c8d", marker="s", s=55, zorder=5, label=f"uniform N={n_val}")

            ax.scatter([1.0], [qf_acc], color="#2c3e50", marker="D", s=55, zorder=6, label="q_frame N=1")
            ax.scatter([n_val], [br_acc], color="#17202a", marker="^", s=65, zorder=6, label=f"{branch} N={n_val}")
            or_acc = 100.0 * blk["routed"][modes[0]][branch]["discriminant"]["oracle_acc"]
            ax.axhline(or_acc, color="#8e44ad", ls="--", lw=1.1, label=f"Oracle ({or_acc:.1f}%)")

            for mode in modes:
                pts = metrics["threshold_sweep"][f"N={n_val}"][mode][branch]["points"]
                xs = [p["avg_frames"] for p in pts]
                ys = [100.0 * p["accuracy"] for p in pts]
                clr = MODE_COLORS.get(mode, "#8e44ad")
                ax.plot(xs, ys, "-o", lw=1.8, ms=3.5, color=clr, label=mode)
                p05 = next((p for p in pts if abs(p["threshold"] - 0.5) < 1e-6), None)
                if p05 is not None:
                    ax.scatter([p05["avg_frames"]], [100.0 * p05["accuracy"]], color=clr, marker="*", s=140, edgecolor="black", zorder=7)

            ax.set_title(f"q_frame + {branch} (N={n_val})", fontweight="bold")
            ax.set_xlabel("Average frames per question")
            ax.set_ylabel("Judge Accuracy [%]")
            ax.set_xlim(0.7, n_val + 0.5)
            ax.legend(fontsize=7.3, frameon=True, loc="best")

    fig.suptitle("Part 2 — Threshold Sensitivity (p_history in [0.05, 0.95], ★ = default 0.50)", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_discriminants(
    runs: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    routers: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Top: discriminant accuracy & recalls per router; Bottom: p_history histograms for qf_only vs mf_only."""
    _apply_style()
    modes = list(routers.keys())
    fig = plt.figure(figsize=(13.2, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, max(1, len(modes)), height_ratios=[1.1, 1.0])

    ax_top = fig.add_subplot(gs[0, :])
    configs = [(m, 8, "hybrid", f"{m}\n(hyb N=8)") for m in modes] + [(m, 16, "topk_spaced", f"{m}\n(sp N=16)") for m in modes]
    x = np.arange(len(configs))
    w = 0.25
    disc_acc = [100.0 * metrics["blocks"][f"N={n}"]["routed"][m][br]["discriminant"]["discriminant_accuracy"] for m, n, br, _ in configs]
    rec_qf = [100.0 * metrics["blocks"][f"N={n}"]["routed"][m][br]["discriminant"]["recent_recall"] for m, n, br, _ in configs]
    rec_mf = [100.0 * metrics["blocks"][f"N={n}"]["routed"][m][br]["discriminant"]["history_recall"] for m, n, br, _ in configs]

    for offset, vals, lbl, clr in [
        (-w, disc_acc, "Discriminant Acc", "#2c3e50"),
        (0.0, rec_qf, "qf_only Recall (RECENT)", "#7f8c8d"),
        (w, rec_mf, "mf_only Recall (HISTORY)", "#27ae60"),
    ]:
        bars = ax_top.bar(x + offset, vals, width=w, label=lbl, color=clr, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax_top.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax_top.axhline(50.0, color="#c0392b", ls="--", lw=1.0, label="Random 50%")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels([c[3] for c in configs], fontsize=8.5)
    ax_top.set_ylim(0, 112)
    ax_top.set_ylabel("Score [%]")
    ax_top.set_title("Discriminant Decisions (qf_only vs mf_only at threshold=0.50)", fontweight="bold")
    ax_top.legend(ncol=4, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=True)

    qf_recs = runs["q_frame_n1"]
    mf_recs = runs["hybrid_n8"] if "hybrid_n8" in runs else runs["topk_spaced_n16"]
    mf_name = "hybrid_n8" if "hybrid_n8" in runs else "topk_spaced_n16"
    bins = np.linspace(0.0, 1.0, 13)
    for col_i, mode in enumerate(modes):
        ax = fig.add_subplot(gs[1, col_i])
        rrecs = routers[mode]
        p_qf = [float(rrecs[k]["p_history"]) for k in keys if qf_recs[k]["judge_ok"] and not mf_recs[k]["judge_ok"]]
        p_mf = [float(rrecs[k]["p_history"]) for k in keys if not qf_recs[k]["judge_ok"] and mf_recs[k]["judge_ok"]]
        ax.hist(p_qf, bins=bins, alpha=0.55, color="#7f8c8d", label=f"qf_only (n={len(p_qf)})")
        ax.hist(p_mf, bins=bins, alpha=0.55, color=MODE_COLORS.get(mode, "#27ae60"), label=f"mf_only (n={len(p_mf)})")
        ax.axvline(0.5, color="#c0392b", ls="--", lw=1.2)
        ax.set_title(f"{mode} — p_history ({mf_name})", fontweight="bold", fontsize=9.5)
        ax.set_xlabel("p_history")
        if col_i == 0:
            ax.set_ylabel("Count")
        ax.legend(fontsize=7.8, frameon=True)

    fig.suptitle("Part 2 — Discriminant Confusion & p_history Separation", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _fmt_pct(val: float | None) -> str:
    return f"{100.0 * val:.2f}%" if val is not None else "n/a"


def _fmt_s(val: float | None) -> str:
    return f"{val:.3f}s" if val is not None else "n/a"


def _fmt_mc(mc: dict[str, Any] | None) -> str:
    return f"{mc['saved']}/{mc['broken']} (p={mc['p_value']:.4g})" if mc else "n/a"


def write_report_md(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write ready-to-paste Markdown report with separate N=8 and N=16 iso-budget blocks."""
    al = metrics["alignment"]
    modes = al["modes_loaded"]
    lines = [
        "# EgoBlind — Part 2: Training-Free Lightweight Binary Router Replay",
        "",
        "## 1. Strict Alignment",
        "",
        f"- Part 1 common questions: **{al['n_part1_common']}**",
        f"- Aligned with routers (`(question_id, video_id, question)`): **{al['n_aligned']}**",
        f"- Unique `(video_id, question)` pairs: **{al['n_unique_video_question']}** "
        f"({len(al['duplicate_video_question'])} duplicate pairs preserved at distinct `question_id`/`t_q`)",
        f"- Loaded routers: {', '.join(f'`{m}`' for m in modes)}",
        "",
        "## 2. Router Diagnostics & 1-Token Compliance (threshold = 0.50)",
        "",
        "| Router | N | 1-token (`1`/`2`) | Mean top-1 prob | % HISTORY | Mean router lat. | Mean decode lat. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        d = metrics["router_diagnostics"][mode]
        top1_s = f"{d['mean_top1_prob']:.3f}" if d["mean_top1_prob"] is not None else "n/a"
        lines.append(
            f"| `{mode}` | {d['n']} | {_fmt_pct(d['compliance_rate'])} | "
            f"{top1_s} | "
            f"{_fmt_pct(d['history_rate'])} | {_fmt_s(d['mean_router_latency_s'])} | {_fmt_s(d['mean_decode_latency_s'])} |"
        )

    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        lines.extend([
            "",
            f"## 3.{1 if n_val == 8 else 2}. Iso-Budget Block N={n_val} (threshold = 0.50)",
            "",
            "| Method | Global | Top-3 | Nav | Safety | Info | % HIST | Avg Frames | Total Lat. | vs q_frame (S/B, p) | vs uniform (S/B, p) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rid in (f"q_frame_n1", f"uniform_n{n_val}", f"hybrid_n{n_val}", f"topk_spaced_n{n_val}"):
            if rid not in blk["baselines"]:
                continue
            b = blk["baselines"][rid]
            c = b["categories"]
            h_str = "0.00%" if rid == "q_frame_n1" else "100.00%"
            lines.append(
                f"| `{rid}` | {_fmt_pct(c['GLOBAL']['accuracy'])} | {_fmt_pct(c['top3_subtotal']['accuracy'])} | "
                f"{_fmt_pct(c.get('navigation', {}).get('accuracy'))} | {_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | "
                f"{_fmt_pct(c.get('information reading', {}).get('accuracy'))} | {h_str} | {b['avg_frames']:.2f} | "
                f"{_fmt_s(b['mean_total_latency_s'])} | — | — |"
            )
        for mode in modes:
            for br in REPLAY_BRANCHES:
                r = blk["routed"][mode][br]
                c = r["categories"]
                lines.append(
                    f"| `{mode} + {br}_n{n_val}` | {_fmt_pct(c['GLOBAL']['accuracy'])} | {_fmt_pct(c['top3_subtotal']['accuracy'])} | "
                    f"{_fmt_pct(c.get('navigation', {}).get('accuracy'))} | {_fmt_pct(c.get('safety warnings', {}).get('accuracy'))} | "
                    f"{_fmt_pct(c.get('information reading', {}).get('accuracy'))} | {_fmt_pct(r['history_rate'])} | "
                    f"{r['avg_frames']:.2f} | {_fmt_s(r['mean_total_latency_s'])} | "
                    f"{_fmt_mc(r['mcnemar_vs_qframe'])} | {_fmt_mc(r['mcnemar_vs_uniform'])} |"
                )

    lines.extend([
        "",
        "## 4. Per-Category Accuracy Breakdown (threshold = 0.50)",
        "",
        "| Method | " + " | ".join(CAT_SHORT.get(c, c) for c in CATEGORIES) + " |",
        "|---|" + "|".join(["---:"] * len(CATEGORIES)) + "|",
    ])
    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        for mode in modes:
            for br in REPLAY_BRANCHES:
                c = blk["routed"][mode][br]["categories"]
                vals = [_fmt_pct(c.get(cat, {}).get("accuracy")) for cat in CATEGORIES]
                lines.append(f"| `{mode} + {br}_n{n_val}` | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 5. Discriminant Cases (`qf_only` vs `mf_only`, threshold = 0.50)",
        "",
        "| Config | n_disc (qf/mf) | Oracle | Disc. Acc | Prec (HIST) | Rec (HIST) | Rec (REC) | F1 (HIST) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for n_val in BUDGETS:
        blk = metrics["blocks"][f"N={n_val}"]
        for mode in modes:
            for br in REPLAY_BRANCHES:
                ds = blk["routed"][mode][br]["discriminant"]
                lines.append(
                    f"| `{mode} + {br}_n{n_val}` | {ds['n_discriminant']} ({ds['n_qf_only']}/{ds['n_mf_only']}) | "
                    f"{_fmt_pct(ds['oracle_acc'])} | {_fmt_pct(ds['discriminant_accuracy'])} | "
                    f"{_fmt_pct(ds['history_precision'])} | {_fmt_pct(ds['history_recall'])} | "
                    f"{_fmt_pct(ds['recent_recall'])} | {_fmt_pct(ds['history_f1'])} |"
                )

    lines.extend([
        "",
        "## 6. Threshold Sensitivity (Best **Post-Hoc** Threshold in `[0.05, 0.95]`)",
        "",
        "> **Warning**: Optimal thresholds below are selected *post-hoc* on the same evaluation set and must not be reported as unbiased generalization scores.",
        "",
        "| Config | Best thr (*post-hoc*) | Global Acc | % HIST | Avg Frames | Total Lat. |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for n_val in BUDGETS:
        for mode in modes:
            for br in REPLAY_BRANCHES:
                bp = metrics["threshold_sweep"][f"N={n_val}"][mode][br]["best_posthoc"]
                lines.append(
                    f"| `{mode} + {br}_n{n_val}` | {bp['threshold']:.2f} (*post-hoc*) | "
                    f"{_fmt_pct(bp['accuracy'])} | {_fmt_pct(bp['history_rate'])} | "
                    f"{bp['avg_frames']:.2f} | {_fmt_s(bp['mean_total_latency_s'])} |"
                )

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def run_replay_eval(
    exp_dir: Path,
    router_dir: Path,
    out_dir: Path,
    eval_csv: Path | None = None,
) -> dict[str, Any]:
    """Run full CPU replay evaluation, threshold sweep, 3 figures, JSON, and Markdown report."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_and_align(exp_dir=exp_dir, router_dir=router_dir, eval_csv=eval_csv)
    runs = loaded["runs"]
    routers = loaded["routers"]
    keys = loaded["common_keys"]

    blocks: dict[str, Any] = {}
    sweep: dict[str, Any] = {}
    for n_val in BUDGETS:
        baselines: dict[str, Any] = {}
        for rid in ("q_frame_n1", f"uniform_n{n_val}", f"hybrid_n{n_val}", f"topk_spaced_n{n_val}"):
            if rid in runs:
                baselines[rid] = _baseline_stats(runs, rid, keys, budget=n_val)
        routed: dict[str, Any] = {}
        sw_n: dict[str, Any] = {}
        for mode, rrecs in routers.items():
            routed[mode] = {
                br: replay_router_branch(runs, rrecs, keys, budget=n_val, branch=br, threshold=0.5)
                for br in REPLAY_BRANCHES
            }
            sw_n[mode] = {
                br: sweep_thresholds(runs, rrecs, keys, budget=n_val, branch=br)
                for br in REPLAY_BRANCHES
            }
        blocks[f"N={n_val}"] = {"baselines": baselines, "routed": routed}
        sweep[f"N={n_val}"] = sw_n

    metrics = _clean_json({
        "alignment": loaded["alignment"],
        "router_diagnostics": _router_diagnostics(routers, keys),
        "blocks": blocks,
        "threshold_sweep": sweep,
    })
    metrics["figures"] = {
        "fig1_router_accuracy_n8_n16": str(plot_fig1_accuracy(metrics, fig_dir / "fig1_router_accuracy_n8_n16.png")),
        "fig2_threshold_sweep": str(plot_fig2_threshold_sweep(metrics, fig_dir / "fig2_threshold_sweep.png")),
        "fig3_discriminant_confusion": str(
            plot_fig3_discriminants(runs, routers, keys, metrics, fig_dir / "fig3_discriminant_confusion.png")
        ),
    }

    (out_dir / "part2_router_metrics.json").write_text(
        json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report_md(metrics, out_dir / "part2_router_report.md")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Part 2 CPU-only exact iso-budget router replay evaluation.")
    parser.add_argument("--exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--router_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments/router"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/outputs/part2_router"))
    parser.add_argument("--eval_csv", type=Path, default=Path("my_project/splits/eval_subset.csv"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if (args.eval_csv and args.eval_csv.is_file()) else (_ROOT / args.eval_csv if args.eval_csv else None)
    metrics = run_replay_eval(
        exp_dir=args.exp_dir,
        router_dir=args.router_dir,
        out_dir=args.out_dir,
        eval_csv=eval_csv,
    )
    print(f"[DONE] Part 2 replay aligned N={metrics['alignment']['n_aligned']} -> {args.out_dir}")
    print(f"       Report : {args.out_dir / 'part2_router_report.md'}")
    print(f"       Metrics: {args.out_dir / 'part2_router_metrics.json'}")


if __name__ == "__main__":
    main()
