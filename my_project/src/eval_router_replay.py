"""Part 2 (CPU-only): exact iso-budget replay evaluation and figures for EgoBlind routers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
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

ROUTER_MODES: tuple[str, ...] = ("text_05b", "text_3b", "vision_3b")
BUDGETS: tuple[int, ...] = (8, 16)
# Strict policy: never route uniform or oxford_topk.
REPLAY_BRANCHES: tuple[str, ...] = ("hybrid", "topk_spaced")
THRESHOLDS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
DEFAULT_IMAGES_DIR: Path = _ROOT / "images" / "Partie 2 - Routeur"

FIGURE_FILES: dict[str, str] = {
    "discriminants_n8": "Figure 1a - Choix du sampling sur les cas discriminants (Budget N=8).png",
    "discriminants_n16": "Figure 1b - Choix du sampling sur les cas discriminants (Budget N=16).png",
    "accuracy_overview": "Figure 2 - Précision globale des routeurs vs baselines (N=8 et N=16).png",
    "threshold_sweep": "Figure 3 - Précision selon le nombre moyen d'images (balayage du seuil).png",
    "probability_dist": "Figure 4 - Distribution des probabilités de routage vers l'historique.png",
}

ROUTER_LABELS_INLINE: dict[str, str] = {
    "text_05b": "Routeur Texte — Qwen2.5-0.5B-Instruct",
    "text_3b": "Routeur Texte — Qwen2.5-VL-3B-Instruct (sans image)",
    "vision_3b": "Routeur Vision + Texte — Qwen2.5-VL-3B-Instruct (image à tQ)",
}
ROUTER_LABELS_MULTILINE: dict[str, str] = {
    "text_05b": "Routeur Texte\nQwen2.5-0.5B-Instruct",
    "text_3b": "Routeur Texte (sans image)\nQwen2.5-VL-3B-Instruct",
    "vision_3b": "Routeur Vision + Texte (image à tQ)\nQwen2.5-VL-3B-Instruct",
}
BASELINE_LABELS: dict[str, str] = {
    "q_frame_n1": "Image unique à tQ (Q-Frame, N=1)",
    "uniform_n8": "Échantillonnage Uniforme (N=8)",
    "uniform_n16": "Échantillonnage Uniforme (N=16)",
    "hybrid_n8": "Hybride 6+2 (N=8)",
    "hybrid_n16": "Hybride 12+4 (N=16)",
    "topk_spaced_n8": "Top-K Espacé (N=8)",
    "topk_spaced_n16": "Top-K Espacé (N=16)",
}
BRANCH_LABELS: dict[tuple[str, int], str] = {
    ("hybrid", 8): "Hybride 6+2 (N=8)",
    ("hybrid", 16): "Hybride 12+4 (N=16)",
    ("topk_spaced", 8): "Top-K Espacé (N=8)",
    ("topk_spaced", 16): "Top-K Espacé (N=16)",
}

# Colorblind-friendly palette (Okabe-Ito inspired) + sober green/red for binary choices.
MODE_COLORS: dict[str, str] = {
    "text_05b": "#E69F00",
    "text_3b": "#0072B2",
    "vision_3b": "#009E73",
}
GOOD_COLOR = "#2E8B57"
BAD_COLOR = "#D9534F"


def _fr_pct(val: float, digits: int = 1) -> str:
    return f"{100.0 * val:.{digits}f} %".replace(".", ",")


def _fr_dec(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def _apply_report_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
    })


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


def plot_discriminant_choices(metrics: dict[str, Any], budget: int, out_path: Path) -> Path:
    """Horizontal 100% stacked bars on discriminant questions (Oracle + routers)."""
    _apply_report_style()
    modes = metrics["alignment"]["modes_loaded"]
    blk = metrics["blocks"][f"N={budget}"]
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.73, bottom=0.14, wspace=0.10)

    row_labels = ["Oracle (choix parfait)"] + [ROUTER_LABELS_MULTILINE[m] for m in modes]
    y_pos = np.arange(len(row_labels))

    for ax, branch in zip(axes, REPLAY_BRANCHES):
        ref_disc = blk["routed"][modes[0]][branch]["discriminant"]
        n_disc = int(ref_disc["n_discriminant"])
        n_qf = int(ref_disc["n_qf_only"])
        n_mf = int(ref_disc["n_mf_only"])

        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

        rows: list[tuple[int, int, int]] = [(n_disc, n_qf, n_mf)]
        for mode in modes:
            ds = blk["routed"][mode][branch]["discriminant"]
            rows.append((int(ds["tp"] + ds["tn"]), int(ds["tn"]), int(ds["tp"])))

        for y, (good, tn, tp) in zip(y_pos, rows):
            good_rate = _safe_div(good, n_disc)
            good_pct = 100.0 * good_rate
            bad_pct = 100.0 - good_pct

            ax.barh(y, good_pct, height=0.44, color=GOOD_COLOR, edgecolor="white", linewidth=0.8)
            if bad_pct > 0.0:
                ax.barh(y, bad_pct, left=good_pct, height=0.44, color=BAD_COLOR, edgecolor="white", linewidth=0.8)

            score_txt = f"{good}/{n_disc} ({_fr_pct(good_rate, 1)})"
            if good_pct >= 28.0:
                ax.text(good_pct / 2.0, y, score_txt, va="center", ha="center", color="white", fontweight="bold", fontsize=10.5)
            else:
                ax.text(
                    min(good_pct + 2.0, 98.0),
                    y,
                    score_txt,
                    va="center",
                    ha="left",
                    color="#1F2937",
                    fontweight="bold",
                    fontsize=10.0,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                )

            detail_txt = f"Image tQ : {tn}/{n_qf}  |  Historique : {tp}/{n_mf}"
            ax.text(1.0, y + 0.34, detail_txt, va="center", ha="left", fontsize=9.5, color="#4A5568")

        ax.axvline(50.0, color="#4A5568", ls="--", lw=1.4, zorder=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(row_labels, fontsize=10.5)
        ax.set_ylim(len(row_labels) - 0.30, -0.55)
        ax.set_xlim(0.0, 102.0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.set_xlabel("Part des cas discriminants (%)")
        ax.set_title(
            f"Image unique à tQ vs {BRANCH_LABELS[(branch, budget)]}\nN = {n_disc} cas discriminants",
            fontweight="bold",
            pad=12,
        )

    handles = [
        Patch(facecolor=GOOD_COLOR, label="Bon sampling choisi"),
        Patch(facecolor=BAD_COLOR, label="Mauvais sampling choisi"),
        Line2D([0], [0], color="#4A5568", ls="--", lw=1.4, label="Hasard (50 %)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.87), ncol=3, frameon=True, edgecolor="#CBD5E1")
    fig.suptitle(
        "Dans combien de cas le routeur choisit-il le bon sampling lorsque les deux méthodes divergent ?\n"
        f"(Budget N = {budget} — Seuil par défaut = 0,50)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_accuracy_overview(metrics: dict[str, Any], out_path: Path) -> Path:
    """Two-panel horizontal bar chart comparing baselines, routers, and Oracle ceilings."""
    _apply_report_style()
    modes = metrics["alignment"]["modes_loaded"]
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.8))
    fig.subplots_adjust(left=0.25, right=0.98, top=0.86, bottom=0.22, wspace=0.58)

    base_colors = {
        "q_frame_n1": "#64748B",
        "uniform": "#94A3B8",
        "hybrid": "#334155",
        "topk_spaced": "#1E3A5F",
    }

    for ax, n_val in zip(axes, BUDGETS):
        blk = metrics["blocks"][f"N={n_val}"]
        labels: list[str] = []
        vals: list[float] = []
        colors: list[str] = []
        hatches: list[str | None] = []

        for rid, clr_key in (
            ("q_frame_n1", "q_frame_n1"),
            (f"uniform_n{n_val}", "uniform"),
            (f"hybrid_n{n_val}", "hybrid"),
            (f"topk_spaced_n{n_val}", "topk_spaced"),
        ):
            if rid in blk["baselines"]:
                labels.append(BASELINE_LABELS[rid])
                vals.append(100.0 * blk["baselines"][rid]["categories"]["GLOBAL"]["accuracy"])
                colors.append(base_colors[clr_key])
                hatches.append(None)

        n_base = len(labels)
        for mode in modes:
            for br, ht in (("hybrid", None), ("topk_spaced", "//")):
                rep = blk["routed"][mode][br]
                labels.append(f"{ROUTER_LABELS_INLINE[mode]}\n+ {BRANCH_LABELS[(br, n_val)]}")
                vals.append(100.0 * rep["categories"]["GLOBAL"]["accuracy"])
                colors.append(MODE_COLORS.get(mode, "#7B1FA2"))
                hatches.append(ht)

        y_pos = np.arange(len(labels))
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        bars = ax.barh(y_pos, vals, height=0.66, color=colors, edgecolor="white", linewidth=0.8)
        for bar, ht, v in zip(bars, hatches, vals):
            if ht:
                bar.set_hatch(ht)
                bar.set_edgecolor("#1F2937")
            ax.text(v + 0.7, bar.get_y() + bar.get_height() / 2.0, _fr_pct(v / 100.0, 2), va="center", ha="left", fontsize=9.8, fontweight="bold", color="#1F2937")

        if n_base > 0:
            ax.axhline(n_base - 0.5, color="#CBD5E1", lw=1.2)

        qf_acc = blk["baselines"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
        or_hyb = blk["routed"][modes[0]]["hybrid"]["discriminant"]["oracle_acc"]
        or_sp = blk["routed"][modes[0]]["topk_spaced"]["discriminant"]["oracle_acc"]
        ax.axvline(100.0 * qf_acc, color="#475569", ls="--", lw=1.3, label=f"Image unique à tQ ({_fr_pct(qf_acc, 2)})")
        ax.axvline(100.0 * or_hyb, color="#1E8449", ls="--", lw=1.4, label=f"Oracle — {BRANCH_LABELS[('hybrid', n_val)]} ({_fr_pct(or_hyb, 2)})")
        ax.axvline(100.0 * or_sp, color="#1F618D", ls=":", lw=1.6, label=f"Oracle — {BRANCH_LABELS[('topk_spaced', n_val)]} ({_fr_pct(or_sp, 2)})")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.3)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(82.0, 100.0 * or_hyb + 10.0, 100.0 * or_sp + 10.0))
        ax.set_xlabel("Précision globale (%)")
        ax.set_title(f"Budget N = {n_val}", fontweight="bold", pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=1, frameon=True, edgecolor="#CBD5E1", fontsize=9.3)

    fig.suptitle(
        f"Précision globale des routeurs vs baselines et Oracle\n"
        f"(N = {metrics['alignment']['n_aligned']} questions alignées — Seuil par défaut = 0,50)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_threshold_sweep(metrics: dict[str, Any], out_path: Path) -> Path:
    """Two-panel threshold sweep (N=8 and N=16): global accuracy vs average frames."""
    _apply_report_style()
    modes = metrics["alignment"]["modes_loaded"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.27, wspace=0.12)

    for ax, n_val in zip(axes, BUDGETS):
        blk = metrics["blocks"][f"N={n_val}"]
        qf_acc = 100.0 * blk["baselines"]["q_frame_n1"]["categories"]["GLOBAL"]["accuracy"]
        ax.scatter([1.0], [qf_acc], color="#334155", marker="D", s=70, zorder=6)

        uni_rid = f"uniform_n{n_val}"
        if uni_rid in blk["baselines"]:
            uni_acc = 100.0 * blk["baselines"][uni_rid]["categories"]["GLOBAL"]["accuracy"]
            ax.scatter([float(n_val)], [uni_acc], color="#94A3B8", marker="s", s=70, zorder=5)

        hyb_acc = 100.0 * blk["baselines"][f"hybrid_n{n_val}"]["categories"]["GLOBAL"]["accuracy"]
        sp_acc = 100.0 * blk["baselines"][f"topk_spaced_n{n_val}"]["categories"]["GLOBAL"]["accuracy"]
        ax.scatter([float(n_val)], [hyb_acc], color="#1E8449", marker="^", s=85, zorder=6)
        ax.scatter([float(n_val)], [sp_acc], color="#1F618D", marker="v", s=85, zorder=6)

        or_max = max(
            100.0 * blk["routed"][modes[0]][br]["discriminant"]["oracle_acc"]
            for br in REPLAY_BRANCHES
        )
        ax.axhline(or_max, color="#6B21A8", ls="--", lw=1.3, zorder=2)

        for mode in modes:
            clr = MODE_COLORS.get(mode, "#7B1FA2")
            for br, ls in (("hybrid", "-"), ("topk_spaced", "--")):
                pts = metrics["threshold_sweep"][f"N={n_val}"][mode][br]["points"]
                xs = [p["avg_frames"] for p in pts]
                ys = [100.0 * p["accuracy"] for p in pts]
                ax.plot(xs, ys, ls=ls, marker="o", ms=3.5, lw=2.0, color=clr, zorder=4)
                p05 = next((p for p in pts if abs(p["threshold"] - 0.5) < 1e-6), None)
                if p05 is not None:
                    ax.scatter([p05["avg_frames"]], [100.0 * p05["accuracy"]], color=clr, marker="*", s=180, edgecolor="black", linewidth=0.8, zorder=7)

        if "text_3b" in modes:
            best_pt = max(
                (metrics["threshold_sweep"][f"N={n_val}"]["text_3b"][br]["best_posthoc"] for br in REPLAY_BRANCHES),
                key=lambda p: (p["accuracy"], -p["avg_frames"]),
            )
            bx, by = best_pt["avg_frames"], 100.0 * best_pt["accuracy"]
            offset_x = 0.65 if bx < n_val * 0.55 else -0.65
            ha = "left" if offset_x > 0 else "right"
            ax.annotate(
                f"Max Qwen2.5-VL-3B texte\n{_fr_pct(best_pt['accuracy'], 1)} (seuil {_fr_dec(best_pt['threshold'])}, post-hoc)",
                xy=(bx, by),
                xytext=(np.clip(bx + offset_x, 1.1, n_val - 0.2), min(by + 3.2, or_max - 1.2)),
                fontsize=9.2,
                fontweight="bold",
                color=MODE_COLORS["text_3b"],
                ha=ha,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": MODE_COLORS["text_3b"], "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": MODE_COLORS["text_3b"], "lw": 1.2},
                zorder=8,
            )

        ax.set_xlim(0.7, n_val + 0.6)
        ax.set_ylim(max(30.0, min(qf_acc, hyb_acc, sp_acc) - 8.0), or_max + 4.5)
        ax.set_xlabel("Nombre moyen d'images par question")
        ax.set_title(
            f"Budget N = {n_val} — {BRANCH_LABELS[('hybrid', n_val)].replace(f' (N={n_val})', '')} et Top-K Espacé",
            fontweight="bold",
            pad=10,
        )

    axes[0].set_ylabel("Précision globale (%)")

    legend_handles = [
        Line2D([0], [0], color=MODE_COLORS[m], lw=2.2, label=ROUTER_LABELS_INLINE[m])
        for m in modes
    ] + [
        Line2D([0], [0], color="#334155", ls="-", lw=2.0, label="Branche Hybride"),
        Line2D([0], [0], color="#334155", ls="--", lw=2.0, label="Branche Top-K Espacé"),
        Line2D([0], [0], color="#334155", marker="*", ms=11, lw=0, markeredgecolor="black", label="Seuil par défaut (0,50)"),
        Line2D([0], [0], color="#334155", marker="D", ms=7, lw=0, label="Image unique à tQ (N=1)"),
        Line2D([0], [0], color="#94A3B8", marker="s", ms=7, lw=0, label="Échantillonnage Uniforme (N)"),
        Line2D([0], [0], color="#6B21A8", ls="--", lw=1.4, label="Oracle maximal"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.01),
        ncol=3,
        frameon=True,
        edgecolor="#CBD5E1",
        fontsize=9.6,
    )
    fig.suptitle(
        "Précision globale selon le nombre moyen d'images (balayage du seuil sur P(Historique) de 0,05 à 0,95)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_probability_distributions(
    routers: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    keys: Sequence[tuple[str, str, str]],
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Three-panel histogram of predicted P(Historique) across all aligned questions."""
    _apply_report_style()
    modes = list(routers.keys())
    fig, axes = plt.subplots(1, len(modes), figsize=(15.5, 5.0), sharey=True, squeeze=False)
    ax_list = axes[0]
    fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.16, wspace=0.12)
    bins = np.linspace(0.0, 1.0, 21)

    max_count = 1
    hists: dict[str, np.ndarray] = {}
    for mode in modes:
        vals = [float(routers[mode][k]["p_history"]) for k in keys]
        counts, _ = np.histogram(vals, bins=bins)
        hists[mode] = counts
        max_count = max(max_count, int(np.max(counts)))

    for i, (ax, mode) in enumerate(zip(ax_list, modes)):
        vals = [float(routers[mode][k]["p_history"]) for k in keys]
        ax.hist(vals, bins=bins, color=MODE_COLORS.get(mode, "#7B1FA2"), alpha=0.82, edgecolor="white", linewidth=0.8)
        ax.axvline(0.5, color="#C0392B", ls="--", lw=1.7, label="Seuil par défaut (0,50)")
        hist_rate = float(metrics["router_diagnostics"][mode]["history_rate"])
        badge = f"Historique : {_fr_pct(hist_rate, 1)}  |  Image unique à tQ : {_fr_pct(1.0 - hist_rate, 1)}"
        ax.text(
            0.5,
            max_count * 1.15,
            badge,
            ha="center",
            va="center",
            fontsize=9.2,
            color="#1F2937",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )
        ax.set_ylim(0, max_count * 1.30)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0,00", "0,25", "0,50", "0,75", "1,00"])
        ax.set_xlabel("Probabilité prédite P(Historique)")
        if i == 0:
            ax.set_ylabel("Nombre de questions")
        ax.set_title(ROUTER_LABELS_MULTILINE[mode], fontweight="bold", pad=10)

    fig.suptitle(
        f"Distribution des probabilités de routage vers l'historique (N = {len(keys)} questions alignées, seuil = 0,50)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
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
    images_dir: Path | None = None,
    drive_images_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full CPU replay evaluation, threshold sweep, 5 clean report figures, JSON, and Markdown report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(images_dir) if images_dir is not None else DEFAULT_IMAGES_DIR
    img_dir.mkdir(parents=True, exist_ok=True)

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

    fig_paths = {
        "discriminants_n8": plot_discriminant_choices(metrics, 8, img_dir / FIGURE_FILES["discriminants_n8"]),
        "discriminants_n16": plot_discriminant_choices(metrics, 16, img_dir / FIGURE_FILES["discriminants_n16"]),
        "accuracy_overview": plot_accuracy_overview(metrics, img_dir / FIGURE_FILES["accuracy_overview"]),
        "threshold_sweep": plot_threshold_sweep(metrics, img_dir / FIGURE_FILES["threshold_sweep"]),
        "probability_dist": plot_probability_distributions(routers, keys, metrics, img_dir / FIGURE_FILES["probability_dist"]),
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
    parser.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--drive_images_dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if (args.eval_csv and args.eval_csv.is_file()) else (_ROOT / args.eval_csv if args.eval_csv else None)
    metrics = run_replay_eval(
        exp_dir=args.exp_dir,
        router_dir=args.router_dir,
        out_dir=args.out_dir,
        eval_csv=eval_csv,
        images_dir=args.images_dir,
        drive_images_dir=args.drive_images_dir,
    )
    print(f"[DONE] Part 2 replay aligned N={metrics['alignment']['n_aligned']} -> {args.out_dir}")
    print(f"       Report : {args.out_dir / 'part2_router_report.md'}")
    print(f"       Metrics: {args.out_dir / 'part2_router_metrics.json'}")
    for p in metrics["figures"].values():
        print(f"       Figure : {p}")
    for p in metrics.get("drive_figures", {}).values():
        print(f"       Drive  : {p}")


if __name__ == "__main__":
    main()
