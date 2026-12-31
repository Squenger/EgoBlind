"""Phase V2.2 (0 GPU): latency aggregation, Critic audit, CSV/JSON tables, and report figures."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.2 - Real-Time Latency Audit Without Precomputed SigLIP Cache"
DEFAULT_OUTPUTS = PHASE_DIR / "outputs"
DEFAULT_IMAGES = PHASE_DIR / "images"
DEFAULT_DATA = PHASE_DIR / "data"
ROOT_IMAGES = _ROOT / "images" / "Phase V2.2 - Real-Time Latency Audit Without Precomputed SigLIP Cache"

STRATEGY_KEYS = ("q_frame_n1", "hybrid_n8", "topk_spaced_n16")
METHOD_LABELS = {
    "q_frame_n1": "Single Frame at tQ (Q-Frame, N=1)",
    "hybrid_n8": "Hybrid 6+2 (N=8)",
    "topk_spaced_n16": "Top-K Spaced (N=16)",
}
BUCKET_LABELS = {
    "short": "Short (tQ < 20 s)",
    "medium": "Medium (20-60 s)",
    "long": "Long (tQ > 60 s)",
}
FIGURE_FILES = {
    "latency_breakdown": "Figure 1 - End-to-End Latency Breakdown Streaming vs Cold Mode by Video Duration.png",
    "ttft_decode": "Figure 2 - VLM Time to First Token vs Token Decoding Latency Across Strategies.png",
    "siglip_throughput": "Figure 3 - Online SigLIP 2fps Per-Frame Encoding Throughput.png",
    "remaining_budget": "Figure 4 - Remaining Latency Budget to Hit 1.5s and 2.0s Real-Time Targets.png",
}
DATA_FILES = {
    "latency_table": "Table - Part V2.2 Streaming vs Cold End-to-End Latency by Video Duration Bucket.csv",
    "siglip_table": "Table - Part V2.2 Online SigLIP 2fps Frame Throughput and Real-Time Margin.csv",
    "metrics_json": "Metrics - Part V2.2 Full Per-Video Real-Time Latency Breakdown.json",
}
OUTPUT_FILES = {
    "smoke_report": "Smoke Test Output - Part V2.2 5-Video Latency Profiling Check.md",
    "critic_report": "Report - Part V2.2 Real-Time Latency Audit Critic Analysis and Feasibility Verdict.md",
}
COLORS = {
    "q_frame_n1": "#0072B2",
    "hybrid_n8": "#009E73",
    "topk_spaced_n16": "#D55E00",
    "ttft": "#0072B2",
    "decode": "#E69F00",
    "cold": "#64748B",
    "stream": "#009E73",
    "target": "#D55E00",
}
TARGET_1_5 = 1.5
TARGET_2_0 = 2.0
SIGLIP_FRAME_BUDGET_MS = 500.0
SIGLIP_QUERY_NEGLIGIBLE_S = 0.050


def _apply_style() -> None:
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
    })


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def flatten_strategy_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Expand nested per-sample JSONL into one row per (question, strategy)."""
    flat: list[dict[str, Any]] = []
    for rec in records:
        for key in STRATEGY_KEYS:
            st = rec["strategies"][key]
            flat.append({
                "question_id": rec["question_id"],
                "video_id": rec["video_id"],
                "t_q": float(rec["t_q"]),
                "bucket": rec["bucket"],
                "n_causal_frames": int(rec["n_causal_frames"]),
                "siglip_vision_per_frame_ms_mean": float(rec["siglip_vision_per_frame_ms_mean"]),
                "online_siglip_query_overhead_s": float(rec["online_siglip_query_overhead_s"]),
                "strategy_key": key,
                "method": METHOD_LABELS[key],
                **{k: st[k] for k in st if k != "selected_timestamps"},
            })
    return pd.DataFrame(flat)


def summarize_latencies(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
    }


def remaining_budget_s(latency_s: float, target_s: float) -> float:
    """Positive means spare time left; negative means the target is already missed."""
    return float(target_s) - float(latency_s)


def pearson_r(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def build_metrics(records: list[dict[str, Any]], io_probe: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    df = flatten_strategy_rows(records)
    per_strategy: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for key in STRATEGY_KEYS:
        sub = df.loc[df["strategy_key"] == key]
        stream = summarize_latencies(sub["streaming_query_latency_s"])
        cold = summarize_latencies(sub["cold_end_to_end_latency_s"])
        ttft = summarize_latencies(sub["vlm_ttft_s"])
        decode = summarize_latencies(sub["vlm_decode_s"])
        tokens = summarize_latencies(sub["n_generated_tokens"])
        per_strategy[key] = {
            "method": METHOD_LABELS[key],
            "streaming": stream,
            "cold": cold,
            "ttft": ttft,
            "decode": decode,
            "n_generated_tokens": tokens,
            "r_decode_vs_tokens": pearson_r(sub["vlm_decode_s"].tolist(), sub["n_generated_tokens"].tolist()),
            "r_vlm_total_vs_tokens": pearson_r(sub["vlm_total_s"].tolist(), sub["n_generated_tokens"].tolist()),
            "remaining_to_1_5s_mean": remaining_budget_s(stream["mean"], TARGET_1_5),
            "remaining_to_2_0s_mean": remaining_budget_s(stream["mean"], TARGET_2_0),
            "by_bucket": {},
        }
        for bucket in ("short", "medium", "long", "all"):
            bsub = sub if bucket == "all" else sub.loc[sub["bucket"] == bucket]
            s_stats = summarize_latencies(bsub["streaming_query_latency_s"])
            c_stats = summarize_latencies(bsub["cold_end_to_end_latency_s"])
            per_strategy[key]["by_bucket"][bucket] = {"streaming": s_stats, "cold": c_stats}
            table_rows.append({
                "method": METHOD_LABELS[key],
                "duration_bucket": "All" if bucket == "all" else BUCKET_LABELS[bucket],
                "n": s_stats["n"],
                "streaming_mean_s": round(s_stats["mean"], 4),
                "streaming_median_s": round(s_stats["median"], 4),
                "streaming_p90_s": round(s_stats["p90"], 4),
                "streaming_p95_s": round(s_stats["p95"], 4),
                "cold_mean_s": round(c_stats["mean"], 4),
                "cold_median_s": round(c_stats["median"], 4),
                "cold_p90_s": round(c_stats["p90"], 4),
                "cold_p95_s": round(c_stats["p95"], 4),
                "mean_ttft_s": round(float(bsub["vlm_ttft_s"].mean()) if len(bsub) else 0.0, 4),
                "mean_decode_s": round(float(bsub["vlm_decode_s"].mean()) if len(bsub) else 0.0, 4),
                "mean_generated_tokens": round(float(bsub["n_generated_tokens"].mean()) if len(bsub) else 0.0, 2),
            })

    frame_ms = [float(x) for rec in records for x in rec.get("siglip_vision_per_frame_ms", [])]
    siglip_stats = summarize_latencies(frame_ms)
    query_overhead = summarize_latencies([rec["online_siglip_query_overhead_s"] for rec in records])
    peak_mem = [rec.get("peak_cuda_mem_gb") for rec in records if rec.get("peak_cuda_mem_gb") is not None]

    qf_tok = per_strategy["q_frame_n1"]["n_generated_tokens"]["mean"]
    hy_tok = per_strategy["hybrid_n8"]["n_generated_tokens"]["mean"]
    qf_stream = per_strategy["q_frame_n1"]["streaming"]["mean"]
    hy_stream = per_strategy["hybrid_n8"]["streaming"]["mean"]

    bottleneck = "vlm_decode"
    mean_ttft = float(np.mean([per_strategy[k]["ttft"]["mean"] for k in STRATEGY_KEYS]))
    mean_decode = float(np.mean([per_strategy[k]["decode"]["mean"] for k in STRATEGY_KEYS]))
    mean_cold_decode = float(np.mean([rec["cold_video_decode_s"] for rec in records])) if records else 0.0
    if mean_ttft >= mean_decode and mean_ttft >= mean_cold_decode:
        bottleneck = "vlm_ttft_prefill"
    elif mean_cold_decode > mean_decode and mean_cold_decode > mean_ttft:
        bottleneck = "cold_video_decode"

    siglip_ok = bool(frame_ms) and siglip_stats["p95"] < SIGLIP_FRAME_BUDGET_MS
    query_siglip_negligible = query_overhead["mean"] < SIGLIP_QUERY_NEGLIGIBLE_S
    stream_hybrid_ok_2s = per_strategy["hybrid_n8"]["streaming"]["p95"] <= TARGET_2_0
    verdict = "GO" if (siglip_ok and query_siglip_negligible and stream_hybrid_ok_2s) else "NO-GO"

    return {
        "n_samples": len(records),
        "per_strategy": per_strategy,
        "latency_table_rows": table_rows,
        "siglip_per_frame_ms": siglip_stats,
        "online_siglip_query_overhead_s": query_overhead,
        "siglip_sustains_2fps": siglip_ok,
        "online_siglip_negligible_at_tq": query_siglip_negligible,
        "q_frame_vs_hybrid": {
            "q_frame_mean_tokens": qf_tok,
            "hybrid_mean_tokens": hy_tok,
            "q_frame_mean_streaming_s": qf_stream,
            "hybrid_mean_streaming_s": hy_stream,
            "q_frame_slower_than_hybrid": qf_stream > hy_stream,
        },
        "mean_ttft_s": mean_ttft,
        "mean_decode_s": mean_decode,
        "mean_cold_decode_s": mean_cold_decode,
        "true_bottleneck": bottleneck,
        "peak_cuda_mem_gb_max": max(peak_mem) if peak_mem else None,
        "io_probe": io_probe or [],
        "verdict": verdict,
        "targets_s": {"realtime_1_5": TARGET_1_5, "realtime_2_0": TARGET_2_0},
    }


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_figures(metrics: dict[str, Any], df: pd.DataFrame, images_dir: Path) -> list[Path]:
    _apply_style()
    paths: list[Path] = []

    # Figure 1: grouped bars, streaming vs cold, by duration bucket.
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    buckets = ("short", "medium", "long")
    x = np.arange(len(STRATEGY_KEYS))
    w = 0.36
    for ax, bucket in zip(axes, buckets):
        stream_vals, cold_vals = [], []
        for key in STRATEGY_KEYS:
            stream_vals.append(metrics["per_strategy"][key]["by_bucket"][bucket]["streaming"]["mean"])
            cold_vals.append(metrics["per_strategy"][key]["by_bucket"][bucket]["cold"]["mean"])
        ax.bar(x - w / 2, stream_vals, width=w, color=COLORS["stream"], label="Streaming perceived latency")
        ax.bar(x + w / 2, cold_vals, width=w, color=COLORS["cold"], label="Cold on-demand latency")
        ax.axhline(TARGET_2_0, color=COLORS["target"], linestyle=":", linewidth=1.2, label="2.0 s target")
        ax.set_title(BUCKET_LABELS[bucket])
        ax.set_xticks(x)
        ax.set_xticklabels([
            "Single Frame at tQ\n(Q-Frame, N=1)",
            "Hybrid 6+2 (N=8)",
            "Top-K Spaced (N=16)",
        ])
        ax.set_ylabel("Mean latency (s)" if bucket == "short" else "")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("End-to-End Latency Breakdown: Streaming vs Cold Mode by Video Duration", y=1.03)
    paths.append(_save_fig(fig, images_dir / FIGURE_FILES["latency_breakdown"]))

    # Figure 2: TTFT vs decode stacked bars + token annotation.
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    labels = [METHOD_LABELS[k] for k in STRATEGY_KEYS]
    ttft = [metrics["per_strategy"][k]["ttft"]["mean"] for k in STRATEGY_KEYS]
    decode = [metrics["per_strategy"][k]["decode"]["mean"] for k in STRATEGY_KEYS]
    tokens = [metrics["per_strategy"][k]["n_generated_tokens"]["mean"] for k in STRATEGY_KEYS]
    xpos = np.arange(len(labels))
    ax.barh(xpos, ttft, color=COLORS["ttft"], label="Time to first token (prefill)")
    ax.barh(xpos, decode, left=ttft, color=COLORS["decode"], label="Autoregressive decode")
    for i, (a, b, tok) in enumerate(zip(ttft, decode, tokens)):
        ax.text(a + b + 0.03, i, f"{tok:.1f} tokens", va="center", fontsize=9.5)
    ax.set_yticks(xpos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean VLM latency (s)")
    ax.set_title("VLM Time to First Token vs Token Decoding Latency Across Strategies")
    ax.legend(frameon=False, loc="lower right")
    paths.append(_save_fig(fig, images_dir / FIGURE_FILES["ttft_decode"]))

    # Figure 3: SigLIP per-frame throughput vs 500 ms budget.
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    means = df.drop_duplicates("question_id")["siglip_vision_per_frame_ms_mean"]
    ax.hist(means, bins=12, color="#0072B2", edgecolor="white")
    ax.axvline(SIGLIP_FRAME_BUDGET_MS, color=COLORS["target"], linestyle="--", label="500 ms / frame (2 fps budget)")
    ax.axvline(float(means.mean()) if len(means) else 0.0, color="#009E73", linestyle=":", label="Mean per-frame encode time")
    ax.set_xlabel("Mean SigLIP vision encode time per frame (ms)")
    ax.set_ylabel("Number of videos")
    ax.set_title("Online SigLIP 2fps Per-Frame Encoding Throughput")
    ax.legend(frameon=False)
    paths.append(_save_fig(fig, images_dir / FIGURE_FILES["siglip_throughput"]))

    # Figure 4: remaining budget to 1.5 s and 2.0 s.
    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    x = np.arange(len(STRATEGY_KEYS))
    rem15 = [metrics["per_strategy"][k]["remaining_to_1_5s_mean"] for k in STRATEGY_KEYS]
    rem20 = [metrics["per_strategy"][k]["remaining_to_2_0s_mean"] for k in STRATEGY_KEYS]
    ax.bar(x - 0.18, rem15, width=0.36, color="#0072B2", label="Remaining budget vs 1.5 s")
    ax.bar(x + 0.18, rem20, width=0.36, color="#009E73", label="Remaining budget vs 2.0 s")
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[k] for k in STRATEGY_KEYS], rotation=8)
    ax.set_ylabel("Remaining latency budget (s)")
    ax.set_title("Remaining Latency Budget to Hit 1.5s and 2.0s Real-Time Targets")
    ax.legend(frameon=False)
    paths.append(_save_fig(fig, images_dir / FIGURE_FILES["remaining_budget"]))
    return paths


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _mirror(paths: list[Path], drive_dir: Path | None, sub: str) -> None:
    if drive_dir is None:
        return
    dest = Path(drive_dir) / sub
    dest.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy2(p, dest / p.name)


def build_smoke_report(records: list[dict[str, Any]], io_probe: list[dict[str, Any]]) -> tuple[str, bool]:
    checks: list[str] = []
    ok = True
    for rec in records:
        for key in STRATEGY_KEYS:
            st = rec["strategies"][key]
            if not (float(st["vlm_ttft_s"]) > 0):
                ok = False
                checks.append(f"- FAIL `{rec['question_id']}` / {METHOD_LABELS[key]}: ttft_s={st['vlm_ttft_s']}")
            if float(st["vlm_decode_s"]) < 0:
                ok = False
                checks.append(f"- FAIL `{rec['question_id']}` / {METHOD_LABELS[key]}: decode_s={st['vlm_decode_s']}")
        if float(rec["siglip_vision_per_frame_ms_mean"]) >= SIGLIP_FRAME_BUDGET_MS:
            ok = False
            checks.append(
                f"- FAIL `{rec['question_id']}`: SigLIP {rec['siglip_vision_per_frame_ms_mean']:.1f} ms/frame >= 500 ms"
            )
    io_ok = True
    for row in io_probe:
        if not row.get("same_timestamps", False):
            io_ok = False
            checks.append(f"- FAIL Drive vs tmp timestamps mismatch on video {row.get('video_id')}")
    if not checks:
        checks.append("- All smoke gates passed: ttft_s > 0, decode_s >= 0, SigLIP < 500 ms/frame, Drive vs tmp timestamps match.")
    md = "\n".join([
        "# Smoke Test Output - Part V2.2 5-Video Latency Profiling Check",
        "",
        f"- Samples: **{len(records)}**",
        f"- Gate: **{'PASS' if ok and io_ok else 'FAIL'}**",
        "",
        "## Checks",
        *checks,
        "",
        "## Drive vs local tmp decode probe",
        "",
        "| Video | tQ (s) | Drive decode (s) | tmp decode (s) | Same timestamps |",
        "|---|---:|---:|---:|---|",
        *[
            f"| {r['video_id']} | {r['t_q']:.2f} | {r['drive_decode_s']:.3f} | {r['tmp_decode_s']:.3f} | {r['same_timestamps']} |"
            for r in io_probe
        ],
        "",
    ])
    return md, bool(ok and io_ok)


def build_critic_report(metrics: dict[str, Any]) -> str:
    qh = metrics["q_frame_vs_hybrid"]
    lines = [
        "# Report - Part V2.2 Real-Time Latency Audit Critic Analysis and Feasibility Verdict",
        "",
        "## Setup",
        "- No precomputed SigLIP `.pt` cache was read.",
        "- Official Table 12 blind-aware prompt, greedy decoding, `min_pixels=3136`, `max_pixels=151200`.",
        "- Videos were copied to local tmp before timing; CUDA stages used `torch.cuda.synchronize()`.",
        f"- Samples: **{metrics['n_samples']}** stratified questions.",
        "",
        "## Streaming vs cold latency (mean seconds)",
        "",
        "| Method | Streaming mean | Streaming p95 | Cold mean | Cold p95 | Mean TTFT | Mean decode | Mean tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in STRATEGY_KEYS:
        s = metrics["per_strategy"][key]
        lines.append(
            f"| {s['method']} | {s['streaming']['mean']:.3f} | {s['streaming']['p95']:.3f} | "
            f"{s['cold']['mean']:.3f} | {s['cold']['p95']:.3f} | {s['ttft']['mean']:.3f} | "
            f"{s['decode']['mean']:.3f} | {s['n_generated_tokens']['mean']:.1f} |"
        )
    sig = metrics["siglip_per_frame_ms"]
    lines.extend([
        "",
        "## Online SigLIP at 2 fps",
        f"- Per-frame encode: mean **{sig['mean']:.1f} ms**, p95 **{sig['p95']:.1f} ms** (budget 500 ms).",
        f"- Query-time SigLIP overhead proxy (mean frame encode): **{metrics['online_siglip_query_overhead_s']['mean']*1000:.1f} ms**.",
        f"- Sustains 2 fps: **{metrics['siglip_sustains_2fps']}**.",
        f"- Negligible at tQ (<50 ms): **{metrics['online_siglip_negligible_at_tq']}**.",
        "",
        "## TTFT vs decode (why Q-Frame can be slower than Hybrid)",
        f"- Q-Frame mean tokens: **{qh['q_frame_mean_tokens']:.1f}**; Hybrid mean tokens: **{qh['hybrid_mean_tokens']:.1f}**.",
        f"- Q-Frame slower than Hybrid on streaming mean: **{qh['q_frame_slower_than_hybrid']}**.",
        f"- Decode vs token correlation (Q-Frame): **{metrics['per_strategy']['q_frame_n1']['r_decode_vs_tokens']}**.",
        "",
        "## Remaining budget for V2.3 / V2.4",
    ])
    for key in STRATEGY_KEYS:
        s = metrics["per_strategy"][key]
        lines.append(
            f"- {s['method']}: remaining vs 1.5 s = **{s['remaining_to_1_5s_mean']:+.3f} s**; "
            f"vs 2.0 s = **{s['remaining_to_2_0s_mean']:+.3f} s**."
        )
    io = metrics.get("io_probe") or []
    if io:
        drive_mean = float(np.mean([r["drive_decode_s"] for r in io]))
        tmp_mean = float(np.mean([r["tmp_decode_s"] for r in io]))
        lines.extend([
            "",
            "## Drive vs local tmp I/O",
            f"- Mean causal decode: Drive **{drive_mean:.3f} s** vs tmp **{tmp_mean:.3f} s** on {len(io)} videos.",
        ])
    lines.extend([
        "",
        "## Critic verdict",
        f"- True bottleneck: **{metrics['true_bottleneck']}**.",
        f"- Peak CUDA memory: **{metrics['peak_cuda_mem_gb_max']} GB**.",
        f"- Smart-glasses real-time feasibility: **{metrics['verdict']}**.",
        "",
        "V2.3 (Q-Frame multi-resolution, FlashVID) and V2.4 (ReQuest) should spend their remaining budget on the VLM bottleneck identified above, not on SigLIP if online 2 fps encoding is already negligible.",
        "",
    ])
    return "\n".join(lines)


def run_analysis(
    jsonl_path: Path,
    outputs_dir: Path = DEFAULT_OUTPUTS,
    images_dir: Path = DEFAULT_IMAGES,
    data_dir: Path = DEFAULT_DATA,
    drive_dir: Path | None = None,
    io_probe_json: Path | None = None,
    smoke: bool = False,
    root_images_dir: Path | None = ROOT_IMAGES,
) -> dict[str, Any]:
    records = load_jsonl(jsonl_path)
    io_probe = json.loads(io_probe_json.read_text(encoding="utf-8")) if io_probe_json and io_probe_json.is_file() else []
    outputs_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        md, gate = build_smoke_report(records, io_probe)
        out = outputs_dir / OUTPUT_FILES["smoke_report"]
        out.write_text(md, encoding="utf-8")
        _mirror([out], drive_dir, "outputs")
        return {"gate_pass": gate, "report_path": str(out)}

    metrics = build_metrics(records, io_probe=io_probe)
    df = flatten_strategy_rows(records)
    fig_paths = plot_figures(metrics, df, images_dir)
    table_path = _write_csv(data_dir / DATA_FILES["latency_table"], metrics["latency_table_rows"])
    siglip_rows = [{
        "n_frames": metrics["siglip_per_frame_ms"]["n"],
        "mean_ms": round(metrics["siglip_per_frame_ms"]["mean"], 3),
        "median_ms": round(metrics["siglip_per_frame_ms"]["median"], 3),
        "p90_ms": round(metrics["siglip_per_frame_ms"]["p90"], 3),
        "p95_ms": round(metrics["siglip_per_frame_ms"]["p95"], 3),
        "budget_ms": SIGLIP_FRAME_BUDGET_MS,
        "sustains_2fps": metrics["siglip_sustains_2fps"],
        "query_overhead_mean_s": round(metrics["online_siglip_query_overhead_s"]["mean"], 4),
        "negligible_at_tq": metrics["online_siglip_negligible_at_tq"],
    }]
    siglip_path = _write_csv(data_dir / DATA_FILES["siglip_table"], siglip_rows)
    metrics_path = data_dir / DATA_FILES["metrics_json"]
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_path = outputs_dir / OUTPUT_FILES["critic_report"]
    report_path.write_text(build_critic_report(metrics), encoding="utf-8")

    if root_images_dir is not None:
        root_images_dir.mkdir(parents=True, exist_ok=True)
        for p in fig_paths:
            shutil.copy2(p, root_images_dir / p.name)

    _mirror([table_path, siglip_path, metrics_path], drive_dir, "data")
    _mirror([report_path], drive_dir, "outputs")
    _mirror(fig_paths, drive_dir, "images")
    return {
        "metrics": metrics,
        "figures": [str(p) for p in fig_paths],
        "report": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase V2.2 latency analysis, Critic audit, and figures.")
    p.add_argument("--jsonl", type=Path, required=True)
    p.add_argument("--io_probe_json", type=Path, default=None)
    p.add_argument("--outputs_dir", type=Path, default=DEFAULT_OUTPUTS)
    p.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--drive_dir", type=Path, default=None)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = run_analysis(
        jsonl_path=args.jsonl,
        outputs_dir=args.outputs_dir,
        images_dir=args.images_dir,
        data_dir=args.data_dir,
        drive_dir=args.drive_dir,
        io_probe_json=args.io_probe_json,
        smoke=args.smoke,
    )
    if args.smoke:
        print(f"Smoke report -> {res['report_path']} | gate_pass={res['gate_pass']}")
        if not res["gate_pass"]:
            sys.exit(1)
        return
    print(f"V2.2 analysis complete | Verdict: {res['metrics']['verdict']}")
    print(f"  report: {res['report']}")
    for p in res["figures"]:
        print(f"  figure: {p}")


if __name__ == "__main__":
    main()
