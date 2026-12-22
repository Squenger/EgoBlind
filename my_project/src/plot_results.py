"""Phase 4.1: judged EgoBlind JSONL -> accuracy/latency figures and a Markdown summary."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.eval_gemini import (
    CATEGORIES,
    compare_eval_runs,
    compute_accuracy_summary,
    load_jsonl,
)

PRED_RE = re.compile(
    r"^(?P<split>.+)_(?P<strategy>q_frame|uniform|oxford_topk|topk_spaced|hybrid|adaptive)_n(?P<n>\d+)\.jsonl$"
)
STRATEGIES = ("q_frame", "uniform", "oxford_topk", "topk_spaced", "hybrid", "adaptive")
PALETTE = {
    "q_frame": "#7f8c8d",
    "uniform": "#95a5a6",
    "oxford_topk": "#e67e22",
    "topk_spaced": "#2980b9",
    "hybrid": "#27ae60",
    "adaptive": "#8e44ad",
}
CAT_SHORT = {
    "GLOBAL": "GLOBAL",
    "information reading": "Info",
    "safety warnings": "Safety",
    "navigation": "Nav",
    "other resources": "Other",
    "tool use": "Tool",
    "social communication": "Social",
}


def discover_runs(out_dir: Path) -> list[dict]:
    """Find prediction JSONL files and their judged counterparts in `out_dir`."""
    runs: list[dict] = []
    for pred_path in sorted(out_dir.glob("*.jsonl")):
        match = PRED_RE.match(pred_path.name)
        if match is None or pred_path.name.endswith("_eval.jsonl"):
            continue
        eval_path = pred_path.with_name(pred_path.stem + "_eval.jsonl")
        preds = load_jsonl(pred_path)
        latencies = [float(r["latency_s"]) for r in preds if r.get("latency_s") is not None]
        runs.append({
            "split": match.group("split"),
            "strategy": match.group("strategy"),
            "n_frames": int(match.group("n")),
            "pred_path": pred_path,
            "eval_path": eval_path if eval_path.is_file() else None,
            "mean_latency_s": (sum(latencies) / len(latencies)) if latencies else float("nan"),
            "n_pred": len(preds),
        })
    return runs


def _eval_summary(run: dict) -> dict | None:
    if run["eval_path"] is None:
        return None
    return compute_accuracy_summary(load_jsonl(run["eval_path"]))


def plot_accuracy_by_category(runs: list[dict], fig_dir: Path) -> list[Path]:
    """Grouped barplots of judged accuracy by strategy and EgoBlind category."""
    saved: list[Path] = []
    cats = ["GLOBAL", *CATEGORIES]
    for n_frames in (8, 16):
        subset = [r for r in runs if r["n_frames"] == n_frames and r["eval_path"] is not None]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(13.5, 5.4), constrained_layout=True)
        x = np.arange(len(cats))
        width = 0.8 / max(1, len(subset))
        for i, run in enumerate(sorted(subset, key=lambda r: STRATEGIES.index(r["strategy"]))):
            summary = _eval_summary(run)
            vals = [100.0 * float(summary.get(c, {}).get("accuracy", 0.0)) for c in cats]
            offset = (i - (len(subset) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=run["strategy"], color=PALETTE[run["strategy"]], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([CAT_SHORT[c] for c in cats])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy [%]")
        ax.set_title(f"EgoBlind accuracy by strategy and category (N={n_frames})")
        ax.legend(ncol=3, fontsize=8, frameon=True)
        ax.grid(axis="y", alpha=0.3)
        path = fig_dir / f"accuracy_by_category_n{n_frames}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)
    return saved


def plot_budget_and_latency(runs: list[dict], fig_dir: Path) -> Path | None:
    """Accuracy vs frame budget N and mean VLM latency."""
    judged = [r for r in runs if r["eval_path"] is not None]
    if not judged:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    for strategy in STRATEGIES:
        pts = sorted((r for r in judged if r["strategy"] == strategy), key=lambda r: r["n_frames"])
        if not pts:
            continue
        ns = [r["n_frames"] for r in pts]
        acc = [100.0 * float(_eval_summary(r)["GLOBAL"]["accuracy"]) for r in pts]
        lat = [r["mean_latency_s"] for r in pts]
        axes[0].plot(ns, acc, marker="o", label=strategy, color=PALETTE[strategy])
        axes[1].plot(ns, lat, marker="o", label=strategy, color=PALETTE[strategy])
    axes[0].set_xlabel("Frame budget N")
    axes[0].set_ylabel("Global accuracy [%]")
    axes[0].set_title("Accuracy vs N")
    axes[1].set_xlabel("Frame budget N")
    axes[1].set_ylabel("Mean latency [s]")
    axes[1].set_title("Latency vs N")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=True)
    path = fig_dir / "accuracy_latency_vs_n.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary_table(runs: list[dict], out_path: Path) -> Path:
    """Write global/category scores plus saved/broken questions versus uniform."""
    lines = [
        "# EgoBlind VLM summary",
        "",
        "| Split | Strategy | N | Acc GLOBAL | Mean latency (s) | Saved vs uniform | Broken vs uniform | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_key = {(r["split"], r["strategy"], r["n_frames"]): r for r in runs}
    for run in sorted(runs, key=lambda r: (r["split"], r["n_frames"], STRATEGIES.index(r["strategy"]))):
        summary = _eval_summary(run)
        acc = f"{100.0 * float(summary['GLOBAL']['accuracy']):.2f}%" if summary else "n/a"
        saved = broken = p_val = "—"
        base = by_key.get((run["split"], "uniform", run["n_frames"]))
        if (
            run["strategy"] != "uniform"
            and run["eval_path"] is not None
            and base is not None
            and base["eval_path"] is not None
        ):
            cmp_res = compare_eval_runs(base["eval_path"], run["eval_path"])
            saved = str(cmp_res["paired"]["saved"])
            broken = str(cmp_res["paired"]["broken"])
            p_val = f"{cmp_res['mcnemar']['p_value']:.4g}"
        lat = run["mean_latency_s"]
        lat_s = f"{lat:.3f}" if lat == lat else "n/a"
        lines.append(
            f"| {run['split']} | {run['strategy']} | {run['n_frames']} | {acc} | {lat_s} | {saved} | {broken} | {p_val} |"
        )

    lines.extend(["", "## Per-category accuracy", ""])
    for run in sorted(runs, key=lambda r: (r["n_frames"], STRATEGIES.index(r["strategy"]))):
        summary = _eval_summary(run)
        if summary is None:
            continue
        lines.append(f"### {run['strategy']} N={run['n_frames']}")
        lines.append("")
        lines.append("| Category | N | Accuracy | Avg score |")
        lines.append("|---|---:|---:|---:|")
        for cat, vals in summary.items():
            lines.append(
                f"| {cat} | {int(vals['n'])} | {100.0 * float(vals['accuracy']):.2f}% | {float(vals['avg_score']):.2f} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_all(out_dir: Path) -> dict[str, Path]:
    """Read judged runs from `out_dir` and write figures plus `summary_table.md`."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(out_dir)
    paths: dict[str, Path] = {}
    for path in plot_accuracy_by_category(runs, fig_dir):
        paths[path.stem] = path
    budget_path = plot_budget_and_latency(runs, fig_dir)
    if budget_path is not None:
        paths[budget_path.stem] = budget_path
    paths["summary_table"] = write_summary_table(runs, out_dir / "summary_table.md")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot judged EgoBlind VLM experiment results.")
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    args = parser.parse_args()
    paths = generate_all(args.out_dir)
    for name, path in paths.items():
        print(f"[SAVED] {name}: {path}")


if __name__ == "__main__":
    main()
