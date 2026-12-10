"""Phase 1 visualization suite: 4 high-resolution SigLIP diagnostic & coherence figures."""

import argparse
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

CATEGORIES = [
    "information reading",
    "safety warnings",
    "navigation",
    "other resources",
    "tool use",
    "social communication",
]
CAT_SHORT = {
    "information reading": "Info Reading",
    "safety warnings": "Safety Warn.",
    "navigation": "Navigation",
    "other resources": "Other Res.",
    "tool use": "Tool Use",
    "social communication": "Social Comm.",
}
PALETTE = {
    "uniform": "#7f8c8d",
    "oxford_topk": "#e67e22",
    "topk_spaced": "#2980b9",
    "hybrid": "#27ae60",
    "explicit": "#2980b9",
    "referential": "#c0392b",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfbfc",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
    })


def plot_fig1_temporal(df: pd.DataFrame, out_path: Path) -> Path:
    """Fig 1 (Phase 1.1): 2x3 grid of delay `t_q - t*` (s) + inset relative time `t* / t_q`."""
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)

    for ax, cat in zip(axes.flat, CATEGORIES):
        sub = df[df["category"] == cat]
        if sub.empty:
            ax.set_title(f"{CAT_SHORT[cat]} (N=0)")
            ax.axis("off")
            continue

        delays = sub["delay_s"].dropna().to_numpy()
        rels = sub["rel_time"].dropna().to_numpy()
        med_d = float(np.median(delays)) if len(delays) else float("nan")
        med_r = float(np.median(rels)) if len(rels) else float("nan")

        # Clip extreme long tail at 98th percentile for legible histograms (exact median untouched).
        hi = max(5.0, float(np.percentile(delays, 98))) if len(delays) else 10.0
        ax.hist(np.clip(delays, 0, hi), bins=24, color="#3498db", alpha=0.75, edgecolor="white")
        ax.axvline(med_d, color="#c0392b", ls="--", lw=1.8, label=f"med={med_d:.2f}s")
        ax.set_title(f"{CAT_SHORT[cat]} (N={len(sub)})", fontweight="bold")
        ax.set_xlabel("Delay $t_Q - t^*$ (s)")
        ax.set_ylabel("Questions")
        ax.legend(loc="upper left", fontsize=8, frameon=True)

        # Top-right inset showing relative position t* / t_Q in [0, 1].
        inset = ax.inset_axes([0.54, 0.50, 0.43, 0.44])
        inset.hist(np.clip(rels, 0.0, 1.0), bins=14, color="#16a085", alpha=0.8, edgecolor="white")
        if not np.isnan(med_r):
            inset.axvline(med_r, color="#c0392b", ls="--", lw=1.4)
        inset.set_xlim(0.0, 1.0)
        inset.set_title(f"$t^*/t_Q$ (med={med_r:.2f})", fontsize=8)
        inset.tick_params(labelsize=7)
        inset.set_yticks([])

    fig.suptitle("Phase 1.1 — SigLIP Temporal Peak Distribution by EgoBlind Category", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_recall(summary: dict, out_path: Path) -> Path:
    """Fig 2 (Phase 1.2): Grouped barplot of Proxy Oracle Recall@8 (±1s) across 4 selectors."""
    _apply_style()
    p2 = summary["phase1_2_recall8"]
    groups = [g for g in ["GLOBAL", *CATEGORIES] if g in p2 and p2[g]["n"] > 0]
    selectors = [
        ("uniform", "Uniform [0, t_Q]"),
        ("oxford_topk", "Oxford Top-8"),
        ("topk_spaced", "Top-8 Spaced (≥2s)"),
        ("hybrid", "Hybrid (4+4)"),
    ]

    x = np.arange(len(groups))
    w = 0.19
    fig, ax = plt.subplots(figsize=(13.5, 5.5), constrained_layout=True)

    for k, (sel_key, label) in enumerate(selectors):
        vals = [100.0 * p2[g][sel_key] for g in groups]
        bars = ax.bar(x + (k - 1.5) * w, vals, width=w, label=label, color=PALETTE[sel_key], edgecolor="white")
        for bar, v in zip(bars, vals):
            if v == v:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    xlabels = [f"{'GLOBAL' if g == 'GLOBAL' else CAT_SHORT[g]}\n(n={p2[g]['n']})" for g in groups]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Proxy Oracle Recall@8 (±1.0s) [%]")
    ax.set_title("Phase 1.2 — Fixed-Budget (N=8) Selector Comparison on Proxy Oracle", fontsize=12.5, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True)
    ax.axvline(0.5, color="#bdc3c7", ls=":", lw=1.2)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_confidence(df: pd.DataFrame, summary: dict, out_path: Path) -> Path:
    """Fig 3 (Phase 1.3): Entropy H(w) and Margin m — Explicit vs Referential + by category."""
    _apply_style()
    th = summary["phase1_3_confidence"]["thresholds"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)

    exp = df[df["q_style"] == "explicit"]
    ref = df[df["q_style"] == "referential"]

    # Top row: Explicit vs Referential distributions with empirical thresholds.
    specs = [
        (axes[0, 0], "entropy_h", "Normalized Entropy $H(w)$", th["H_midpoint"], th["H_youden"]),
        (axes[0, 1], "margin_m", "Peak Margin $m = \\max(s) - \\mathrm{median}(s)$", th["m_midpoint"], th["m_youden"]),
    ]
    for ax, col, ylabel, t_mid, t_youd in specs:
        data = [exp[col].dropna().to_numpy(), ref[col].dropna().to_numpy()]
        labels = [f"Explicit\n(n={len(data[0])})", f"Referential\n(n={len(data[1])})"]
        if all(len(d) > 0 for d in data):
            vp = ax.violinplot(data, positions=[1, 2], showmeans=False, showmedians=False, widths=0.6)
            for body, clr in zip(vp["bodies"], [PALETTE["explicit"], PALETTE["referential"]]):
                body.set_facecolor(clr)
                body.set_alpha(0.28)
            bp = ax.boxplot(data, positions=[1, 2], widths=0.22, patch_artist=True, showfliers=False)
            for patch, clr in zip(bp["boxes"], [PALETTE["explicit"], PALETTE["referential"]]):
                patch.set_facecolor(clr)
                patch.set_alpha(0.75)
            for med in bp["medians"]:
                med.set(color="black", linewidth=1.8)
        if t_mid == t_mid:
            ax.axhline(t_mid, color="#8e44ad", ls="--", lw=1.5, label=f"Midpoint={t_mid:.3f}")
        if t_youd == t_youd:
            ax.axhline(t_youd, color="#27ae60", ls=":", lw=1.6, label=f"Youden={t_youd:.3f}")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — Explicit vs Referential", fontweight="bold")
        ax.legend(fontsize=8, frameon=True)

    # Bottom row: By EgoBlind category.
    present = [c for c in CATEGORIES if (df["category"] == c).any()]
    for ax, col, ylabel in [
        (axes[1, 0], "entropy_h", "Normalized Entropy $H(w)$"),
        (axes[1, 1], "margin_m", "Peak Margin $m$"),
    ]:
        cat_data = [df.loc[df["category"] == c, col].dropna().to_numpy() for c in present]
        bp = ax.boxplot(cat_data, patch_artist=True, showfliers=False, widths=0.5)
        for patch in bp["boxes"]:
            patch.set_facecolor("#5dade2")
            patch.set_alpha(0.7)
        for med in bp["medians"]:
            med.set(color="#c0392b", linewidth=1.6)
        ax.set_xticklabels([CAT_SHORT[c] for c in present], rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by Category", fontweight="bold")

    fig.suptitle("Phase 1.3 — SigLIP Confidence Calibration & Adaptive Thresholding", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_thumbnails(video_path: Path | None, timestamps: list[float], t_q: float) -> list[np.ndarray | None]:
    """Decode strictly causal thumbnails at requested timestamps via decord (graceful fallback)."""
    if video_path is None or not video_path.is_file():
        return [None] * len(timestamps)
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0))
        n = len(vr)
        if n == 0:
            return [None] * len(timestamps)
        try:
            pts = np.asarray(vr.get_frame_timestamp(np.arange(n))[:, 0], dtype=np.float64)
        except Exception:
            pts = np.arange(n, dtype=np.float64) / float(vr.get_avg_fps())

        valid = np.flatnonzero(pts <= t_q + 1e-6)
        if len(valid) == 0:
            return [None] * len(timestamps)

        idxs = [int(valid[int(np.argmin(np.abs(pts[valid] - t)))]) for t in timestamps]
        batch = vr.get_batch(idxs).asnumpy()
        # Lightweight 2x spatial stride downsample for crisp, fast matplotlib rendering.
        step = max(1, batch.shape[1] // 180)
        return [frame[::step, ::step] for frame in batch]
    except Exception:
        return [None] * len(timestamps)


def plot_fig4_qualitative(examples: list[dict], out_path: Path, video_dir: Path | None = None, n_thumbs: int = 5) -> Path:
    """Fig 4: 8 qualitative coherence panels — s(t) curve + hybrid markers + causal frame strip."""
    _apply_style()
    n_ex = len(examples)
    if n_ex == 0:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, "No qualitative examples available.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return out_path

    vid_index = None
    if video_dir and Path(video_dir).is_dir():
        from my_project.src.video_io import build_video_index, resolve_video_path
        vid_index = build_video_index(Path(video_dir))

    fig = plt.figure(figsize=(16.5, 2.75 * n_ex))
    gs = GridSpec(n_ex, n_thumbs + 2, figure=fig, width_ratios=[2.8, 0.15, *([1.0] * n_thumbs)], hspace=0.58, wspace=0.08)

    for r, ex in enumerate(examples):
        ts = np.asarray(ex["ts"], dtype=float)
        scores = np.asarray(ex["scores"], dtype=float)
        hyb_idx = np.asarray(ex["hybrid_idx"], dtype=int)
        t_q, t_star, t_oracle = float(ex["t_q"]), float(ex["t_star"]), ex.get("t_oracle")

        ax = fig.add_subplot(gs[r, 0])
        ax.plot(ts, scores, color="#2c3e50", lw=1.4, label="SigLIP $s(t)$")
        ax.fill_between(ts, scores.min(), scores, color="#3498db", alpha=0.12)
        ax.axvline(t_star, color="#e67e22", ls="--", lw=1.6, label=f"$t^*$={t_star:.1f}s")
        if t_oracle is not None:
            ax.axvline(float(t_oracle), color="#27ae60", ls="-.", lw=1.6, label=f"$t_{{ora}}$={float(t_oracle):.1f}s")
        ax.scatter(ts[hyb_idx], scores[hyb_idx], color="#c0392b", s=28, zorder=5, label="Hybrid 8")

        q_short = ex["question"][:68] + ("…" if len(ex["question"]) > 68 else "")
        gt_short = (ex.get("gt_answer") or "")[:36]
        gt_tag = f" | GT: {gt_short}" if gt_short else ""
        ax.set_title(f"[{CAT_SHORT.get(ex['category'], ex['category'])} | {ex['q_style']}] {q_short}{gt_tag}", loc="left", fontsize=8.8, fontweight="bold")
        ax.set_xlim(0.0, max(t_q, float(ts[-1]) + 0.1))
        ax.set_xlabel("Time (s)" if r == n_ex - 1 else "", fontsize=8)
        ax.set_ylabel("$s(t)$", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.legend(loc="lower left", ncol=4, fontsize=6.8, frameon=True, handlelength=1.4, columnspacing=0.8)

        # Pick n_thumbs key timestamps from hybrid selection (always including closest to t* and last).
        hyb_ts = ts[hyb_idx]
        if len(hyb_ts) <= n_thumbs:
            thumb_ts = hyb_ts.tolist()
        else:
            pick = np.linspace(0, len(hyb_ts) - 1, n_thumbs).round().astype(int).tolist()
            star_pos = int(np.argmin(np.abs(hyb_ts - t_star)))
            if star_pos not in pick:
                pick[min(range(len(pick)), key=lambda i: abs(pick[i] - star_pos))] = star_pos
            thumb_ts = [float(hyb_ts[i]) for i in sorted(set(pick))[:n_thumbs]]

        vpath = resolve_video_path(Path(video_dir), ex["video_name"], index=vid_index) if vid_index is not None else None
        thumbs = _extract_thumbnails(vpath, thumb_ts, t_q=t_q)

        for c in range(n_thumbs):
            ax_im = fig.add_subplot(gs[r, 2 + c])
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            if c < len(thumb_ts):
                t_val = thumb_ts[c]
                img = thumbs[c]
                if img is not None:
                    ax_im.imshow(img)
                else:
                    ax_im.set_facecolor("#ecf0f1")
                    ax_im.text(0.5, 0.5, f"vid {ex['video_name']}\n{t_val:.1f}s", ha="center", va="center", fontsize=7.5)
                is_star = abs(t_val - t_star) <= 0.55
                title_lbl = f"t={t_val:.1f}s ★" if is_star else f"t={t_val:.1f}s"
                ax_im.set_title(title_lbl, fontsize=7.8, color="#c0392b" if is_star else "#2c3e50", fontweight="bold" if is_star else "normal")
                for spine in ax_im.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#c0392b" if is_star else "#bdc3c7")
                    spine.set_linewidth(1.8 if is_star else 0.8)
            else:
                ax_im.axis("off")

    fig.suptitle("Fig 4 — Qualitative Coherence Check: SigLIP Similarity Curve s(t) & Causal Keyframes", fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(out_dir: Path, video_dir: Path | None = None) -> dict[str, Path]:
    """Load saved Phase 1 outputs from `out_dir` and render all 4 PNG figures into `out_dir/figures/`."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out_dir / "diagnostic_metrics.csv")
    summary = json.loads((out_dir / "summary.json").read_text())
    examples = json.loads((out_dir / "qualitative_examples.json").read_text())

    return {
        "fig1_temporal": plot_fig1_temporal(df, fig_dir / "fig1_phase1_1_temporal.png"),
        "fig2_recall": plot_fig2_recall(summary, fig_dir / "fig2_phase1_2_recall.png"),
        "fig3_confidence": plot_fig3_confidence(df, summary, fig_dir / "fig3_phase1_3_confidence.png"),
        "fig4_qualitative": plot_fig4_qualitative(examples, fig_dir / "fig4_qualitative_coherence.png", video_dir=video_dir),
    }


def main() -> None:
    """Standalone CLI to regenerate all 4 diagnostic figures from `--out_dir`."""
    parser = argparse.ArgumentParser(description="Generate Phase 1 SigLIP diagnostic figures.")
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/phase1_diagnostic_siglip"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    args = parser.parse_args()

    paths = generate_all_figures(args.out_dir, video_dir=args.video_dir if args.video_dir.is_dir() else None)
    for name, path in paths.items():
        print(f"[SAVED] {name}: {path}")


if __name__ == "__main__":
    main()
