"""Phase 1: CPU-only SigLIP diagnostic (temporal mapping, Proxy Oracle Recall@8, confidence/referentials)."""

import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_CAUSAL_EPS = 1e-6
CATEGORIES = [
    "information reading",
    "safety warnings",
    "navigation",
    "other resources",
    "tool use",
    "social communication",
]
SELECTORS = ["uniform", "oxford_topk", "topk_spaced", "hybrid"]

_TRIVIAL_ANS = {"", "yes", "no", "i dont know", "i do not know", "idk", "unknown"}
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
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


def _as_tensor(out: torch.Tensor | object) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def normalize_category(val: object) -> str:
    """Normalize EgoBlind category casing/punctuation into one of the 6 canonical labels."""
    return str(val).strip().lower().rstrip(".")


def is_referential_question(question: str) -> bool:
    """Detect deictic/referential questions lacking an explicit object noun."""
    cleaned = _REL_THAT.sub("", _EXPLETIVE_IT.sub("", _EXISTENTIAL_THERE.sub("", str(question))))
    return bool(_REF_RE.search(cleaned))


def extract_nontrivial_answers(row: pd.Series, ans_cols: list[str]) -> list[str]:
    """Return deduplicated non-trivial GT answers (excluding yes/no/I don't know)."""
    out: list[str] = []
    seen: set[str] = set()
    for col in ans_cols:
        val = row.get(col)
        if pd.isna(val):
            continue
        text = str(val).strip()
        norm = _PUNCT_RE.sub("", text.lower()).strip()
        if norm not in _TRIVIAL_ANS and norm not in seen:
            seen.add(norm)
            out.append(text)
    return out


def select_uniform(ts: np.ndarray, n: int = 8) -> np.ndarray:
    """Select `min(n, M)` uniformly spaced frame indices over `[0, t_q]`."""
    m = len(ts)
    if m <= n:
        return np.arange(m, dtype=int)
    targets = np.linspace(float(ts[0]), float(ts[-1]), n)
    picked: list[int] = []
    used: set[int] = set()
    for t in targets:
        order = np.argsort(np.abs(ts - t))
        idx = next(int(i) for i in order if int(i) not in used)
        picked.append(idx)
        used.add(idx)
    return np.sort(np.asarray(picked, dtype=int))


def select_oxford_topk(scores: np.ndarray, n: int = 8) -> np.ndarray:
    """Select Top-`n` highest-scoring SigLIP frames, sorted chronologically."""
    m = len(scores)
    if m <= n:
        return np.arange(m, dtype=int)
    return np.sort(np.argsort(scores)[-n:]).astype(int)


def select_topk_spaced(scores: np.ndarray, ts: np.ndarray, n: int = 8, min_gap: float = 2.0) -> np.ndarray:
    """Greedy Top-`n` selection enforcing `>= min_gap` seconds spacing, with short-video fallback."""
    m = len(scores)
    if m <= n:
        return np.arange(m, dtype=int)
    order = np.argsort(scores)[::-1]
    picked: list[int] = []
    for i in order:
        idx = int(i)
        if all(abs(float(ts[idx]) - float(ts[j])) >= min_gap - 1e-9 for j in picked):
            picked.append(idx)
            if len(picked) == n:
                break
    # Greedy fallback if video duration < n * min_gap: fill remaining slots by score.
    if len(picked) < n:
        picked_set = set(picked)
        for i in order:
            idx = int(i)
            if idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)
                if len(picked) == n:
                    break
    return np.sort(np.asarray(picked, dtype=int))


def select_hybrid(scores: np.ndarray, ts: np.ndarray, k1: int = 4, k2: int = 4, min_gap: float = 2.0) -> np.ndarray:
    """Select `k1` spaced Top-K semantic peaks + `k2` most recent frames before `t_q`, deduplicated."""
    m, n = len(scores), k1 + k2
    if m <= n:
        return np.arange(m, dtype=int)
    peaks = select_topk_spaced(scores, ts, n=k1, min_gap=min_gap).tolist()
    picked = set(peaks)
    recent: list[int] = []
    for idx in range(m - 1, -1, -1):
        if idx not in picked:
            recent.append(idx)
            picked.add(idx)
            if len(recent) == k2:
                break
    return np.sort(np.asarray(peaks + recent, dtype=int))


def encode_texts_siglip(
    texts: list[str],
    model_name: str,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Encode unique strings on CPU with SigLIP (`padding='max_length', truncation=True`, L2-norm)."""
    unique = list(dict.fromkeys(texts))
    if not unique:
        return {}
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out: dict[str, np.ndarray] = {}

    with torch.inference_mode():
        for i in tqdm(range(0, len(unique), batch_size), desc="SigLIP text (CPU)", unit="batch"):
            batch = unique[i : i + batch_size]
            # SigLIP was trained with fixed max_length padding (64 tokens); required for valid cosine scores.
            inputs = processor(text=batch, padding="max_length", truncation=True, return_tensors="pt")
            feats = _as_tensor(model.get_text_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1).cpu().numpy()
            for txt, vec in zip(batch, feats):
                out[txt] = vec
    return out


def _youden_threshold(vals_pos: np.ndarray, vals_neg: np.ndarray, higher_is_pos: bool = True) -> float:
    """Find threshold maximizing TPR - FPR between `vals_pos` (referential) and `vals_neg` (explicit)."""
    if len(vals_pos) == 0 or len(vals_neg) == 0:
        return float("nan")
    grid = np.quantile(np.concatenate([vals_pos, vals_neg]), np.linspace(0.05, 0.95, 91))
    best_t, best_j = float(grid[len(grid) // 2]), -2.0
    for t in grid:
        tpr = float((vals_pos >= t).mean() if higher_is_pos else (vals_pos <= t).mean())
        fpr = float((vals_neg >= t).mean() if higher_is_pos else (vals_neg <= t).mean())
        if tpr - fpr > best_j:
            best_j, best_t = tpr - fpr, float(t)
    return best_t


def _load_dataset(csv_path: Path, gt_csv: Path | None) -> tuple[pd.DataFrame, list[str]]:
    """Load CSV, optionally left-joining GT answers/type from `gt_csv` if missing."""
    df = pd.read_csv(csv_path)
    ans_cols = [c for c in df.columns if c.startswith("answer")]
    if (not ans_cols or "type" not in df.columns) and gt_csv and gt_csv.is_file():
        gt = pd.read_csv(gt_csv)
        join_cols = ["question_id"] + [c for c in gt.columns if (c.startswith("answer") or c == "type") and c not in df.columns]
        if len(join_cols) > 1:
            df = df.merge(gt[join_cols], on="question_id", how="left")
            ans_cols = [c for c in df.columns if c.startswith("answer")]
    df["category"] = df["type"].map(normalize_category) if "type" in df.columns else "unknown"
    return df, ans_cols


def _pick_qualitative_examples(pool: list[dict], target_n: int = 8) -> list[dict]:
    """Select 8 diverse visual coherence examples (navigation, safety, explicit, referential)."""
    # Prefer rich videos (>= 12 frames, t_q >= 6s) with oracle available.
    rich = [x for x in pool if len(x["ts"]) >= 12 and x["t_q"] >= 6.0 and x["t_oracle"] is not None]
    if len(rich) < target_n:
        rich = [x for x in pool if len(x["ts"]) >= 4]

    buckets = [
        lambda x: x["category"] == "navigation" and x["q_style"] == "explicit",
        lambda x: x["category"] == "safety warnings" and x["q_style"] == "explicit",
        lambda x: x["q_style"] == "referential",
        lambda x: x["category"] in {"information reading", "tool use", "other resources", "social communication"} and x["q_style"] == "explicit",
    ]
    chosen: list[dict] = []
    used_vids: set[str] = set()
    used_qids: set[str] = set()

    # Pick 2 per bucket from distinct videos when possible.
    for pred in buckets:
        cands = [x for x in rich if pred(x) and x["question_id"] not in used_qids]
        # Prefer examples where hybrid improves over uniform or highlights interesting temporal peaks.
        cands.sort(key=lambda x: (x["video_name"] in used_vids, -(x["hit_hybrid"] - x["hit_uniform"]), -len(x["ts"])))
        for item in cands[:2]:
            chosen.append(item)
            used_vids.add(item["video_name"])
            used_qids.add(item["question_id"])

    for item in rich:
        if len(chosen) >= target_n:
            break
        if item["question_id"] not in used_qids:
            chosen.append(item)
            used_qids.add(item["question_id"])
    return chosen[:target_n]


def run_diagnostic(
    csv_path: Path,
    cache_dir: Path,
    out_dir: Path,
    model_name: str = "google/siglip-base-patch16-224",
    tau: float = 0.1,
    budget: int = 8,
    min_gap: float = 2.0,
    batch_size: int = 128,
    gt_csv: Path | None = None,
    video_dir: Path | None = None,
    make_plots: bool = True,
) -> dict:
    """Run Phase 1.1, 1.2, 1.3 diagnostics on cached SigLIP embeddings and write artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df, ans_cols = _load_dataset(csv_path, gt_csv)

    # Filter to questions whose cached video `.pt` exists before encoding text.
    available_vids = {p.stem for p in cache_dir.glob("*.pt")}
    df["vid_str"] = df["video_name"].astype(str).str.strip()
    df_eval = df[df["vid_str"].isin(available_vids)].copy()
    if df_eval.empty:
        raise FileNotFoundError(f"No matching .pt caches in {cache_dir} for {csv_path.name}.")

    # Prepare non-trivial GT answers & collect all unique texts to encode once on CPU.
    nontrivial_map: dict[int, list[str]] = {}
    texts_to_encode: list[str] = []
    for idx, row in df_eval.iterrows():
        q = str(row["question"]).strip()
        texts_to_encode.append(q)
        gt_list = extract_nontrivial_answers(row, ans_cols)
        nontrivial_map[idx] = gt_list
        for ans in gt_list:
            texts_to_encode.append(f"{q} {ans}")

    text_embs = encode_texts_siglip(texts_to_encode, model_name=model_name, batch_size=batch_size)

    rows: list[dict] = []
    qual_pool: list[dict] = []
    causal_violations = 0
    k1 = budget // 2
    k2 = budget - k1

    # Group by video so each Drive `.pt` file is loaded exactly once.
    for vid_str, group in tqdm(df_eval.groupby("vid_str", sort=True), desc="Diagnostic", unit="vid"):
        data = torch.load(cache_dir / f"{vid_str}.pt", map_location="cpu", weights_only=True)
        embs_all = data["embeddings"].float().numpy()
        ts_all = data["timestamps"].float().numpy()

        for idx, row in group.iterrows():
            t_q = float(row["start-time/s"])
            mask = ts_all <= t_q + _CAUSAL_EPS
            if not np.any(mask):
                continue

            ts_c = ts_all[mask]
            emb_c = embs_all[mask]
            if float(ts_c.max()) > t_q + _CAUSAL_EPS:
                causal_violations += 1
                raise AssertionError(f"Causal leak on {row['question_id']}: {ts_c.max()} > {t_q}")

            q = str(row["question"]).strip()
            s = emb_c @ text_embs[q]
            m = len(s)

            # Stable Oxford softmax weights w_i = softmax(s_i / tau).
            z = (s - float(s.max())) / tau
            exp_z = np.exp(z)
            w = exp_z / float(exp_z.sum())

            # Phase 1.1: temporal peak & barycenter.
            t_star = float(ts_c[int(np.argmax(s))])
            t_bar = float(np.dot(w, ts_c))
            delay_s = max(0.0, t_q - t_star)
            rel_time = (t_star / t_q) if t_q > _CAUSAL_EPS else float("nan")

            # Phase 1.3: normalized entropy H(w) in [0, 1] and margin m.
            entropy_h = float(np.clip(-(1.0 / np.log(m)) * np.sum(w * np.log(w + 1e-12)), 0.0, 1.0)) if m > 1 else 0.0
            margin_m = float(np.max(s) - np.median(s))
            q_style = "referential" if is_referential_question(q) else "explicit"

            # Phase 1.2: Proxy Oracle t_oracle & 4 fixed-budget selectors.
            gt_list = nontrivial_map[idx]
            has_oracle = len(gt_list) > 0
            t_oracle = float("nan")
            hits = {sel: float("nan") for sel in SELECTORS}
            sel_hybrid = select_hybrid(s, ts_c, k1=k1, k2=k2, min_gap=min_gap)

            if has_oracle:
                s_oracle = np.max(np.stack([emb_c @ text_embs[f"{q} {a}"] for a in gt_list], axis=0), axis=0)
                t_oracle = float(ts_c[int(np.argmax(s_oracle))])
                selections = {
                    "uniform": select_uniform(ts_c, n=budget),
                    "oxford_topk": select_oxford_topk(s, n=budget),
                    "topk_spaced": select_topk_spaced(s, ts_c, n=budget, min_gap=min_gap),
                    "hybrid": sel_hybrid,
                }
                for sel_name, sel_idx in selections.items():
                    hits[sel_name] = float(np.min(np.abs(ts_c[sel_idx] - t_oracle)) <= 1.0 + _CAUSAL_EPS)

            rec = {
                "question_id": str(row["question_id"]),
                "video_name": vid_str,
                "category": str(row["category"]),
                "question": q,
                "t_q": t_q,
                "n_frames": m,
                "t_star": t_star,
                "t_bar": t_bar,
                "delay_s": delay_s,
                "rel_time": rel_time,
                "entropy_h": entropy_h,
                "margin_m": margin_m,
                "q_style": q_style,
                "has_oracle": has_oracle,
                "t_oracle": t_oracle,
                "hit_uniform": hits["uniform"],
                "hit_oxford_topk": hits["oxford_topk"],
                "hit_topk_spaced": hits["topk_spaced"],
                "hit_hybrid": hits["hybrid"],
            }
            rows.append(rec)

            # Keep compact candidate curves for Fig 4 qualitative selection.
            if m >= 4:
                qual_pool.append({
                    "question_id": rec["question_id"],
                    "video_name": vid_str,
                    "category": rec["category"],
                    "q_style": q_style,
                    "question": q,
                    "gt_answer": gt_list[0] if gt_list else "",
                    "t_q": t_q,
                    "t_star": t_star,
                    "t_oracle": None if np.isnan(t_oracle) else t_oracle,
                    "hit_uniform": 0.0 if np.isnan(hits["uniform"]) else hits["uniform"],
                    "hit_hybrid": 0.0 if np.isnan(hits["hybrid"]) else hits["hybrid"],
                    "ts": ts_c.tolist(),
                    "scores": s.tolist(),
                    "hybrid_idx": sel_hybrid.tolist(),
                })

    metrics_df = pd.DataFrame(rows)
    metrics_csv = out_dir / "diagnostic_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # Aggregate Phase 1.1, 1.2, 1.3 summaries.
    present_cats = [c for c in CATEGORIES if c in set(metrics_df["category"])]
    phase1_1: dict[str, dict] = {}
    for cat in ["GLOBAL", *present_cats]:
        sub = metrics_df if cat == "GLOBAL" else metrics_df[metrics_df["category"] == cat]
        phase1_1[cat] = {
            "n": int(len(sub)),
            "median_delay_s": float(np.nanmedian(sub["delay_s"])),
            "mean_delay_s": float(np.nanmean(sub["delay_s"])),
            "median_rel_time": float(np.nanmedian(sub["rel_time"])),
        }

    oracle_df = metrics_df[metrics_df["has_oracle"]]
    phase1_2: dict[str, dict] = {}
    for cat in ["GLOBAL", *present_cats]:
        sub = oracle_df if cat == "GLOBAL" else oracle_df[oracle_df["category"] == cat]
        phase1_2[cat] = {
            "n": int(len(sub)),
            **{sel: (float(sub[f"hit_{sel}"].mean()) if len(sub) else float("nan")) for sel in SELECTORS},
        }

    exp_df = metrics_df[metrics_df["q_style"] == "explicit"]
    ref_df = metrics_df[metrics_df["q_style"] == "referential"]
    h_exp_med = float(np.nanmedian(exp_df["entropy_h"])) if len(exp_df) else float("nan")
    h_ref_med = float(np.nanmedian(ref_df["entropy_h"])) if len(ref_df) else float("nan")
    m_exp_med = float(np.nanmedian(exp_df["margin_m"])) if len(exp_df) else float("nan")
    m_ref_med = float(np.nanmedian(ref_df["margin_m"])) if len(ref_df) else float("nan")

    phase1_3 = {
        "explicit": {
            "n": int(len(exp_df)),
            "median_H": h_exp_med,
            "mean_H": float(np.nanmean(exp_df["entropy_h"])) if len(exp_df) else float("nan"),
            "median_m": m_exp_med,
            "mean_m": float(np.nanmean(exp_df["margin_m"])) if len(exp_df) else float("nan"),
        },
        "referential": {
            "n": int(len(ref_df)),
            "median_H": h_ref_med,
            "mean_H": float(np.nanmean(ref_df["entropy_h"])) if len(ref_df) else float("nan"),
            "median_m": m_ref_med,
            "mean_m": float(np.nanmean(ref_df["margin_m"])) if len(ref_df) else float("nan"),
        },
        "thresholds": {
            "H_midpoint": float(0.5 * (h_exp_med + h_ref_med)) if not np.isnan(h_exp_med + h_ref_med) else float("nan"),
            "H_youden": _youden_threshold(ref_df["entropy_h"].to_numpy(), exp_df["entropy_h"].to_numpy(), higher_is_pos=True),
            "m_midpoint": float(0.5 * (m_exp_med + m_ref_med)) if not np.isnan(m_exp_med + m_ref_med) else float("nan"),
            "m_youden": _youden_threshold(ref_df["margin_m"].to_numpy(), exp_df["margin_m"].to_numpy(), higher_is_pos=False),
        },
        "by_category": {
            cat: {
                "n": int(len(sub)),
                "median_H": float(np.nanmedian(sub["entropy_h"])),
                "median_m": float(np.nanmedian(sub["margin_m"])),
            }
            for cat in present_cats
            for sub in [metrics_df[metrics_df["category"] == cat]]
        },
    }

    qual_examples = _pick_qualitative_examples(qual_pool, target_n=8)
    (out_dir / "qualitative_examples.json").write_text(json.dumps(qual_examples, indent=2))

    summary = {
        "config": {
            "csv": str(csv_path),
            "model": model_name,
            "tau": tau,
            "budget": budget,
            "min_gap_s": min_gap,
            "cache_dir": str(cache_dir),
            "out_dir": str(out_dir),
        },
        "stats": {
            "cached_videos_used": int(metrics_df["video_name"].nunique()),
            "total_csv_videos": int(df["video_name"].nunique()),
            "questions_evaluated": int(len(metrics_df)),
            "questions_oracle": int(len(oracle_df)),
            "causal_violations": causal_violations,
        },
        "phase1_1_temporal": phase1_1,
        "phase1_2_recall8": phase1_2,
        "phase1_3_confidence": phase1_3,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if make_plots:
        from my_project.src.plot_diagnostic import generate_all_figures

        fig_paths = generate_all_figures(out_dir=out_dir, video_dir=video_dir)
        summary["figures"] = {k: str(v) for k, v in fig_paths.items()}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    return summary


def format_final_report(summary: dict) -> str:
    """Format a compact, copy-pasteable Phase 1 diagnostic report."""
    cfg, st = summary["config"], summary["stats"]
    p1, p2, p3 = summary["phase1_1_temporal"], summary["phase1_2_recall8"], summary["phase1_3_confidence"]
    th = p3["thresholds"]

    lines = [
        "=" * 78,
        "EGOBLIND PHASE 1 — SIGLIP DIAGNOSTIC REPORT",
        "=" * 78,
        f"Model / tau    : {cfg['model']} | tau={cfg['tau']} | budget={cfg['budget']} | gap>={cfg['min_gap_s']}s",
        f"Videos / Qs    : {st['cached_videos_used']}/{st['total_csv_videos']} videos | "
        f"{st['questions_evaluated']} Qs evaluated | {st['questions_oracle']} Proxy Oracle Qs",
        f"Causal leaks   : {st['causal_violations']} (strict ts <= t_q + 1e-6)",
        "-" * 78,
        "PHASE 1.1 — TEMPORAL MAPPING (median delay t_q - t* & relative t* / t_q)",
        f"{'Category':<22} | {'N':>5} | {'med(t_q-t*)':>11} | {'mean(t_q-t*)':>12} | {'med(t*/t_q)':>11}",
        "-" * 72,
    ]
    for cat, vals in p1.items():
        lines.append(
            f"{cat:<22} | {vals['n']:>5d} | {vals['median_delay_s']:>10.2f}s | "
            f"{vals['mean_delay_s']:>11.2f}s | {vals['median_rel_time']:>11.3f}"
        )

    lines.extend([
        "-" * 78,
        "PHASE 1.2 — PROXY ORACLE RECALL@8 (+-1.0s)",
        f"{'Category':<22} | {'N':>5} | {'Uniform':>8} | {'OxfTopK':>8} | {'Spaced':>8} | {'Hybrid':>8}",
        "-" * 72,
    ])
    for cat, vals in p2.items():
        fmt = lambda v: f"{100 * v:7.1f}%" if v == v else "     n/a"
        lines.append(
            f"{cat:<22} | {vals['n']:>5d} | {fmt(vals['uniform'])} | "
            f"{fmt(vals['oxford_topk'])} | {fmt(vals['topk_spaced'])} | {fmt(vals['hybrid'])}"
        )

    exp, ref = p3["explicit"], p3["referential"]
    lines.extend([
        "-" * 78,
        "PHASE 1.3 — CONFIDENCE & REFERENTIAL QUESTIONS",
        f"{'Group':<14} | {'N':>5} | {'med H(w)':>9} | {'mean H(w)':>9} | {'med m':>9} | {'mean m':>9}",
        "-" * 68,
        f"{'explicit':<14} | {exp['n']:>5d} | {exp['median_H']:>9.4f} | {exp['mean_H']:>9.4f} | {exp['median_m']:>9.4f} | {exp['mean_m']:>9.4f}",
        f"{'referential':<14} | {ref['n']:>5d} | {ref['median_H']:>9.4f} | {ref['mean_H']:>9.4f} | {ref['median_m']:>9.4f} | {ref['mean_m']:>9.4f}",
        f"Suggested thresholds -> H(w): midpoint={th['H_midpoint']:.4f}, youden={th['H_youden']:.4f} "
        f"| m: midpoint={th['m_midpoint']:.4f}, youden={th['m_youden']:.4f}",
        "=" * 78,
    ])
    return "\n".join(lines)


def _resolve_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.exists() else (_ROOT / path)


def main() -> None:
    """CLI entrypoint for Phase 1 CPU SigLIP diagnostic."""
    parser = argparse.ArgumentParser(description="Run Phase 1 SigLIP diagnostic on cached embeddings (CPU).")
    parser.add_argument("--csv", type=Path, default=Path("test.csv"))
    parser.add_argument("--gt_csv", type=Path, default=Path("test_half_release.csv"))
    parser.add_argument("--cache_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/siglip_cache/siglip_base_2fps"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/phase1_diagnostic_siglip"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--model", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--min_gap", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()

    summary = run_diagnostic(
        csv_path=_resolve_path(args.csv),
        gt_csv=_resolve_path(args.gt_csv),
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        video_dir=args.video_dir if args.video_dir.is_dir() else None,
        model_name=args.model,
        tau=args.tau,
        budget=args.budget,
        min_gap=args.min_gap,
        batch_size=args.batch_size,
        make_plots=not args.no_plot,
    )
    print(format_final_report(summary))


if __name__ == "__main__":
    main()
