"""Phase 2.1: Blind human calibration tool for the EgoBlind Gemini judge (stdlib only)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
from typing import Any
import webbrowser

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.eval_gemini import (
    CATEGORIES,
    compute_cohen_kappa,
    load_jsonl,
    normalize_category,
)

BLIND_FIELDS = ("item_id", "category", "question", "gt_answers", "prediction")
_RUN_RE = re.compile(
    r"(?:^|_)(?P<strategy>q_frame|uniform|oxford_topk|topk_spaced|hybrid|adaptive)_n(?P<n>\d+)(?:_|$)"
)
_N_RE = re.compile(r"(?:^|_)n(?P<n>\d+)(?:_|$)")


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON atomically via temp file + fsync + os.replace to prevent annotation loss."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _extract_video_id(rec: dict[str, Any]) -> str:
    for key in ("video_id", "video_name"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    qid = str(rec.get("question_id", "")).strip()
    return qid.rsplit("_", 1)[0] if "_" in qid else qid


def _extract_gt_answers(rec: dict[str, Any]) -> list[str]:
    raw = (
        rec["gt_answers"]
        if isinstance(rec.get("gt_answers"), list)
        else rec["answers"]
        if isinstance(rec.get("answers"), list)
        else [rec.get(f"answer{i}") for i in range(4)]
    )
    answers: list[str] = []
    for val in raw:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        text = str(val).strip()
        if text and text.lower() not in {"n/a", "nan", "none"}:
            answers.append(text)
    return answers


def _infer_run_meta(path: Path, rec: dict[str, Any]) -> tuple[str, int | None]:
    """Resolve (strategy, n_frames) from record fields, falling back to EgoBlind filename patterns."""
    match = _RUN_RE.search(path.stem)
    strategy = str(rec.get("strategy") or (match.group("strategy") if match else path.stem)).strip()
    raw_n = rec.get("n_frames")
    if raw_n is not None and str(raw_n).strip():
        n_frames: int | None = int(raw_n)
    elif match is not None:
        n_frames = int(match.group("n"))
    else:
        n_match = _N_RE.search(path.stem)
        n_frames = int(n_match.group("n")) if n_match else None
    return strategy, n_frames


def _parse_judged_record(rec: dict[str, Any], source_path: Path) -> dict[str, Any] | None:
    """Normalize one judged JSONL row using eval_gemini.py field conventions."""
    pred_judge = str(rec.get("judge_pred", rec.get("pred_judge", ""))).strip().lower()
    if pred_judge not in {"yes", "no"}:
        return None
    question = str(rec.get("question", "")).strip()
    if not question:
        return None
    strategy, n_frames = _infer_run_meta(source_path, rec)
    raw_score = rec.get("judge_score", rec.get("score", 0))
    return {
        "video_id": _extract_video_id(rec),
        "category": normalize_category(rec.get("category", rec.get("type", "unknown"))),
        "question": question,
        "gt_answers": _extract_gt_answers(rec),
        "prediction": str(rec.get("pred", rec.get("prediction", ""))).strip(),
        "gemini_pred": pred_judge,
        "gemini_score": int(round(float(raw_score))),
        "strategy": strategy,
        "n_frames": n_frames,
        "source_file": source_path.name,
    }


def _dedup_key(item: dict[str, Any]) -> tuple[str, str]:
    return (item["video_id"].strip().lower(), item["question"].strip().lower())


def _proportional_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation summing to `target` without exceeding bucket sizes."""
    total = sum(counts.values())
    if total == 0 or target <= 0:
        return {k: 0 for k in counts}
    exact = {k: (v / total) * target for k, v in counts.items()}
    quotas = {k: min(counts[k], int(math.floor(exact[k]))) for k in counts}
    rem = target - sum(quotas.values())
    # Prioritize buckets with largest fractional remainder (ties broken deterministically by key).
    order = sorted(counts, key=lambda k: (exact[k] - quotas[k], counts[k], k), reverse=True)
    for k in order:
        if rem <= 0:
            break
        if quotas[k] < counts[k]:
            quotas[k] += 1
            rem -= 1
    return quotas


def resolve_input_files(input_dir: Path, files: Sequence[Path] | None = None) -> list[Path]:
    """Return sorted judged `.jsonl` files from `--files` or `--input_dir`."""
    paths = [Path(p) for p in files] if files else sorted(Path(input_dir).glob("*.jsonl"))
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing calibration input file(s): {', '.join(str(p) for p in missing)}")
    if not paths:
        raise FileNotFoundError(f"No .jsonl files found in {input_dir}")
    return paths


def prepare_calibration_sample(
    input_files: Sequence[Path],
    out_dir: Path,
    n: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Draw a blind, deduplicated, balanced (yes/no), category-stratified sample across runs."""
    rng = random.Random(seed)
    pools: list[list[dict[str, Any]]] = []
    unique_cats: dict[tuple[str, str], str] = {}

    for path in input_files:
        seen_in_file: set[tuple[str, str]] = set()
        rows: list[dict[str, Any]] = []
        for raw in load_jsonl(path):
            parsed = _parse_judged_record(raw, path)
            if parsed is None:
                continue
            key = _dedup_key(parsed)
            if key in seen_in_file:
                continue
            seen_in_file.add(key)
            rows.append(parsed)
            unique_cats.setdefault(key, parsed["category"])
        if not rows:
            raise ValueError(f"No valid judged records (with yes/no verdict) in {path}")
        rng.shuffle(rows)
        pools.append(rows)

    n_runs = len(pools)
    target = min(max(1, n), len(unique_cats))
    run_rem = [target // n_runs + (1 if i < target % n_runs else 0) for i in range(n_runs)]
    pred_rem = {"yes": target // 2, "no": target - target // 2}
    cat_rem = _proportional_quotas(dict(Counter(unique_cats.values())), target)

    selected: list[dict[str, Any]] = []
    seen_global: set[tuple[str, str]] = set()

    # Greedy joint-quota selection: strictly deduplicated across runs, prioritizing run/yes-no/category balance.
    for _ in range(target):
        best_score: tuple[int, ...] | None = None
        best_pick: tuple[int, dict[str, Any]] | None = None
        for r_idx, pool in enumerate(pools):
            for item in pool:
                if _dedup_key(item) in seen_global:
                    continue
                p, c = item["gemini_pred"], item["category"]
                score = (
                    int(run_rem[r_idx] > 0),
                    int(pred_rem[p] > 0),
                    int(cat_rem.get(c, 0) > 0),
                    pred_rem[p],
                    cat_rem.get(c, 0),
                    run_rem[r_idx],
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_pick = (r_idx, item)
        if best_pick is None:
            break
        r_idx, chosen = best_pick
        seen_global.add(_dedup_key(chosen))
        selected.append(chosen)
        run_rem[r_idx] = max(0, run_rem[r_idx] - 1)
        pred_rem[chosen["gemini_pred"]] = max(0, pred_rem[chosen["gemini_pred"]] - 1)
        cat_rem[chosen["category"]] = max(0, cat_rem.get(chosen["category"], 0) - 1)

    rng.shuffle(selected)

    blind_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(selected, start=1):
        item_id = f"cal_{idx:03d}"
        blind_items.append({
            "item_id": item_id,
            "category": item["category"],
            "question": item["question"],
            "gt_answers": item["gt_answers"],
            "prediction": item["prediction"],
        })
        key_map[item_id] = {
            "source_file": item["source_file"],
            "strategy": item["strategy"],
            "n_frames": item["n_frames"],
            "video_id": item["video_id"],
            "gemini_pred": item["gemini_pred"],
            "gemini_score": item["gemini_score"],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out_dir / "calibration_blind.json", blind_items)
    _write_json_atomic(out_dir / "calibration_key.json", key_map)
    return blind_items, key_map


def load_annotations(path: Path) -> dict[str, str]:
    """Load saved human yes/no annotations (`item_id -> 'yes'|'no'`)."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return {
        str(k): str(v).strip().lower()
        for k, v in raw.items()
        if str(v).strip().lower() in {"yes", "no"}
    }


def save_annotation(path: Path, item_id: str, human_pred: str) -> dict[str, str]:
    """Atomically upsert one human yes/no annotation and return the full mapping."""
    label = str(human_pred).strip().lower()
    if label not in {"yes", "no"}:
        raise ValueError(f"Invalid human_pred {human_pred!r}; expected 'yes' or 'no'.")
    annotations = load_annotations(path)
    annotations[item_id] = label
    _write_json_atomic(path, annotations)
    return annotations


def first_unannotated_index(blind_items: Sequence[dict[str, Any]], annotations: dict[str, str]) -> int:
    """Return index of the first unannotated item, or `len(blind_items)` if complete."""
    for idx, item in enumerate(blind_items):
        if item["item_id"] not in annotations:
            return idx
    return len(blind_items)


def _group_metrics(human: Sequence[str], gemini: Sequence[str]) -> dict[str, Any]:
    res = compute_cohen_kappa(human, gemini)
    c = res["confusion"]
    yy, yn, ny, nn = (
        c["human_yes_judge_yes"],
        c["human_yes_judge_no"],
        c["human_no_judge_yes"],
        c["human_no_judge_no"],
    )
    h_no = ny + nn
    h_yes = yy + yn
    return {
        "n": res["n"],
        "agreement": res["agreement"],
        "expected_agreement": res["expected_agreement"],
        "kappa": res["kappa"],
        "confusion": c,
        "human_yes": h_yes,
        "human_no": h_no,
        "gemini_yes": yy + ny,
        "gemini_no": yn + nn,
        "gemini_fp_count": ny,
        "gemini_fp_rate": (ny / h_no) if h_no else 0.0,
        "gemini_fn_count": yn,
        "gemini_fn_rate": (yn / h_yes) if h_yes else 0.0,
    }


def _strategy_label(meta: dict[str, Any], multi_n: set[str]) -> str:
    strat = str(meta.get("strategy", "unknown"))
    n_f = meta.get("n_frames")
    return f"{strat}_n{n_f}" if (strat in multi_n and n_f is not None) else strat


def compute_calibration_report(
    blind_items: Sequence[dict[str, Any]],
    key_map: dict[str, dict[str, Any]],
    annotations: dict[str, str],
) -> dict[str, Any]:
    """Compute global, per-category, and per-strategy Human vs Gemini calibration metrics."""
    paired: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for item in blind_items:
        iid = item["item_id"]
        if iid in annotations and iid in key_map:
            paired.append((item, key_map[iid], annotations[iid]))
    if not paired:
        raise ValueError("No annotated items found to score.")

    # Disambiguate strategy labels with `_n{N}` only when one strategy appears under multiple budgets.
    n_by_strat: dict[str, set[int | None]] = defaultdict(set)
    for _, meta, _ in paired:
        n_by_strat[str(meta.get("strategy", "unknown"))].add(meta.get("n_frames"))
    multi_n = {s for s, ns in n_by_strat.items() if len(ns) > 1}

    global_h = [h for _, _, h in paired]
    global_g = [str(meta["gemini_pred"]).strip().lower() for _, meta, _ in paired]

    cat_buckets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    strat_buckets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for item, meta, h in paired:
        g = str(meta["gemini_pred"]).strip().lower()
        cat_buckets[item["category"]][0].append(h)
        cat_buckets[item["category"]][1].append(g)
        s_lbl = _strategy_label(meta, multi_n)
        strat_buckets[s_lbl][0].append(h)
        strat_buckets[s_lbl][1].append(g)

    ordered_cats = [*[c for c in CATEGORIES if c in cat_buckets], *sorted(c for c in cat_buckets if c not in CATEGORIES)]
    return {
        "total_sample": len(blind_items),
        "n_annotated": len(paired),
        "global": _group_metrics(global_h, global_g),
        "by_category": {c: _group_metrics(*cat_buckets[c]) for c in ordered_cats},
        "by_strategy": {s: _group_metrics(*strat_buckets[s]) for s in sorted(strat_buckets)},
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render calibration metrics into clean Markdown tables ready for the report."""
    g = report["global"]
    c = g["confusion"]
    lines = [
        "# Phase 2.1 — Calibration Humaine vs Juge Gemini (EgoBlind)",
        "",
        f"Échantillon annoté à l'aveugle : **{report['n_annotated']} / {report['total_sample']}**.",
        "",
        "## Métriques globales",
        "",
        "| Métrique | Valeur |",
        "|---|---:|",
        f"| Accord brut (Humain vs Gemini) | {100.0 * g['agreement']:.1f}% ({c['human_yes_judge_yes'] + c['human_no_judge_no']}/{g['n']}) |",
        f"| Kappa de Cohen ($\\kappa$) | {g['kappa']:.3f} |",
        f"| Taux de faux positifs Gemini (`Gemini=yes`, `Humain=no`) | {100.0 * g['gemini_fp_rate']:.1f}% ({g['gemini_fp_count']}/{g['human_no']}) |",
        f"| Taux de faux négatifs Gemini (`Gemini=no`, `Humain=yes`) | {100.0 * g['gemini_fn_rate']:.1f}% ({g['gemini_fn_count']}/{g['human_yes']}) |",
        "",
        "## Matrice de confusion 2×2",
        "",
        "| Humain \\ Gemini | Gemini = yes | Gemini = no | Total |",
        "|---|---:|---:|---:|",
        f"| **Humain = yes** | {c['human_yes_judge_yes']} | {c['human_yes_judge_no']} | {g['human_yes']} |",
        f"| **Humain = no** | {c['human_no_judge_yes']} | {c['human_no_judge_no']} | {g['human_no']} |",
        f"| **Total** | {g['gemini_yes']} | {g['gemini_no']} | {g['n']} |",
        "",
        "## Détail par catégorie EgoBlind",
        "",
        "| Catégorie | N | Accord | $\\kappa$ | FP Gemini | FN Gemini |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, m in report["by_category"].items():
        lines.append(
            f"| {cat} | {m['n']} | {100.0 * m['agreement']:.1f}% | {m['kappa']:.3f} | "
            f"{m['gemini_fp_count']}/{m['human_no']} ({100.0 * m['gemini_fp_rate']:.0f}%) | "
            f"{m['gemini_fn_count']}/{m['human_yes']} ({100.0 * m['gemini_fn_rate']:.0f}%) |"
        )
    lines.extend([
        "",
        "## Détail par stratégie",
        "",
        "| Stratégie | N | Accord | $\\kappa$ | FP Gemini | FN Gemini |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for strat, m in report["by_strategy"].items():
        lines.append(
            f"| {strat} | {m['n']} | {100.0 * m['agreement']:.1f}% | {m['kappa']:.3f} | "
            f"{m['gemini_fp_count']}/{m['human_no']} ({100.0 * m['gemini_fp_rate']:.0f}%) | "
            f"{m['gemini_fn_count']}/{m['human_yes']} ({100.0 * m['gemini_fn_rate']:.0f}%) |"
        )
    return "\n".join(lines) + "\n"


def export_calibration_report(out_dir: Path) -> dict[str, Any]:
    """Compute and export `calibration_report.json` and `calibration_report.md` in `out_dir`."""
    blind = json.loads((out_dir / "calibration_blind.json").read_text(encoding="utf-8"))
    key_map = json.loads((out_dir / "calibration_key.json").read_text(encoding="utf-8"))
    annotations = load_annotations(out_dir / "human_annotations.json")
    report = compute_calibration_report(blind, key_map, annotations)
    _write_json_atomic(out_dir / "calibration_report.json", report)
    md = format_report_markdown(report)
    tmp_md = out_dir / f".calibration_report.{os.getpid()}.tmp"
    tmp_md.write_text(md, encoding="utf-8")
    os.replace(tmp_md, out_dir / "calibration_report.md")
    return report


_HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EgoBlind — Calibration Humaine (Aveugle)</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#111827; --muted:#6b7280; --border:#e5e7eb;
          --yes:#15803d; --yes-bg:#dcfce7; --no:#b91c1c; --no-bg:#fee2e2; --accent:#2563eb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
         background:var(--bg); color:var(--ink); display:flex; justify-content:center;
         padding:28px 16px; min-height:100vh; }
  .wrap { width:100%; max-width:740px; }
  .progress-row { display:flex; justify-content:space-between; align-items:center;
                  font-size:14px; color:var(--muted); margin-bottom:8px; }
  .bar { height:8px; background:#e5e7eb; border-radius:99px; overflow:hidden; margin-bottom:18px; }
  .bar-fill { height:100%; background:var(--accent); transition:width .15s ease; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px;
          padding:26px 28px; box-shadow:0 4px 20px rgba(0,0,0,.04); }
  .badge { display:inline-block; font-size:12px; font-weight:600; text-transform:uppercase;
           letter-spacing:.04em; background:#eff6ff; color:#1d4ed8; padding:4px 10px;
           border-radius:99px; margin-bottom:14px; }
  .label { font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.04em;
           color:var(--muted); margin:16px 0 6px; }
  .question { font-size:21px; font-weight:650; line-height:1.35; margin:0 0 12px; }
  ul.gt { margin:0; padding-left:20px; line-height:1.55; font-size:16px; }
  ul.gt li { margin-bottom:4px; }
  .pred-box { margin-top:6px; padding:14px 16px; border-radius:10px; background:#f8fafc;
              border:1px solid #cbd5e1; border-left:4px solid var(--accent);
              font-size:17px; line-height:1.45; white-space:pre-wrap; }
  .rule { margin-top:16px; font-size:12.5px; color:var(--muted); border-top:1px solid var(--border);
          padding-top:12px; }
  .actions { display:flex; gap:12px; margin-top:20px; }
  button { flex:1; border:1px solid var(--border); border-radius:10px; padding:13px 16px;
           font-size:16px; font-weight:650; cursor:pointer; background:#fff; color:var(--ink);
           transition:transform .05s, box-shadow .1s; }
  button:active { transform:translateY(1px); }
  .btn-no { background:var(--no-bg); color:var(--no); border-color:#fca5a5; }
  .btn-yes { background:var(--yes-bg); color:var(--yes); border-color:#86efac; }
  .btn-back { flex:0 0 auto; padding:13px 16px; font-size:14px; color:var(--muted); }
  .saved-tag { outline:3px solid var(--accent); }
  .kbd { font-size:11px; font-weight:500; opacity:.75; margin-left:6px; }
  table { width:100%; border-collapse:collapse; margin:12px 0 18px; font-size:14px; }
  th, td { border-bottom:1px solid var(--border); padding:8px 10px; text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; background:#f9fafb; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:14px 0 18px; }
  .kpi { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px; }
  .kpi-val { font-size:22px; font-weight:700; margin-top:4px; }
  .kpi-lbl { font-size:12px; color:var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <div class="progress-row">
    <span id="status-text">Chargement…</span>
    <span id="counter">0 / 0</span>
  </div>
  <div class="bar"><div class="bar-fill" id="bar-fill" style="width:0%"></div></div>
  <div class="card" id="app"></div>
</div>
<script>
const state = { items: [], annotations: {}, idx: 0, busy: false, report: null };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m]));
}

function pct(x) { return (100 * x).toFixed(1) + "%"; }

async function loadState() {
  const res = await fetch("/api/state");
  const data = await res.json();
  state.items = data.items;
  state.annotations = data.annotations || {};
  state.idx = data.start_index;
  state.report = data.report || null;
  render();
}

async function submitChoice(choice) {
  if (state.busy || state.idx >= state.items.length) return;
  state.busy = true;
  const item = state.items[state.idx];
  try {
    const res = await fetch("/api/annotate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ item_id: item.item_id, human_pred: choice })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Erreur serveur");
    state.annotations = data.annotations;
    state.report = data.report || null;
    const nextUn = state.items.findIndex((it, i) => i > state.idx && !state.annotations[it.item_id]);
    if (nextUn !== -1) state.idx = nextUn;
    else if (state.idx + 1 < state.items.length && Object.keys(state.annotations).length < state.items.length) state.idx += 1;
    else state.idx = state.items.length;
  } catch (err) {
    alert("Échec de sauvegarde : " + err.message);
  } finally {
    state.busy = false;
    render();
  }
}

function goBack() {
  if (state.busy || state.idx <= 0) return;
  state.idx = Math.min(state.idx - 1, state.items.length - 1);
  render();
}

function renderReport() {
  const r = state.report, g = r.global, c = g.confusion;
  const rows = (obj) => Object.entries(obj).map(([k, m]) =>
    `<tr><td>${esc(k)}</td><td>${m.n}</td><td>${pct(m.agreement)}</td><td>${m.kappa.toFixed(3)}</td>` +
    `<td>${m.gemini_fp_count}/${m.human_no} (${pct(m.gemini_fp_rate)})</td>` +
    `<td>${m.gemini_fn_count}/${m.human_yes} (${pct(m.gemini_fn_rate)})</td></tr>`
  ).join("");
  return `
    <span class="badge">Calibration terminée</span>
    <h2 style="margin:0 0 6px">Résultats Humain vs Gemini (${r.n_annotated}/${r.total_sample})</h2>
    <div style="font-size:13px;color:var(--muted)">Exporté dans <code>calibration_report.md</code> et <code>calibration_report.json</code>.</div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Accord brut</div><div class="kpi-val">${pct(g.agreement)}</div></div>
      <div class="kpi"><div class="kpi-lbl">Kappa de Cohen</div><div class="kpi-val">${g.kappa.toFixed(3)}</div></div>
      <div class="kpi"><div class="kpi-lbl">FP Gemini (H=no, G=yes)</div><div class="kpi-val">${pct(g.gemini_fp_rate)}</div></div>
      <div class="kpi"><div class="kpi-lbl">FN Gemini (H=yes, G=no)</div><div class="kpi-val">${pct(g.gemini_fn_rate)}</div></div>
    </div>
    <div class="label">Matrice de confusion 2×2</div>
    <table>
      <tr><th>Humain \\ Gemini</th><th>Gemini = yes</th><th>Gemini = no</th><th>Total</th></tr>
      <tr><td><strong>Humain = yes</strong></td><td>${c.human_yes_judge_yes}</td><td>${c.human_yes_judge_no}</td><td>${g.human_yes}</td></tr>
      <tr><td><strong>Humain = no</strong></td><td>${c.human_no_judge_yes}</td><td>${c.human_no_judge_no}</td><td>${g.human_no}</td></tr>
      <tr><td><strong>Total</strong></td><td>${g.gemini_yes}</td><td>${g.gemini_no}</td><td>${g.n}</td></tr>
    </table>
    <div class="label">Par catégorie</div>
    <table>
      <tr><th>Catégorie</th><th>N</th><th>Accord</th><th>&kappa;</th><th>FP Gemini</th><th>FN Gemini</th></tr>
      ${rows(r.by_category)}
    </table>
    <div class="label">Par stratégie</div>
    <table>
      <tr><th>Stratégie</th><th>N</th><th>Accord</th><th>&kappa;</th><th>FP Gemini</th><th>FN Gemini</th></tr>
      ${rows(r.by_strategy)}
    </table>
    <div class="actions">
      <button class="btn-back" onclick="goBack()">&larr; Revenir à la dernière carte (U / Backspace)</button>
    </div>`;
}

function render() {
  const total = state.items.length;
  const done = Object.keys(state.annotations).length;
  document.getElementById("bar-fill").style.width = total ? (100 * done / total) + "%" : "0%";
  const app = document.getElementById("app");
  if (state.idx >= total && state.report) {
    document.getElementById("status-text").textContent = "Terminé — rapport généré";
    document.getElementById("counter").textContent = `${done} / ${total}`;
    app.innerHTML = renderReport();
    return;
  }
  const item = state.items[state.idx];
  const saved = state.annotations[item.item_id];
  document.getElementById("status-text").textContent = `Carte ${state.idx + 1} (${done} annotées)`;
  document.getElementById("counter").textContent = `${state.idx + 1} / ${total}`;
  const gtHtml = item.gt_answers.length
    ? item.gt_answers.map(a => `<li>${esc(a)}</li>`).join("")
    : "<li><em>(aucune réponse GT)</em></li>";
  app.innerHTML = `
    <span class="badge">${esc(item.category)}</span>
    <div class="label">Question</div>
    <div class="question">${esc(item.question)}</div>
    <div class="label">Réponses humaines (GT)</div>
    <ul class="gt">${gtHtml}</ul>
    <div class="label">Prédiction Qwen2.5-VL-7B</div>
    <div class="pred-box">${esc(item.prediction || "(vide)")}</div>
    <div class="rule">Règle EgoBlind (Table 14) : même sens factuel (synonymes / paraphrases acceptés) = <strong>OUI</strong> · faux / contradictoire / hors-sujet = <strong>NON</strong>.</div>
    <div class="actions">
      <button class="btn-back" onclick="goBack()" ${state.idx === 0 ? "disabled" : ""}>&larr; Retour <span class="kbd">U / ⌫</span></button>
      <button class="btn-no ${saved === "no" ? "saved-tag" : ""}" onclick="submitChoice('no')">NON <span class="kbd">N / &larr;</span></button>
      <button class="btn-yes ${saved === "yes" ? "saved-tag" : ""}" onclick="submitChoice('yes')">OUI <span class="kbd">Y / &rarr;</span></button>
    </div>`;
}

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "y" || e.key === "ArrowRight") { e.preventDefault(); submitChoice("yes"); }
  else if (k === "n" || e.key === "ArrowLeft") { e.preventDefault(); submitChoice("no"); }
  else if (k === "u" || e.key === "Backspace") { e.preventDefault(); goBack(); }
});

loadState();
</script>
</body>
</html>
"""


def _make_handler(out_dir: Path, blind_items: list[dict[str, Any]]) -> type[BaseHTTPRequestHandler]:
    valid_ids = {item["item_id"] for item in blind_items}
    ann_path = out_dir / "human_annotations.json"
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal clean during rapid annotation.

        def _send(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self._send(_HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                annotations = load_annotations(ann_path)
                start_idx = first_unannotated_index(blind_items, annotations)
                # Strict blind guarantee: never compute or return Gemini report until all cards are annotated.
                report = export_calibration_report(out_dir) if len(annotations) == len(blind_items) else None
                self._send_json({
                    "items": blind_items,
                    "annotations": annotations,
                    "start_index": start_idx,
                    "report": report,
                })
            else:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/annotate":
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                item_id = str(body.get("item_id", ""))
                human_pred = str(body.get("human_pred", "")).strip().lower()
                if item_id not in valid_ids or human_pred not in {"yes", "no"}:
                    raise ValueError("Invalid item_id or human_pred")
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            with lock:
                annotations = save_annotation(ann_path, item_id, human_pred)
                report = export_calibration_report(out_dir) if len(annotations) == len(blind_items) else None
            self._send_json({"annotations": annotations, "report": report})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blind human calibration UI & scorer for EgoBlind Gemini judge.")
    parser.add_argument("--input_dir", type=Path, default=Path("my_project/data/calibration_inputs"))
    parser.add_argument("--files", type=Path, nargs="+", default=None, help="Explicit judged .jsonl files.")
    parser.add_argument("--out_dir", type=Path, default=Path("my_project/outputs/calibration"))
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--score_only", action="store_true", help="Compute & export calibration report without launching UI.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    blind_path = out_dir / "calibration_blind.json"

    if args.score_only:
        report = export_calibration_report(out_dir)
        print(format_report_markdown(report))
        print(f"Saved: {out_dir / 'calibration_report.md'} & {out_dir / 'calibration_report.json'}")
        return

    if not blind_path.is_file():
        files = resolve_input_files(args.input_dir, args.files)
        blind_items, _ = prepare_calibration_sample(files, out_dir, n=args.n, seed=args.seed)
        print(f"Prepared {len(blind_items)} blind items in {out_dir} (from {len(files)} runs; key sealed).")
    else:
        blind_items = json.loads(blind_path.read_text(encoding="utf-8"))
        print(f"Resuming existing blind sample ({len(blind_items)} items) in {out_dir}.")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler(out_dir, blind_items))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Calibration UI running at {url} — Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
