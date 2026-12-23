"""Local unit tests for Phase 4.1 CPU audit, Oracle Router, panels & notebook (0 GPU, 0 Drive, 0 torch)."""

from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import analyze_phase41 as p41


def _write_mp4(path: Path, n_frames: int = 24, fps: float = 2.0, size: tuple[int, int] = (64, 48)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[:, :, 1] = min(255, i * 10)
            frame[:, :, 2] = max(0, min(255, 255 - i * 8))
            writer.write(frame)
    finally:
        writer.release()


def _build_synthetic_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create eval_subset.csv (16 rows, incl. 2 duplicate (vid, q) pairs) + 11 judged/raw runs."""
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    eval_csv = tmp_path / "eval_subset.csv"
    video_dir = tmp_path / "videos" / "sub"
    video_dir.mkdir(parents=True)

    # 16 questions: q_missing is absent from all 10 multi-frame runs (only in CSV + q_frame).
    rows = [
        ("v_001_1", "1", "navigation", 12.0, "Which way is the exit?", "Turn right."),
        ("v_002_1", "2", "navigation", 22.0, "Where is this door?", "Ahead."),
        ("v_003_1", "3", "navigation", 35.0, "Should I turn left here?", "Yes."),
        ("v_004_1", "4", "navigation", 8.0, "Where is the bus stop?", "Left."),
        ("v_004_2", "4", "navigation", 42.0, "Where is the bus stop?", "Ahead."),  # dup (vid, q)
        ("v_005_1", "5", "safety warnings", 18.0, "Are there any obstacles ahead?", "No."),
        ("v_006_1", "6", "safety warnings", 33.0, "Is it safe to cross now?", "No."),
        ("v_007_1", "7", "safety warnings", 10.0, "Is there a car coming?", "Yes."),
        ("v_008_1", "8", "safety warnings", 25.0, "Are bicycles blocking it?", "Yes."),
        ("v_009_1", "9", "information reading", 16.0, "What does this sign say?", "Exit."),
        ("v_010_1", "10", "information reading", 6.0, "Is the shop open?", "Yes."),
        ("v_011_1", "11", "information reading", 40.0, "What floor is shown?", "3."),
        ("v_012_1", "12", "other resources", 14.0, "Where can I sit?", "On the bench."),
        ("v_013_1", "13", "tool use", 9.0, "How do I open this gate?", "Swipe card."),
        ("v_014_1", "14", "social communication", 20.0, "Is someone waving at me?", "No."),
        ("v_missing", "99", "safety warnings", 27.0, "Any obstruction in the aisle?", "No."),
    ]

    with eval_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "video_name", "question", "answer0", "answer1", "answer2", "answer3", "type", "start-time/s"])
        for qid, vid, cat, tq, q, ans in rows:
            w.writerow([qid, vid, q, ans, "", "", "", cat, tq])

    # Create tiny videos for qualitative panel candidates.
    for vid in ("1", "2", "3", "5", "6", "9", "10", "11", "12"):
        _write_mp4(video_dir / f"{vid.zfill(5)}.mp4", n_frames=90, fps=2.0)

    # Deterministic verdict table over the 15 common items.
    ok_sets: dict[str, set[str]] = {
        "q_frame_n1": {"v_001_1", "v_004_1", "v_007_1", "v_009_1", "v_010_1", "v_012_1"},
        "uniform_n8": {"v_004_1", "v_005_1", "v_007_1", "v_012_1"},
        "oxford_topk_n8": {"v_001_1", "v_004_1", "v_007_1"},
        "topk_spaced_n8": {"v_001_1", "v_002_1", "v_005_1", "v_007_1"},
        "hybrid_n8": {"v_001_1", "v_002_1", "v_003_1", "v_005_1", "v_007_1", "v_011_1", "v_014_1"},
        "adaptive_n8": {"v_001_1", "v_004_1", "v_005_1", "v_007_1", "v_012_1"},
        "uniform_n16": {"v_004_1", "v_007_1", "v_012_1"},
        "oxford_topk_n16": {"v_002_1", "v_005_1", "v_007_1"},
        "topk_spaced_n16": {"v_002_1", "v_005_1", "v_006_1", "v_007_1", "v_008_1", "v_011_1"},
        "hybrid_n16": {"v_001_1", "v_005_1", "v_006_1", "v_007_1"},
        "adaptive_n16": {"v_001_1", "v_002_1", "v_005_1", "v_007_1"},
    }
    # Common failures: v_004_2, v_013_1 (wrong in q_frame_n1, uniform_n8, hybrid_n8, topk_spaced_n16)
    # q_frame-only wins: v_004_1, v_009_1, v_010_1, v_012_1
    # Saved hybrid_n8 vs uniform_n8 (nav): v_001_1, v_002_1, v_003_1
    # Saved topk_spaced_n16 vs uniform_n16 (safety): v_005_1, v_006_1, v_008_1

    for strategy, nf in p41.EXPECTED_RUNS:
        rid = p41.run_id(strategy, nf)
        eval_path = exp_dir / f"eval_subset_{rid}_eval.jsonl"
        raw_path = exp_dir / f"eval_subset_{rid}.jsonl"
        run_rows = rows if rid == "q_frame_n1" else [r for r in rows if r[0] != "v_missing"]
        with eval_path.open("w", encoding="utf-8") as fe, raw_path.open("w", encoding="utf-8") as fr:
            for idx, (qid, vid, cat, tq, q, ans) in enumerate(run_rows):
                ok = qid in ok_sets[rid]
                pred_text = ans if ok else "wrong verbose answer " * (3 if rid == "q_frame_n1" else 1)
                # Inject obvious warmup spike on q_frame first 10 questions.
                if rid == "q_frame_n1":
                    lat = 3.0 if idx < 10 else 0.5
                elif rid == "uniform_n8":
                    lat = 1.0 + 0.01 * idx
                else:
                    lat = 1.8 + 0.01 * idx
                used_fb = (idx % 2 == 0) if strategy == "adaptive" else False
                ts_sel = sorted(set(np.linspace(0.0, max(0.5, tq), min(nf, 8)).round(2).tolist()))
                fe.write(json.dumps({
                    "question_id": qid,
                    "category": cat,
                    "question": q,
                    "answer0": ans,
                    "answer1": "N/A",
                    "answer2": "N/A",
                    "answer3": "N/A",
                    "pred": pred_text,
                    "judge_pred": "yes" if ok else "no",
                    "judge_score": 5 if ok else 1,
                    "model": "gemini-3.8-flash",
                    "location": "global",
                    "strategy": strategy,
                    "t_q": tq,
                }) + "\n")
                fr.write(json.dumps({
                    "question_id": qid,
                    "video_id": vid,
                    "category": cat,
                    "question": q,
                    "t_q": tq,
                    "gt_answers": [ans],
                    "prediction": pred_text,
                    "pred": pred_text,
                    "strategy": strategy,
                    "n_frames": len(ts_sel),
                    "selected_timestamps": ts_sel,
                    "entropy": 0.95 if used_fb else 0.65,
                    "margin": 0.01 if used_fb else 0.08,
                    "used_fallback": used_fb,
                    "latency_s": lat,
                    "prompt_mode": "blind_aware",
                    "max_pixels": 151200,
                }) + "\n")

    return exp_dir, eval_csv, video_dir


def test_syntax_no_pydantic_and_no_top_level_torch() -> None:
    src = (_ROOT / "my_project/src/analyze_phase41.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "pydantic" not in src.lower()
    top_imports = [
        n.names[0].name for n in tree.body if isinstance(n, ast.Import)
    ] + [
        n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module
    ]
    assert not any(m.startswith(("torch", "transformers")) for m in top_imports)

    parser = p41.build_parser()
    args = parser.parse_args(["--skip_panels"])
    assert args.skip_panels is True
    assert "EgoBlind_data/outputs/phase41" in str(args.out_dir).replace("\\", "/")


def test_notebook_05_valid_json_and_cpu_checks() -> None:
    nb_path = _ROOT / "my_project/notebooks/05_phase41_audit_and_figures.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert "accelerator" not in nb.get("metadata", {})
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        'drive.mount("/content/drive")',
        "torch.cuda.is_available()",
        "adaptive-sampling",
        '"git", "pull", "--ff-only"',
        "analyze_phase41.py",
        "EgoBlind_data/outputs/phase41",
        "phase41_report.md",
        "fig1_category_comparison.png",
        "fig2_oracle_router_headroom.png",
        "fig3_latency_audit.png",
    ):
        assert token in joined


def test_full_pipeline_alignment_oracle_latency_adaptive_and_skip_panels(tmp_path: Path) -> None:
    exp_dir, eval_csv, video_dir = _build_synthetic_fixture(tmp_path)
    out_dir = tmp_path / "out_skip"
    p41.main([
        "--exp_dir", str(exp_dir),
        "--eval_csv", str(eval_csv),
        "--video_dir", str(video_dir),
        "--out_dir", str(out_dir),
        "--skip_panels",
    ])

    metrics = json.loads((out_dir / "phase41_metrics.json").read_text(encoding="utf-8"))
    al = metrics["alignment"]
    assert al["n_csv"] == 16
    assert al["n_common"] == 15
    assert al["n_unique_video_question"] == 14
    assert [m["question_id"] for m in al["missing_vs_csv"]] == ["v_missing"]
    assert [m["question_id"] for m in al["missing_vs_qframe"]] == ["v_missing"]
    assert len(al["duplicate_video_question"]) == 1

    # Table + McNemar vs uniform AND vs q_frame
    hyb8 = metrics["aligned_table"]["hybrid_n8"]
    assert hyb8["categories"]["GLOBAL"]["yes"] == 7
    assert hyb8["categories"]["top3_subtotal"]["n"] == 12
    assert hyb8["mcnemar_vs_uniform"]["saved"] == 5
    assert hyb8["mcnemar_vs_uniform"]["broken"] == 2
    assert hyb8["mcnemar_vs_qframe"]["saved"] == 5
    assert hyb8["mcnemar_vs_qframe"]["broken"] == 4
    assert 0.0 <= hyb8["mcnemar_vs_qframe"]["p_value"] <= 1.0

    # Latency warmup & verbosity
    qf_lat = metrics["latency_audit"]["q_frame_n1"]
    assert qf_lat["first_10_mean_s"] == pytest.approx(3.0)
    assert qf_lat["rest_mean_s"] == pytest.approx(0.5)
    assert qf_lat["warmup_diff_s"] == pytest.approx(2.5)
    assert qf_lat["p90_s"] >= qf_lat["median_s"]
    assert qf_lat["mean_words"] > metrics["latency_audit"]["uniform_n8"]["mean_words"]

    # Adaptive branches
    ad8 = metrics["adaptive_audit"]["adaptive_n8"]
    assert ad8["source"] == "logged"
    assert ad8["recent_fallback"]["n"] + ad8["hybrid_active"]["n"] == 15

    # Oracle Router pairs + trio contingency sums
    for pdata in metrics["oracle_router"]["pairs"].values():
        g = pdata["by_category"]["GLOBAL"]
        assert g["both_ok"] + g["q_frame_only"] + g["multiframe_only"] + g["both_wrong"] == 15
        assert g["oracle_acc"] >= g["best_single_acc"]
    trio_g = metrics["oracle_router"]["trio"]["by_category"]["GLOBAL"]
    assert trio_g["oracle_acc"] >= metrics["oracle_router"]["pairs"]["q_frame_n1+hybrid_n8"]["by_category"]["GLOBAL"]["oracle_acc"]

    # Saved/Broken & reports
    errors = json.loads((out_dir / "error_cases.json").read_text(encoding="utf-8"))
    assert "hybrid_n8_vs_uniform_n8" in errors["pairs"]
    assert "topk_spaced_n16_vs_uniform_n16" in errors["pairs"]
    assert "hybrid_n8_vs_q_frame_n1" in errors["pairs"]
    assert "topk_spaced_n16_vs_q_frame_n1" in errors["pairs"]
    assert len(errors["curated_20"]) > 0
    assert (out_dir / "error_cases_summary.md").is_file()
    report_md = (out_dir / "phase41_report.md").read_text(encoding="utf-8")
    assert "identical code path" in report_md
    assert "select_hybrid" in report_md
    assert "v_missing" in report_md

    for fig in ("fig1_category_comparison.png", "fig2_oracle_router_headroom.png", "fig3_latency_audit.png"):
        assert (out_dir / "figures" / fig).is_file()
    assert metrics["qualitative_panels"] == []


def test_qualitative_panels_with_synthetic_mp4_and_dummy_scores(tmp_path: Path) -> None:
    exp_dir, eval_csv, video_dir = _build_synthetic_fixture(tmp_path)
    out_dir = tmp_path / "out_panels"

    def _dummy_scores(items):
        out = {}
        for it in items:
            ts = np.arange(0.0, float(it["t_q"]) + 0.01, 0.5)
            scores = 0.1 + 0.15 * np.sin(ts * 0.7)
            out[(it["question_id"], it["video_id"], it["question"])] = (ts, scores)
        return out

    metrics = p41.run_phase41(
        exp_dir=exp_dir,
        eval_csv=eval_csv,
        out_dir=out_dir,
        video_dir=video_dir,
        skip_panels=False,
        score_provider=_dummy_scores,
    )
    assert len(metrics["qualitative_panels"]) == 8
    for p_str in metrics["qualitative_panels"]:
        p = Path(p_str)
        assert p.is_file() and p.stat().st_size > 10_000
