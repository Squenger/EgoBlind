"""Unit tests for Part 2 lightweight binary router & exact iso-budget CPU replay (0 GPU, 0 Drive)."""

from __future__ import annotations

import ast
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import analyze_phase41 as p41
from my_project.src import eval_router_replay as er
from my_project.src import router_runner as rr
from my_project.src.video_io import load_last_causal_frame


def _write_mp4(path: Path, n_frames: int = 20, fps: float = 2.0, size: tuple[int, int] = (48, 36)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.full((size[1], size[0], 3), fill_value=min(255, i * 12), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _build_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build 16 CSV rows (incl. 1 duplicate (vid, q) and 1 missing), 11 Part 1 runs, and 3 router JSONLs."""
    exp_dir = tmp_path / "exp"
    router_dir = exp_dir / "router"
    exp_dir.mkdir(parents=True)
    router_dir.mkdir(parents=True)
    eval_csv = tmp_path / "eval_subset.csv"

    rows = [
        ("v_001_1", "1", "navigation", 12.0, "Which way is the exit?", "Right."),
        ("v_002_1", "2", "navigation", 22.0, "Where is this door?", "Ahead."),
        ("v_003_1", "3", "navigation", 35.0, "Should I turn left here?", "Yes."),
        ("v_004_1", "4", "navigation", 8.0, "Where is the bus stop?", "Left."),
        ("v_004_2", "4", "navigation", 42.0, "Where is the bus stop?", "Ahead."),  # dup (vid, q)
        ("v_005_1", "5", "safety warnings", 18.0, "Any obstacles ahead?", "No."),
        ("v_006_1", "6", "safety warnings", 33.0, "Safe to cross now?", "No."),
        ("v_007_1", "7", "safety warnings", 10.0, "Car coming?", "Yes."),
        ("v_008_1", "8", "safety warnings", 25.0, "Bicycles blocking path?", "Yes."),
        ("v_009_1", "9", "information reading", 16.0, "What does this sign say?", "Exit."),
        ("v_010_1", "10", "information reading", 6.0, "Is the shop open?", "Yes."),
        ("v_011_1", "11", "information reading", 40.0, "What floor is shown?", "3."),
        ("v_012_1", "12", "other resources", 14.0, "Where can I sit?", "Bench."),
        ("v_013_1", "13", "tool use", 9.0, "How do I open this gate?", "Swipe."),
        ("v_014_1", "14", "social communication", 20.0, "Is someone waving?", "No."),
        ("v_missing", "99", "safety warnings", 27.0, "Blocked aisle?", "No."),
    ]

    with eval_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "video_name", "question", "answer0", "answer1", "answer2", "answer3", "type", "start-time/s"])
        for qid, vid, cat, tq, q, ans in rows:
            w.writerow([qid, vid, q, ans, "", "", "", cat, tq])

    # Non-empty qf_only and mf_only for both hybrid_n8 and topk_spaced_n16.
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

    common_rows = [r for r in rows if r[0] != "v_missing"]
    for strategy, nf in p41.EXPECTED_RUNS:
        rid = p41.run_id(strategy, nf)
        eval_path = exp_dir / f"eval_subset_{rid}_eval.jsonl"
        raw_path = exp_dir / f"eval_subset_{rid}.jsonl"
        run_rows = rows if rid == "q_frame_n1" else common_rows
        with eval_path.open("w", encoding="utf-8") as fe, raw_path.open("w", encoding="utf-8") as fr:
            for qid, vid, cat, tq, q, ans in run_rows:
                ok = qid in ok_sets[rid]
                lat = 0.4 if nf == 1 else (1.0 if nf == 8 else 2.0)
                fe.write(json.dumps({
                    "question_id": qid,
                    "category": cat,
                    "question": q,
                    "answer0": ans,
                    "pred": ans if ok else "wrong",
                    "judge_pred": "yes" if ok else "no",
                    "judge_score": 5 if ok else 0,
                    "strategy": strategy,
                    "t_q": tq,
                }) + "\n")
                fr.write(json.dumps({
                    "question_id": qid,
                    "video_id": vid,
                    "category": cat,
                    "question": q,
                    "t_q": tq,
                    "prediction": ans if ok else "wrong",
                    "strategy": strategy,
                    "latency_s": lat,
                }) + "\n")

    # Hand-controllable router probabilities over the 15 common items.
    probs_map = {
        "text_05b": {
            "v_001_1": 0.2, "v_002_1": 0.8, "v_003_1": 0.7, "v_004_1": 0.3, "v_004_2": 0.6,
            "v_005_1": 0.9, "v_006_1": 0.4, "v_007_1": 0.1, "v_008_1": 0.85, "v_009_1": 0.15,
            "v_010_1": 0.65, "v_011_1": 0.55, "v_012_1": 0.25, "v_013_1": 0.45, "v_014_1": 0.75,
        },
        "text_3b": {
            "v_001_1": 0.1, "v_002_1": 0.9, "v_003_1": 0.8, "v_004_1": 0.2, "v_004_2": 0.3,
            "v_005_1": 0.85, "v_006_1": 0.7, "v_007_1": 0.2, "v_008_1": 0.6, "v_009_1": 0.1,
            "v_010_1": 0.2, "v_011_1": 0.9, "v_012_1": 0.1, "v_013_1": 0.4, "v_014_1": 0.8,
        },
        "vision_3b": {
            # Oracle-like on hybrid_n8 discriminants (mf_only: 2,3,5,11,14 -> >=0.5; qf_only: 4_1,9,10,12 -> <0.5)
            "v_001_1": 0.2, "v_002_1": 0.92, "v_003_1": 0.88, "v_004_1": 0.12, "v_004_2": 0.3,
            "v_005_1": 0.95, "v_006_1": 0.78, "v_007_1": 0.15, "v_008_1": 0.82, "v_009_1": 0.08,
            "v_010_1": 0.18, "v_011_1": 0.91, "v_012_1": 0.10, "v_013_1": 0.4, "v_014_1": 0.86,
        },
    }
    lat_map = {"text_05b": 0.05, "text_3b": 0.10, "vision_3b": 0.20}
    dec_map = {"text_05b": 0.0, "text_3b": 0.0, "vision_3b": 0.03}

    for mode, pdict in probs_map.items():
        rpath = router_dir / f"router_{mode}.jsonl"
        with rpath.open("w", encoding="utf-8") as fout:
            for idx, (qid, vid, cat, tq, q, _ans) in enumerate(common_rows):
                p_h = pdict[qid]
                tok = "sure" if (mode == "text_05b" and idx == 0) else ("2" if p_h >= 0.5 else "1")
                fout.write(json.dumps({
                    "question_id": qid,
                    "video_id": vid,
                    "question": q,
                    "category": cat,
                    "t_q": tq,
                    "mode": mode,
                    "model_name": rr.MODE_MODELS[mode],
                    "dtype": "float16",
                    "logit_1": 0.0,
                    "logit_2": math.log(p_h / (1.0 - p_h)),
                    "p_history": p_h,
                    "decision": "HISTORY" if p_h >= 0.5 else "RECENT",
                    "top1_token": tok,
                    "top1_prob": 0.9,
                    "router_latency_s": lat_map[mode],
                    "decode_latency_s": dec_map[mode],
                    "frame_ts": (tq - 0.1) if mode == "vision_3b" else None,
                }) + "\n")

    return exp_dir, router_dir, eval_csv


def test_score_router_logits_stability_and_tie() -> None:
    vocab = {0: "foo", 1: "1", 2: "2", 3: "yes"}
    res = rr.score_router_logits([990.0, 1000.0, 1002.0, 995.0], 1, 2, lambda i: vocab[i])
    expected = math.exp(2.0) / (1.0 + math.exp(2.0))
    assert res["p_history"] == pytest.approx(expected, rel=1e-9)
    assert res["decision"] == "HISTORY"
    assert res["top1_token"] == "2"
    assert 0.0 < res["top1_prob"] <= 1.0

    # Exact tie defaults to HISTORY (>= 0.5).
    tie = rr.score_router_logits([0.0, 3.0, 3.0, -5.0], 1, 2, lambda i: vocab[i])
    assert tie["p_history"] == pytest.approx(0.5)
    assert tie["decision"] == "HISTORY"

    # Non-compliant top-1 token is reported faithfully while softmax still uses logits '1' vs '2'.
    non_comp = rr.score_router_logits([0.0, 4.0, 1.0, 10.0], 1, 2, lambda i: vocab[i])
    assert non_comp["decision"] == "RECENT"
    assert non_comp["top1_token"] == "yes"
    assert non_comp["p_history"] == pytest.approx(1.0 / (1.0 + math.exp(3.0)), rel=1e-9)


def test_load_last_causal_frame_strict_causality(tmp_path: Path) -> None:
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, n_frames=20, fps=2.0)
    t_q = 4.3
    img, frame_ts = load_last_causal_frame(mp4, t_q=t_q)
    assert img.mode == "RGB"
    assert img.size == (48, 36)
    assert frame_ts <= t_q + 1e-6
    assert frame_ts == pytest.approx(4.0, abs=0.55)

    with pytest.raises(FileNotFoundError):
        load_last_causal_frame(tmp_path / "missing.mp4", t_q=1.0)
    with pytest.raises(RuntimeError):
        load_last_causal_frame(mp4, t_q=-1.0)


def test_replay_alignment_isobudget_discriminants_and_cli(tmp_path: Path) -> None:
    exp_dir, router_dir, eval_csv = _build_fixture(tmp_path)
    out_dir = tmp_path / "out"
    images_dir = tmp_path / "repo" / "images" / "Part 2 - Router"
    drive_images_dir = tmp_path / "drive" / "images" / "Part 2 - Router"

    er.main([
        "--exp_dir", str(exp_dir),
        "--router_dir", str(router_dir),
        "--out_dir", str(out_dir),
        "--eval_csv", str(eval_csv),
        "--images_dir", str(images_dir),
        "--drive_images_dir", str(drive_images_dir),
    ])

    metrics = json.loads((out_dir / "part2_router_metrics.json").read_text(encoding="utf-8"))
    al = metrics["alignment"]
    assert al["n_part1_common"] == 15
    assert al["n_aligned"] == 15
    assert al["n_unique_video_question"] == 14
    assert len(al["duplicate_video_question"]) == 1
    assert al["modes_loaded"] == ["text_05b", "text_3b", "vision_3b"]

    # Strict iso-budget blocks and no routing on uniform / oxford_topk.
    assert set(metrics["blocks"].keys()) == {"N=8", "N=16"}
    for n_key in ("N=8", "N=16"):
        for mode in al["modes_loaded"]:
            assert set(metrics["blocks"][n_key]["routed"][mode].keys()) == {"hybrid", "topk_spaced"}

    # Exact compliance rate check (14/15 for text_05b due to 1 "sure" token).
    assert metrics["router_diagnostics"]["text_05b"]["compliance_rate"] == pytest.approx(14.0 / 15.0)
    assert metrics["router_diagnostics"]["vision_3b"]["compliance_rate"] == pytest.approx(1.0)

    # Hand-verified vision_3b + hybrid_n8 (perfect on all 9 discriminants: 5 mf_only, 4 qf_only).
    v_h8 = metrics["blocks"]["N=8"]["routed"]["vision_3b"]["hybrid"]
    assert v_h8["n_history"] == 7
    assert v_h8["n_recent"] == 8
    assert v_h8["avg_frames"] == pytest.approx((8 * 1.0 + 7 * 8.0) / 15.0)
    assert v_h8["mean_total_latency_s"] == pytest.approx(0.20 + (8 * 0.4 + 7 * 1.0) / 15.0)
    ds = v_h8["discriminant"]
    assert (ds["n_qf_only"], ds["n_mf_only"], ds["n_discriminant"]) == (4, 5, 9)
    assert (ds["tp"], ds["fn"], ds["tn"], ds["fp"]) == (5, 0, 4, 0)
    assert ds["discriminant_accuracy"] == pytest.approx(1.0)
    assert ds["history_precision"] == pytest.approx(1.0)
    assert ds["history_recall"] == pytest.approx(1.0)
    assert ds["recent_recall"] == pytest.approx(1.0)
    assert v_h8["categories"]["GLOBAL"]["accuracy"] == pytest.approx(ds["oracle_acc"])
    assert v_h8["mcnemar_vs_qframe"]["saved"] == 5
    assert v_h8["mcnemar_vs_qframe"]["broken"] == 0
    assert v_h8["mcnemar_vs_uniform"]["saved"] >= 0

    # Threshold sweep check (0.05..0.95 step 0.05 -> 19 points + explicit post-hoc label).
    sw = metrics["threshold_sweep"]["N=16"]["text_3b"]["topk_spaced"]
    assert len(sw["points"]) == 19
    assert sw["points"][0]["threshold"] == pytest.approx(0.05)
    assert sw["points"][-1]["threshold"] == pytest.approx(0.95)
    assert sw["best_posthoc"]["label"] == "post-hoc"

    # All 5 clean PNGs exist in both images_dir and drive_images_dir, with no legacy underscore files.
    assert not (out_dir / "figures").exists()
    assert len(er.FIGURE_FILES) == 5
    for fname in er.FIGURE_FILES.values():
        assert "_" not in fname
        repo_png = images_dir / fname
        drive_png = drive_images_dir / fname
        assert repo_png.is_file() and repo_png.stat().st_size > 10_000
        assert drive_png.is_file() and drive_png.stat().st_size == repo_png.stat().st_size
    assert not any(out_dir.rglob("fig[123]_*.png"))

    report = (out_dir / "part2_router_report.md").read_text(encoding="utf-8")
    assert "Iso-Budget Block N=8" in report
    assert "Iso-Budget Block N=16" in report
    assert "post-hoc" in report


def test_static_constraints_and_notebook_06() -> None:
    for rel in ("my_project/src/router_runner.py", "my_project/src/eval_router_replay.py"):
        src = (_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "pydantic" not in src.lower()
        top_imports = [
            n.names[0].name for n in tree.body if isinstance(n, ast.Import)
        ] + [
            n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module
        ]
        assert not any(m.startswith(("torch", "transformers")) for m in top_imports)

    # Zero underscores in centralized visual labels and figure filenames.
    for mapping in (
        er.FIGURE_FILES,
        er.ROUTER_LABELS_INLINE,
        er.ROUTER_LABELS_MULTILINE,
        er.BASELINE_LABELS,
        er.BRANCH_LABELS,
    ):
        for val in mapping.values():
            assert "_" not in val, f"Underscore found in visual label/filename: {val!r}"

    # Permanent project figure convention recorded in AGENTS.md.
    agents_md = (_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "## 3. Report-Ready Figures and `images/` Directory" in agents_md
    assert "English-only project" in agents_md

    # Few-shot examples must stay strictly outside eval_subset.csv.
    with (_ROOT / "my_project/splits/eval_subset.csv").open("r", encoding="utf-8") as f:
        eval_qs = [r["question"].lower() for r in csv.DictReader(f)]
    for term in ("thermostat", "post office"):
        assert not any(term in q for q in eval_qs)

    nb = json.loads((_ROOT / "my_project/notebooks/06_part2_lightweight_router.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for cell in code_cells:
        ast.parse("".join(cell["source"]))

    # Cell 1 must allow 100% CPU execution (no CUDA assert) so Cell 1 -> Cell 4 runs without GPU.
    cell1_src = "".join(code_cells[0]["source"])
    assert "assert torch.cuda.is_available()" not in cell1_src

    cell4_src = "".join(code_cells[3]["source"])
    for token in ("--images_dir", "--drive_images_dir", "Part 2 - Router", *er.FIGURE_FILES.values()):
        assert token in cell4_src

    joined = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        'drive.mount("/content/drive")',
        "nvidia-smi",
        '"git", "pull", "--ff-only"',
        "--limit",
        "router_runner.py",
        "eval_router_replay.py",
        "part2_router_report.md",
    ):
        assert token in joined
