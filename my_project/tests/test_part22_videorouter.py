"""Unit tests for Part 2.2 VideoRouter verifier, 5-fold question-form router, and figures (0 GPU)."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import analyze_phase41 as p41
from my_project.src import eval_videorouter as evr
from my_project.src import videorouter_runner as vrr


def _write_mp4(path: Path, n_frames: int = 24, fps: float = 2.0, size: tuple[int, int] = (48, 36)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            writer.write(np.full((size[1], size[0], 3), min(255, i * 10), dtype=np.uint8))
    finally:
        writer.release()


def _build_part1_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create 16 aligned items (incl. 1 duplicate (vid, q) and identical answers), 11 runs, Part 2.1 routers."""
    exp_dir = tmp_path / "exp"
    video_dir = tmp_path / "videos"
    router_dir = exp_dir / "router"
    exp_dir.mkdir(parents=True)
    video_dir.mkdir(parents=True)
    router_dir.mkdir(parents=True)
    eval_csv = tmp_path / "eval_subset.csv"

    rows = [
        ("v_001_1", "1", "navigation", 5.0, "Where is the exit?", "Right."),
        ("v_001_2", "1", "navigation", 8.0, "Where is the exit?", "Ahead."),  # dup (vid, q), same vid=1
        ("v_002_1", "2", "navigation", 6.0, "Where is the bus stop?", "Left."),
        ("v_003_1", "3", "navigation", 7.0, "What floor is shown?", "3."),
        ("v_004_1", "4", "information reading", 4.5, "What does this sign say?", "Exit."),
        ("v_005_1", "5", "information reading", 6.5, "What is the price?", "5 dollars."),
        ("v_006_1", "6", "safety warnings", 5.5, "Is it safe to cross?", "No."),
        ("v_007_1", "7", "safety warnings", 7.5, "Are there obstacles?", "Yes."),
        ("v_008_1", "8", "safety warnings", 4.0, "Can I walk straight?", "Yes."),
        ("v_009_1", "9", "safety warnings", 6.0, "Do cars approach?", "No."),
        ("v_010_1", "10", "tool use", 5.0, "How do I open this gate?", "Swipe."),
        ("v_011_1", "11", "tool use", 8.5, "How do I turn it on?", "Press."),
        ("v_012_1", "12", "other resources", 5.5, "Which side has a bench?", "Right."),
        ("v_013_1", "13", "social communication", 6.0, "Does he wave?", "No."),
        ("v_014_1", "14", "information reading", 7.0, "Did we pass the store?", "Yes."),
        ("v_015_1", "15", "navigation", 5.0, "Who is ahead?", "A pedestrian."),
    ]

    for vid in sorted({r[1] for r in rows}):
        _write_mp4(video_dir / f"{int(vid):05d}.mp4", n_frames=20, fps=2.0)

    with eval_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "video_name", "question", "answer0", "answer1", "answer2", "answer3", "type", "start-time/s"])
        for qid, vid, cat, tq, q, ans in rows:
            w.writerow([qid, vid, q, ans, "", "", "", cat, tq])

    ok_sets: dict[str, set[str]] = {
        "q_frame_n1": {"v_001_1", "v_004_1", "v_005_1", "v_006_1", "v_008_1", "v_010_1", "v_012_1"},
        "uniform_n8": {"v_001_1", "v_002_1", "v_006_1", "v_008_1", "v_012_1"},
        "oxford_topk_n8": {"v_001_1", "v_006_1", "v_008_1"},
        "topk_spaced_n8": {"v_001_1", "v_002_1", "v_006_1", "v_007_1", "v_011_1"},
        "hybrid_n8": {"v_001_1", "v_002_1", "v_003_1", "v_006_1", "v_007_1", "v_009_1", "v_013_1", "v_014_1"},
        "adaptive_n8": {"v_001_1", "v_002_1", "v_006_1", "v_008_1"},
        "uniform_n16": {"v_001_1", "v_006_1", "v_008_1", "v_012_1"},
        "oxford_topk_n16": {"v_001_1", "v_006_1", "v_007_1"},
        "topk_spaced_n16": {"v_001_1", "v_002_1", "v_003_1", "v_006_1", "v_007_1", "v_009_1", "v_013_1", "v_015_1"},
        "hybrid_n16": {"v_001_1", "v_002_1", "v_006_1", "v_008_1", "v_009_1", "v_014_1"},
        "adaptive_n16": {"v_001_1", "v_006_1", "v_007_1", "v_008_1"},
    }
    # Force normalized identical answers on v_001_1 and v_006_1 across q_frame and history runs.
    identical_qids = {"v_001_1", "v_006_1"}

    for strategy, nf in p41.EXPECTED_RUNS:
        rid = p41.run_id(strategy, nf)
        eval_path = exp_dir / f"eval_subset_{rid}_eval.jsonl"
        raw_path = exp_dir / f"eval_subset_{rid}.jsonl"
        with eval_path.open("w", encoding="utf-8") as fe, raw_path.open("w", encoding="utf-8") as fr:
            for qid, vid, cat, tq, q, ans in rows:
                ok = qid in ok_sets[rid]
                if qid in identical_qids:
                    pred = ans.lower().strip(".") + "!" if nf > 1 else ans
                else:
                    pred = ans if ok else f"wrong {rid} {qid}"
                ts = [round(tq, 2)] if nf == 1 else [round(max(0.0, tq - 0.5 * i), 2) for i in range(min(3, nf), -1, -1)]
                ts = sorted(set(ts))
                lat = 0.4 if nf == 1 else (1.0 if nf == 8 else 2.0)
                fe.write(json.dumps({
                    "question_id": qid,
                    "category": cat,
                    "question": q,
                    "answer0": ans,
                    "pred": pred,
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
                    "prediction": pred,
                    "pred": pred,
                    "strategy": strategy,
                    "selected_timestamps": ts,
                    "latency_s": lat,
                }) + "\n")

    for mode, p_val in (("text_05b", 0.35), ("vision_3b", 0.65)):
        with (router_dir / f"router_{mode}.jsonl").open("w", encoding="utf-8") as fout:
            for idx, (qid, vid, cat, tq, q, _ans) in enumerate(rows):
                p_h = p_val if idx % 2 == 0 else (1.0 - p_val)
                fout.write(json.dumps({
                    "question_id": qid,
                    "video_id": vid,
                    "question": q,
                    "category": cat,
                    "t_q": tq,
                    "p_history": p_h,
                    "decision": "HISTORY" if p_h >= 0.5 else "RECENT",
                    "router_latency_s": 0.05 if mode == "text_05b" else 0.15,
                }) + "\n")

    return exp_dir, video_dir, router_dir, eval_csv


def test_score_ab_and_debiased_aggregation() -> None:
    def _dummy_fwd(input_ids, use_cache=True, logits_to_keep=0):
        return input_ids

    assert vrr._build_forward_kwargs(_dummy_fwd) == {"use_cache": False, "logits_to_keep": 1}
    assert vrr._build_forward_kwargs(lambda x: x) == {}
    vrr._release_host_ram()
    assert vrr._rss_gb() >= 0.0

    vocab = {0: "other", 1: "A", 2: "B"}
    # Pass 1: A=q_frame, B=hist -> strong HISTORY (B)
    p1 = vrr.score_ab_logits([0.0, 100.0, 102.0], id_a=1, id_b=2, decode_fn=lambda i: vocab[i])
    # Pass 2: A=hist, B=q_frame -> strong HISTORY (A)
    p2 = vrr.score_ab_logits([0.0, 103.0, 100.0], id_a=1, id_b=2, decode_fn=lambda i: vocab[i])
    agg = vrr.aggregate_debiased_passes(p1, p2)
    exp_p1 = math.exp(2.0) / (1.0 + math.exp(2.0))
    exp_p2 = math.exp(3.0) / (1.0 + math.exp(3.0))
    assert agg["p1_history"] == pytest.approx(exp_p1, rel=1e-9)
    assert agg["p2_history"] == pytest.approx(exp_p2, rel=1e-9)
    assert agg["p_history"] == pytest.approx(0.5 * (exp_p1 + exp_p2), rel=1e-9)
    assert agg["decision"] == "HISTORY"
    assert agg["position_consistent"] is True
    assert agg["top1_pass1"] == "B"
    assert agg["top1_pass2"] == "A"

    # Position bias flip: model always prefers A regardless of content -> p_history=0.5, inconsistent.
    always_a = vrr.score_ab_logits([0.0, 5.0, 1.0], id_a=1, id_b=2, decode_fn=lambda i: vocab[i])
    inconsistent = vrr.aggregate_debiased_passes(always_a, always_a)
    assert inconsistent["p_history"] == pytest.approx(0.5)
    assert inconsistent["position_consistent"] is False
    assert inconsistent["decision"] == "HISTORY"

    # Consistent RECENT preference.
    p1_r = vrr.score_ab_logits([0.0, 3.0, 1.0], id_a=1, id_b=2, decode_fn=lambda i: vocab[i])
    p2_r = vrr.score_ab_logits([0.0, 1.0, 4.0], id_a=1, id_b=2, decode_fn=lambda i: vocab[i])
    agg_r = vrr.aggregate_debiased_passes(p1_r, p2_r)
    assert agg_r["decision"] == "RECENT"
    assert agg_r["position_consistent"] is True


def test_normalize_timestamps_skip_identical_single_open_and_resume(tmp_path: Path) -> None:
    assert vrr.normalize_answer("  Turn   Left! ") == "turn left"
    assert vrr.normalize_answer("turn, left.") == "turn left"

    ts = vrr.build_verifier_timestamps([4.0, 1.0, 2.5, 4.0005], [5.0], t_q=5.0)
    assert ts == [1.0, 2.5, 4.0, 5.0]
    with pytest.raises(AssertionError):
        vrr.build_verifier_timestamps([1.0, 5.2], [5.0], t_q=5.0)

    exp_dir, video_dir, _router_dir, eval_csv = _build_part1_fixture(tmp_path)
    out_dir = tmp_path / "vr_out"

    opened_paths: list[Path] = []

    class _CountingHandle(vrr._CausalVideoHandle):
        def __init__(self, path: Path) -> None:
            opened_paths.append(path)
            super().__init__(path)

    class _FakeVerifier:
        model_name = "fake-verifier"

        def __init__(self) -> None:
            self.calls = 0

        def verify(self, frames, question, q_frame_pred, hist_pred):
            self.calls += 1
            assert len(frames) >= 1
            return {
                "p1_history": 0.8,
                "p2_history": 0.7,
                "p_history": 0.75,
                "decision": "HISTORY",
                "position_consistent": True,
                "top1_pass1": "B",
                "top1_pass2": "A",
                "top1_prob_pass1": 0.9,
                "top1_prob_pass2": 0.85,
            }, 0.25

    fake = _FakeVerifier()
    paths = vrr.run_videorouter(
        exp_dir=exp_dir,
        video_dir=video_dir,
        out_dir=out_dir,
        pairs=("hybrid_n8",),
        eval_csv=eval_csv,
        verifier=fake,
        video_opener=_CountingHandle,
    )

    out_jsonl = paths["hybrid_n8"]
    recs = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 16
    skipped = [r for r in recs if r["skipped_identical"]]
    assert {r["question_id"] for r in skipped} == {"v_001_1", "v_006_1"}
    for r in skipped:
        assert r["p_history"] == 0.5
        assert r["decision"] == "RECENT"
        assert r["verifier_latency_s"] == 0.0
        assert r["decode_latency_s"] == 0.0
        assert r["n_verifier_frames"] == 0

    assert fake.calls == 14
    # Video 1 has v_001_1 (skipped) and v_001_2 (verified) -> opened once; video 6 has only skipped -> never opened.
    assert len(opened_paths) == len(set(opened_paths)) == 14
    assert not any(p.stem == "00006" for p in opened_paths)

    # Resume must make zero new verifier calls and keep exact row count.
    prev_calls = fake.calls
    vrr.run_videorouter(
        exp_dir=exp_dir,
        video_dir=video_dir,
        out_dir=out_dir,
        pairs=("hybrid_n8",),
        eval_csv=eval_csv,
        resume=True,
        verifier=fake,
        video_opener=_CountingHandle,
    )
    assert fake.calls == prev_calls
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 16


def test_question_form_router_cv_leak_free(tmp_path: Path) -> None:
    assert evr.classify_question_form("Where is the door?") == "Where"
    assert evr.classify_question_form("what does it say?") == "What"
    for aux in ("Is", "Are", "Can", "Do", "Does", "Did"):
        assert evr.classify_question_form(f"{aux} there a step?") == "Is/Are/Can/Do/Does/Did"
    assert evr.classify_question_form("How do I swipe?") == "How"
    assert evr.classify_question_form("Which way?") == "Other"

    exp_dir, _video_dir, _router_dir, eval_csv = _build_part1_fixture(tmp_path)
    eval_meta = p41.load_eval_csv(eval_csv)
    runs, _ = p41.load_all_runs(exp_dir, eval_meta, stem="eval_subset")
    keys = p41.align_runs(runs, eval_meta)["common_keys"]

    # Check disjoint complete 5-fold partition.
    forms = [evr.classify_question_form(runs["q_frame_n1"][k]["question"]) for k in keys]
    folds = evr.make_stratified_folds(keys, forms, n_splits=5, seed=42)
    flat = [k for fld in folds for k in fld]
    assert len(flat) == len(keys) and set(flat) == set(keys)

    res_base = evr.evaluate_question_form_router_cv(runs, keys, budget=8, branch="hybrid", n_splits=5, seed=42)
    assert res_base["n_history"] + res_base["n_recent"] == len(keys)
    assert res_base["mean_total_latency_s"] is not None

    # Flipping judge_ok solely inside fold 0 must NOT alter fold 0's learned policy.
    runs_flip = {
        rid: {k: dict(v) for k, v in recs.items()}
        for rid, recs in runs.items()
    }
    for k in folds[0]:
        runs_flip["q_frame_n1"][k]["judge_ok"] = not runs_flip["q_frame_n1"][k]["judge_ok"]
        runs_flip["hybrid_n8"][k]["judge_ok"] = not runs_flip["hybrid_n8"][k]["judge_ok"]
    res_flip = evr.evaluate_question_form_router_cv(runs_flip, keys, budget=8, branch="hybrid", n_splits=5, seed=42)
    assert res_flip["fold_policies"][0] == res_base["fold_policies"][0]


def test_eval_videorouter_cli_figures_and_static_checks(tmp_path: Path) -> None:
    exp_dir, video_dir, router_dir, eval_csv = _build_part1_fixture(tmp_path)
    vr_dir = exp_dir / "videorouter"
    out_dir = tmp_path / "eval_out"
    images_dir = tmp_path / "repo" / "images" / "Part 2.2 - VideoRouter"
    drive_images_dir = tmp_path / "drive" / "images" / "Part 2.2 - VideoRouter"

    class _FakeVerifier:
        model_name = "Qwen/Qwen2.5-VL-7B-Instruct"

        def verify(self, frames, question, q_frame_pred, hist_pred):
            is_hist = question.lower().startswith(("where", "what", "are", "did"))
            return {
                "p1_history": 0.85 if is_hist else 0.15,
                "p2_history": 0.80 if is_hist else 0.20,
                "p_history": 0.825 if is_hist else 0.175,
                "decision": "HISTORY" if is_hist else "RECENT",
                "position_consistent": True,
                "top1_pass1": "B" if is_hist else "A",
                "top1_pass2": "A" if is_hist else "B",
                "top1_prob_pass1": 0.92,
                "top1_prob_pass2": 0.91,
            }, 0.30

    vrr.run_videorouter(
        exp_dir=exp_dir,
        video_dir=video_dir,
        out_dir=vr_dir,
        pairs=vrr.ALLOWED_PAIRS,
        eval_csv=eval_csv,
        verifier=_FakeVerifier(),
    )

    evr.main([
        "--exp_dir", str(exp_dir),
        "--vr_dir", str(vr_dir),
        "--router_dir", str(router_dir),
        "--out_dir", str(out_dir),
        "--eval_csv", str(eval_csv),
        "--images_dir", str(images_dir),
        "--drive_images_dir", str(drive_images_dir),
    ])

    metrics = json.loads((out_dir / "part22_videorouter_metrics.json").read_text(encoding="utf-8"))
    al = metrics["alignment"]
    assert al["n_aligned"] == 16
    assert al["n_unique_video_question"] == 15
    assert len(al["duplicate_video_question"]) == 1
    assert set(metrics["blocks"].keys()) == {"N=8", "N=16"}

    h8 = metrics["blocks"]["N=8"]["videorouter"]["hybrid_n8"]
    assert h8["diagnostics"]["n_skipped_identical"] == 2
    assert h8["diagnostics"]["n_verified"] == 14
    assert h8["diagnostics"]["position_consistency_rate"] == pytest.approx(1.0)
    assert h8["diagnostics"]["compliance_both_rate"] == pytest.approx(1.0)
    # Transparent end-to-end latency: q_frame (0.4) + hist (1.0) + mean verifier (14/16 * 0.30).
    assert h8["latency"]["mean_total_latency_s"] == pytest.approx(0.4 + 1.0 + (14.0 / 16.0) * 0.30)
    assert {"mcnemar_vs_qframe", "mcnemar_vs_uniform", "mcnemar_vs_hist"} <= set(h8.keys())

    # Skipped identical row v_001_1 must remain RECENT even with p_history=0.5.
    assert h8["n_history"] + h8["n_recent"] == 16

    expected_names = {
        "Figure 1a - VideoRouter Sampling Choice on Discriminant Cases (Budget N=8).png",
        "Figure 1b - VideoRouter Sampling Choice on Discriminant Cases (Budget N=16).png",
        "Figure 2 - Overall Accuracy of VideoRouter vs Baselines and Prior Routers (N=8 and N=16).png",
        "Figure 3 - Per-Category EgoBlind Accuracy for VideoRouter (N=8 and N=16).png",
    }
    assert set(evr.FIGURE_FILES.values()) == expected_names
    for fname in expected_names:
        assert "_" not in fname
        src = images_dir / fname
        dst = drive_images_dir / fname
        assert src.is_file() and src.stat().st_size > 10_000
        assert dst.is_file() and dst.stat().st_size == src.stat().st_size

    report = (out_dir / "part22_videorouter_report.md").read_text(encoding="utf-8")
    assert "Iso-Budget Block N=8" in report
    assert "Iso-Budget Block N=16" in report
    assert "QuestionForm CV5" in report

    # Zero underscores in visual labels.
    for mapping in (
        evr.FIGURE_FILES,
        evr.BASELINE_LABELS,
        evr.BRANCH_LABELS,
        evr.METHOD_LABELS_MULTILINE,
        evr.METHOD_LABELS_INLINE,
        evr.CAT_LABELS,
    ):
        for val in mapping.values():
            assert "_" not in val, f"Underscore found in visual label: {val!r}"

    # No Pydantic, no top-level torch/transformers imports.
    for rel in ("my_project/src/videorouter_runner.py", "my_project/src/eval_videorouter.py"):
        src_txt = (_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src_txt)
        assert "pydantic" not in src_txt.lower()
        top_imports = [
            n.names[0].name for n in tree.body if isinstance(n, ast.Import)
        ] + [
            n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module
        ]
        assert not any(m.startswith(("torch", "transformers")) for m in top_imports)

    # Notebook 07 validity check.
    nb = json.loads((_ROOT / "my_project/notebooks/07_part22_videorouter.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    cell1 = "".join(code_cells[0]["source"])
    assert "assert torch.cuda.is_available()" not in cell1
    assert 'shutil.which("nvidia-smi")' in cell1
    cell4 = "".join(code_cells[3]["source"])
    for token in ("Part 2.2 - VideoRouter", "eval_videorouter.py", "part22_videorouter_report.md", *expected_names):
        assert token in cell4
    cell5 = "".join(code_cells[4]["source"])
    for token in ("sweep_videorouter_thresholds", "eval_cv5_threshold", "inspect_question_form_rules"):
        assert token in cell5
    cell6 = "".join(code_cells[5]["source"])
    for token in ("plot_videorouter_threshold_sweeps", "SWEEP_FIGURE_FILES", "Part 2.2 - VideoRouter"):
        assert token in cell6


def test_threshold_sweep_cv5_and_figures(tmp_path: Path) -> None:
    exp_dir, video_dir, router_dir, eval_csv = _build_part1_fixture(tmp_path)
    vr_dir = exp_dir / "videorouter"
    images_dir = tmp_path / "repo" / "images" / "Part 2.2 - VideoRouter"
    drive_images_dir = tmp_path / "drive" / "images" / "Part 2.2 - VideoRouter"

    class _FakeVerifier:
        model_name = "Qwen/Qwen2.5-VL-7B-Instruct"

        def verify(self, frames, question, q_frame_pred, hist_pred):
            p = 0.15 + 0.05 * (sum(ord(c) for c in question) % 15)
            return {
                "p1_history": p,
                "p2_history": p,
                "p_history": p,
                "decision": "HISTORY" if p >= 0.5 else "RECENT",
                "position_consistent": True,
                "top1_pass1": "B" if p >= 0.5 else "A",
                "top1_pass2": "A" if p >= 0.5 else "B",
                "top1_prob_pass1": 0.9,
                "top1_prob_pass2": 0.9,
            }, 0.25

    vrr.run_videorouter(
        exp_dir=exp_dir,
        video_dir=video_dir,
        out_dir=vr_dir,
        pairs=vrr.ALLOWED_PAIRS,
        eval_csv=eval_csv,
        verifier=_FakeVerifier(),
    )

    loaded = evr.load_and_align_videorouter(exp_dir, vr_dir, router_dir=router_dir, eval_csv=eval_csv)
    runs, vr_runs, keys = loaded["runs"], loaded["vr_runs"], loaded["common_keys"]

    # (a) Threshold sweep: 19 points (0.05..0.95) and monotonic non-increasing % History.
    sweep_res = evr.sweep_videorouter_thresholds(runs, vr_runs, keys)
    assert set(sweep_res.keys()) == set(vrr.ALLOWED_PAIRS)
    for pair in vrr.ALLOWED_PAIRS:
        pts = sweep_res[pair]["points"]
        assert len(pts) == 19
        assert pts[0]["threshold"] == pytest.approx(0.05)
        assert pts[-1]["threshold"] == pytest.approx(0.95)
        rates = [p["history_rate"] for p in pts]
        assert all(rates[i] >= rates[i + 1] - 1e-12 for i in range(len(rates) - 1))
        assert sweep_res[pair]["best_posthoc"]["label"] == "post-hoc"

    # (b) Zero-leakage 5-fold CV threshold evaluation.
    cv5_base = evr.eval_cv5_threshold(runs, vr_runs, keys, n_splits=5, seed=42)
    assert set(cv5_base.keys()) == set(vrr.ALLOWED_PAIRS)
    for pair in vrr.ALLOWED_PAIRS:
        c = cv5_base[pair]
        assert len(c["fold_thresholds"]) == 5
        assert 0.0 <= c["global_accuracy"] <= 1.0
        assert 0.0 <= c["discriminant_accuracy"] <= 1.0
        assert {"mcnemar_vs_qframe", "mcnemar_vs_uniform", "mcnemar_vs_hist"} <= set(c.keys())

    folds = evr.make_stratified_folds(keys, [runs["q_frame_n1"][k]["category"] for k in keys], n_splits=5, seed=42)
    runs_flip = {rid: {k: dict(v) for k, v in recs.items()} for rid, recs in runs.items()}
    for k in folds[0]:
        runs_flip["q_frame_n1"][k]["judge_ok"] = not runs_flip["q_frame_n1"][k]["judge_ok"]
        runs_flip["hybrid_n8"][k]["judge_ok"] = not runs_flip["hybrid_n8"][k]["judge_ok"]
    cv5_flip = evr.eval_cv5_threshold(runs_flip, vr_runs, keys, n_splits=5, seed=42)
    assert cv5_flip["hybrid_n8"]["fold_thresholds"][0] == cv5_base["hybrid_n8"]["fold_thresholds"][0]

    # Question-form rules inspection & Markdown formatters.
    rules_res = evr.inspect_question_form_rules(runs, keys, n_splits=5, seed=42)
    assert set(rules_res["hybrid_n8"]["buckets"].keys()) == {"Where", "What", "Yes/No", "How", "Other"}
    assert "5-Fold CV (unbiased)" in evr.format_threshold_summary_md(sweep_res, cv5_base)
    assert "Yes/No" in evr.format_question_form_rules_md(rules_res)

    # (c) Both new clean PNGs exist in repo and Drive dirs with zero underscores.
    expected_sweep_pngs = {
        "Figure 4 - VideoRouter Threshold Sweep on Global Accuracy (N=8 and N=16).png",
        "Figure 5 - VideoRouter Threshold Sweep on Discriminant Cases (N=8 and N=16).png",
    }
    assert set(evr.SWEEP_FIGURE_FILES.values()) == expected_sweep_pngs
    fig_paths = evr.plot_videorouter_threshold_sweeps(
        sweep_res=sweep_res,
        cv5_res=cv5_base,
        images_dir=images_dir,
        drive_images_dir=drive_images_dir,
    )
    assert len(fig_paths) == 2
    for fname in expected_sweep_pngs:
        assert "_" not in fname
        src = images_dir / fname
        dst = drive_images_dir / fname
        assert src.is_file() and src.stat().st_size > 10_000
        assert dst.is_file() and dst.stat().st_size == src.stat().st_size
