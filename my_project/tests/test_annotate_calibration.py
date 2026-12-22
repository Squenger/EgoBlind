"""Unit tests for Phase 2.1 blind human calibration tool (0 network, 0 external deps)."""

from collections import Counter
import json
import math
from pathlib import Path
import sys
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import annotate_calibration as cal
from my_project.src.eval_gemini import CATEGORIES


def _write_fake_run(path: Path, strategy: str, n_questions: int = 120, yes_mod: int = 2, offset: int = 0) -> None:
    """Create a synthetic judged JSONL mirroring eval_gemini.py output schema."""
    # Realistic uneven EgoBlind category proportions across 6 categories.
    cat_pattern = [
        CATEGORIES[0], CATEGORIES[0], CATEGORIES[0],  # information reading (3/12)
        CATEGORIES[1], CATEGORIES[1],                 # safety warnings (2/12)
        CATEGORIES[2], CATEGORIES[2], CATEGORIES[2],  # navigation (3/12)
        CATEGORIES[3], CATEGORIES[3],                 # other resources (2/12)
        CATEGORIES[4],                                # tool use (1/12)
        CATEGORIES[5],                                # social communication (1/12)
    ]
    with path.open("w", encoding="utf-8") as f:
        for i in range(n_questions):
            vid = f"v_{i // 2:05d}"
            qid = f"{vid}_{i % 2 + 1}"
            is_yes = ((i + offset) % yes_mod) == 0
            rec = {
                "question_id": qid,
                "category": cat_pattern[i % len(cat_pattern)],
                "question": f"Sample question {i}?",
                "answer0": f"Reference answer A{i}",
                "answer1": f"Reference answer B{i}",
                "answer2": "N/A",
                "answer3": "N/A",
                "pred": f"{strategy} prediction for {i}",
                "judge_pred": "yes" if is_yes else "no",
                "judge_score": 4 if is_yes else 1,
                "strategy": strategy,
            }
            f.write(json.dumps(rec) + "\n")


def test_strict_blind_and_balanced_deduplicated_sample(tmp_path: Path) -> None:
    """50 drawn items are strictly blind, deduplicated across runs, ~17/17/16, ~25/25 yes/no, and stratified."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    # All 3 runs share the exact same 120 (video_id, question) pairs, matching real eval_subset runs.
    files = [
        in_dir / "eval_subset_uniform_n8_eval.jsonl",
        in_dir / "eval_subset_hybrid_n8_eval.jsonl",
        in_dir / "eval_subset_topk_spaced_n16_eval.jsonl",
    ]
    _write_fake_run(files[0], "uniform", n_questions=120, yes_mod=2, offset=0)
    _write_fake_run(files[1], "hybrid", n_questions=120, yes_mod=2, offset=1)
    _write_fake_run(files[2], "topk_spaced", n_questions=120, yes_mod=3, offset=0)

    resolved = cal.resolve_input_files(in_dir)
    assert len(resolved) == 3

    blind, key_map = cal.prepare_calibration_sample(resolved, out_dir, n=50, seed=42)
    assert len(blind) == 50
    assert len(key_map) == 50

    # 1. Strict blind check on persisted JSON file.
    blind_disk = json.loads((out_dir / "calibration_blind.json").read_text(encoding="utf-8"))
    key_disk = json.loads((out_dir / "calibration_key.json").read_text(encoding="utf-8"))
    forbidden = {"gemini_pred", "gemini_score", "judge_pred", "judge_score", "strategy", "n_frames", "source_file", "video_id"}
    for item in blind_disk:
        assert tuple(item.keys()) == cal.BLIND_FIELDS
        assert not (set(item.keys()) & forbidden)
        assert item["gt_answers"] == [a for a in item["gt_answers"] if a != "N/A"]
        assert item["item_id"] in key_disk

    # Key contains expected metadata including inferred n_frames from filename.
    expected_key_fields = {"source_file", "strategy", "n_frames", "video_id", "gemini_pred", "gemini_score"}
    for meta in key_disk.values():
        assert set(meta.keys()) == expected_key_fields
        assert meta["n_frames"] in {8, 16}

    # 2. Strict deduplication on (video_id, question) across runs.
    pairs = [(key_disk[it["item_id"]]["video_id"], it["question"]) for it in blind_disk]
    assert len(set(pairs)) == 50

    # 3. Equal run split (~17 / 17 / 16) and balanced yes/no (~25 / 25).
    run_counts = Counter(meta["source_file"] for meta in key_disk.values())
    assert sorted(run_counts.values()) == [16, 17, 17]

    pred_counts = Counter(meta["gemini_pred"] for meta in key_disk.values())
    assert pred_counts["yes"] == 25 and pred_counts["no"] == 25

    # 4. Proportional category stratification (exact for our 12-cycle synthetic pool).
    cat_counts = Counter(it["category"] for it in blind_disk)
    assert set(cat_counts.keys()) == set(CATEGORIES)
    assert cat_counts["information reading"] >= cat_counts["tool use"]


def test_cohen_kappa_and_report_metrics_on_toy_cases(tmp_path: Path) -> None:
    """Verify exact Cohen's Kappa, FP/FN rates, and Markdown/JSON report export on known cases."""
    # Perfect agreement -> kappa = 1.0
    r_perf = cal.compute_cohen_kappa(["yes", "yes", "no", "no"], ["yes", "yes", "no", "no"])
    assert math.isclose(r_perf["agreement"], 1.0)
    assert math.isclose(r_perf["kappa"], 1.0)

    # Chance-level agreement -> p_o = 0.5, p_e = 0.5 -> kappa = 0.0
    r_chance = cal.compute_cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"])
    assert math.isclose(r_chance["agreement"], 0.5)
    assert math.isclose(r_chance["kappa"], 0.0, abs_tol=1e-12)

    # Known 2x2 table: yy=20, yn=5 (FN), ny=10 (FP), nn=15 -> N=50
    # p_o = 35/50 = 0.70; p_h_yes = 25/50 = 0.50; p_g_yes = 30/50 = 0.60
    # p_e = 0.5*0.6 + 0.5*0.4 = 0.50 -> kappa = (0.70 - 0.50) / 0.50 = 0.40
    # Gemini FPR = 10 / (10 + 15) = 0.40; Gemini FNR = 5 / (20 + 5) = 0.20
    pairs = ([("yes", "yes")] * 20) + ([("yes", "no")] * 5) + ([("no", "yes")] * 10) + ([("no", "no")] * 15)
    blind = []
    key_map = {}
    annotations = {}
    for i, (h, g) in enumerate(pairs, start=1):
        iid = f"cal_{i:03d}"
        cat = "navigation" if i <= 25 else "safety warnings"
        strat = "uniform" if i <= 25 else "hybrid"
        blind.append({"item_id": iid, "category": cat, "question": f"Q{i}", "gt_answers": ["A"], "prediction": "P"})
        key_map[iid] = {
            "source_file": f"eval_subset_{strat}_n8_eval.jsonl",
            "strategy": strat,
            "n_frames": 8,
            "video_id": f"v_{i:05d}",
            "gemini_pred": g,
            "gemini_score": 4 if g == "yes" else 1,
        }
        annotations[iid] = h

    out_dir = tmp_path / "cal_out"
    out_dir.mkdir()
    (out_dir / "calibration_blind.json").write_text(json.dumps(blind), encoding="utf-8")
    (out_dir / "calibration_key.json").write_text(json.dumps(key_map), encoding="utf-8")
    (out_dir / "human_annotations.json").write_text(json.dumps(annotations), encoding="utf-8")

    report = cal.export_calibration_report(out_dir)
    g = report["global"]
    assert g["n"] == 50
    assert math.isclose(g["agreement"], 0.70, abs_tol=1e-12)
    assert math.isclose(g["kappa"], 0.40, abs_tol=1e-12)
    assert g["gemini_fp_count"] == 10 and math.isclose(g["gemini_fp_rate"], 0.40, abs_tol=1e-12)
    assert g["gemini_fn_count"] == 5 and math.isclose(g["gemini_fn_rate"], 0.20, abs_tol=1e-12)
    assert set(report["by_category"].keys()) == {"safety warnings", "navigation"}
    assert set(report["by_strategy"].keys()) == {"hybrid", "uniform"}

    md_path = out_dir / "calibration_report.md"
    json_path = out_dir / "calibration_report.json"
    assert md_path.is_file() and json_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "0.400" in md_text and "70.0%" in md_text


def test_incremental_atomic_save_and_resume(tmp_path: Path) -> None:
    """Annotations persist atomically after each answer, resume at first gap, and allow edits."""
    ann_path = tmp_path / "human_annotations.json"
    blind = [
        {"item_id": f"cal_{i:03d}", "category": "navigation", "question": f"Q{i}", "gt_answers": ["A"], "prediction": "P"}
        for i in range(1, 5)
    ]

    assert cal.load_annotations(ann_path) == {}
    assert cal.first_unannotated_index(blind, {}) == 0

    cal.save_annotation(ann_path, "cal_001", "yes")
    cal.save_annotation(ann_path, "cal_002", "NO")
    reloaded = cal.load_annotations(ann_path)
    assert reloaded == {"cal_001": "yes", "cal_002": "no"}
    assert cal.first_unannotated_index(blind, reloaded) == 2

    # Backspace / undo edit overwrites previous answer atomically.
    cal.save_annotation(ann_path, "cal_002", "yes")
    reloaded = cal.load_annotations(ann_path)
    assert reloaded["cal_002"] == "yes"
    assert cal.first_unannotated_index(blind, reloaded) == 2

    # Completing remaining items moves resume index to len(blind).
    cal.save_annotation(ann_path, "cal_003", "no")
    cal.save_annotation(ann_path, "cal_004", "yes")
    assert cal.first_unannotated_index(blind, cal.load_annotations(ann_path)) == 4

    with pytest.raises(ValueError):
        cal.save_annotation(ann_path, "cal_001", "maybe")
