"""Local unit tests (0 GPU) for Phase V2.1 Two-Step Anti-Sycophancy Prompting."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import eval_gemini, run_experiment, vlm_runner

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.1 - Two-Step Anti-Sycophancy Prompting"
EVAL_SCRIPT = PHASE_DIR / "scripts" / "evaluate_part_v21_two_step_anti_sycophancy_prompting.py"
NOTEBOOK_PATH = PHASE_DIR / "notebooks" / "Notebook - Part V2.1 Two-Step Anti-Sycophancy Prompting Experiment.ipynb"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("evaluate_part_v21_mod", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_mp4(path: Path, n_frames: int = 20, fps: float = 2.0, size: tuple[int, int] = (48, 36)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            writer.write(np.full((size[1], size[0], 3), min(255, i * 10), dtype=np.uint8))
    finally:
        writer.release()


def _write_synthetic_cache(path: Path, ts: list[float], dim: int = 4) -> None:
    embs = np.zeros((len(ts), dim), dtype=np.float32)
    embs[:, 0] = 1.0
    torch.save({
        "embeddings": torch.tensor(embs, dtype=torch.float16),
        "timestamps": torch.tensor(ts, dtype=torch.float32),
        "t_q_max": float(max(ts)),
        "model": run_experiment.DEFAULT_SIGLIP_MODEL,
    }, path)


def test_syntax_no_pydantic_and_zero_underscores_in_figure_names() -> None:
    mod = _load_eval_module()
    for path in (
        _ROOT / "my_project/src/vlm_runner.py",
        _ROOT / "my_project/src/run_experiment.py",
        _ROOT / "my_project/src/eval_gemini.py",
        EVAL_SCRIPT,
    ):
        src = path.read_text(encoding="utf-8")
        ast.parse(src)
        assert "pydantic" not in src.lower()

    for fname in mod.FIGURE_FILES.values():
        assert "_" not in fname, f"Underscore forbidden in PNG filename: {fname}"
    for lbl in mod.METHOD_LABELS.values():
        assert "_" not in lbl, f"Underscore forbidden in plot method label: {lbl}"
    for lbl in mod.CAT_LABELS.values():
        assert "_" not in lbl, f"Underscore forbidden in plot category label: {lbl}"


def test_prompt_and_max_tokens_defaults() -> None:
    assert "anti_sycophancy_2step" in vlm_runner.PROMPT_MODES
    assert vlm_runner.default_max_new_tokens("blind_aware") == 64
    assert vlm_runner.default_max_new_tokens("anti_sycophancy_2step") == 96

    p = vlm_runner.build_prompt("Is there a crosswalk ahead?", prompt_mode="anti_sycophancy_2step")
    assert "blind person" in p.lower()
    assert "Visual check:" in p
    assert "Answer:" in p
    assert "I don't know" in p
    assert "Is there a crosswalk ahead?" in p
    assert "Chinese" in p


def test_parse_two_step_response_and_refusal_detection() -> None:
    # 1. Clean 2-line output
    clean = vlm_runner.parse_two_step_response(
        "Visual check: A red bus is stopped on the left; the crosswalk is clearly visible.\n"
        "Answer: Yes, the crosswalk is directly ahead."
    )
    assert clean["format_ok"] is True
    assert clean["visual_check"].startswith("A red bus")
    assert clean["prediction"] == "Yes, the crosswalk is directly ahead."
    assert clean["is_refusal"] is False

    # 2. Markdown-bolded labels with honest refusal
    md = vlm_runner.parse_two_step_response(
        "**Visual check:** The sign text is severely blurred.\n"
        "**Answer:** I don't know."
    )
    assert md["format_ok"] is True
    assert md["prediction"] == "I don't know."
    assert md["is_refusal"] is True
    assert vlm_runner.is_i_dont_know(md["prediction"]) is True

    # 3. Answer-only fallback (missing Visual check:)
    ans_only = vlm_runner.parse_two_step_response("Answer: Turn left at the door.")
    assert ans_only["format_ok"] is False
    assert ans_only["visual_check"] == ""
    assert ans_only["prediction"] == "Turn left at the door."

    # 4. Truncated Visual check-only fallback (96-token cutoff)
    vc_only = vlm_runner.parse_two_step_response("Visual check: Only a blurry wall is visible.")
    assert vc_only["format_ok"] is False
    assert vc_only["visual_check"] == "Only a blurry wall is visible."
    assert vc_only["prediction"] == "Only a blurry wall is visible."

    # 5. Free-form fallback & empty
    free = vlm_runner.parse_two_step_response("Go straight ahead.")
    assert free["format_ok"] is False
    assert free["prediction"] == "Go straight ahead."
    empty = vlm_runner.parse_two_step_response("   ")
    assert empty["format_ok"] is False
    assert empty["prediction"] == ""

    # 6. Stray preamble fails format_ok
    preamble = vlm_runner.parse_two_step_response(
        "Sure! Here is my response:\nVisual check: Clear path.\nAnswer: Walk straight."
    )
    assert preamble["format_ok"] is False
    assert preamble["prediction"] == "Walk straight."

    # 7. Refusal detection must NOT falsely trigger on negative factual answers.
    assert vlm_runner.is_refusal_answer("No, I cannot see any cars approaching.") is False
    assert vlm_runner.is_refusal_answer("No obstacles are visible ahead.") is False
    assert vlm_runner.is_refusal_answer("I can't tell which platform it is from this angle.") is True
    assert vlm_runner.is_refusal_answer("There is insufficient visual information to answer.") is True
    assert vlm_runner.is_refusal_answer("Unknown.") is True


def test_run_experiment_2step_timing_resume_and_judge_stripping(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    video_dir.mkdir()
    cache_dir.mkdir()
    _write_synthetic_mp4(video_dir / "00953.mp4", n_frames=20, fps=2.0)
    _write_synthetic_cache(cache_dir / "953.pt", [i * 0.5 for i in range(20)])

    csv_path = tmp_path / "mini.csv"
    pd.DataFrame([
        {"question_id": "q1", "video_name": "953", "question": "Where is the exit?", "answer0": "Left", "type": "navigation", "start-time/s": 6.0},
        {"question_id": "q2", "video_name": "953", "question": "What does the sign say?", "answer0": "I don't know", "type": "information reading", "start-time/s": 8.0},
    ]).to_csv(csv_path, index=False)

    # CLI --resume flag accepted and --max_new_tokens defaults to None (resolved per prompt_mode).
    args = run_experiment.build_parser().parse_args([
        "--out_jsonl", "x.jsonl", "--strategy", "hybrid", "--prompt_mode", "anti_sycophancy_2step", "--resume",
    ])
    assert args.resume is True and args.max_new_tokens is None

    class MockTwoStepRunner:
        def __init__(self) -> None:
            self.seen_max_tokens: list[int] = []
            self.last_timing: dict[str, float | int | None] | None = None

        def generate(self, frames, question: str, prompt_mode: str = "blind_aware", max_new_tokens: int = 64) -> tuple[str, float]:
            self.seen_max_tokens.append(max_new_tokens)
            self.last_timing = {"latency_s": 0.9, "ttft_s": 0.3, "decode_s": 0.6, "n_gen_tokens": 24}
            if "exit" in question:
                return "Visual check: Green exit sign on the left wall.\nAnswer: Turn left.", 0.9
            return "Visual check: Sign is too blurry to read.\nAnswer: I don't know.", 0.9

    runner = MockTwoStepRunner()
    out_jsonl = tmp_path / "two_step.jsonl"
    stats = run_experiment.run_experiment(
        csv_path=csv_path,
        video_dir=video_dir,
        cache_dir=cache_dir,
        out_jsonl=out_jsonl,
        strategy="hybrid",
        n_frames=4,
        k1=2,
        k2=2,
        prompt_mode="anti_sycophancy_2step",
        resume=True,
        runner=runner,
        text_encoder=lambda qs: {q: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for q in qs},
    )
    assert stats["processed"] == 2 and stats["errors"] == 0
    assert runner.seen_max_tokens == [96, 96]

    recs = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert recs[0]["prediction"] == "Turn left."
    assert recs[0]["pred"] == "Turn left."
    assert recs[0]["visual_check"] == "Green exit sign on the left wall."
    assert recs[0]["raw_prediction"].startswith("Visual check:")
    assert recs[0]["format_ok"] is True
    assert recs[0]["is_refusal"] is False
    assert recs[0]["ttft_s"] == pytest.approx(0.3)
    assert recs[0]["decode_s"] == pytest.approx(0.6)
    assert recs[0]["n_gen_tokens"] == 24
    assert recs[1]["is_refusal"] is True

    # Judge prompt neutrality: Visual check: must NEVER appear even on a corrupted unparsed record.
    dry = eval_gemini.run_judge(out_jsonl, tmp_path / "j.jsonl", gt_csv=csv_path, dry_run=True)
    assert "Visual check:" not in dry["sample_prompt"]
    assert "Predicted Answer: Turn left." in dry["sample_prompt"]

    corrupted = tmp_path / "corrupted.jsonl"
    corrupted.write_text(json.dumps({
        "question_id": "q1",
        "question": "Where is the exit?",
        "gt_answers": ["Left"],
        "prompt_mode": "anti_sycophancy_2step",
        "pred": "Visual check: Long reasoning trace.\nAnswer: Turn left.",
    }) + "\n", encoding="utf-8")
    dry_corr = eval_gemini.run_judge(corrupted, tmp_path / "jc.jsonl", dry_run=True)
    assert "Visual check:" not in dry_corr["sample_prompt"]
    assert "Long reasoning trace" not in dry_corr["sample_prompt"]
    assert "Predicted Answer: Turn left." in dry_corr["sample_prompt"]

    # Subprocess CLI invocation of eval_gemini.py must also resolve my_project.src.vlm_runner cleanly.
    import subprocess
    proc = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "my_project/src/eval_gemini.py"),
            "judge",
            "--pred_jsonl", str(out_jsonl),
            "--out_jsonl", str(tmp_path / "j_cli.jsonl"),
            "--gt_csv", str(csv_path),
            "--dry_run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Visual check:" not in proc.stdout
    assert "Predicted Answer: Turn left." in proc.stdout


def _build_eval_fixture(tmp_path: Path):
    """Build 20 aligned questions incl. 2 duplicate (vid, q) pairs at distinct t_q and 4 common failures."""
    eval_csv = tmp_path / "eval_subset.csv"
    base_dir = tmp_path / "baseline"
    v21_dir = tmp_path / "v21"
    smoke_dir = tmp_path / "smoke"
    for d in (base_dir, v21_dir, smoke_dir):
        d.mkdir(parents=True)

    rows = [
        ("v_01_1", "1", "navigation", 5.0, "Where is the exit?", "Right."),
        ("v_01_2", "1", "navigation", 9.0, "Where is the exit?", "Ahead."),  # dup pair 1
        ("v_02_1", "2", "navigation", 6.0, "Which way to the stairs?", "Left."),
        ("v_02_2", "2", "navigation", 10.0, "Which way to the stairs?", "Straight."),  # dup pair 2
        ("v_03_1", "3", "navigation", 7.0, "Where is the elevator?", "Right."),
        ("v_04_1", "4", "navigation", 4.0, "Where is the bench?", "Left."),
        ("v_05_1", "5", "navigation", 5.5, "How do I reach the gate?", "Go straight."),
        ("v_06_1", "6", "navigation", 8.0, "Which side is the curb?", "Right."),
        ("v_07_1", "7", "safety warnings", 5.0, "Is it safe to cross?", "No."),
        ("v_08_1", "8", "safety warnings", 6.0, "Are there obstacles ahead?", "Yes."),
        ("v_09_1", "9", "safety warnings", 7.0, "Can I walk straight?", "Yes."),
        ("v_10_1", "10", "safety warnings", 4.5, "Is a bike approaching?", "Yes."),
        ("v_11_1", "11", "safety warnings", 8.5, "Is there a step down?", "Yes."),
        ("v_12_1", "12", "safety warnings", 6.5, "Are cars coming?", "No."),
        ("v_13_1", "13", "information reading", 5.0, "What does this sign say?", "I don't know."),
        ("v_14_1", "14", "information reading", 6.0, "What is the price?", "5 dollars."),
        ("v_15_1", "15", "information reading", 7.5, "What floor is shown?", "3."),
        ("v_16_1", "16", "other resources", 5.0, "Where is a trash can?", "Right."),
        ("v_17_1", "17", "tool use", 6.0, "How do I open this door?", "Push."),
        ("v_18_1", "18", "social communication", 7.0, "Is he waving at me?", "No."),
    ]
    with eval_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "video_name", "question", "answer0", "answer1", "answer2", "answer3", "type", "start-time/s"])
        for qid, vid, cat, tq, q, ans in rows:
            w.writerow([qid, vid, q, ans, "", "", "", cat, tq])

    # Common failures in baseline (both q_frame and hybrid wrong): v_03_1, v_04_1, v_13_1, v_15_1
    b_qf_ok = {"v_01_1", "v_02_1", "v_05_1", "v_07_1", "v_08_1", "v_09_1", "v_10_1", "v_12_1", "v_14_1", "v_16_1", "v_17_1"}
    b_hy_ok = {"v_01_1", "v_01_2", "v_02_2", "v_06_1", "v_07_1", "v_08_1", "v_10_1", "v_11_1", "v_12_1", "v_14_1", "v_18_1"}
    b_uni_ok = {"v_01_1", "v_02_1", "v_07_1", "v_08_1", "v_09_1", "v_12_1", "v_14_1", "v_16_1", "v_17_1", "v_18_1"}
    # Two-step rescues v_03_1 (both), v_13_1 (both), v_04_1 (hybrid only); breaks v_10_1 (q_frame via refusal).
    v_qf_ok = (b_qf_ok - {"v_10_1"}) | {"v_03_1", "v_13_1"}
    v_hy_ok = b_hy_ok | {"v_03_1", "v_04_1", "v_13_1"}

    def _dump(directory: Path, prefix: str, ok_set: set[str], strat: str, nf: int, two_step: bool) -> None:
        raw_p = directory / f"{prefix}.jsonl"
        eval_p = directory / f"{prefix}_eval.jsonl"
        with raw_p.open("w", encoding="utf-8") as fr, eval_p.open("w", encoding="utf-8") as fe:
            for qid, vid, cat, tq, q, ans in rows:
                ok = qid in ok_set
                is_ref = two_step and qid in {"v_13_1", "v_10_1"}
                pred = "I don't know." if is_ref else (ans if ok else "Wrong guess.")
                rec_raw = {
                    "question_id": qid,
                    "video_id": vid,
                    "category": cat,
                    "question": q,
                    "t_q": tq,
                    "gt_answers": [ans],
                    "prediction": pred,
                    "pred": pred,
                    "strategy": strat,
                    "n_frames": nf,
                    "latency_s": (0.8 if nf == 1 else 1.4) + (0.2 if two_step else 0.0),
                    "prompt_mode": "anti_sycophancy_2step" if two_step else "blind_aware",
                }
                if two_step:
                    rec_raw.update({
                        "raw_prediction": f"Visual check: Scene checked.\nAnswer: {pred}",
                        "visual_check": "Scene checked.",
                        "format_ok": qid != "v_18_1",
                        "is_refusal": is_ref,
                        "ttft_s": 0.3 if nf == 1 else 0.7,
                        "decode_s": 0.7 if nf == 1 else 0.9,
                        "n_gen_tokens": 22,
                    })
                fr.write(json.dumps(rec_raw) + "\n")
                fe.write(json.dumps({
                    "question_id": qid,
                    "video_id": vid,
                    "category": cat,
                    "question": q,
                    "t_q": tq,
                    "answer0": ans,
                    "pred": pred,
                    "judge_pred": "yes" if ok else "no",
                    "judge_score": 5 if ok else 0,
                    "strategy": strat,
                }) + "\n")

    _dump(base_dir, "eval_subset_q_frame_n1", b_qf_ok, "q_frame", 1, False)
    _dump(base_dir, "eval_subset_hybrid_n8", b_hy_ok, "hybrid", 8, False)
    _dump(base_dir, "eval_subset_uniform_n8", b_uni_ok, "uniform", 8, False)
    _dump(v21_dir, "eval_subset_q_frame_n1_anti_sycophancy_2step", v_qf_ok, "q_frame", 1, True)
    _dump(v21_dir, "eval_subset_hybrid_n8_anti_sycophancy_2step", v_hy_ok, "hybrid", 8, True)
    return eval_csv, base_dir, v21_dir, smoke_dir


def test_end_to_end_smoke_eval_mirror_and_iteration_label(tmp_path: Path) -> None:
    mod = _load_eval_module()
    eval_csv, base_dir, v21_dir, smoke_dir = _build_eval_fixture(tmp_path)

    # 1. Smoke CSV builder (15 mixed rows)
    smoke_csv = smoke_dir / "smoke_15.csv"
    mod.build_smoke_subset_csv(eval_csv, base_dir, smoke_csv, n=15)
    with smoke_csv.open("r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
    assert len(s_rows) == 15
    assert "v_13_1" in {r["question_id"] for r in s_rows}  # GT-refusal common failure prioritized

    # 2. Smoke report generation
    for src_name, dst_name in (
        ("eval_subset_q_frame_n1_anti_sycophancy_2step.jsonl", "smoke_q_frame_n1_anti_sycophancy_2step.jsonl"),
        ("eval_subset_hybrid_n8_anti_sycophancy_2step.jsonl", "smoke_hybrid_n8_anti_sycophancy_2step.jsonl"),
    ):
        (smoke_dir / dst_name).write_text((v21_dir / src_name).read_text(encoding="utf-8"), encoding="utf-8")
    out_dir = tmp_path / "phase_outputs"
    img_dir = tmp_path / "phase_images"
    data_dir = tmp_path / "phase_data"
    drive_dir = tmp_path / "drive_mirror"

    smoke_res = mod.generate_smoke_report(
        smoke_dir, eval_csv, base_dir, out_dir / mod.OUTPUT_FILES["smoke_report"], drive_dir=drive_dir
    )
    assert smoke_res["gate_pass"] is True
    assert (drive_dir / "outputs" / mod.OUTPUT_FILES["smoke_report"]).is_file()

    # 3. Full evaluation + Drive mirroring
    res = mod.run_evaluation(
        baseline_exp_dir=base_dir,
        v21_dir=v21_dir,
        eval_csv=eval_csv,
        outputs_dir=out_dir,
        images_dir=img_dir,
        data_dir=data_dir,
        drive_dir=drive_dir,
    )
    m = res["metrics"]
    assert m["alignment"]["n_aligned"] == 20
    assert m["alignment"]["n_unique_video_question"] == 18
    assert len(m["alignment"]["duplicate_video_question"]) == 2
    cf = m["common_failures"]
    assert cf["n_common_failures"] == 4
    assert cf["rescued_qframe"] == 2
    assert cf["rescued_hybrid"] == 3
    assert cf["rescued_either"] == 3
    assert cf["rescued_both"] == 2
    assert cf["still_failed_both"] == 1
    assert cf["broken_qframe_total"] == 1
    assert cf["broken_qframe_due_to_refusal"] == 1

    # QuestionForm CV5 replayed cleanly on both prompt variants.
    assert m["baseline"]["qform_cv5_hybrid_n8"]["n_splits"] == 5
    assert m["twostep"]["qform_cv5_hybrid_n8"]["n_splits"] == 5

    # All expected files created locally and mirrored to Drive.
    for fname in mod.DATA_FILES.values():
        assert (data_dir / fname).is_file()
        assert (drive_dir / "data" / fname).is_file()
    for fname in (mod.OUTPUT_FILES["critic_report"], mod.OUTPUT_FILES["qualitative_md"]):
        assert (out_dir / fname).is_file()
        assert (drive_dir / "outputs" / fname).is_file()
    for fname in mod.FIGURE_FILES.values():
        assert "_" not in fname
        assert (img_dir / fname).is_file()
        assert (img_dir / fname).stat().st_size > 10_000
        assert (drive_dir / "images" / fname).is_file()

    # 4. Iteration 2 label keeps artifacts separated without overwriting Iteration 1.
    res2 = mod.run_evaluation(
        baseline_exp_dir=base_dir,
        v21_dir=v21_dir,
        eval_csv=eval_csv,
        outputs_dir=out_dir,
        images_dir=img_dir,
        data_dir=data_dir,
        drive_dir=drive_dir,
        iteration_label="Iteration 2",
    )
    assert "(Iteration 2)" in Path(res2["output_files"][0]).name
    assert "(Iteration 2)" in Path(res2["data_files"][0]).name
    assert "_" not in Path(res2["image_files"][0]).name
    assert (out_dir / mod.OUTPUT_FILES["critic_report"]).is_file()


def test_notebook_valid_json_and_required_tokens() -> None:
    assert NOTEBOOK_PATH.is_file()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for c in code_cells:
        ast.parse("".join(c["source"]))
    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    for tok in (
        "drive.mount",
        "egoblind-mva",
        "adaptive-sampling",
        "anti_sycophancy_2step",
        "MAX_NEW_TOKENS = 96",
        "Visual check:",
        "gemini-3.8-flash",
        "Phase V2.1 - Two-Step Anti-Sycophancy Prompting",
        "evaluate_part_v21_two_step_anti_sycophancy_prompting.py",
        "--resume",
    ):
        assert tok in all_code, f"Missing notebook token: {tok!r}"
