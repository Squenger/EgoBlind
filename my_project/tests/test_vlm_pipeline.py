"""Local unit tests for VLM runner, experiment orchestrator, and Colab notebook (0 GPU, 0 downloads)."""

import ast
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import eval_gemini, run_experiment, vlm_runner

REQUIRED_JSONL_KEYS = {
    "question_id",
    "video_id",
    "category",
    "question",
    "t_q",
    "gt_answers",
    "prediction",
    "strategy",
    "n_frames",
    "selected_timestamps",
    "entropy",
    "margin",
    "used_fallback",
    "latency_s",
    "prompt_mode",
    "max_pixels",
}


def _write_synthetic_mp4(path: Path, n_frames: int = 20, fps: float = 2.0, size: tuple[int, int] = (64, 48)) -> None:
    """Create a tiny synthetic MP4 where frame `i` has distinct red intensity `min(255, i * 12)`."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), f"Failed to create synthetic video at {path}"
    try:
        for i in range(n_frames):
            bgr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            bgr[:, :, 2] = min(255, i * 12)  # Red channel encodes frame index.
            writer.write(bgr)
    finally:
        writer.release()


def _write_synthetic_cache(path: Path, embs: np.ndarray, timestamps: list[float], t_q_max: float) -> None:
    payload = {
        "embeddings": torch.tensor(embs, dtype=torch.float16),
        "timestamps": torch.tensor(timestamps, dtype=torch.float32),
        "t_q_max": float(t_q_max),
        "model": run_experiment.DEFAULT_SIGLIP_MODEL,
    }
    torch.save(payload, path)


def test_syntax_imports_and_no_pydantic() -> None:
    """Verify valid Python syntax, clean module imports, and strict Ponytail no-Pydantic rule."""
    for rel in ("my_project/src/vlm_runner.py", "my_project/src/run_experiment.py", "my_project/src/plot_results.py"):
        src = (_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)
        assert "pydantic" not in src.lower()

    assert hasattr(vlm_runner, "decode_frames_at_timestamps")
    assert hasattr(vlm_runner, "QwenVLRunner")
    assert hasattr(run_experiment, "run_experiment")
    assert hasattr(run_experiment, "build_parser")
    parser = run_experiment.build_parser()
    args = parser.parse_args(["--out_jsonl", "out.jsonl", "--strategy", "topk_spaced"])
    assert args.strategy == "topk_spaced"
    assert args.tau == pytest.approx(0.01)
    assert args.margin_thresh == pytest.approx(0.0216)


def test_notebook_valid_json_and_structure() -> None:
    """Verify 04_run_vlm_experiments.ipynb is valid nbformat 4 JSON with all 8 required code cells."""
    nb_path = _ROOT / "my_project/notebooks/04_run_vlm_experiments.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8

    for cell in code_cells:
        ast.parse("".join(cell["source"]))

    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        'drive.mount("/content/drive")',
        "authenticate_user",
        "egoblind-mva",
        "nvidia-smi",
        "vram_gb >= 20.0",
        '"git", "pull", "--ff-only"',
        "adaptive-sampling",
        "qwen-vl-utils",
        "decord",
        "debug_20.csv",
        "--limit",
        "eval_subset.csv",
        "topk_spaced",
        "0.0216",
        "EgoBlind_data/experiments",
        "empty_cache",
        "runtime.unassign",
        "eval_gemini.py",
        "gemini-3.8-flash",
        "calibrate_export",
        "plot_results.py",
    ):
        assert token in all_code, f"Missing expected notebook content: {token!r}"


def test_blind_aware_prompt_and_validation() -> None:
    """Verify official EgoBlind Table 12 blind-aware prompt wording and error handling."""
    prompt = vlm_runner.build_prompt("Where is the door?", prompt_mode="blind_aware")
    assert "Your task is to answer the blind person's question which was posed in the last frame of the video." in prompt
    assert "Where is the door?" in prompt

    with pytest.raises(ValueError, match="Unknown prompt_mode"):
        vlm_runner.build_prompt("Test?", prompt_mode="invalid_mode")


def test_decode_frames_causality_order_and_real_video(tmp_path: Path) -> None:
    """Verify strict causality & chronological order guardrails and exact N-frame RGB decoding."""
    vid = tmp_path / "00953.mp4"
    _write_synthetic_mp4(vid, n_frames=20, fps=2.0)  # 0.0s .. 9.5s at 0.5s steps

    # 1) Future timestamp > t_q must fail BEFORE decoding.
    with pytest.raises(AssertionError, match="Causality violation"):
        vlm_runner.decode_frames_at_timestamps(vid, [0.5, 5.5], t_q=5.0)

    # 2) Duplicate or non-increasing timestamps must fail BEFORE decoding.
    with pytest.raises(AssertionError, match="strictly increasing"):
        vlm_runner.decode_frames_at_timestamps(vid, [1.0, 1.0, 2.0], t_q=5.0)
    with pytest.raises(AssertionError, match="strictly increasing"):
        vlm_runner.decode_frames_at_timestamps(vid, [2.0, 1.0], t_q=5.0)

    # 3) Empty timestamps must raise ValueError.
    with pytest.raises(ValueError, match="non-empty"):
        vlm_runner.decode_frames_at_timestamps(vid, [], t_q=5.0)

    # 4) Valid causal decoding returns exactly N RGB PIL Images in chronological order.
    frames = vlm_runner.decode_frames_at_timestamps(vid, [0.5, 2.5, 4.5], t_q=5.0)
    assert len(frames) == 3
    assert all(isinstance(im, Image.Image) and im.mode == "RGB" for im in frames)
    # Red channel increases monotonically with frame index (accounting for mild MP4 compression).
    red_means = [float(np.asarray(im)[:, :, 0].mean()) for im in frames]
    assert red_means[0] < red_means[1] < red_means[2]


def test_run_experiment_dry_run_cli_and_resume(tmp_path: Path) -> None:
    """Verify CLI --dry_run JSONL schema, auto-resume without duplicates, and eval_gemini compatibility."""
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    video_dir.mkdir()
    cache_dir.mkdir()

    _write_synthetic_mp4(video_dir / "00953.mp4", n_frames=20, fps=2.0)
    _write_synthetic_mp4(video_dir / "01100.mp4", n_frames=20, fps=2.0)

    ts = [i * 0.5 for i in range(20)]
    embs = np.zeros((20, 4), dtype=np.float32)
    embs[:, 0] = 1.0
    _write_synthetic_cache(cache_dir / "953.pt", embs, ts, t_q_max=9.5)
    _write_synthetic_cache(cache_dir / "1100.pt", embs, ts, t_q_max=9.5)

    csv_path = tmp_path / "mini.csv"
    pd.DataFrame([
        {"question_id": "q1", "video_name": "953", "question": "Where is the fridge?", "answer0": "Left", "answer1": "On your left", "answer2": "", "answer3": "", "type": "other resources", "start-time/s": 5.0},
        {"question_id": "q2", "video_name": "953", "question": "How to open?", "answer0": "Pull", "answer1": "", "answer2": "", "answer3": "", "type": "tool use", "start-time/s": 8.0},
        {"question_id": "q3", "video_name": "1100", "question": "Any obstacles?", "answer0": "No", "answer1": "", "answer2": "", "answer3": "", "type": "safety warnings", "start-time/s": 6.0},
        {"question_id": "q4", "video_name": "1100", "question": "Which way?", "answer0": "Straight", "answer1": "", "answer2": "", "answer3": "", "type": "Information reading.", "start-time/s": 9.0},
    ]).to_csv(csv_path, index=False)

    out_jsonl = tmp_path / "out" / "uniform_dry.jsonl"

    # Pass 1: CLI --dry_run with --limit 2 writes exactly 2 lines.
    run_experiment.main([
        "--csv", str(csv_path),
        "--video_dir", str(video_dir),
        "--cache_dir", str(cache_dir),
        "--out_jsonl", str(out_jsonl),
        "--strategy", "uniform",
        "--n_frames", "4",
        "--limit", "2",
        "--dry_run",
    ])
    lines1 = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["question_id"] for r in lines1] == ["q1", "q2"]

    # Pass 2: Full CSV run resumes automatically -> skips q1/q2, appends only q3/q4 (no duplicates).
    run_experiment.main([
        "--csv", str(csv_path),
        "--video_dir", str(video_dir),
        "--cache_dir", str(cache_dir),
        "--out_jsonl", str(out_jsonl),
        "--strategy", "uniform",
        "--n_frames", "4",
        "--dry_run",
    ])
    lines2 = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["question_id"] for r in lines2] == ["q1", "q2", "q3", "q4"]

    for rec in lines2:
        assert REQUIRED_JSONL_KEYS <= set(rec.keys())
        assert rec["pred"] == rec["prediction"]
        assert rec["strategy"] == "uniform"
        assert rec["n_frames"] == 4
        assert rec["prompt_mode"] == "blind_aware"
        assert rec["max_pixels"] == vlm_runner.DEFAULT_MAX_PIXELS
        ts_sel = rec["selected_timestamps"]
        assert len(ts_sel) == 4
        assert max(ts_sel) <= rec["t_q"] + vlm_runner.CAUSAL_EPS
        assert all(ts_sel[i] < ts_sel[i + 1] for i in range(len(ts_sel) - 1))

    assert lines2[0]["gt_answers"] == ["Left", "On your left"]
    assert lines2[3]["category"] == "information reading"

    # Verify seamless compatibility with eval_gemini.py (0 API calls dry_run).
    judge_dry = eval_gemini.run_judge(out_jsonl, tmp_path / "judge_out.jsonl", gt_csv=csv_path, dry_run=True)
    assert judge_dry["pending"] == 4
    assert "[DRY_RUN:blind_aware:4f]" in judge_dry["sample_prompt"]


def test_run_experiment_adaptive_mock_runner_and_fallback(tmp_path: Path) -> None:
    """Verify adaptive strategy with mocked runner, synthetic SigLIP embeddings, fallback stats, and resume."""
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    video_dir.mkdir()
    cache_dir.mkdir()

    _write_synthetic_mp4(video_dir / "00953.mp4", n_frames=20, fps=2.0)
    ts = [i * 0.5 for i in range(20)]

    # Craft 2D L2-normalized embeddings:
    # - axis 0: flat across all frames -> high entropy -> triggers adaptive recent fallback.
    # - axis 1: sharp peak at frame 2 (t=1.0s) -> low entropy -> uses hybrid (keeps early peak).
    embs = np.zeros((20, 2), dtype=np.float32)
    embs[:, 0] = 1.0
    embs[2] = np.array([0.0, 1.0], dtype=np.float32)
    _write_synthetic_cache(cache_dir / "953.pt", embs, ts, t_q_max=9.5)

    csv_path = tmp_path / "adaptive.csv"
    pd.DataFrame([
        {"question_id": "q_flat", "video_name": "953", "question": "What is this?", "answer0": "A cup", "type": "information reading", "start-time/s": 9.0},
        {"question_id": "q_peak", "video_name": "953", "question": "Where is the exit?", "answer0": "Left", "type": "navigation", "start-time/s": 9.0},
    ]).to_csv(csv_path, index=False)

    class MockQwenRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[int, str, str]] = []

        def generate(self, frames, question: str, prompt_mode: str = "blind_aware", max_new_tokens: int = 64) -> tuple[str, float]:
            self.calls.append((len(frames), question, prompt_mode))
            return f"Mock answer for {question}", 0.1234

    def fake_text_encoder(questions):
        mapping = {
            "What is this?": np.array([1.0, 0.0], dtype=np.float32),
            "Where is the exit?": np.array([0.0, 1.0], dtype=np.float32),
        }
        return {q: mapping[q] for q in questions}

    runner = MockQwenRunner()
    out_jsonl = tmp_path / "adaptive.jsonl"

    stats1 = run_experiment.run_experiment(
        csv_path=csv_path,
        video_dir=video_dir,
        cache_dir=cache_dir,
        out_jsonl=out_jsonl,
        strategy="adaptive",
        n_frames=4,
        k1=2,
        k2=2,
        entropy_thresh=0.90,
        runner=runner,
        text_encoder=fake_text_encoder,
    )
    assert stats1["processed"] == 2 and stats1["skipped"] == 0 and stats1["errors"] == 0
    assert stats1["fallback_count"] == 1
    assert stats1["fallback_rate"] == pytest.approx(0.5)
    assert len(runner.calls) == 2

    recs = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["question_id"]: r for r in recs}
    assert by_id["q_flat"]["used_fallback"] is True
    assert by_id["q_flat"]["selected_timestamps"] == [7.5, 8.0, 8.5, 9.0]  # 4 most recent <= 9.0
    assert by_id["q_peak"]["used_fallback"] is False
    assert 1.0 in by_id["q_peak"]["selected_timestamps"]  # Early semantic peak preserved by hybrid

    # Second run must skip both completed IDs and make 0 additional runner calls.
    stats2 = run_experiment.run_experiment(
        csv_path=csv_path,
        video_dir=video_dir,
        cache_dir=cache_dir,
        out_jsonl=out_jsonl,
        strategy="adaptive",
        n_frames=4,
        k1=2,
        k2=2,
        entropy_thresh=0.90,
        runner=runner,
        text_encoder=fake_text_encoder,
    )
    assert stats2["processed"] == 0 and stats2["skipped"] == 2 and stats2["errors"] == 0
    assert len(runner.calls) == 2


def test_run_experiment_topk_spaced_mock_runner(tmp_path: Path) -> None:
    """Verify topk_spaced is wired through the orchestrator and keeps causal spaced peaks."""
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    video_dir.mkdir()
    cache_dir.mkdir()
    _write_synthetic_mp4(video_dir / "00953.mp4", n_frames=20, fps=2.0)
    ts = [i * 0.5 for i in range(20)]
    embs = np.zeros((20, 2), dtype=np.float32)
    embs[:, 0] = 1.0
    embs[2] = np.array([0.0, 1.0], dtype=np.float32)   # t=1.0s peak
    embs[10] = np.array([0.2, 0.98], dtype=np.float32)  # t=5.0s second peak
    embs[10] /= np.linalg.norm(embs[10])
    _write_synthetic_cache(cache_dir / "953.pt", embs, ts, t_q_max=9.5)

    csv_path = tmp_path / "spaced.csv"
    pd.DataFrame([
        {"question_id": "q1", "video_name": "953", "question": "Where is the exit?", "answer0": "Left", "type": "navigation", "start-time/s": 9.0},
    ]).to_csv(csv_path, index=False)

    class MockQwenRunner:
        def generate(self, frames, question: str, prompt_mode: str = "blind_aware", max_new_tokens: int = 64) -> tuple[str, float]:
            return "Left", 0.05

    stats = run_experiment.run_experiment(
        csv_path=csv_path,
        video_dir=video_dir,
        cache_dir=cache_dir,
        out_jsonl=tmp_path / "spaced.jsonl",
        strategy="topk_spaced",
        n_frames=4,
        min_gap=2.0,
        runner=MockQwenRunner(),
        text_encoder=lambda qs: {q: np.array([0.0, 1.0], dtype=np.float32) for q in qs},
    )
    rec = json.loads((tmp_path / "spaced.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert stats["processed"] == 1 and stats["errors"] == 0
    assert rec["strategy"] == "topk_spaced"
    assert rec["n_frames"] == 4
    assert 1.0 in rec["selected_timestamps"]
    assert max(rec["selected_timestamps"]) <= 9.0 + 1e-6
    assert all(rec["selected_timestamps"][i] < rec["selected_timestamps"][i + 1] for i in range(3))


def test_plot_results_writes_figures_and_summary(tmp_path: Path) -> None:
    """Synthetic judged JSONL files produce category plots, budget curves, and a Markdown table."""
    from my_project.src import plot_results

    def _write_pair(strategy: str, n_frames: int, yes_flags: list[bool], latency: float) -> None:
        pred_path = tmp_path / f"eval_subset_{strategy}_n{n_frames}.jsonl"
        eval_path = tmp_path / f"eval_subset_{strategy}_n{n_frames}_eval.jsonl"
        preds, evals = [], []
        cats = ["navigation", "safety warnings", "information reading", "tool use"]
        for i, yes in enumerate(yes_flags):
            qid = f"q{i}"
            preds.append({
                "question_id": qid, "strategy": strategy, "n_frames": n_frames,
                "latency_s": latency, "prediction": "x", "pred": "x",
            })
            evals.append({
                "question_id": qid, "category": cats[i % len(cats)],
                "judge_pred": "yes" if yes else "no", "judge_score": 5 if yes else 1,
            })
        pred_path.write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")
        eval_path.write_text("\n".join(json.dumps(r) for r in evals) + "\n", encoding="utf-8")

    _write_pair("q_frame", 1, [True, False, False, True], 0.4)
    _write_pair("uniform", 8, [True, False, True, False], 1.1)
    _write_pair("topk_spaced", 8, [True, True, True, False], 1.2)
    _write_pair("uniform", 16, [True, True, True, False], 1.8)
    _write_pair("adaptive", 16, [True, True, False, True], 1.9)

    paths = plot_results.generate_all(tmp_path)
    assert (tmp_path / "figures" / "accuracy_by_category_n8.png").is_file()
    assert (tmp_path / "figures" / "accuracy_by_category_n16.png").is_file()
    assert (tmp_path / "figures" / "accuracy_latency_vs_n.png").is_file()
    summary = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    assert "topk_spaced" in summary and "Saved vs uniform" in summary
    assert "adaptive" in summary
    assert paths["summary_table"].is_file()
