"""Local unit tests (0 GPU) for Phase V2.3 visual pipeline modules."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import samplers, vlm_runner

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.3 - Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID"
CAL_SCRIPT = PHASE_DIR / "scripts" / "calibrate_part_v23a_cses_peak_prominence_on_siglip_cache.py"
EVAL_SCRIPT = PHASE_DIR / "scripts" / "evaluate_part_v23_visual_pipeline_cses_qframe_and_flashvid.py"
NOTEBOOK = PHASE_DIR / "notebooks" / "Notebook - Part V2.3 Visual Pipeline CSES Q-Frame Multi-Resolution and FlashVID.ipynb"
EVAL_CSV = _ROOT / "my_project" / "splits" / "eval_subset.csv"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_recent_sampler_causality_spacing_and_short_video() -> None:
    ts = np.arange(0.0, 10.0, 0.5)
    res = samplers.select_frames(ts, t_q=6.0, strategy="recent", n_frames=4, recent_fps=1.0)
    assert max(res.timestamps) <= 6.0 + 1e-6
    assert all(res.timestamps[i] < res.timestamps[i + 1] for i in range(len(res.timestamps) - 1))
    assert len(res.timestamps) == 4
    assert res.timestamps[-1] == pytest.approx(6.0)
    short = samplers.select_frames(np.array([0.0, 0.5, 1.0]), t_q=1.0, strategy="recent", n_frames=4)
    assert short.timestamps == [0.0, 0.5, 1.0]


def test_cses_peak_prominence_math_and_adaptive_branching() -> None:
    sharp = np.array([0.10, 0.11, 0.12, 0.90, 0.11], dtype=np.float64)
    flat = np.full(8, 0.20, dtype=np.float64)
    p_sharp = samplers.compute_cses_peak_prominence(sharp)
    p_flat = samplers.compute_cses_peak_prominence(flat)
    med = float(np.median(sharp))
    mad = float(np.median(np.abs(sharp - med)))
    assert p_sharp == pytest.approx((0.90 - med) / (mad + 1e-6))
    assert p_flat == pytest.approx(0.0)
    assert p_sharp > p_flat

    ts = np.arange(0.0, 8.0, 0.5)
    scores = np.full(len(ts), 0.10)
    scores[4] = 0.95
    peak = samplers.select_frames(ts, t_q=7.5, strategy="adaptive_cses", n_frames=8, scores=scores, cses_p_thresh=1.0, k1=6, k2=2)
    assert peak.cses_branch == "peak"
    assert peak.timestamps[-1] == pytest.approx(7.5)
    diffuse = samplers.select_frames(ts, t_q=7.5, strategy="adaptive_cses", n_frames=4, scores=np.full(len(ts), 0.2), cses_p_thresh=1.0)
    assert diffuse.cses_branch == "recent_fallback"
    future = scores.copy()
    future[-1] = 9.0
    causal = samplers.select_frames(ts, t_q=6.0, strategy="adaptive_cses", n_frames=8, scores=future, cses_p_thresh=1.0)
    assert max(causal.timestamps) <= 6.0 + 1e-6


def test_qframe_multi_res_resize_and_backward_compatible_default() -> None:
    frames = [Image.new("RGB", (640, 480), color=(i * 20, 40, 80)) for i in range(4)]
    resized = vlm_runner.apply_qframe_multi_res(frames, tq_max_pixels=302400, hist_max_pixels=37800)
    hist_area = resized[0].size[0] * resized[0].size[1]
    tq_area = resized[-1].size[0] * resized[-1].size[1]
    assert hist_area <= 37800 + 28 * 28
    assert tq_area <= 302400 + 28 * 28
    assert tq_area > hist_area
    for img in resized:
        assert img.size[0] % 28 == 0 and img.size[1] % 28 == 0
    assert "multi_res_mode" in vlm_runner.QwenVLRunner.generate.__code__.co_varnames
    same = vlm_runner.apply_qframe_multi_res(frames[:1])
    assert len(same) == 1
    assert vlm_runner.MULTI_RES_MODES[0] == "none"


def test_flashvid_mutex_and_token_merge_reduction() -> None:
    vlm_runner.assert_flashvid_isolation("none", "flashvid")
    with pytest.raises(AssertionError):
        vlm_runner.assert_flashvid_isolation("qframe_high_tq", "flashvid")
    rng = np.random.default_rng(0)
    frames = [rng.normal(size=(20, 8)).astype(np.float32) for _ in range(4)]
    merged = vlm_runner.dyseg_spatiotemporal_merge(frames, retention=0.20)
    assert merged["before"] == 80
    assert merged["after"] < merged["before"]
    assert merged["keep_counts"][-1] >= max(merged["keep_counts"][:-1])
    ids = [1, 9, 9, 9, 9, 2, 9, 9, 3]
    kept = vlm_runner.shrink_placeholder_runs(ids, {9}, [2, 1])
    assert kept == [1, 9, 9, 2, 9, 3]
    t, h, w = vlm_runner.grid_thw_for_token_count(12)
    assert (t * h * w) // 4 == 12
    packed = vlm_runner.MergedVisionFeatures(([1, 2], [3]))
    assert packed.pooler_output == ([1, 2], [3])
    assert list(packed) == [[1, 2], [3]]
    assert packed.to_tuple() == (([1, 2], [3]),)
    assert packed.keys() == ("last_hidden_state", "pooler_output")
    src = Path(vlm_runner.__file__).read_text(encoding="utf-8")
    assert "_patched_visual" in src
    assert "visual.forward = _patched_visual" in src
    assert "mm_encoder_outputs" in src
    assert "pixel_values: Any = None, image_grid_thw: Any = None" in src
    assert 'new_inputs.pop(pixel_key, None)' in src


def test_visual_output_helper_preserves_pooling_and_tensor_returns() -> None:
    tensor = np.arange(6, dtype=np.float32).reshape(2, 3)

    class PoolOut:
        def __init__(self, last_hidden_state=None, pooler_output=None):
            self.last_hidden_state = last_hidden_state
            self.pooler_output = pooler_output

    pooled = vlm_runner._as_visual_output(PoolOut(pooler_output=tensor), tensor)
    assert pooled.pooler_output is tensor
    assert vlm_runner._as_visual_output(tensor, tensor) is tensor


def test_calibration_and_eval_outputs(tmp_path: Path) -> None:
    cal = _load(CAL_SCRIPT, "cal_v23")
    rec = cal.recommend_threshold([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    assert 0.15 <= rec["fallback_rate"] <= 0.85
    assert rec["recommended_cses_p_thresh"] > 0

    df = pd.read_csv(EVAL_CSV)
    df = df.loc[df["question_id"] != "v_01306_2"].head(3)

    def encoder(questions):
        return {q: np.array([1.0, 0.0], dtype=np.float32) for q in questions}

    def loader(_vid):
        ts = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        embs = np.array([[0.2, 0.0], [0.2, 0.0], [0.9, 0.0], [0.2, 0.0]], dtype=np.float32)
        return ts, embs

    result = cal.calibrate(EVAL_CSV, tmp_path, text_encoder=encoder, cache_loader=loader)
    assert result["n"] == 344
    csv_path, md_path = cal.write_outputs(result, tmp_path / "data", tmp_path / "outputs")
    assert csv_path.is_file() and md_path.is_file()
    assert "_" not in csv_path.name and "_" not in md_path.name

    ev = _load(EVAL_SCRIPT, "eval_v23")
    for fname in list(ev.FIGURE_FILES.values()) + list(ev.DATA_FILES.values()) + [ev.REPORT_NAME]:
        assert "_" not in Path(fname).name

    meta_df = pd.read_csv(EVAL_CSV)
    meta_df = meta_df.loc[meta_df["question_id"] != "v_01306_2"]
    assert len(meta_df) == 344

    def write_run(path: Path, acc_every: int, tokens: int, latency: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(meta_df.to_dict(orient="records")):
                rec = {
                    "question_id": row["question_id"],
                    "video_id": str(row["video_name"]),
                    "question": row["question"],
                    "category": str(row["type"]).strip().lower(),
                    "judge_pred": "yes" if i % acc_every == 0 else "no",
                    "judge_score": 4 if i % acc_every == 0 else 1,
                    "n_visual_tokens": tokens,
                    "ttft_s": 0.3,
                    "decode_s": latency - 0.3,
                    "latency_s": latency,
                    "cses_branch": "peak" if i % 2 == 0 else "recent_fallback",
                    "cses_peak_prominence": 1.0 + (i % 5) * 0.2,
                }
                f.write(json.dumps(rec) + "\n")

    part1 = tmp_path / "part1"
    v23 = tmp_path / "v23"
    write_run(part1 / "eval_subset_q_frame_n1_eval.jsonl", 2, 193, 2.15)
    write_run(part1 / "eval_subset_uniform_n8_eval.jsonl", 3, 1544, 1.49)
    write_run(part1 / "eval_subset_hybrid_n8_eval.jsonl", 3, 1544, 1.52)
    write_run(part1 / "eval_subset_topk_spaced_n16_eval.jsonl", 3, 3088, 2.19)
    write_run(v23 / "eval_subset_recent_n4_eval.jsonl", 2, 772, 1.40)
    write_run(v23 / "eval_subset_adaptive_cses_n8_eval.jsonl", 2, 1544, 1.55)
    write_run(v23 / "eval_subset_qframe_multires_hybrid_n8_eval.jsonl", 2, 722, 1.35)
    write_run(v23 / "eval_subset_flashvid_topk_spaced_n16_eval.jsonl", 2, 620, 1.60)

    out = ev.run_evaluation(
        part1_exp_dir=part1,
        v23_exp_dir=v23,
        eval_csv=EVAL_CSV,
        out_dir=tmp_path / "eval_outputs",
        images_dir=tmp_path / "images",
        data_dir=tmp_path / "eval_data",
    )
    assert out["metrics"]["n_aligned"] == 344
    qids = set(meta_df["question_id"])
    assert "v_01556_1" in qids and "v_01556_4" in qids
    assert (tmp_path / "eval_outputs" / ev.REPORT_NAME).is_file()
    assert (tmp_path / "eval_data" / ev.DATA_FILES["table"]).is_file()
    assert (tmp_path / "eval_data" / ev.DATA_FILES["metrics"]).is_file()
    for fname in ev.FIGURE_FILES.values():
        fig = tmp_path / "images" / fname
        assert fig.is_file() and fig.stat().st_size > 1000
        assert "_" not in fig.name
    hybrid = out["metrics"]["per_run"]["qframe_multires_hybrid_n8"]
    assert hybrid["oracle_with_q_frame"] >= hybrid["global_accuracy"]
    _ = df  # keep the 3-row slice referenced for the synthetic calibration comment above.


def test_scripts_notebook_and_no_pydantic() -> None:
    for path in (CAL_SCRIPT, EVAL_SCRIPT, _ROOT / "my_project/src/samplers.py", _ROOT / "my_project/src/vlm_runner.py"):
        src = path.read_text(encoding="utf-8")
        ast.parse(src)
        assert "pydantic" not in src.lower()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 7
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "calibrate_part_v23a_cses_peak_prominence_on_siglip_cache.py" in joined
    assert "flashvid_topk_spaced_n32" in joined
    assert "runtime.unassign" in joined
    assert "_patched_visual" in joined
    assert '"git", "log"' in joined
    assert "git pull" in joined or '"git", "pull"' in joined
    assert "shutil.copy2(err_path" not in joined
