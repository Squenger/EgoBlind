"""Local unit tests (0 GPU) for Phase V2.2 real-time latency audit."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PHASE_DIR = _ROOT / "my_project" / "Part 2" / "Phase V2.2 - Real-Time Latency Audit Without Precomputed SigLIP Cache"
BENCH_SCRIPT = PHASE_DIR / "scripts" / "benchmark_part_v22_real_time_end_to_end_latency_without_siglip_cache.py"
ANALYZE_SCRIPT = PHASE_DIR / "scripts" / "analyze_part_v22_real_time_latency_audit_and_figures.py"
EVAL_CSV = _ROOT / "my_project" / "splits" / "eval_subset.csv"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_syntax_no_pydantic_and_phase_directories() -> None:
    for path in (BENCH_SCRIPT, ANALYZE_SCRIPT, _ROOT / "my_project/src/vlm_runner.py"):
        src = path.read_text(encoding="utf-8")
        ast.parse(src)
        assert "pydantic" not in src.lower()
    for sub in ("scripts", "notebooks", "outputs", "images", "data"):
        (PHASE_DIR / sub).mkdir(parents=True, exist_ok=True)
        assert (PHASE_DIR / sub).is_dir()
    analyze = _load(ANALYZE_SCRIPT, "analyze_v22")
    for fname in list(analyze.FIGURE_FILES.values()) + list(analyze.DATA_FILES.values()) + list(analyze.OUTPUT_FILES.values()):
        assert "_" not in Path(fname).name, f"Underscore forbidden in output filename: {fname}"
    for lbl in analyze.METHOD_LABELS.values():
        assert "_" not in lbl


def test_stratified_50_sample_selection_across_duration_buckets() -> None:
    bench = _load(BENCH_SCRIPT, "bench_v22")
    rows = bench.select_stratified_samples(EVAL_CSV, seed=42)
    assert len(rows) == 50
    ids = [(r["question_id"], r["video_id"]) for r in rows]
    assert len(set(ids)) == 50
    assert all(r["question_id"] != "v_01306_2" for r in rows)
    buckets = pd.Series([r["bucket"] for r in rows]).value_counts().to_dict()
    assert buckets["short"] == 17
    assert buckets["medium"] == 17
    assert buckets["long"] == 16
    for r in rows:
        assert r["bucket"] == bench.duration_bucket(r["t_q"])
        if r["bucket"] == "short":
            assert r["t_q"] < 20.0
        elif r["bucket"] == "medium":
            assert 20.0 <= r["t_q"] <= 60.0
        else:
            assert r["t_q"] > 60.0
    again = bench.select_stratified_samples(EVAL_CSV, seed=42)
    assert [r["question_id"] for r in rows] == [r["question_id"] for r in again]
    # Smoke prefix covers all three buckets.
    smoke_buckets = {r["bucket"] for r in rows[:5]}
    assert smoke_buckets == {"short", "medium", "long"}


def test_latency_aggregation_formulas_streaming_cold_and_vlm_split() -> None:
    bench = _load(BENCH_SCRIPT, "bench_v22_formulas")
    analyze = _load(ANALYZE_SCRIPT, "analyze_v22_formulas")
    row = {
        "siglip_text_encode_s": 0.012,
        "cosine_similarity_and_sampling_s": 0.003,
        "vlm_preprocess_s": 0.080,
        "vlm_ttft_s": 0.410,
        "vlm_decode_s": 0.920,
        "cold_video_decode_s": 0.250,
        "cold_siglip_vision_encode_s": 0.180,
    }
    stream = bench.streaming_query_latency_s(row)
    cold = bench.cold_end_to_end_latency_s(row)
    vlm = bench.vlm_total_s(row)
    assert stream == pytest.approx(0.012 + 0.003 + 0.080 + 0.410 + 0.920)
    assert vlm == pytest.approx(0.410 + 0.920)
    assert cold == pytest.approx(0.250 + 0.180 + stream)
    assert analyze.remaining_budget_s(1.80, 2.0) == pytest.approx(0.20)
    assert analyze.remaining_budget_s(1.80, 1.5) == pytest.approx(-0.30)
    stats = analyze.summarize_latencies([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean"] == pytest.approx(3.0)
    assert stats["median"] == pytest.approx(3.0)
    assert stats["n"] == 5


def test_analysis_smoke_and_figures_from_synthetic_jsonl(tmp_path: Path) -> None:
    analyze = _load(ANALYZE_SCRIPT, "analyze_v22_run")
    rec = {
        "question_id": "v_demo_1",
        "video_id": "1",
        "question": "Is the path clear?",
        "t_q": 8.0,
        "bucket": "short",
        "category": "safety warnings",
        "n_causal_frames": 16,
        "siglip_vision_per_frame_ms": [12.0, 11.5, 13.0],
        "siglip_vision_per_frame_ms_mean": 12.166,
        "online_siglip_query_overhead_s": 0.012,
        "cold_video_decode_s": 0.20,
        "cold_siglip_vision_encode_s": 0.15,
        "peak_cuda_mem_gb": 18.2,
        "strategies": {},
    }
    for key, tokens, ttft, decode in (
        ("q_frame_n1", 28, 0.22, 1.70),
        ("hybrid_n8", 12, 0.55, 0.70),
        ("topk_spaced_n16", 11, 0.90, 0.65),
    ):
        rec["strategies"][key] = {
            "siglip_text_encode_s": 0.01 if key != "q_frame_n1" else 0.0,
            "cosine_similarity_and_sampling_s": 0.002,
            "vlm_preprocess_s": 0.08,
            "vlm_ttft_s": ttft,
            "vlm_decode_s": decode,
            "n_generated_tokens": tokens,
            "vlm_total_s": ttft + decode,
            "cold_video_decode_s": 0.20 if key != "q_frame_n1" else 0.05,
            "cold_siglip_vision_encode_s": 0.15 if key != "q_frame_n1" else 0.0,
            "streaming_query_latency_s": (0.01 if key != "q_frame_n1" else 0.0) + 0.002 + 0.08 + ttft + decode,
            "cold_end_to_end_latency_s": 0.0,
        }
        rec["strategies"][key]["cold_end_to_end_latency_s"] = (
            rec["strategies"][key]["cold_video_decode_s"]
            + rec["strategies"][key]["cold_siglip_vision_encode_s"]
            + rec["strategies"][key]["streaming_query_latency_s"]
        )

    jsonl = tmp_path / "bench.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    io_path = tmp_path / "io.json"
    io_path.write_text(json.dumps([{
        "video_id": "1", "t_q": 8.0, "drive_decode_s": 0.4, "tmp_decode_s": 0.2, "same_timestamps": True,
    }]), encoding="utf-8")

    smoke = analyze.run_analysis(
        jsonl_path=jsonl,
        outputs_dir=tmp_path / "outputs",
        images_dir=tmp_path / "images",
        data_dir=tmp_path / "data",
        io_probe_json=io_path,
        smoke=True,
        root_images_dir=None,
    )
    assert smoke["gate_pass"] is True
    smoke_name = Path(smoke["report_path"]).name
    assert "_" not in smoke_name

    full = analyze.run_analysis(
        jsonl_path=jsonl,
        outputs_dir=tmp_path / "outputs",
        images_dir=tmp_path / "images",
        data_dir=tmp_path / "data",
        io_probe_json=io_path,
        smoke=False,
        root_images_dir=tmp_path / "root_images",
    )
    assert full["metrics"]["n_samples"] == 1
    for fig in full["figures"]:
        p = Path(fig)
        assert p.is_file()
        assert "_" not in p.name
        assert p.stat().st_size > 1000
    for fname in analyze.FIGURE_FILES.values():
        assert (tmp_path / "images" / fname).is_file()
        assert (tmp_path / "root_images" / fname).is_file()
