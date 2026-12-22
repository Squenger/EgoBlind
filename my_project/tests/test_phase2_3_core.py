"""Local unit tests for Phase 2–3 core modules (0 GPU, 0 network/API calls)."""

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src import eval_gemini, samplers


# ---------------------------------------------------------------------------
# samplers.py tests
# ---------------------------------------------------------------------------


def test_compute_confidence_uniform_peaked_and_edge_cases() -> None:
    """Verify softmax stability, normalized entropy bounds, margin, and M <= 1 edge cases."""
    w0, h0, m0 = samplers.compute_confidence([], tau=0.1)
    assert len(w0) == 0 and h0 == 0.0 and m0 == 0.0

    w1, h1, m1 = samplers.compute_confidence([0.42], tau=0.1)
    assert np.allclose(w1, [1.0]) and h1 == 0.0 and m1 == 0.0

    # Uniform distribution -> H_norm ≈ 1.0, margin == 0.0.
    w_u, h_u, m_u = samplers.compute_confidence(np.full(16, 0.25), tau=0.1)
    assert np.isclose(w_u.sum(), 1.0)
    assert np.allclose(w_u, 1.0 / 16.0)
    assert h_u > 0.999
    assert math.isclose(m_u, 0.0, abs_tol=1e-12)

    # Sharp peak with large offset -> numerically stable, low entropy, positive margin.
    scores = np.full(20, 1000.0)
    scores[7] = 1002.0
    w_p, h_p, m_p = samplers.compute_confidence(scores, tau=0.1)
    assert np.isfinite(w_p).all() and np.isclose(w_p.sum(), 1.0)
    assert int(np.argmax(w_p)) == 7
    assert h_p < 0.05
    assert math.isclose(m_p, 2.0, abs_tol=1e-9)


@pytest.mark.parametrize("strategy", samplers.STRATEGIES)
def test_all_strategies_long_video_causality_and_monotonicity(strategy: str) -> None:
    """All public strategies enforce ts <= t_q, strict chronological order, and no duplicates."""
    ts = np.arange(0.0, 20.0, 0.5)  # 40 frames (0.0s .. 19.5s); future frames > t_q=14.0 exist.
    t_q = 14.0
    scores = np.linspace(0.05, 0.20, len(ts))
    # Place highest scores in the FUTURE to guarantee causal filtering ignores them.
    scores[ts > t_q] = 10.0
    # Add distinct causal peaks.
    scores[4] = 0.95   # t = 2.0s
    scores[12] = 0.90  # t = 6.0s
    scores[20] = 0.85  # t = 10.0s

    res = samplers.select_frames(ts, t_q=t_q, strategy=strategy, n_frames=8, scores=scores)
    assert isinstance(res, samplers.SelectionResult)
    assert res.strategy == strategy
    assert len(res.indices) == len(res.timestamps)
    assert len(set(res.indices)) == len(res.indices)
    assert max(res.timestamps) <= t_q + samplers.CAUSAL_EPS
    assert all(res.timestamps[i] < res.timestamps[i + 1] for i in range(len(res.timestamps) - 1))
    assert [float(ts[i]) for i in res.indices] == res.timestamps

    if strategy == "q_frame":
        assert res.indices == [28]  # t = 14.0s
        assert res.timestamps == [14.0]
    else:
        assert len(res.indices) == 8


@pytest.mark.parametrize("strategy", samplers.STRATEGIES)
def test_all_strategies_short_video_no_duplicates(strategy: str) -> None:
    """When M < n_frames, selectors return min(n_frames, M) unique frames (1 for q_frame)."""
    ts = np.array([0.0, 0.5, 1.0, 5.0])  # Only 3 causal frames <= t_q=1.2.
    scores = np.array([0.1, 0.8, 0.3, 9.9])
    res = samplers.select_frames(ts, t_q=1.2, strategy=strategy, n_frames=8, scores=scores)

    if strategy == "q_frame":
        assert res.indices == [2]
        assert res.timestamps == [1.0]
    else:
        assert res.indices == [0, 1, 2]
        assert res.timestamps == [0.0, 0.5, 1.0]


def test_hybrid_spacing_overlap_and_short_duration_fallback() -> None:
    """Verify hybrid respects min_gap, deduplicates peak/recent overlap, and fills short videos."""
    ts = np.arange(0.0, 15.0, 0.5)  # 30 causal frames <= t_q=14.5
    scores = np.zeros(len(ts))
    # Adjacent peak cluster near t=2.0s (should pick 2.0s, skip 2.5s/3.0s due to min_gap=2.0s)
    # plus a peak inside the recent tail (t=14.5s) to test peak/recent deduplication.
    scores[4] = 0.99   # t=2.0s
    scores[5] = 0.98   # t=2.5s (within 2.0s of 2.0s)
    scores[6] = 0.97   # t=3.0s (within 2.0s of 2.0s)
    scores[14] = 0.90  # t=7.0s
    scores[22] = 0.85  # t=11.0s
    scores[29] = 0.95  # t=14.5s (also most recent)

    res = samplers.select_frames(ts, t_q=14.5, strategy="hybrid", n_frames=8, scores=scores, k1=4, k2=4, min_gap=2.0)
    assert len(res.indices) == 8
    assert 4 in res.indices and 5 not in res.indices and 6 not in res.indices
    assert 14 in res.indices and 22 in res.indices and 29 in res.indices
    # Because index 29 overlapped peaks & recent, completion adds the next most recent frames (28, 27, 26, 25).
    assert set([25, 26, 27, 28, 29]).issubset(set(res.indices))

    # Short causal duration (1.75s < 4 * 2.0s) with M=8 frames -> greedy fallback still reaches 8.
    short_ts = np.arange(0.0, 2.0, 0.25)
    short_scores = np.linspace(0.1, 0.9, len(short_ts))
    res_short = samplers.select_frames(short_ts, t_q=2.0, strategy="hybrid", n_frames=6, scores=short_scores, k1=4, k2=2, min_gap=2.0)
    assert len(res_short.indices) == 6
    assert all(res_short.timestamps[i] < res_short.timestamps[i + 1] for i in range(len(res_short.timestamps) - 1))


def test_topk_spaced_enforces_min_gap_and_short_video_fallback() -> None:
    """topk_spaced keeps >= min_gap peaks, then fills greedily when the causal span is short."""
    ts = np.arange(0.0, 15.0, 0.5)
    scores = np.zeros(len(ts))
    scores[4] = 0.99   # t=2.0s
    scores[5] = 0.98   # t=2.5s, within 2.0s of the first peak
    scores[14] = 0.90  # t=7.0s
    scores[22] = 0.85  # t=11.0s
    scores[28] = 0.80  # t=14.0s

    res = samplers.select_frames(ts, t_q=14.5, strategy="topk_spaced", n_frames=4, scores=scores, min_gap=2.0)
    assert res.indices == [4, 14, 22, 28]
    assert 5 not in res.indices
    assert all(res.timestamps[i] < res.timestamps[i + 1] for i in range(len(res.timestamps) - 1))

    short_ts = np.arange(0.0, 2.0, 0.25)
    short_scores = np.linspace(0.1, 0.9, len(short_ts))
    res_short = samplers.select_frames(
        short_ts, t_q=2.0, strategy="topk_spaced", n_frames=6, scores=short_scores, min_gap=2.0
    )
    assert len(res_short.indices) == 6
    assert max(res_short.timestamps) <= 2.0 + samplers.CAUSAL_EPS


def test_siglip_tau_recalibration_avoids_permanent_adaptive_fallback() -> None:
    """Tight SigLIP-like margins stay near-uniform at tau=0.1; tau=0.01 restores a usable switch."""
    ts = np.arange(0.0, 15.0, 0.5)
    typical = np.full(len(ts), 0.20)
    typical[5] = 0.2216  # median-scale SigLIP margin m ≈ 0.0216
    _, h_loose, margin = samplers.compute_confidence(typical, tau=0.1)
    _, h_tight, _ = samplers.compute_confidence(typical, tau=samplers.DEFAULT_TAU)
    assert math.isclose(margin, 0.0216, abs_tol=1e-9)
    assert h_loose > 0.99
    assert h_tight < h_loose

    peaked = np.full(len(ts), 0.20)
    peaked[5] = 0.24  # margin=0.04, above the SigLIP median
    res_old = samplers.select_frames(
        ts, t_q=14.5, strategy="adaptive", n_frames=8, scores=typical, tau=0.1, entropy_thresh=0.90
    )
    res_new = samplers.select_frames(
        ts,
        t_q=14.5,
        strategy="adaptive",
        n_frames=8,
        scores=peaked,
        tau=samplers.DEFAULT_TAU,
        entropy_thresh=0.90,
        margin_thresh=samplers.DEFAULT_MARGIN_THRESH,
    )
    res_low_margin = samplers.select_frames(
        ts,
        t_q=14.5,
        strategy="adaptive",
        n_frames=8,
        scores=typical,
        tau=samplers.DEFAULT_TAU,
        entropy_thresh=0.90,
        margin_thresh=samplers.DEFAULT_MARGIN_THRESH,
    )
    assert res_old.used_fallback is True
    assert res_new.used_fallback is False
    assert 5 in res_new.indices
    assert res_low_margin.used_fallback is True


def test_adaptive_switches_between_recent_fallback_and_hybrid() -> None:
    """Adaptive falls back to recent on flat scores (or low margin) and uses hybrid on peaked scores."""
    ts = np.arange(0.0, 15.0, 0.5)  # 30 frames
    t_q = 14.5

    # 1) Uniform scores -> high entropy -> fallback to recent (indices 22..29).
    flat_scores = np.full(len(ts), 0.2)
    res_flat = samplers.select_frames(ts, t_q=t_q, strategy="adaptive", n_frames=8, scores=flat_scores, entropy_thresh=0.90)
    assert res_flat.used_fallback is True
    assert res_flat.entropy is not None and res_flat.entropy >= 0.90
    assert res_flat.indices == list(range(22, 30))

    # 2) Sharp peak early in video -> low entropy -> uses hybrid (includes early peak).
    peaked_scores = np.zeros(len(ts))
    peaked_scores[2] = 1.0  # t = 1.0s
    peaked_scores[10] = 0.8  # t = 5.0s
    res_peak = samplers.select_frames(ts, t_q=t_q, strategy="adaptive", n_frames=8, scores=peaked_scores, entropy_thresh=0.90)
    res_hyb = samplers.select_frames(ts, t_q=t_q, strategy="hybrid", n_frames=8, scores=peaked_scores)
    assert res_peak.used_fallback is False
    assert res_peak.entropy is not None and res_peak.entropy < 0.90
    assert res_peak.indices == res_hyb.indices
    assert 2 in res_peak.indices

    # 3) Margin threshold override: low margin triggers fallback even when entropy_thresh=1.01.
    res_margin = samplers.select_frames(
        ts, t_q=t_q, strategy="adaptive", n_frames=8, scores=peaked_scores, entropy_thresh=1.01, margin_thresh=1.5
    )
    assert res_margin.used_fallback is True
    assert res_margin.indices == list(range(22, 30))


def test_samplers_empty_and_error_handling() -> None:
    """Handle M == 0 cleanly and reject missing scores or unknown strategies."""
    res_empty = samplers.select_frames([5.0, 6.0], t_q=1.0, strategy="uniform", n_frames=8)
    assert res_empty.indices == [] and res_empty.timestamps == []

    with pytest.raises(ValueError):
        samplers.select_frames([0.0, 1.0], t_q=1.0, strategy="hybrid", scores=None)
    with pytest.raises(ValueError):
        samplers.select_frames([0.0, 1.0], t_q=1.0, strategy="unknown_strategy")


# ---------------------------------------------------------------------------
# eval_gemini.py tests
# ---------------------------------------------------------------------------


def test_gemini3_config_has_no_legacy_params() -> None:
    """Config strictly uses thinking_level and never emits forbidden legacy parameters."""
    cfg = eval_gemini.build_generation_config("LOW")
    assert cfg == {"thinking_config": {"thinking_level": "LOW"}}
    forbidden = {"temperature", "top_p", "top_k", "candidate_count", "thinking_budget"}
    assert not (forbidden & set(cfg.keys()))
    assert "thinking_budget" not in cfg["thinking_config"]
    assert eval_gemini.build_generation_config(None) == {}


def test_table14_prompt_formatting_and_nan_handling() -> None:
    """Verify verbatim Table 14 instructions, Left front example, and clean NaN/missing handling."""
    prompt = eval_gemini.build_eval_prompt(
        question="Where is the exit?",
        answers=["Left front", float("nan"), None, ""],
        pred="About ten meters to your left front",
    )
    for snippet in (
        "Focus on meaningful matches",
        "Criteria for Correctness",
        "Allow for Paraphrasing",
        "Flexibility in Evaluation",
        "'Left front'",
        "'About ten meters to your left front'",
        "Question: Where is the exit?",
        "Correct Answer0: Left front",
        "Correct Answer1: N/A",
        "Correct Answer2: N/A",
        "Correct Answer3: N/A",
        "Predicted Answer: About ten meters to your left front",
    ):
        assert snippet in prompt
    assert "Correct Answer1: nan" not in prompt


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"pred": "yes", "score": 5}', {"pred": "yes", "score": 5}),
        ("{'pred': 'no', 'score': 1}", {"pred": "no", "score": 1}),
        ('```json\n{"pred": "YES", "score": 4}\n```', {"pred": "yes", "score": 4}),
        ("```python\n{'pred': 'No', 'score': 0}\n```", {"pred": "no", "score": 0}),
        ("Verdict: {'pred': 'yes', 'score': 4.8}", {"pred": "yes", "score": 5}),
        ("pred: no, score: 2", {"pred": "no", "score": 2}),
    ],
)
def test_parse_judge_response_variants(raw: str, expected: dict) -> None:
    """Robustly parse JSON, Python dict, markdown-fenced, and noisy judge outputs."""
    out = eval_gemini.parse_judge_response(raw)
    assert out == expected
    assert type(out["score"]) is int


@pytest.mark.parametrize("bad", ["", "{}", '{"pred": "maybe", "score": 3}', '{"pred": "yes", "score": 9}', '{"pred": "yes", "score": true}'])
def test_parse_judge_response_rejects_invalid(bad: str) -> None:
    """Reject empty, out-of-range, or malformed judge outputs."""
    with pytest.raises(ValueError):
        eval_gemini.parse_judge_response(bad)


def test_cohen_kappa_and_calibration_roundtrip(tmp_path: Path) -> None:
    """Verify exact Cohen's Kappa formula and stratified export -> annotate -> score roundtrip."""
    # Exact synthetic matrix matching EgoBlind Fig. 16 proportions (34, 2, 10, 54).
    human = ["yes"] * 34 + ["yes"] * 2 + ["no"] * 10 + ["no"] * 54
    judge = ["yes"] * 34 + ["no"] * 2 + ["yes"] * 10 + ["no"] * 54
    res = eval_gemini.compute_cohen_kappa(human, judge)
    assert res["n"] == 100
    assert math.isclose(res["agreement"], 0.88, abs_tol=1e-9)
    expected_pe = 0.36 * 0.44 + 0.64 * 0.56
    expected_k = (0.88 - expected_pe) / (1.0 - expected_pe)
    assert math.isclose(res["kappa"], expected_k, abs_tol=1e-9)

    # Perfect agreement -> kappa == 1.0.
    perf = eval_gemini.compute_cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"])
    assert perf["agreement"] == 1.0 and perf["kappa"] == 1.0

    # Stratified export & roundtrip scoring.
    eval_path = tmp_path / "eval.jsonl"
    cats = ["navigation", "safety warnings", "Information reading", "tool use", "other resources", "social communication"]
    rows = []
    for i in range(60):
        rows.append({
            "question_id": f"q_{i}",
            "category": cats[i % len(cats)],
            "question": f"Q{i}?",
            "answer0": "Yes",
            "pred": "Yes",
            "judge_pred": "yes" if i % 2 == 0 else "no",
            "judge_score": 5 if i % 2 == 0 else 1,
        })
    eval_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cal_csv = tmp_path / "cal.csv"
    sample = eval_gemini.export_calibration_sample(eval_path, cal_csv, n=36, seed=42)
    assert len(sample) == 36

    with cal_csv.open("r", encoding="utf-8", newline="") as f:
        exported = list(csv.DictReader(f))
    assert len(exported) == 36
    assert all(r["human_pred"] == "" for r in exported)
    assert len({r["category"] for r in exported}) == 6  # All 6 categories represented.

    # Simulate human annotation agreeing on 33/36 items.
    ann_csv = tmp_path / "cal_annotated.csv"
    with ann_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exported[0].keys()))
        writer.writeheader()
        for idx, r in enumerate(exported):
            r["human_pred"] = r["judge_pred"] if idx < 33 else ("no" if r["judge_pred"] == "yes" else "yes")
            writer.writerow(r)

    cal_res = eval_gemini.score_calibration_csv(ann_csv)
    assert cal_res["n"] == 36
    assert math.isclose(cal_res["agreement"], 33 / 36, abs_tol=1e-9)
    assert cal_res["kappa"] > 0.75


def test_mcnemar_exact_and_compare_runs(tmp_path: Path) -> None:
    """Verify exact binomial McNemar p-values (small & large N) and paired run comparison."""
    assert eval_gemini.mcnemar_test(0, 0)["p_value"] == 1.0
    # saved=10, broken=0 -> exact two-sided p = 2 * 2^-10 = 1/512.
    m1 = eval_gemini.mcnemar_test(10, 0)
    assert math.isclose(m1["p_value"], 2.0 / 1024.0, abs_tol=1e-12)
    # saved=8, broken=2 -> 2 * (C(10,0)+C(10,1)+C(10,2)) / 1024 = 112 / 1024.
    m2 = eval_gemini.mcnemar_test(8, 2)
    assert math.isclose(m2["p_value"], 112.0 / 1024.0, abs_tol=1e-12)
    assert math.isclose(eval_gemini.mcnemar_test(2, 8)["p_value"], m2["p_value"], abs_tol=1e-12)
    # Large discordant count (> 1000) uses log-space path without overflow.
    m_big = eval_gemini.mcnemar_test(600, 500)
    assert 0.0 < m_big["p_value"] < 0.01

    # Paired comparison of two .jsonl files.
    run_a = tmp_path / "run_a.jsonl"
    run_b = tmp_path / "run_b.jsonl"
    recs_a = [
        {"question_id": "q1", "category": "navigation", "judge_pred": "no", "judge_score": 1},
        {"question_id": "q2", "category": "navigation", "judge_pred": "no", "judge_score": 2},
        {"question_id": "q3", "category": "Information reading", "judge_pred": "yes", "judge_score": 5},
        {"question_id": "q4", "category": "safety warnings", "judge_pred": "yes", "judge_score": 4},
        {"question_id": "only_a", "category": "navigation", "judge_pred": "yes", "judge_score": 5},
    ]
    recs_b = [
        {"question_id": "q1", "category": "navigation", "judge_pred": "yes", "judge_score": 5},
        {"question_id": "q2", "category": "navigation", "judge_pred": "yes", "judge_score": 4},
        {"question_id": "q3", "category": "information reading", "judge_pred": "yes", "judge_score": 5},
        {"question_id": "q4", "category": "safety warnings", "judge_pred": "no", "judge_score": 1},
    ]
    run_a.write_text("\n".join(json.dumps(r) for r in recs_a) + "\n", encoding="utf-8")
    run_b.write_text("\n".join(json.dumps(r) for r in recs_b) + "\n", encoding="utf-8")

    cmp_res = eval_gemini.compare_eval_runs(run_a, run_b)
    assert cmp_res["n_common"] == 4 and cmp_res["n_only_a"] == 1 and cmp_res["n_only_b"] == 0
    assert cmp_res["paired"] == {"both_yes": 1, "saved": 2, "broken": 1, "both_no": 0}
    assert math.isclose(cmp_res["by_category"]["GLOBAL"]["delta"], 0.25, abs_tol=1e-9)
    assert "information reading" in cmp_res["by_category"]
    assert math.isclose(cmp_res["mcnemar"]["p_value"], 1.0, abs_tol=1e-9)


def test_run_judge_streaming_resume_and_dry_run(tmp_path: Path) -> None:
    """Verify --dry_run makes 0 calls, streaming writes per item, and resume skips done IDs."""
    pred_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "eval_out.jsonl"
    preds = [
        {"question_id": f"q_{i}", "type": "Information reading" if i % 2 == 0 else "navigation", "question": f"Q{i}?", "answer0": "Left", "pred": "Left"}
        for i in range(5)
    ]
    pred_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    # 1) Dry run makes 0 API calls and creates no output file.
    dry = eval_gemini.run_judge(pred_path, out_path, dry_run=True)
    assert dry["dry_run"] is True and dry["pending"] == 5 and "Left front" in dry["sample_prompt"]
    assert not out_path.exists()

    # 2) Simulated crash after 3 items: 3 items must already be flushed on disk.
    calls_pass1: list[str] = []

    def flaky_judge(prompt: str) -> dict:
        if len(calls_pass1) == 3:
            raise RuntimeError("Simulated mid-run crash")
        calls_pass1.append(prompt)
        return {"pred": "yes", "score": 5}

    with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
        eval_gemini.run_judge(pred_path, out_path, judge_fn=flaky_judge)
    assert len(eval_gemini.load_jsonl(out_path)) == 3

    # 3) Resume evaluates ONLY the remaining 2 items and normalizes category casing.
    calls_pass2: list[str] = []

    def ok_judge(prompt: str) -> dict:
        calls_pass2.append(prompt)
        return {"pred": "no", "score": 1}

    res = eval_gemini.run_judge(pred_path, out_path, judge_fn=ok_judge)
    assert len(calls_pass2) == 2
    assert res["evaluated_now"] == 2 and res["resumed"] == 3 and res["total"] == 5
    assert math.isclose(res["summary"]["GLOBAL"]["accuracy"], 3 / 5, abs_tol=1e-9)
    assert "information reading" in res["summary"]
    assert "Information reading" not in res["summary"]


def test_no_pydantic_imports() -> None:
    """Ponytail guardrail: neither samplers.py nor eval_gemini.py imports pydantic."""
    for rel in ("my_project/src/samplers.py", "my_project/src/eval_gemini.py"):
        src = (_ROOT / rel).read_text(encoding="utf-8")
        assert "pydantic" not in src.lower()
