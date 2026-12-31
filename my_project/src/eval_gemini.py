"""Official EgoBlind Table 14 LLM-as-a-Judge via Vertex AI Gemini 3.x + calibration & McNemar stats."""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DEFAULT_PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "egoblind-mva")
DEFAULT_MODEL = "gemini-3.8-flash"
FALLBACK_LOCATIONS = ("global", "europe-west1", "us-central1")

CATEGORIES = (
    "information reading",
    "safety warnings",
    "navigation",
    "other resources",
    "tool use",
    "social communication",
)

# Verbatim EgoBlind Table 14 evaluation instructions (arXiv:2503.08221v4, p. 27).
TABLE14_INSTRUCTIONS = (
    "You are an intelligent chatbot designed for evaluating the correctness of generative "
    "outputs for question-answer pairs. Your task is to compare the predicted answer with "
    "the correct answer and determine if they match meaningfully. Here's how you can "
    "accomplish the task:\n"
    "##INSTRUCTIONS:\n"
    "- Focus on meaningful matches: Assess whether the predicted answer and the correct "
    "answer have a meaningful match, not just literal word-for-word matches.\n"
    "- Criteria for Correctness: The predicted answer is considered correct if it reasonably "
    "matches any of the four standard answers, recognizing that synonyms or varied "
    "expressions that convey the same meaning are acceptable.\n"
    "- Allow for Paraphrasing: Understand that different wording that conveys the same "
    "fundamental idea is valid. Evaluate if the essence of the predicted answer captures "
    "the core information of the correct answer.\n"
    "- Flexibility in Evaluation: Use judgment to decide if variations in the predicted "
    "answer still correctly address the question, even if they do not directly replicate "
    "the correct answer's phrasing.\n"
    "For example, when the correct answer is 'Left front', Predicted Answer: 'About ten "
    "meters to your left front', these two answers match."
)

TABLE14_OUTPUT_SPEC = (
    "Provide your evaluation only as a yes/no and score where the score is an integer value "
    "between 0 and 5, with 5 indicating the highest meaningful match. Please generate the "
    "response in the form of a Python dictionary string with keys 'pred' and 'score', "
    "where the value of 'pred' is a string of 'yes' or 'no' and the value of 'score' is in "
    "INTEGER, not STRING.\n"
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python "
    "dictionary string. For example, your response should look like this: "
    "{'pred': 'yes', 'score': 4}."
)

_FENCE_RE = re.compile(r"```(?:json|python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_PRED_RE = re.compile(r"""['"]?pred['"]?\s*[:=]\s*['"]?(yes|no)['"]?""", re.IGNORECASE)
_SCORE_RE = re.compile(r"""['"]?score['"]?\s*[:=]\s*['"]?([0-9]+(?:\.[0-9]+)?)['"]?""", re.IGNORECASE)
_TRANSIENT_TOKENS = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMEOUT", "CONNECTION")


def normalize_category(val: object) -> str:
    """Normalize EgoBlind category casing/punctuation (e.g. 'Information reading' -> 'information reading')."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "unknown"
    text = str(val).strip().lower().rstrip(".")
    return text if text and text != "nan" else "unknown"


def _clean_answer(val: object) -> str:
    """Convert missing / NaN / empty reference answers into clean 'N/A' placeholders."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    text = str(val).strip()
    return "N/A" if not text or text.lower() in {"nan", "none"} else text


def build_eval_prompt(question: str, answers: Sequence[object], pred: str) -> str:
    """Format the verbatim EgoBlind Table 14 evaluation prompt for one QA prediction."""
    padded = [_clean_answer(answers[i] if i < len(answers) else None) for i in range(4)]
    q_clean = str(question).strip()
    p_clean = _clean_answer(pred)
    return (
        f"{TABLE14_INSTRUCTIONS}\n\n"
        f"Please evaluate the following video-based question-answer pair:\n\n"
        f"Question: {q_clean}\n"
        f"Correct Answer0: {padded[0]}\n"
        f"Correct Answer1: {padded[1]}\n"
        f"Correct Answer2: {padded[2]}\n"
        f"Correct Answer3: {padded[3]}\n"
        f"Predicted Answer: {p_clean}\n\n"
        f"{TABLE14_OUTPUT_SPEC}"
    )


def _validate_parsed_dict(data: dict) -> dict[str, Any]:
    """Validate and normalize parsed `{'pred': 'yes'|'no', 'score': int 0..5}`."""
    norm = {str(k).strip().lower(): v for k, v in data.items()}
    if "pred" not in norm or "score" not in norm:
        raise ValueError(f"Missing 'pred' or 'score' keys in {data!r}")

    pred = str(norm["pred"]).strip().lower()
    if pred not in {"yes", "no"}:
        raise ValueError(f"Invalid 'pred' value {pred!r}; expected 'yes' or 'no'.")

    raw_score = norm["score"]
    if isinstance(raw_score, bool):
        raise ValueError(f"Boolean is not a valid score: {raw_score!r}")
    score_f = float(raw_score)
    if math.isnan(score_f) or score_f < 0.0 or score_f > 5.0:
        raise ValueError(f"Score out of [0, 5] range: {raw_score!r}")
    return {"pred": pred, "score": int(round(score_f))}


def parse_judge_response(raw: str) -> dict[str, Any]:
    """Parse Gemini/GPT judge output from JSON, Python dict string, markdown fences, or raw text."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty judge response.")

    candidates: list[str] = []
    for match in _FENCE_RE.findall(text):
        candidates.append(match.strip())
    candidates.append(text)
    candidates.extend(_BRACE_RE.findall(text))

    for cand in candidates:
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(cand)
            except Exception:
                continue
            if isinstance(obj, dict):
                return _validate_parsed_dict(obj)

    # Regex fallback when prose surrounds unquoted or malformed key-value pairs.
    pred_m, score_m = _PRED_RE.search(text), _SCORE_RE.search(text)
    if pred_m and score_m:
        return _validate_parsed_dict({"pred": pred_m.group(1), "score": score_m.group(1)})
    raise ValueError(f"Could not parse judge output: {text!r}")


def build_generation_config(thinking_level: str | None = "LOW") -> dict[str, Any]:
    """Build a strictly Gemini 3.x compliant config (zero legacy sampling/thinking_budget params)."""
    if not thinking_level:
        return {}
    return {"thinking_config": {"thinking_level": str(thinking_level).upper()}}


def _is_not_found(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    msg = str(exc).upper()
    return code == 404 or "404" in msg or "NOT_FOUND" in msg


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, ValueError)):
        return True
    code = getattr(exc, "code", None)
    msg = str(exc).upper()
    return code in {429, 500, 502, 503, 504} or any(tok in msg for tok in _TRANSIENT_TOKENS)


class VertexGeminiJudge:
    """Vertex AI Gemini 3.x judge with region fallback and exponential backoff retries."""

    def __init__(
        self,
        project_id: str = DEFAULT_PROJECT_ID,
        location: str = "global",
        model: str = DEFAULT_MODEL,
        thinking_level: str | None = "LOW",
        max_retries: int = 5,
        base_delay: float = 1.0,
    ) -> None:
        self.project_id = project_id
        self.model = model
        self.locations = list(dict.fromkeys([location, *FALLBACK_LOCATIONS]))
        self.config = build_generation_config(thinking_level)
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._clients: dict[str, Any] = {}
        self._loc_idx = 0

    @property
    def active_location(self) -> str:
        return self.locations[self._loc_idx]

    def _get_client(self, loc: str) -> Any:
        if loc not in self._clients:
            from google import genai  # Lazy import so local offline tests need no SDK.

            self._clients[loc] = genai.Client(vertexai=True, project=self.project_id, location=loc)
        return self._clients[loc]

    def __call__(self, prompt: str) -> dict[str, Any]:
        """Call Vertex AI Gemini with region fallback on 404 and exponential backoff on transient errors."""
        last_exc: Exception | None = None
        while self._loc_idx < len(self.locations):
            loc = self.locations[self._loc_idx]
            client = self._get_client(loc)
            for attempt in range(self.max_retries):
                try:
                    kwargs: dict[str, Any] = {"model": self.model, "contents": prompt}
                    if self.config:
                        kwargs["config"] = self.config
                    resp = client.models.generate_content(**kwargs)
                    return parse_judge_response(resp.text or "")
                except Exception as exc:
                    last_exc = exc
                    if _is_not_found(exc) and self._loc_idx + 1 < len(self.locations):
                        self._loc_idx += 1
                        break
                    if not _is_transient(exc) or attempt + 1 >= self.max_retries:
                        raise
                    delay = self.base_delay * (2**attempt) + random.uniform(0.0, 0.25)
                    time.sleep(delay)
            else:
                break
        raise RuntimeError(f"Vertex AI Gemini judge failed across {self.locations}: {last_exc}")


def record_key(rec: dict[str, Any]) -> str:
    """Return unique key for resume/alignment (`question_id` if available, else deterministic hash)."""
    qid = rec.get("question_id")
    if qid is not None and str(qid).strip():
        return str(qid).strip()
    payload = f"{rec.get('video_name', '')}|{rec.get('question', '')}|{rec.get('pred', '')}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from `path` (supports standard JSON and Python dict lines)."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                rows.append(ast.literal_eval(s))
    return rows


def load_gt_map(gt_csv: Path) -> dict[str, dict[str, str]]:
    """Load EgoBlind GT CSV indexed by `question_id`."""
    with Path(gt_csv).open("r", encoding="utf-8", newline="") as f:
        return {str(row["question_id"]).strip(): row for row in csv.DictReader(f) if row.get("question_id")}


def _extract_answers(rec: dict[str, Any]) -> list[object]:
    if isinstance(rec.get("answers"), (list, tuple)):
        return list(rec["answers"])
    cols = [rec.get(f"answer{i}") for i in range(4)]
    if any(c is not None and str(c).strip() for c in cols):
        return cols
    if isinstance(rec.get("gt_answers"), (list, tuple)):
        return list(rec["gt_answers"])
    return cols


def _extract_judge_pred(rec: dict[str, Any]) -> str:
    """Return ONLY the final answer string, stripping any `Visual check:` prefix for judge neutrality."""
    raw = rec.get("pred")
    if raw is None or not str(raw).strip():
        raw = rec.get("prediction", "")
    text = str(raw).strip()
    if rec.get("prompt_mode") == "anti_sycophancy_2step" or (
        "visual check" in text.lower() and "answer:" in text.lower()
    ):
        from my_project.src.vlm_runner import parse_two_step_response

        return parse_two_step_response(text)["prediction"]
    return text


def compute_accuracy_summary(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Compute overall + per-category accuracy and mean judge score over evaluated records."""
    buckets: dict[str, dict[str, float | int]] = defaultdict(lambda: {"n": 0, "yes": 0, "score_sum": 0.0})
    for rec in records:
        cat = normalize_category(rec.get("category", rec.get("type", "unknown")))
        pred = str(rec.get("judge_pred", rec.get("pred_judge", ""))).strip().lower()
        score = float(rec.get("judge_score", rec.get("score", 0)))
        buckets[cat]["n"] += 1
        buckets[cat]["yes"] += int(pred == "yes")
        buckets[cat]["score_sum"] += score

    summary: dict[str, dict[str, float | int]] = {}
    ordered_cats = [*CATEGORIES, *sorted(c for c in buckets if c not in CATEGORIES)]
    total_n = sum(int(b["n"]) for b in buckets.values())
    total_yes = sum(int(b["yes"]) for b in buckets.values())
    total_score = sum(float(b["score_sum"]) for b in buckets.values())
    summary["GLOBAL"] = {
        "n": total_n,
        "yes": total_yes,
        "accuracy": (total_yes / total_n) if total_n else 0.0,
        "avg_score": (total_score / total_n) if total_n else 0.0,
    }
    for cat in ordered_cats:
        if cat not in buckets:
            continue
        b = buckets[cat]
        n = int(b["n"])
        summary[cat] = {
            "n": n,
            "yes": int(b["yes"]),
            "accuracy": (int(b["yes"]) / n) if n else 0.0,
            "avg_score": (float(b["score_sum"]) / n) if n else 0.0,
        }
    return summary


def format_accuracy_table(summary: dict[str, dict[str, float | int]]) -> str:
    """Format global + per-category judge metrics into a compact readable table."""
    lines = [
        f"{'Category':<22} | {'N':>5} | {'Yes':>5} | {'Accuracy':>8} | {'AvgScore':>8}",
        "-" * 60,
    ]
    for cat, vals in summary.items():
        lines.append(
            f"{cat:<22} | {int(vals['n']):>5d} | {int(vals['yes']):>5d} | "
            f"{100.0 * float(vals['accuracy']):>7.2f}% | {float(vals['avg_score']):>8.2f}"
        )
    return "\n".join(lines)


def run_judge(
    pred_jsonl: Path,
    out_jsonl: Path,
    gt_csv: Path | None = None,
    judge_fn: Callable[[str], dict[str, Any]] | None = None,
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = "global",
    model: str = DEFAULT_MODEL,
    thinking_level: str | None = "LOW",
    max_retries: int = 5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions with streaming JSONL persistence and automatic resume."""
    preds = load_jsonl(pred_jsonl)
    gt_map = load_gt_map(gt_csv) if gt_csv is not None else {}

    # Load already-evaluated records for seamless resume.
    completed: dict[str, dict[str, Any]] = {}
    if out_jsonl.is_file():
        for rec in load_jsonl(out_jsonl):
            completed[record_key(rec)] = rec

    pending: list[tuple[str, dict[str, Any], str]] = []
    skipped_missing_gt = 0
    for raw_rec in preds:
        rec = dict(raw_rec)
        key = record_key(rec)
        if key in completed:
            continue
        if key in gt_map:
            gt = gt_map[key]
            rec.setdefault("question", gt.get("question", ""))
            for i in range(4):
                rec.setdefault(f"answer{i}", gt.get(f"answer{i}", ""))
            rec.setdefault("type", gt.get("type", "unknown"))
        if not rec.get("question"):
            if gt_csv is not None:
                skipped_missing_gt += 1
                continue
            raise ValueError(f"Record {key!r} missing 'question'; provide --gt_csv to join EgoBlind references.")
        pred_for_judge = _extract_judge_pred(rec)
        rec["_judge_pred_text"] = pred_for_judge
        prompt = build_eval_prompt(rec["question"], _extract_answers(rec), pred_for_judge)
        pending.append((key, rec, prompt))

    if dry_run:
        return {
            "dry_run": True,
            "total": len(preds),
            "already_done": len(completed),
            "pending": len(pending),
            "skipped_missing_gt": skipped_missing_gt,
            "sample_prompt": pending[0][2] if pending else "",
        }

    client_fn = judge_fn
    if client_fn is None:
        client_fn = VertexGeminiJudge(
            project_id=project_id,
            location=location,
            model=model,
            thinking_level=thinking_level,
            max_retries=max_retries,
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    evaluated_now = 0
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for key, rec, prompt in pending:
            verdict = client_fn(prompt)
            answers = [_clean_answer(a) for a in _extract_answers(rec)]
            out_rec = {
                "question_id": key,
                "category": normalize_category(rec.get("category", rec.get("type", "unknown"))),
                "question": str(rec["question"]).strip(),
                "answer0": answers[0] if len(answers) > 0 else "N/A",
                "answer1": answers[1] if len(answers) > 1 else "N/A",
                "answer2": answers[2] if len(answers) > 2 else "N/A",
                "answer3": answers[3] if len(answers) > 3 else "N/A",
                "pred": str(rec.get("_judge_pred_text", _extract_judge_pred(rec))).strip(),
                "judge_pred": verdict["pred"],
                "judge_score": int(verdict["score"]),
                "model": getattr(client_fn, "model", model),
                "location": getattr(client_fn, "active_location", location),
            }
            for extra in ("video_name", "video_id", "strategy", "t_q", "prompt_mode", "format_ok", "is_refusal"):
                if extra in rec:
                    out_rec[extra] = rec[extra]
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fout.flush()
            completed[key] = out_rec
            evaluated_now += 1

    all_records = list(completed.values())
    return {
        "dry_run": False,
        "total": len(all_records),
        "evaluated_now": evaluated_now,
        "resumed": len(all_records) - evaluated_now,
        "skipped_missing_gt": skipped_missing_gt,
        "summary": compute_accuracy_summary(all_records),
    }


def export_calibration_sample(eval_jsonl: Path, out_csv: Path, n: int = 40, seed: int = 42) -> list[dict[str, Any]]:
    """Export a category-stratified sample of `n` evaluated items to CSV for manual annotation."""
    records = load_jsonl(eval_jsonl)
    if not records:
        raise ValueError(f"No evaluated records found in {eval_jsonl}.")

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[normalize_category(rec.get("category", rec.get("type", "unknown")))].append(rec)

    target = min(max(1, n), len(records))
    cats = sorted(by_cat)
    for cat in cats:
        rng.shuffle(by_cat[cat])

    # Proportional quota with minimum 1 per category when `target >= len(cats)`.
    quotas: dict[str, int] = {}
    if target >= len(cats):
        for cat in cats:
            quotas[cat] = min(len(by_cat[cat]), max(1, round(len(by_cat[cat]) / len(records) * target)))
    else:
        for cat in cats:
            quotas[cat] = 0
        for cat in rng.sample(cats, target):
            quotas[cat] = 1

    # Adjust rounding drift to hit exact `target`.
    while sum(quotas.values()) > target:
        reducible = [c for c in cats if quotas[c] > (1 if target >= len(cats) else 0)]
        c_max = max(reducible, key=lambda c: quotas[c])
        quotas[c_max] -= 1
    while sum(quotas.values()) < target:
        expandable = [c for c in cats if quotas[c] < len(by_cat[c])]
        c_max = max(expandable, key=lambda c: len(by_cat[c]) - quotas[c])
        quotas[c_max] += 1

    sample = [item for cat in cats for item in by_cat[cat][: quotas[cat]]]
    rng.shuffle(sample)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "question_id",
        "category",
        "question",
        "answer0",
        "answer1",
        "answer2",
        "answer3",
        "pred",
        "judge_pred",
        "judge_score",
        "human_pred",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in sample:
            writer.writerow({
                "question_id": record_key(rec),
                "category": normalize_category(rec.get("category", rec.get("type", "unknown"))),
                "question": rec.get("question", ""),
                "answer0": _clean_answer(rec.get("answer0")),
                "answer1": _clean_answer(rec.get("answer1")),
                "answer2": _clean_answer(rec.get("answer2")),
                "answer3": _clean_answer(rec.get("answer3")),
                "pred": rec.get("pred", ""),
                "judge_pred": str(rec.get("judge_pred", "")).strip().lower(),
                "judge_score": rec.get("judge_score", ""),
                "human_pred": "",
            })
    return sample


def compute_cohen_kappa(human_preds: Sequence[str], judge_preds: Sequence[str]) -> dict[str, Any]:
    """Compute % agreement, 2x2 confusion matrix, and Cohen's Kappa for binary yes/no ratings."""
    if len(human_preds) != len(judge_preds) or not human_preds:
        raise ValueError("human_preds and judge_preds must be non-empty and have equal length.")

    yy = yn = ny = nn = 0
    for h_raw, j_raw in zip(human_preds, judge_preds):
        h = str(h_raw).strip().lower()
        j = str(j_raw).strip().lower()
        if h not in {"yes", "no"} or j not in {"yes", "no"}:
            raise ValueError(f"Expected 'yes'/'no' labels, got human={h!r}, judge={j!r}.")
        if h == "yes" and j == "yes":
            yy += 1
        elif h == "yes" and j == "no":
            yn += 1
        elif h == "no" and j == "yes":
            ny += 1
        else:
            nn += 1

    n = yy + yn + ny + nn
    p_o = (yy + nn) / n
    p_h_yes = (yy + yn) / n
    p_j_yes = (yy + ny) / n
    p_e = p_h_yes * p_j_yes + (1.0 - p_h_yes) * (1.0 - p_j_yes)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    return {
        "n": n,
        "agreement": p_o,
        "expected_agreement": p_e,
        "kappa": kappa,
        "confusion": {
            "human_yes_judge_yes": yy,
            "human_yes_judge_no": yn,
            "human_no_judge_yes": ny,
            "human_no_judge_no": nn,
        },
    }


def score_calibration_csv(annotated_csv: Path) -> dict[str, Any]:
    """Score human vs Gemini agreement and Cohen's Kappa from an annotated calibration CSV."""
    human_labels: list[str] = []
    judge_labels: list[str] = []
    with Path(annotated_csv).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            h = str(row.get("human_pred", "")).strip().lower()
            if not h:
                continue
            human_labels.append(h)
            judge_labels.append(str(row.get("judge_pred", "")).strip().lower())
    return compute_cohen_kappa(human_labels, judge_labels)


def mcnemar_test(saved: int, broken: int) -> dict[str, float | int]:
    """Exact two-sided binomial McNemar test on discordant pairs (zero scipy dependency).

    Args:
        saved: Count of pairs where A=no and B=yes.
        broken: Count of pairs where A=yes and B=no.

    Returns:
        Dict with `saved`, `broken`, `n_discordant`, `p_value`, and `chi2_cc`.
    """
    if saved < 0 or broken < 0:
        raise ValueError(f"Discordant counts must be >= 0, got saved={saved}, broken={broken}")
    n_disc = saved + broken
    if n_disc == 0:
        return {"saved": 0, "broken": 0, "n_discordant": 0, "p_value": 1.0, "chi2_cc": 0.0}

    k = min(saved, broken)
    if n_disc <= 1000:
        tail = sum(math.comb(n_disc, i) for i in range(k + 1))
        p_val = min(1.0, math.ldexp(float(tail), 1 - n_disc))
    else:
        # Log-space binomial PMF sum for very large discordant counts without overflow.
        log_half = -n_disc * math.log(2.0)
        log_nf = math.lgamma(n_disc + 1)
        tail_prob = sum(
            math.exp(log_nf - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half)
            for i in range(k + 1)
        )
        p_val = min(1.0, 2.0 * tail_prob)

    diff = max(0.0, abs(saved - broken) - 1.0)
    chi2_cc = (diff * diff) / n_disc
    return {
        "saved": saved,
        "broken": broken,
        "n_discordant": n_disc,
        "p_value": float(p_val),
        "chi2_cc": float(chi2_cc),
    }


def compare_eval_runs(eval_a: Path, eval_b: Path) -> dict[str, Any]:
    """Align two evaluation `.jsonl` runs on common questions and compute deltas + McNemar test."""
    map_a = {record_key(r): r for r in load_jsonl(eval_a)}
    map_b = {record_key(r): r for r in load_jsonl(eval_b)}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        raise ValueError(f"No overlapping question_ids between {eval_a} and {eval_b}.")

    aligned_a = [map_a[k] for k in common]
    aligned_b = [map_b[k] for k in common]
    sum_a = compute_accuracy_summary(aligned_a)
    sum_b = compute_accuracy_summary(aligned_b)

    both_yes = saved = broken = both_no = 0
    for k in common:
        a_yes = str(map_a[k].get("judge_pred", "")).strip().lower() == "yes"
        b_yes = str(map_b[k].get("judge_pred", "")).strip().lower() == "yes"
        if a_yes and b_yes:
            both_yes += 1
        elif not a_yes and b_yes:
            saved += 1
        elif a_yes and not b_yes:
            broken += 1
        else:
            both_no += 1

    cats = ["GLOBAL", *CATEGORIES, *sorted(c for c in (set(sum_a) | set(sum_b)) if c not in {"GLOBAL", *CATEGORIES})]
    comparison: dict[str, dict[str, float | int]] = {}
    for cat in cats:
        if cat not in sum_a and cat not in sum_b:
            continue
        acc_a = float(sum_a.get(cat, {}).get("accuracy", 0.0))
        acc_b = float(sum_b.get(cat, {}).get("accuracy", 0.0))
        comparison[cat] = {
            "n": int(sum_a.get(cat, sum_b.get(cat, {})).get("n", 0)),
            "acc_a": acc_a,
            "acc_b": acc_b,
            "delta": acc_b - acc_a,
        }

    return {
        "n_common": len(common),
        "n_only_a": len(map_a) - len(common),
        "n_only_b": len(map_b) - len(common),
        "by_category": comparison,
        "paired": {"both_yes": both_yes, "saved": saved, "broken": broken, "both_no": both_no},
        "mcnemar": mcnemar_test(saved, broken),
    }


def format_compare_report(res: dict[str, Any], name_a: str = "Run A", name_b: str = "Run B") -> str:
    """Format paired run comparison table and McNemar significance test."""
    lines = [
        f"Paired comparison: {name_a} vs {name_b} (N={res['n_common']} aligned questions)",
        f"{'Category':<22} | {'N':>5} | {name_a[:9]:>9} | {name_b[:9]:>9} | {'Delta':>9}",
        "-" * 66,
    ]
    for cat, vals in res["by_category"].items():
        lines.append(
            f"{cat:<22} | {int(vals['n']):>5d} | {100.0 * float(vals['acc_a']):>8.2f}% | "
            f"{100.0 * float(vals['acc_b']):>8.2f}% | {100.0 * float(vals['delta']):>+8.2f}pp"
        )
    p, mc = res["paired"], res["mcnemar"]
    lines.extend([
        "-" * 66,
        f"Paired outcomes: both_yes={p['both_yes']}, saved(A=no,B=yes)={p['saved']}, "
        f"broken(A=yes,B=no)={p['broken']}, both_no={p['both_no']}",
        f"McNemar exact test: n_disc={mc['n_discordant']}, chi2_cc={mc['chi2_cc']:.3f}, p={mc['p_value']:.4g}",
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for judge, calibrate_export, calibrate_score, and compare."""
    parser = argparse.ArgumentParser(description="EgoBlind Vertex AI Gemini judge & statistical evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_judge = sub.add_parser("judge", help="Evaluate predictions with Vertex AI Gemini (streaming + resume).")
    p_judge.add_argument("--pred_jsonl", type=Path, required=True)
    p_judge.add_argument("--out_jsonl", type=Path, required=True)
    p_judge.add_argument("--gt_csv", type=Path, default=None, help="Optional EgoBlind CSV to join question/answers/type.")
    p_judge.add_argument("--project_id", default=DEFAULT_PROJECT_ID)
    p_judge.add_argument("--location", default="global")
    p_judge.add_argument("--model", default=DEFAULT_MODEL)
    p_judge.add_argument("--thinking_level", default="LOW", help="Gemini 3.x thinking level (default: LOW).")
    p_judge.add_argument("--max_retries", type=int, default=5)
    p_judge.add_argument("--dry_run", action="store_true", help="Validate inputs and print sample prompt with 0 API calls.")

    p_exp = sub.add_parser("calibrate_export", help="Export stratified calibration CSV for human annotation.")
    p_exp.add_argument("--eval_jsonl", type=Path, required=True)
    p_exp.add_argument("--out_csv", type=Path, required=True)
    p_exp.add_argument("--n", type=int, default=40)
    p_exp.add_argument("--seed", type=int, default=42)

    p_cal = sub.add_parser("calibrate_score", help="Compute human vs Gemini agreement, confusion matrix, and Cohen's Kappa.")
    p_cal.add_argument("--annotated_csv", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="Compare two evaluated runs with paired McNemar's test.")
    p_cmp.add_argument("--eval_a", type=Path, required=True)
    p_cmp.add_argument("--eval_b", type=Path, required=True)
    p_cmp.add_argument("--name_a", default=None)
    p_cmp.add_argument("--name_b", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    if args.command == "judge":
        res = run_judge(
            pred_jsonl=args.pred_jsonl,
            out_jsonl=args.out_jsonl,
            gt_csv=args.gt_csv,
            project_id=args.project_id,
            location=args.location,
            model=args.model,
            thinking_level=args.thinking_level or None,
            max_retries=args.max_retries,
            dry_run=args.dry_run,
        )
        if res["dry_run"]:
            print(
                f"[DRY RUN] total={res['total']} | done={res['already_done']} | "
                f"pending={res['pending']} | skipped_missing_gt={res['skipped_missing_gt']}"
            )
            if res["sample_prompt"]:
                print("\n--- SAMPLE TABLE 14 PROMPT ---\n" + res["sample_prompt"])
        else:
            print(f"Evaluated: {res['evaluated_now']} new, {res['resumed']} resumed (total={res['total']})\n")
            print(format_accuracy_table(res["summary"]))
    elif args.command == "calibrate_export":
        sample = export_calibration_sample(args.eval_jsonl, args.out_csv, n=args.n, seed=args.seed)
        print(f"Exported {len(sample)} stratified items to {args.out_csv} (fill 'human_pred' with yes/no).")
    elif args.command == "calibrate_score":
        res = score_calibration_csv(args.annotated_csv)
        c = res["confusion"]
        print(f"Human vs Judge calibration (N={res['n']}):")
        print(f"  Agreement : {100.0 * res['agreement']:.2f}%")
        print(f"  Cohen's K : {res['kappa']:.4f}")
        print(
            f"  Confusion : H=yes/J=yes={c['human_yes_judge_yes']}, H=yes/J=no={c['human_yes_judge_no']}, "
            f"H=no/J=yes={c['human_no_judge_yes']}, H=no/J=no={c['human_no_judge_no']}"
        )
    elif args.command == "compare":
        res = compare_eval_runs(args.eval_a, args.eval_b)
        name_a = args.name_a or args.eval_a.stem
        name_b = args.name_b or args.eval_b.stem
        print(format_compare_report(res, name_a=name_a, name_b=name_b))


if __name__ == "__main__":
    main()
