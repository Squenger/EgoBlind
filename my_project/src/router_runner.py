"""Training-free 1-forward-pass binary router for EgoBlind (logits '1' vs '2', no generate())."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from my_project.src.analyze_phase41 import align_runs, load_all_runs, load_eval_csv
from my_project.src.video_io import build_video_index, load_last_causal_frame, resolve_video_path
from my_project.src.vlm_runner import CAUSAL_EPS, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS

ROUTER_MODES: tuple[str, ...] = ("text_05b", "text_3b", "vision_3b")
MODE_MODELS: dict[str, str] = {
    "text_05b": "Qwen/Qwen2.5-0.5B-Instruct",
    "text_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "vision_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
}

TEXT_PROMPT_TEMPLATE = (
    "You are a fast router for a first-person visual assistant helping a blind user.\n"
    "Decide whether answering the question likely needs only the current instant frame (1) "
    "or earlier video history (2):\n"
    "- 1: the current frame alone is likely enough (reading a nearby sign/display, identifying "
    "an object right in front, checking an immediate obstacle).\n"
    "- 2: past video context is needed (navigation, locating an entrance/exit/stop, tracking "
    "motion, or recalling something passed earlier).\n\n"
    "Examples:\n"
    "Question: What temperature is shown on the thermostat display right in front of me?\n"
    "Answer: 1\n\n"
    "Question: Did we already walk past the post office entrance along this block?\n"
    "Answer: 2\n\n"
    "Question: {question}\n"
    "Reply with a single digit: 1 or 2."
)

VISION_PROMPT_TEMPLATE = (
    "You are a fast router for a first-person visual assistant helping a blind user.\n"
    "Look at the attached current video frame at query time and decide:\n"
    "- 1: ONLY if the answer to the question is clearly visible and readable in this single image.\n"
    "- 2: if this image is blurry, obstructed, too close, or does not contain the needed "
    "information and earlier video frames are required.\n\n"
    "Examples:\n"
    "Question: What temperature is shown on the thermostat display right in front of me?\n"
    "(Assume the digits on the thermostat screen are sharp and fully visible.)\n"
    "Answer: 1\n\n"
    "Question: Did we already walk past the post office entrance along this block?\n"
    "(The current frame only shows plain sidewalk ahead without the earlier storefront.)\n"
    "Answer: 2\n\n"
    "Question: {question}\n"
    "Reply with a single digit: 1 or 2."
)


def build_router_prompt(question: str, use_vision: bool = False) -> str:
    """Format the 2-shot binary routing prompt ('1' = RECENT, '2' = HISTORY)."""
    tmpl = VISION_PROMPT_TEMPLATE if use_vision else TEXT_PROMPT_TEMPLATE
    return tmpl.format(question=str(question).strip())


def _select_dtype(torch_mod: Any) -> Any:
    """Prefer BF16 when GPU supports it, else FP16 on CUDA (Tesla T4), else FP32."""
    if torch_mod.cuda.is_available():
        return torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16
    return torch_mod.float32


def score_router_logits(
    next_logits: Any,
    id_1: int,
    id_2: int,
    decode_fn: Callable[[int], str],
) -> dict[str, Any]:
    """Compute exact 2-class softmax p_history and full-vocab top-1 sanity check from last-token logits."""
    if hasattr(next_logits, "detach"):
        arr = next_logits.detach().float().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(next_logits, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D logits vector, got shape {arr.shape}")

    logit_1 = float(arr[id_1])
    logit_2 = float(arr[id_2])
    m = max(logit_1, logit_2)
    e1 = math.exp(logit_1 - m)
    e2 = math.exp(logit_2 - m)
    p_history = e2 / (e1 + e2)

    top1_id = int(np.argmax(arr))
    max_all = float(arr[top1_id])
    lse = max_all + float(np.log(np.sum(np.exp(arr - max_all))))
    top1_prob = float(math.exp(max_all - lse))

    return {
        "logit_1": logit_1,
        "logit_2": logit_2,
        "p_history": p_history,
        "decision": "HISTORY" if p_history >= 0.5 else "RECENT",
        "top1_token": str(decode_fn(top1_id)),
        "top1_prob": top1_prob,
    }


def load_target_items(eval_csv: Path, exp_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return Part 1 aligned items (preserving duplicate (vid, question) pairs), or full CSV fallback."""
    eval_meta = load_eval_csv(eval_csv)
    if exp_dir is not None and Path(exp_dir).is_dir():
        runs, _ = load_all_runs(Path(exp_dir), eval_meta, stem=eval_csv.stem)
        if runs:
            aligned = align_runs(runs, eval_meta)
            sample_run = next(iter(runs.values()))
            return [
                {
                    "question_id": sample_run[k]["question_id"],
                    "video_id": sample_run[k]["video_id"],
                    "question": sample_run[k]["question"],
                    "category": sample_run[k]["category"],
                    "t_q": float(sample_run[k]["t_q"]),
                }
                for k in aligned["common_keys"]
            ]
    return [
        {
            "question_id": m["question_id"],
            "video_id": m["video_id"],
            "question": m["question"],
            "category": m["category"],
            "t_q": float(m["t_q"]),
        }
        for m in sorted(eval_meta.values(), key=lambda x: x["csv_idx"])
    ]


def _load_completed_qids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                qid = str(json.loads(s).get("question_id", "")).strip()
            except json.JSONDecodeError:
                continue
            if qid:
                done.add(qid)
    return done


def _load_model_and_processor(mode: str, torch_mod: Any) -> tuple[Any, Any, Any, Any]:
    model_name = MODE_MODELS[mode]
    dtype = _select_dtype(torch_mod)
    if mode == "text_05b":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
        ).eval()
        return model, tokenizer, tokenizer, dtype

    # Both text_3b and vision_3b share Qwen2.5-VL-3B and its processor to isolate visual input.
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=DEFAULT_MIN_PIXELS,
        max_pixels=DEFAULT_MAX_PIXELS,
    )
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = DEFAULT_MIN_PIXELS
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = DEFAULT_MAX_PIXELS
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    ).eval()
    tokenizer = getattr(processor, "tokenizer", processor)
    return model, processor, tokenizer, dtype


def run_router(
    mode: str,
    eval_csv: Path,
    exp_dir: Path | None,
    video_dir: Path | None,
    out_dir: Path,
    limit: int | None = None,
    resume: bool = False,
) -> Path:
    """Run 1-forward-pass routing on aligned items and save incremental router_{mode}.jsonl."""
    if mode not in ROUTER_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {ROUTER_MODES}")

    import torch

    items = load_target_items(eval_csv, exp_dir)
    if limit is not None:
        items = items[: max(0, int(limit))]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"router_{mode}.jsonl"
    done_qids = _load_completed_qids(out_jsonl) if resume else set()
    pending = [it for it in items if it["question_id"] not in done_qids]

    use_vision = mode == "vision_3b"
    vid_index = build_video_index(Path(video_dir)) if (use_vision and video_dir is not None) else None
    model = processor = tokenizer = None

    try:
        model, processor, tokenizer, dtype = _load_model_and_processor(mode, torch)
        ids_1 = tokenizer.encode("1", add_special_tokens=False)
        ids_2 = tokenizer.encode("2", add_special_tokens=False)
        assert len(ids_1) == 1 and len(ids_2) == 1, f"Expected 1-token digits, got '1'={ids_1}, '2'={ids_2}"
        id_1, id_2 = int(ids_1[0]), int(ids_2[0])

        target_device = next(model.parameters()).device
        use_cuda = target_device.type == "cuda"
        dtype_name = str(dtype).replace("torch.", "")
        model_name = MODE_MODELS[mode]

        file_mode = "a" if resume else "w"
        n_ok = 0
        n_comp = 0
        n_hist = 0
        lat_sum = 0.0
        dec_sum = 0.0

        with out_jsonl.open(file_mode, encoding="utf-8") as fout:
            for it in pending:
                prompt = build_router_prompt(it["question"], use_vision=use_vision)
                decode_latency_s = 0.0
                frame_ts: float | None = None

                if mode == "text_05b":
                    messages = [{"role": "user", "content": prompt}]
                    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer([chat], return_tensors="pt")
                elif mode == "text_3b":
                    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[chat], padding=True, return_tensors="pt")
                else:
                    if video_dir is None:
                        raise ValueError("--video_dir is required for vision_3b.")
                    vpath = resolve_video_path(Path(video_dir), it["video_id"], index=vid_index)
                    if vpath is None:
                        raise FileNotFoundError(f"Video not found for video_id={it['video_id']!r} in {video_dir}")
                    td0 = time.perf_counter()
                    frame, frame_ts = load_last_causal_frame(vpath, it["t_q"])
                    decode_latency_s = time.perf_counter() - td0
                    assert frame_ts <= it["t_q"] + CAUSAL_EPS, f"Causality violation: {frame_ts} > {it['t_q']}"
                    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[chat], images=[frame], padding=True, return_tensors="pt")

                inputs = {k: (v.to(target_device) if hasattr(v, "to") else v) for k, v in inputs.items()}

                if use_cuda:
                    torch.cuda.synchronize(target_device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = model(**inputs)
                if use_cuda:
                    torch.cuda.synchronize(target_device)
                router_latency_s = time.perf_counter() - t0

                scored = score_router_logits(
                    out.logits[0, -1, :].float(),
                    id_1=id_1,
                    id_2=id_2,
                    decode_fn=lambda tid: tokenizer.decode([tid]),
                )
                rec = {
                    "question_id": it["question_id"],
                    "video_id": it["video_id"],
                    "question": it["question"],
                    "category": it["category"],
                    "t_q": it["t_q"],
                    "mode": mode,
                    "model_name": model_name,
                    "dtype": dtype_name,
                    **scored,
                    "router_latency_s": float(router_latency_s),
                    "decode_latency_s": float(decode_latency_s),
                    "frame_ts": frame_ts,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

                n_ok += 1
                n_comp += int(scored["top1_token"] in {"1", "2"})
                n_hist += int(scored["decision"] == "HISTORY")
                lat_sum += router_latency_s
                dec_sum += decode_latency_s

        if n_ok:
            print(
                f"[{mode}] wrote {n_ok} rows (skipped {len(done_qids)}) -> {out_jsonl} | "
                f"dtype={dtype_name} | HISTORY={100.0 * n_hist / n_ok:.1f}% | "
                f"1-token={100.0 * n_comp / n_ok:.1f}% | "
                f"router={1000.0 * lat_sum / n_ok:.1f}ms | decode={1000.0 * dec_sum / n_ok:.1f}ms"
            )
        else:
            print(f"[{mode}] nothing pending (already done={len(done_qids)}) -> {out_jsonl}")
        return out_jsonl
    finally:
        del model, processor, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EgoBlind training-free 1-forward-pass binary router.")
    parser.add_argument("--mode", choices=ROUTER_MODES, required=True)
    parser.add_argument("--eval_csv", type=Path, default=Path("my_project/splits/eval_subset.csv"))
    parser.add_argument("--exp_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments"))
    parser.add_argument("--video_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/test_videos"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/drive/MyDrive/EgoBlind_data/experiments/router"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    eval_csv = args.eval_csv if args.eval_csv.is_file() else (_ROOT / args.eval_csv)
    run_router(
        mode=args.mode,
        eval_csv=eval_csv,
        exp_dir=args.exp_dir,
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
