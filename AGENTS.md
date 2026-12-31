# Permanent Rules for the EgoBlind Project

These rules strictly apply to **all** present and future parts of the EgoBlind project.

## 1. Code Standards (Ponytail Skill)

- Apply the Ponytail skill systematically: ultra-concise, readable code, clean file headers and technical comments.
- **English-only project**: All repository files added or modified by us (rules, docs, code, variable names, comments, docstrings, print statements, notebooks, generated reports, `images/` folder/file names, and figure labels) must be in English. Keep wording concise and direct.
- Do not use Pydantic by default (prefer `dataclasses` or plain `dict`s).
- Write local `pytest` unit tests (0 GPU) for every new script and verify they pass before finishing.

## 2. Strict Scientific Rules

- 100% training-free / zero-shot paradigm.
- Strict causality: never decode or read any frame at `t > t_Q`.
- Chronological order: always sort selected frames by ascending timestamp before any VLM.
- Iso-conditions: always evaluate `N=8` and `N=16` budgets in separate tables, same Qwen resolution (`min_pixels=3136`, `max_pixels=151200`), same judge (`gemini-3.8-flash` on Vertex AI `egoblind-mva`).
- Strict question alignment by `(question_id, video_id, question)` to preserve duplicate `(video_id, question)` pairs at distinct `t_q`.

## 3. Report-Ready Figures and `images/` Directory

- **Mandatory location**: `<project_root>/images/<Explicit Part Name>/` (e.g. `images/Part 2 - Router/`, `images/Part 2.2 - VideoRouter/`). Never mix figures from different parts. On Colab, automatically copy each PNG to the equivalent Google Drive subfolder.
- **Clean filenames**: spaces and hyphens, zero underscores or code names (e.g. `Figure 1a - Sampling Choice on Discriminant Cases (Budget N=8).png`), handled via `pathlib.Path`.
- **Zero underscores or internal identifiers on visuals**: always display full explicit English model and method names:
  - `Text Router — Qwen2.5-0.5B-Instruct`
  - `Text Router — Qwen2.5-VL-3B-Instruct (no image)`
  - `Vision + Text Router — Qwen2.5-VL-3B-Instruct (frame at tQ)`
  - `Visual Verifier — Qwen2.5-VL-7B-Instruct`
  - `Single Frame at tQ (Q-Frame, N=1)`
  - `Uniform Sampling (N=8)` / `Uniform Sampling (N=16)`
  - `Hybrid 6+2 (N=8)` / `Hybrid 12+4 (N=16)`
  - `Top-K Spaced (N=8)` / `Top-K Spaced (N=16)`
  - `Oracle (perfect choice)`
- **Academic readability**: `300 dpi`, white background, no top/right spines, wide airy figures, horizontal bars for long labels, zero text overlap, sober colorblind-friendly palette, `bbox_inches="tight"`.

## 4. Git Hygiene & Multi-Machine Workflow (Mac, Windows PC, Colab)

- Work only on personal fork `Squenger/EgoBlind`, branch `adaptive-sampling`. Never open a Pull Request to `doc-doc/EgoBlind`.
- Never commit or download heavy files locally (`.mp4`, `.pt`, `.npy`, `cache/`, `results/`, `videos/`). Ensure `.gitignore` allows `.png` files under `images/`.
- On Colab, always serialize `.jsonl` outputs live to Google Drive with `--resume`.

## 5. Persistent Experiment Result Logs

- Maintain two persistent Markdown result logs in English:
  - Part 1 summary: `my_project/Part 1 - Experiment Results Summary.md`
  - Part 2 living log: `my_project/Part 2/Summary - Part 2 Experiments and Results.md`
- **Mandatory update rule**: Whenever the user shares commented experimental results for any phase or step, ALWAYS update the corresponding Markdown log with key numbers, what worked, what did not work, scientific takeaways, and an explicit keep/drop (`GO` / `NO-GO`) decision so no result or conclusion is lost across sessions.
