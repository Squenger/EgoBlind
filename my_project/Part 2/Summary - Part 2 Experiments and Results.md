# EgoBlind — Part 2: Experiments and Results Log

Living log updated after every Part 2 phase with key metrics, what worked, what did not work, conclusions, and explicit keep/drop (`GO` / `NO-GO`) verdicts. All runs are strictly aligned on the **344** common EgoBlind questions (`342` unique `(video_id, question)` pairs) under frozen `Qwen/Qwen2.5-VL-7B-Instruct` BF16, `min_pixels=3136`, `max_pixels=151200`, and `gemini-3.8-flash` (Table 14) judging.

---

## Reference Baselines (Part 1, `N=344`)

| Baseline | Global | Top-3 | Navigation | Safety Warnings | Info Reading | Mean Lat. |
|---|---:|---:|---:|---:|---:|---:|
| `Single Frame at tQ (Q-Frame, N=1)` | 58.14% | 56.93% | 48.47% | 70.71% | 64.86% | 2.152s |
| `Uniform Sampling (N=8)` | 55.23% | 55.12% | 47.96% | 67.68% | 59.46% | 1.493s |
| `Hybrid 6+2 (N=8)` | 56.98% | 56.63% | 51.53% | 64.65% | 62.16% | 1.518s |
| `Top-K Spaced (N=16)` | 57.85% | 58.13% | 49.49% | 72.73% | 64.86% | 2.186s |

---

## Part 2.1 — Training-Free Lightweight Binary Routers (Pre-Inference)

- **Idea**: Route each question before VLM inference to `Q-Frame (N=1)` vs `Hybrid` / `Top-K Spaced` using 1-token logits from `Qwen2.5-0.5B-Instruct` (`text_05b`), `Qwen2.5-VL-3B-Instruct` text-only (`text_3b`), or `Qwen2.5-VL-3B-Instruct` + frame at `tQ` (`vision_3b`).
- **Key numbers (threshold = 0.50)**:
  - `text_05b + Hybrid 6+2 (N=8)`: **57.56%** global (`10.8%` HISTORY, `1.75` avg frames, `2.202s`, vs Q-Frame `p=0.688`).
  - `text_3b + Hybrid 6+2 (N=8)`: **58.14%** global (collapsed to **0.0%** HISTORY — identical to Q-Frame).
  - `vision_3b + Hybrid 6+2 (N=8)`: **55.81%** global (`62.2%` HISTORY, `5.35` avg frames, `3.092s`, vs Q-Frame `p=0.358`).
  - `vision_3b + Top-K Spaced (N=16)`: **55.52%** global (`62.2%` HISTORY, `10.33` avg frames, `3.534s`).
- **What worked**: 100% 1-token compliance across all three routers; clean probability logging.
- **What did not work**: Zero-shot pre-inference routers cannot predict whether multi-frame history will help; `text_3b` collapsed to 0% HISTORY and `vision_3b` over-routed (62% HISTORY) while losing accuracy.
- **Conclusion & Verdict**: **NO-GO** (clean negative result: pre-inference zero-shot routing fails to beat `Q-Frame`).

---

## Part 2.2 — VideoRouter Visual Verifier & Question-Form CV5 Control

- **Idea**: (a) **VideoRouter**: post-hoc position-debiased visual verifier (`Qwen2.5-VL-7B-Instruct`, 2 passes A/B & B/A) selecting between `Q-Frame` and multi-frame answers; (b) **Question-Form CV5**: leak-free 5-fold CV zero-GPU router based on the leading question word (`Where`, `What`, `Yes/No`, `How`, `Other`).
- **Key numbers**:
  - `Question-Form CV5 + Hybrid 6+2 (N=8)`: **60.76%** global (**+2.62 pp** vs Q-Frame, **+5.53 pp** vs Uniform N=8 with **p = 0.0271**; Nav **53.57%**, Safety **69.70%**, Info **67.57%**, `36.3%` HISTORY, **1.782s** — faster than Q-Frame!). Discriminant accuracy: **62.50%** (`55/88`).
  - `VideoRouter (Top-K Spaced N=8)`: **60.47%** global (`15.7%` HISTORY, `5.614s`, vs `topk_spaced_n8` **p = 0.0370**). Discriminant accuracy: **64.21%** (`61/95`).
  - `VideoRouter (Hybrid N=8)`: **59.88%** global (`14.8%` HISTORY, `9.000s`).
  - `VideoRouter (Top-K Spaced N=16)`: **60.47%** global (Safety **73.74%**, `11.6%` HISTORY, `7.938s`, vs Q-Frame `11/3`, `p = 0.0574`).
  - Verifier diagnostics: 100% 1-token A/B compliance, `77.5%–80.1%` position consistency, `6.4%–7.6%` identical-answer skip rate.
- **What worked**: Both methods beat `Q-Frame (58.14%)` and break the 60% barrier (**60.76%** for Question-Form CV5 + Hybrid N=8; **60.47%** for VideoRouter); `Question-Form CV5 + Hybrid N=8` achieves statistically significant gain over `Uniform N=8` (`p=0.027`) at **0 GPU routing overhead** and lower latency (`1.782s`).
- **What did not work**: VideoRouter has heavy end-to-end latency (`5.6–9.0s` due to running both branches + 2 verifier passes) and strong conservatism (`11.6–15.7%` HISTORY).
- **Conclusion & Verdict**: **GO — KEEP** `Question-Form CV5 + Hybrid 6+2 (N=8)` (**60.76%**) as primary strong routing baseline and `VideoRouter` (**60.47%**) as training-free post-hoc verifier reference.

---

## Phase V2.1 — Two-Step Anti-Sycophancy Prompting (Iteration 1)

- **Idea**: Replace Table 12 prompt with a 2-line structured anti-sycophancy prompt (`Visual check:` then `Answer:`, `max_new_tokens=96`, judge grading ONLY `Answer:`) to reduce hallucination/sycophancy on the **102 common failures (29.65%)**.
- **Key numbers (`N=344` aligned)**:
  - **Two-Step `Q-Frame (N=1)`**: **52.91%** global (**-5.23 pp** vs 58.14%, McNemar 50/68, `p=0.117`); Nav **57.65%** (**+9.18 pp**), Safety **44.44%** (**-26.27 pp**), Info **48.65%** (**-16.21 pp**); Mean latency `2.149s` (TTFT `0.215s`, Decode `1.934s`, `33.3` tok).
  - **Two-Step `Hybrid 6+2 (N=8)`**: **50.58%** global (**-6.40 pp** vs 56.98%, statistically significant regression McNemar 37/59, **p = 0.0316**); Nav **42.86%** (-8.67 pp), Safety **59.60%** (-5.05 pp), Info **67.57%** (**+5.41 pp**); Mean latency `1.721s` (TTFT `0.871s`, Decode `0.850s`, `15.0` tok).
  - **Two-Step `Question-Form CV5 + Hybrid 6+2 (N=8)`**: **56.98%** global (**-3.78 pp** vs 60.76%, McNemar 38/51, `p=0.203`).
  - **Oracle Pair ceiling**: dropped from **70.35% → 68.60%** (-1.75 pp).
  - **102 Common Failures**: **38/102 (37.3%)** rescued by at least one run (`29/102` Q-Frame, `18/102` Hybrid 6+2, `9/102` both, `64/102` still failed).
  - **Diagnostics**:
    - `Q-Frame (N=1)`: `format_ok = 85.2%`, `0.0%` truncation, `I don't know = 41.9%` (vs `3.2%` baseline), **over-refusal on GT-answerable = 31.9%**, refusal recall on GT-unanswerable = **72.2%** (vs 16.7%), refusal precision = `44.5%`. **36/68 (52.9%)** broken cases were refusals.
    - `Hybrid 6+2 (N=8)`: **`format_ok = 4.1%`** (instruction-following collapse under 8-frame load), `I don't know = 17.2%`, over-refusal = `11.0%`, `5/59 (8.5%)` broken cases were refusals.
- **What worked**:
  - Validated that ~37% of the 102 common failures are sensitive to anti-sycophancy prompting (`38/102` rescued).
  - Strong targeted gains on `Q-Frame` Navigation (**+9.18 pp**, `57.65%`) and `Hybrid 6+2` Info Reading (**+5.41 pp**, `67.57%`), with zero truncation and negligible latency overhead.
- **What did not work**:
  - Severe **over-refusal on `N=1`** (`41.9%` `I don't know`) devastated Safety Warnings (**-26.3 pp**).
  - Severe **2-line format collapse on `N=8`** (`format_ok = 4.1%`), causing a significant accuracy drop (`p = 0.032`).
  - Even the Oracle ceiling dropped (`70.35% → 68.60%`).
- **Conclusion & Verdict**: **NO-GO (do not carry into V2.2–V2.5; report as clean negative result)**. Keep the official Table 12 blind-aware prompt for subsequent phases and move directly to **V2.2**.

---

## Phase V2.2 — Real-Time Latency Audit Without Precomputed SigLIP Cache

- **Idea**: Measure whether EgoBlind can run as a smart-glasses pipeline with **online SigLIP at 2 fps** and **no precomputed `.pt` cache**. Compare **streaming** query latency (frames already available at `t_Q`) vs **cold** on-demand latency (video decode + online SigLIP + VLM) on **50** duration-stratified questions. Frozen Table 12 prompt, greedy decoding, `min_pixels=3136`, `max_pixels=151200`. Videos copied to local tmp before timing; CUDA stages used `torch.cuda.synchronize()`.
- **Scope**: latency / feasibility audit only. No Gemini accuracy re-judge on these 50 samples.

### Key numbers (50 stratified questions)

| Method | Streaming mean | Streaming p95 | Cold mean | Cold p95 | Mean TTFT | Mean decode | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single Frame at tQ (Q-Frame, N=1) | 2.153 s | 3.961 s | 2.344 s | 4.150 s | 0.175 s | 1.958 s | 33.8 |
| Hybrid 6+2 (N=8) | 1.657 s | 2.340 s | 6.906 s | 16.718 s | 0.870 s | 0.647 s | 11.7 |
| Top-K Spaced (N=16) | 2.507 s | 3.277 s | 7.755 s | 17.781 s | 1.755 s | 0.498 s | 9.2 |

**Online SigLIP at 2 fps**
- Per-frame encode: mean **16.0 ms**, p95 **18.4 ms** (budget 500 ms).
- Query-time SigLIP overhead proxy: **16.3 ms**.
- Sustains 2 fps: **True**. Negligible at `t_Q` (<50 ms): **True**.

**Remaining budget vs real-time targets (streaming mean)**
- Q-Frame: vs 1.5 s = **-0.653 s**; vs 2.0 s = **-0.153 s**.
- Hybrid 6+2 (N=8): vs 1.5 s = **-0.157 s**; vs 2.0 s = **+0.343 s**.
- Top-K Spaced (N=16): vs 1.5 s = **-1.007 s**; vs 2.0 s = **-0.507 s**.

**Other diagnostics**
- Q-Frame slower than Hybrid on streaming mean: **True** (2.153 s vs 1.657 s).
- Q-Frame decode vs generated-token correlation: **0.99999**.
- Drive vs local tmp causal decode on 5 videos: **3.643 s** vs **3.531 s**.
- Peak CUDA memory: **16.579 GB** (fits L4 24 GB).
- Automated Critic bottleneck label: **cold_video_decode**.
- Automated feasibility verdict: **NO-GO** because Hybrid streaming **p95 = 2.340 s > 2.0 s**, even though Hybrid streaming **mean = 1.657 s < 2.0 s**.

### What happened
The run succeeded end-to-end: 50 questions, no SigLIP cache, streaming and cold timings, online 2 fps encoding, TTFT/decode split, Drive vs tmp I/O probe, and the four report figures. Q-Frame streaming mean (**2.153 s**) reproduces the Part 1 cached-SigLIP latency (**2.152 s**), so removing the cache did not change the single-frame VLM cost.

Two operating modes must not be mixed:
1. **Streaming / smart glasses**: SigLIP runs continuously in the background; at `t_Q` the query pays sampling + VLM only.
2. **Cold / on-demand**: the system first decodes the causal video and encodes SigLIP, then runs the VLM. Multi-frame cold means jump to **6.9–7.8 s**.

### What worked
- **Online SigLIP is solved.** 16 ms/frame is ~30× under the 500 ms 2 fps slot, and query-time overhead is ~16 ms. The precomputed cache is not required for real-time scoring.
- **Hybrid 6+2 (N=8) is the only streaming candidate near the 2.0 s mean target** (1.657 s, +0.343 s remaining). It is also faster than Q-Frame, matching Part 1.
- **The Q-Frame vs Hybrid latency paradox is explained again**: Q-Frame generates **33.8** tokens and spends **1.958 s** in decode; Hybrid generates **11.7** tokens and spends **0.647 s** in decode. Correlation decode/tokens on Q-Frame is essentially 1.0. Extra frames shorten answers; they do not automatically slow the query.
- **Drive FUSE is not the main tax** on this probe (+0.11 s vs tmp).
- **VRAM is comfortable** (16.6 GB peak).

### What did not work
- **No method hits the 1.5 s streaming mean target.** Closest is Hybrid, short by **157 ms**.
- **Q-Frame and Top-K Spaced (N=16) miss the 2.0 s mean target** (2.153 s and 2.507 s).
- **Tails are not real-time.** Hybrid streaming p95 is **2.340 s**, which is why the automated rule returns NO-GO even though the Hybrid mean is under 2.0 s. Q-Frame p95 is **3.961 s**.
- **Cold multi-frame decode is unusable for glasses.** Hybrid cold mean **6.906 s** / p95 **16.718 s**; Top-K cold mean **7.755 s** / p95 **17.781 s**. A wearable cannot reopen and decode the video at question time.
- **Top-K Spaced (N=16) streaming is prefill-bound** (TTFT **1.755 s**), so extra frames buy Safety accuracy from Part 1 at a real-time cost.
- The Critic label `cold_video_decode` describes the **cold** path. For the intended streaming glasses path, the remaining bottleneck is the **VLM**: decode/verbosity for Q-Frame, TTFT/prefill for N=8/N=16.

### Relevance of the method
The audit is **scientifically relevant and correctly designed**. It asked the right deployment question: can we drop the SigLIP cache and still answer at `t_Q` under causal constraints? The answer on SigLIP is yes. The answer on full smart-glasses real-time is no, with a precise remaining gap.

Keep the measurement protocol (streaming vs cold, online 2 fps, TTFT vs decode, tmp copy, CUDA sync). Do **not** spend V2.3/V2.4 budget on SigLIP acceleration. Spend it on:
- **V2.3**: visual-token / TTFT reduction (Q-Frame multi-resolution, FlashVID), especially Hybrid N=8 prefill (**0.870 s**) and Top-K N=16 prefill (**1.755 s**).
- **Q-Frame latency**: still dominated by long answers (**~1.96 s decode**), so token pruning helps N=1 less than verbosity control.
- **V2.4 routing**: Hybrid remains the latency-friendly multi-frame branch; Q-Frame remains the accuracy anchor from Part 1, but it is not the fast branch.

### Full Critic report (as produced on Colab)

```
# Report - Part V2.2 Real-Time Latency Audit Critic Analysis and Feasibility Verdict

## Setup
- No precomputed SigLIP `.pt` cache was read.
- Official Table 12 blind-aware prompt, greedy decoding, `min_pixels=3136`, `max_pixels=151200`.
- Videos were copied to local tmp before timing; CUDA stages used `torch.cuda.synchronize()`.
- Samples: **50** stratified questions.

## Streaming vs cold latency (mean seconds)

| Method | Streaming mean | Streaming p95 | Cold mean | Cold p95 | Mean TTFT | Mean decode | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single Frame at tQ (Q-Frame, N=1) | 2.153 | 3.961 | 2.344 | 4.150 | 0.175 | 1.958 | 33.8 |
| Hybrid 6+2 (N=8) | 1.657 | 2.340 | 6.906 | 16.718 | 0.870 | 0.647 | 11.7 |
| Top-K Spaced (N=16) | 2.507 | 3.277 | 7.755 | 17.781 | 1.755 | 0.498 | 9.2 |

## Online SigLIP at 2 fps
- Per-frame encode: mean **16.0 ms**, p95 **18.4 ms** (budget 500 ms).
- Query-time SigLIP overhead proxy (mean frame encode): **16.3 ms**.
- Sustains 2 fps: **True**.
- Negligible at tQ (<50 ms): **True**.

## TTFT vs decode (why Q-Frame can be slower than Hybrid)
- Q-Frame mean tokens: **33.8**; Hybrid mean tokens: **11.7**.
- Q-Frame slower than Hybrid on streaming mean: **True**.
- Decode vs token correlation (Q-Frame): **0.9999947426932425**.

## Remaining budget for V2.3 / V2.4
- Single Frame at tQ (Q-Frame, N=1): remaining vs 1.5 s = **-0.653 s**; vs 2.0 s = **-0.153 s**.
- Hybrid 6+2 (N=8): remaining vs 1.5 s = **-0.157 s**; vs 2.0 s = **+0.343 s**.
- Top-K Spaced (N=16): remaining vs 1.5 s = **-1.007 s**; vs 2.0 s = **-0.507 s**.

## Drive vs local tmp I/O
- Mean causal decode: Drive **3.643 s** vs tmp **3.531 s** on 5 videos.

## Critic verdict
- True bottleneck: **cold_video_decode**.
- Peak CUDA memory: **16.579 GB**.
- Smart-glasses real-time feasibility: **NO-GO**.

V2.3 (Q-Frame multi-resolution, FlashVID) and V2.4 (ReQuest) should spend their remaining budget on the VLM bottleneck identified above, not on SigLIP if online 2 fps encoding is already negligible.
```

- **Conclusion & Verdict**: **NO-GO for smart-glasses real-time** (1.5 s unmet; Hybrid p95 2.340 s > 2.0 s; cold multi-frame unusable). **GO / KEEP the protocol and the SigLIP finding**: online 2 fps encoding is negligible, so subsequent phases should attack VLM TTFT/decode, not SigLIP. Hybrid 6+2 (N=8) remains the only streaming branch close to 2.0 s mean.

---

## Upcoming Phases (Template)

*(Append each new phase here immediately after receiving commented results: Idea, Key Numbers, What Worked, What Did Not Work, Conclusion & GO/NO-GO Verdict.)*
